"""Brain adapter: plugs the coordination controllers into the simulator's hook (swarm/sim/brain.py).

    .venv/bin/python -m swarm.sim.run --controller swarm.coordination.sim_adapter:make_controller ...

Factory: `make_controller(public: PublicScenario) -> SimController`. Each 0.1 s tick the engine calls
`step(t, {drone_id: Observation})` for live drones and applies the returned `{drone_id: Command}`:
  - one ScoutController per scout and one CoordinatorController for "c", each with its own state (the
    PerDroneController rule: drones exchange information only through Command.outbox);
  - Observation.inbox [(src, msg)] -> the controller's inbox; ControlOutput.messages -> Command.outbox;
  - Observation.neighbors (id, dx, dy, dz, dvx, dvy, dvz) relative -> [(rel_pos, abs_vel)] for the CBF filter;
  - ControlOutput.velocity (CBF-filtered) -> Command.velocity every tick. The simulator only applies velocity
    overrides in FLYING mode, so on a drone's first tick on the ground the adapter also sends a one-point
    waypoint list above its pad (this switches GROUND -> FLYING); after that only velocities are sent;
  - Observation.frames -> tags through an optional per-scout perception callable (see `perception`); with
    none, scouts emit no tags (coverage, fault handling, separation and NFZ still run; victims cannot be
    found). Killed scouts get no observation; the simulator lands them.
    Look closing (tracker flush hook): a scout's open looks are flushed when its confirm hover ends, when it
    lands, and once when the coordinator declares the mission complete; between frames the tracker's
    close_stale(t) runs every tick, so a look also closes when the scout stops producing frames.
  - Logging (optional `log=IntegrationLog()`): one detections line per processed frame, every Tag produced
    (with its first-send time and number of radio sends) and, at the end, the coordinator's fused tracks.
    `write_outputs(out_dir)` writes detections.jsonl and tags.jsonl (swarm.experiments.score reads them).
Optional engine hooks: trace_signals() (fault_det, orphans, orphan_age, declared_failed_s0..s2) and done()
(coordinator mission_complete, plus 5 s so the last events reach the log).

Only public data is used: PublicScenario (never swarm.sim.truth) and the sanitised ScenarioConfig.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from swarm.interfaces import COORD_ID, SCOUT_IDS, Status, Tag
from swarm.sim.brain import Command

from .controller import CoordinatorController, ScoutController
from .gridmap import GridMap
from .params import CoordParams

# perception(scout_id, public) -> callable(obs) -> [Tag]   (obs = brain.Observation of that scout)
# The callable may also have flush() -> [Tag] and close_stale(t) -> [Tag] (ScoutPerception has both).
PerceptionFactory = Callable[[str, object], Callable[[object], list]]


# ---------------------------------------------------------------- logging

def _r(v, nd=4):
    return round(float(v), nd)


def tag_record(g: Tag) -> dict:
    d = asdict(g)
    for k in ("t_first", "t_last", "est_x", "est_y", "cov_xx", "cov_xy", "cov_yy"):
        d[k] = _r(d[k], 4)
    d["confidence"] = _r(d["confidence"], 6)
    return d


@dataclass
class IntegrationLog:
    """Per-run record of what perception produced and what went over the radio. No wall clock in the
    detections/tags records (they are hashed for determinism); detector wall time is kept separately."""
    detections: list = field(default_factory=list)      # {"scout_id","frame_idx","t","dets":[[x1,y1,x2,y2,s]]}
    tags: dict = field(default_factory=dict)            # tag_id -> record
    det_ms: list = field(default_factory=list)          # detector wall time per processed frame (not hashed)

    def add_frame(self, scout_id: str, frame_idx: int, t: float, dets) -> None:
        self.detections.append({"scout_id": scout_id, "frame_idx": int(frame_idx), "t": _r(t, 3),
                                "dets": [[d.x1, d.y1, d.x2, d.y2, d.score] for d in dets]})

    def add_produced(self, g: Tag, t: float, why: str, scout_status: Optional[str] = None) -> None:
        if g.tag_id not in self.tags:
            self.tags[g.tag_id] = {"kind": "tag", "t_produced": _r(t, 3), "closed_by": why, "t_first_sent": None,
                                   "n_sends": 0, "scout_status": scout_status, "tag": tag_record(g)}

    def add_sent(self, g: Tag, t: float) -> None:
        r = self.tags.get(g.tag_id)
        if r is None:                                     # not produced by our perception (should not happen)
            r = self.tags[g.tag_id] = {"kind": "tag", "t_produced": None, "closed_by": None,
                                       "t_first_sent": None, "n_sends": 0, "tag": tag_record(g)}
        if r["t_first_sent"] is None:
            r["t_first_sent"] = _r(t, 3)
            r["tag"] = tag_record(g)                      # as sent: carries the scout's task_id stamp
        r["n_sends"] += 1


# ---------------------------------------------------------------- per-scout perception

class ScoutPerception:
    """One scout's onboard perception: detections per frame -> LookTracker -> Tags.

    `detect(frame, image) -> [Detection]` is the detector (ONNX on pixels, or the measured stand-in model).
    Frames without an image are skipped when `needs_image` is True."""

    def __init__(self, scout_id: str, detect: Callable, tracker, needs_image: bool = True,
                 log: Optional[IntegrationLog] = None):
        self.scout_id = scout_id
        self.detect = detect
        self.trk = tracker
        self.needs_image = needs_image
        self.log = log
        self.n_frames = 0

    def __call__(self, o) -> list:
        tags = []
        for fr, img in o.frames:
            if self.needs_image and img is None:
                continue
            t0 = time.perf_counter()
            dets = self.detect(fr, img)
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            self.n_frames += 1
            if self.log is not None:
                self.log.add_frame(self.scout_id, fr.frame_idx, fr.t, dets)
                self.log.det_ms.append(dt_ms)
            tags += self.trk.update(fr, dets, velocity_xy=tuple(o.est_vel[:2]))
        tags += self.trk.close_stale(o.t)
        return tags

    def flush(self) -> list:
        return self.trk.flush()

    def close_stale(self, t: float) -> list:
        return self.trk.close_stale(t)


def _tracker(scout_id: str, pub, tracker_kw: Optional[dict], confidence_model, sigma_px: Optional[float] = None):
    """sigma_px: measured box-centre pixel error for the geotag covariance (None = GeotagNoise's 3 px assumption)."""
    from swarm.perception import LookTracker
    from swarm.perception.geotag import GeotagNoise
    kw = dict(tracker_kw or {})
    if confidence_model is not None:
        kw["confidence_model"] = confidence_model
    nkw = {} if sigma_px is None else {"sigma_px": float(sigma_px)}
    return LookTracker(scout_id=scout_id, noise=GeotagNoise.from_profile(pub.cfg.noise, **nkw), **kw)


# ---------------------------------------------------------------- controller

class SimController:
    def __init__(self, pub, params: Optional[CoordParams] = None, perception: Optional[PerceptionFactory] = None,
                 log: Optional[IntegrationLog] = None):
        self.pub = pub
        cfg = pub.cfg
        self.p = params or CoordParams.from_scenario(cfg)
        self.grid = GridMap.from_public(pub, nfz_margin_m=self.p.nfz_margin_m, nfz_extra_m=self.p.nfz_extra_m,
                                        cover_r_m=self.p.cover_r_m)
        self.ids = list(SCOUT_IDS[: cfg.n_scouts])
        self.coord = CoordinatorController(cfg, self.grid, {s: pub.launch[s][:2] for s in self.ids},
                                           pub.launch[COORD_ID], self.p, scout_ids=self.ids)
        self.scouts = {s: ScoutController(s, self.grid, self.p, pub.launch[s]) for s in self.ids}
        self.perc = {s: perception(s, pub) for s in self.ids} if perception is not None else {}
        self.log = log
        self.launched: set = set()
        self.t = 0.0
        self.t_complete: Optional[float] = None
        self._held: dict = {s: [] for s in self.ids}       # flushed tags handed to the scout on its next tick
        self._hover_end: dict = {s: None for s in self.ids}
        self._landed_flushed: set = set()
        self._complete_flushed = False

    def _flush(self, s: str, why: str) -> None:
        f = getattr(self.perc.get(s), "flush", None)
        if f is None:
            return
        for g in f():
            self._held[s].append((g, why))

    def step(self, t: float, obs: dict) -> dict:
        self.t = t
        out = {}
        for d in sorted(obs):
            o = obs[d]
            vel = np.asarray(o.est_vel, float)
            nb = [((n[1], n[2], n[3]), tuple(vel + np.array(n[4:7], float))) for n in o.neighbors]
            msgs = [m for _, m in o.inbox]
            if d == COORD_ID:
                co = self.coord.step(t, msgs, o.est_pos, nb)
                alt = self.p.coord_alt_m
            elif d in self.scouts:
                tags = []
                if d in self.perc:
                    tags = [(g, "frame") for g in self.perc[d](o)]
                tags = self._held[d] + tags
                self._held[d] = []
                sc = self.scouts[d]
                if self.log is not None:
                    st = sc.status.value if isinstance(sc.status, Status) else str(sc.status)
                    for g, why in tags:
                        self.log.add_produced(g, t, why, st)
                co = sc.step(t, o.est_pos, o.est_vel, msgs, [g for g, _ in tags], nb)
                if self.log is not None:
                    for m in co.messages:
                        if isinstance(m.msg, Tag):
                            self.log.add_sent(m.msg, t)
                # flush hook: confirm hover just ended, or the scout is down
                lc = sc.last_confirm
                h_end = lc[2] if lc is not None else None
                if h_end is not None and h_end != self._hover_end[d]:
                    self._hover_end[d] = h_end
                    self._flush(d, "confirm_hover_end")
                if o.mode in ("LANDING", "LANDED") and d in self.launched and d not in self._landed_flushed \
                        and co.status in (Status.LANDING, Status.LANDED):
                    self._landed_flushed.add(d)
                    self._flush(d, "landing")
                alt = self.p.survey_alt_m
            else:
                continue
            cmd = Command(velocity=tuple(float(v) for v in co.velocity),
                          outbox=[(m.dst, m.msg) for m in co.messages], events=list(co.events), status=co.status)
            if d not in self.launched and o.mode in ("GROUND", "LANDED"):
                self.launched.add(d)
                x, y, _ = o.est_pos
                cmd.waypoints = [(float(x), float(y), float(alt))]      # GROUND -> FLYING; velocity takes over
            out[d] = cmd
        if self.coord.mission_complete and self.t_complete is None:
            self.t_complete = t
        if self.t_complete is not None and not self._complete_flushed:
            self._complete_flushed = True
            for s in self.ids:
                if s in obs:
                    self._flush(s, "mission_complete")
        return out

    def trace_signals(self) -> dict:
        return self.coord.trace_signals(self.t)

    def done(self) -> bool:
        return self.t_complete is not None and self.t >= self.t_complete + 5.0

    # ---------------------------------------------------------------- outputs
    def fused_tracks(self) -> list:
        """Every coordinator track at the current time (reported or not), with confidence and state."""
        out = []
        for tr in self.coord.tags.tracks:
            out.append({"kind": "fused", "track_id": tr.track_id, "x": _r(tr.x[0]), "y": _r(tr.x[1]),
                        "confidence": _r(tr.conf, 6), "state": tr.state.value,
                        "reported": bool(tr.conf >= self.p.report_p), "n_tags": len(tr.tag_ids),
                        "tag_ids": list(tr.tag_ids), "scouts": tr.scouts_seen, "sigma_max_m": _r(tr.sigma_max)})
        return out

    def write_outputs(self, out_dir) -> dict:
        """detections.jsonl, tags.jsonl (tags as sent + fused tracks at the end), perception_timing.json."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        log = self.log or IntegrationLog()
        with open(out / "detections.jsonl", "w") as f:
            for rec in log.detections:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        tags = sorted(log.tags.values(), key=lambda r: (r["t_produced"] if r["t_produced"] is not None else -1,
                                                      r["tag"]["tag_id"]))
        fused = self.fused_tracks()
        with open(out / "tags.jsonl", "w") as f:
            for r in tags:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            f.write(json.dumps({"kind": "final", "t": _r(self.t, 3), "report_p": self.p.report_p,
                                "n_tracks": len(fused), "n_reported": sum(r["reported"] for r in fused)},
                               sort_keys=True) + "\n")
            for r in fused:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        ms = np.asarray(log.det_ms, float)
        timing = {"what": "detector wall time per processed frame (detect call only), not part of any hash",
                  "n_frames": int(len(ms))}
        if len(ms):
            timing.update(median_ms=_r(np.median(ms), 2), p90_ms=_r(np.percentile(ms, 90), 2),
                          mean_ms=_r(ms.mean(), 2), max_ms=_r(ms.max(), 2), total_s=_r(ms.sum() / 1000.0, 2))
        (out / "perception_timing.json").write_text(json.dumps(timing, indent=1, sort_keys=True))
        return {"n_frames": len(log.detections), "n_tags": len(tags), "n_tracks": len(fused)}


def make_controller(pub) -> SimController:
    """Engine factory (no perception wired: no tags). See make_factory for a perception-backed variant."""
    return SimController(pub)


def make_factory(perception: Optional[PerceptionFactory] = None, log: Optional[IntegrationLog] = None,
                 params: Optional[CoordParams] = None, holder: Optional[dict] = None,
                 coord_overrides: Optional[dict] = None):
    """Engine factory with perception and logging wired. The built controller is stored in holder["controller"]
    so the caller can write the logs after the run. coord_overrides (used only by the coordination ablation)
    replaces CoordParams fields on top of CoordParams.from_scenario(pub.cfg) when params is not given."""
    def factory(pub):
        p = params
        if p is None and coord_overrides:
            p = CoordParams.from_scenario(pub.cfg, **coord_overrides)
        c = SimController(pub, params=p, perception=perception, log=log)
        if holder is not None:
            holder["controller"] = c
        return c
    factory.__module__ = __name__
    factory.__qualname__ = "make_factory.<perception>" if perception is not None else "make_controller"
    return factory


def onnx_perception(model_path: str, confidence_model=None, mode: str = "tiled", score_threshold: Optional[float] = None,
                    num_threads: int = 4, tracker_kw: Optional[dict] = None,
                    log: Optional[IntegrationLog] = None, sigma_px: Optional[float] = None) -> PerceptionFactory:
    """Per-scout perception from the perception package: OnnxDetector -> LookTracker -> interfaces.Tag.

    Frames are passed in memory (Observation.frames carries the rendered BGR array); frames without an image
    are skipped, so this needs ScenarioConfig.frames True. mode: "tiled" (native-scale 640 tiles) or
    "onepass" (one pass on the whole frame: the detector's letterbox mode; native scale only with a
    960x1280 or dynamic export). The detector is stateless, so one ONNX Runtime session (fixed thread count,
    sequential execution, CPU) is shared by the scouts; each scout has its own tracker. The confidence model
    defaults to the tracker's placeholder (UncalibratedConfidence) until a fitted model is passed; sigma_px (measured
    box-centre error) replaces the 3 px assumption in the geotag covariance when given."""
    det_mode = {"tiled": "tiled", "onepass": "letterbox", "letterbox": "letterbox"}[mode]
    shared: dict = {}

    def factory(scout_id: str, pub):
        from swarm.perception import DetectorConfig, OnnxDetector
        if "det" not in shared:
            kw = dict(model_path=str(model_path), mode=det_mode, num_threads=int(num_threads))
            if score_threshold is not None:
                kw["score_threshold"] = float(score_threshold)
            shared["det"] = OnnxDetector(DetectorConfig(**kw))
        det = shared["det"]
        return ScoutPerception(scout_id, det.detect_frame,
                               _tracker(scout_id, pub, tracker_kw, confidence_model, sigma_px),
                               needs_image=True, log=log)
    return factory


def sensor_perception(oracle: Callable, params=None, confidence_model=None, tracker_kw: Optional[dict] = None,
                      log: Optional[IntegrationLog] = None, sigma_px: Optional[float] = None) -> PerceptionFactory:
    """Per-scout perception with the measured stand-in detector (swarm.perception.sensor_model) for no-frames runs.

    `oracle(scout_id, frame_idx) -> (true_pose, victims_xy, distractors_xy)` is supplied by the SIMULATOR side
    (swarm.sim.run); this module never imports ground truth, it only receives it as an argument, exactly like
    MeasuredDetectorModel.emit. Each scout draws from its own seeded stream (seed, 7713, scout index), so runs
    are deterministic. Downstream (geotag from the ESTIMATED pose, tracker, coordinator) is the real code."""
    def factory(scout_id: str, pub):
        from swarm.perception.sensor_model import MeasuredDetectorModel
        model = MeasuredDetectorModel(params, pub.cfg.camera)
        rng = np.random.default_rng([int(pub.cfg.seed), 7713, SCOUT_IDS.index(scout_id)])

        def detect(fr, _img):
            pose, vic, dis = oracle(scout_id, fr.frame_idx)
            return model.emit(fr.frame_idx, pose, vic, dis, rng)
        return ScoutPerception(scout_id, detect, _tracker(scout_id, pub, tracker_kw, confidence_model, sigma_px),
                               needs_image=False, log=log)
    return factory
