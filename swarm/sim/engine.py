"""Mission engine: one deterministic run of 3 scouts + 1 coordinator (T-SIM-1, T-SIM-2).

Loop at dt = 0.05 s (physics), logged at 10 Hz, telemetry/heartbeat at 5 Hz.

Controller interface (what the coordination owners implement; swarm/coordination/baseline.py is the
reference implementation):

  scout controller
      attributes: id, status (Status), task_id, path_index, epoch, look_id
      step(t, nav: NavEstimate, inbox: list[Msg], neighbours: list[NeighbourState])
          -> (VelocityCommand, list[Msg])            # outgoing messages to the coordinator
      queue_tags(t, tags: list[Tag])                  # perception hands finished tags to the scout
  coordinator controller
      attributes: id, status, epoch, events (list of (t, type, actor, details) the engine drains)
      step(t, nav, inbox) -> (VelocityCommand, list[(dst_scout_id, Msg)])
      heartbeat(t, seq) -> Heartbeat
      trace_signals(t) -> dict with fault_det, orphans, orphan_age, link_age_max, declared_failed_<s>
      final_victims() -> list[{x, y, confidence, ...}]

The engine owns ground truth, physics, the cameras, the per-scout perception pipelines, the comms channel,
fault injection and the trace. Controllers and perception only receive navigation estimates and messages.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from swarm.config import REPO, ScenarioConfig
from swarm.coordination.baseline import BaselineCoordinator, BaselineScout, nearest_reachable, plan_static_sectors
from swarm.geometry import Intrinsics, footprint_polygon
from swarm.interfaces import (COORD_ID, DRONE_IDS, PAIRS, SCOUT_IDS, Event, Frame, NeighbourState, Status,
                              Telemetry)
from swarm.perception.tagger import Calibrator, ScoutPerception
from swarm.sim.camera import CameraRenderer
from swarm.sim.comms import Channel
from swarm.sim.dynamics import Fleet, NavNoise
from swarm.sim.imagery import load_crops, load_ortho
from swarm.sim.scenario import generate, rng_for
from swarm.sim.sensor_model import SensorModel, load_sensor_model
from swarm.sim.trace import NOT_AIRBORNE, TraceLogger, cpa_distance


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return "unknown"


class Mission:
    def __init__(self, cfg: ScenarioConfig, out_dir: str | Path | None = None, frames: bool = True,
                 detector=None, save_frames: int = 0, controllers=None):
        self.cfg = cfg
        self.out = Path(out_dir) if out_dir else None
        self.frames_mode = frames
        self.save_frames = save_frames
        t0 = time.perf_counter()
        self.ortho = load_ortho(cfg) if frames else None
        valid = self.ortho.valid if self.ortho is not None else None
        if valid is None and cfg.map_size != "large":
            try:
                valid = load_ortho(cfg).valid
            except Exception:
                valid = None
        self.crops = None
        n_p = n_d = 1
        try:
            self.crops = load_crops(cfg.crop_pool)
            n_p, n_d = len(self.crops.persons), max(len(self.crops.distractors), 1)
        except FileNotFoundError:
            if frames:
                raise
        self.scn = generate(cfg, valid_fn=valid, n_person_crops=n_p, n_distractor_crops=n_d)
        self.t_load = time.perf_counter() - t0
        c = cfg.camera
        self.intr = Intrinsics(c.width, c.height, c.f_mm, c.sensor_w_mm)
        self.K = self.intr.K
        self.renderer = CameraRenderer(self.ortho, c, cfg.appearance, self.crops) if frames else None
        self.sensor_params = load_sensor_model()
        self.sensor = SensorModel(self.sensor_params, self.K, c.width, c.height)
        self.detector = detector
        self.calibrator = Calibrator()
        self.controllers = controllers

    # ------------------------------------------------------------------ setup
    def _build_controllers(self):
        cfg, scn = self.cfg, self.scn
        fw, _ = self.intr.footprint(cfg.dynamics.scout_alt_m)
        plans = plan_static_sectors(scn, len(SCOUT_IDS), lane_m=0.8 * fw)
        scouts = [BaselineScout(s, i, plans[i], scn.base_xy, scn.reach, scn.cell_m, cfg.dynamics.scout_alt_m,
                                takeoff_delay=8.0 * i) for i, s in enumerate(SCOUT_IDS)]
        centre = nearest_reachable(scn.reach, scn.cell_of(scn.width_m / 2, scn.height_m / 2))
        station = ((centre[1] + 0.5) * scn.cell_m, (centre[0] + 0.5) * scn.cell_m)
        from swarm.coordination.baseline import bfs_path, simplify
        route = [((c + 0.5) * scn.cell_m, (r + 0.5) * scn.cell_m)
                 for r, c in simplify(bfs_path(scn.reach, scn.cell_of(*scn.base_xy), centre))]
        coord = BaselineCoordinator(station, cfg.dynamics.coord_alt_m, cfg.match_radius_m, route=route)
        return scouts, coord

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        cfg, scn = self.cfg, self.scn
        dt = cfg.dynamics.dt
        log_every = int(round(0.1 / dt))
        tel_every = int(round(1.0 / cfg.comms.telemetry_hz / dt))
        n = len(DRONE_IDS)
        idx = {d: i for i, d in enumerate(DRONE_IDS)}
        start = np.array([[scn.base_xy[0] + 15.0 * i, scn.base_xy[1]] for i in range(n)])
        start[-1] = [scn.base_xy[0], scn.base_xy[1] + 15.0]
        fleet = Fleet(n, start, cfg.dynamics, rng_for(cfg.seed, "dyn"))
        nav = NavNoise(n, cfg.nav, [rng_for(cfg.seed, "nav", i) for i in range(n)])
        links = {(a, b): rng_for(cfg.seed, "comms", i, j) for i, a in enumerate(DRONE_IDS)
                 for j, b in enumerate(DRONE_IDS) if a != b}
        chan = Channel(cfg.comms, links)
        cam_rng = [rng_for(cfg.seed, "cam", i) for i in range(len(SCOUT_IDS))]
        sens_rng = [rng_for(cfg.seed, "sensor", i) for i in range(len(SCOUT_IDS))]
        scouts, coord = self.controllers() if self.controllers else self._build_controllers()
        percs = [ScoutPerception(s, self.K, cfg.camera.width, cfg.camera.height, nav.sigmas(),
                                 detector=self.detector, calibrator=self.calibrator) for s in SCOUT_IDS]
        log = TraceLogger(self.out)
        frames_dir = (self.out / "frames") if (self.out and self.save_frames) else None
        if frames_dir:
            frames_dir.mkdir(parents=True, exist_ok=True)
        observed = np.zeros(scn.grid.shape, np.uint8)
        first_seen = np.full(scn.grid.shape, np.nan)
        reach_n = max(scn.n_reachable, 1)
        last_shot = [None] * len(SCOUT_IDS)
        frame_id = 0
        saved = 0
        inbox = {d: [] for d in DRONE_IDS}
        tel_seq = {d: 0 for d in DRONE_IDS}
        killed_idx = SCOUT_IDS.index(cfg.faults.kill_scout) if cfg.faults.kill_scout else None
        truly_failed = {s: False for s in SCOUT_IDS}
        blk_prev, blk_end_t = False, None
        prev_pos = fleet.pos.copy()
        sep_min = {p: np.inf for p in PAIRS}
        nfz_min = np.full(n, np.inf)
        t_cov95 = None
        steps = int(round(cfg.duration_s / dt))
        timers = {"render": 0.0, "detect": 0.0, "perception": 0.0}
        n_frames = 0
        wall0 = time.perf_counter()
        t = 0.0
        for k in range(steps + 1):
            t = round(k * dt, 6)
            # ---- faults
            if killed_idx is not None and not truly_failed[SCOUT_IDS[killed_idx]] and t >= cfg.faults.kill_time:
                fleet.kill(killed_idx, cfg.faults.kill_mode)
                truly_failed[SCOUT_IDS[killed_idx]] = True
                log.event(Event(t, "scout_fail", SCOUT_IDS[killed_idx], {"mode": cfg.faults.kill_mode}))
            blk = chan.blackout(t)
            if blk != blk_prev:
                log.event(Event(t, "blackout_start" if blk else "blackout_end", COORD_ID, {}))
                if not blk:
                    blk_end_t = t
                blk_prev = blk
            # ---- comms delivery
            got = chan.deliver(t)
            for d in DRONE_IDS:
                inbox[d].extend(got[d])
            truth_pos = {d: fleet.pos[idx[d]].copy() for d in DRONE_IDS}
            # ---- controllers
            v_cmd = np.zeros((n, 3))
            navs = {}
            for i, d in enumerate(DRONE_IDS):
                roll, pitch, yaw = fleet.attitude(i)
                navs[d] = nav.estimate(i, fleet.pos[i], roll, pitch, yaw)
            for i, sc in enumerate(scouts):
                d = SCOUT_IDS[i]
                if not fleet.controllable[i]:
                    inbox[d].clear()
                    continue
                nbs = [NeighbourState(o, t, *map(float, fleet.pos[idx[o]]), *map(float, fleet.vel[idx[o]]))
                       for o in DRONE_IDS if o != d and fleet.airborne()[idx[o]]
                       and np.linalg.norm(fleet.pos[idx[o]] - fleet.pos[i]) <= cfg.comms.local_sensing_range_m]
                cmd, outmsgs = sc.step(t, navs[d], inbox[d], nbs)
                inbox[d] = []
                v_cmd[i] = [cmd.vx, cmd.vy, cmd.vz]
                for m in outmsgs:
                    chan.send(t, d, COORD_ID, m, truth_pos)
                if k % tel_every == 0:
                    nv = navs[d]
                    tel_seq[d] += 1
                    chan.send(t, d, COORD_ID, Telemetry(d, t, tel_seq[d], nv.x, nv.y, nv.z, *map(float, fleet.vel[i]),
                                                        sc.status, sc.task_id, sc.path_index, 1.0, sc.epoch), truth_pos)
            ci = idx[COORD_ID]
            cmd, outmsgs = coord.step(t, navs[COORD_ID], inbox[COORD_ID])
            inbox[COORD_ID] = []
            v_cmd[ci] = [cmd.vx, cmd.vy, cmd.vz]
            for dst, m in outmsgs:
                chan.send(t, COORD_ID, dst, m, truth_pos)
            if k % tel_every == 0:
                tel_seq[COORD_ID] += 1
                hb = coord.heartbeat(t, tel_seq[COORD_ID])
                for s in SCOUT_IDS:
                    chan.send(t, COORD_ID, s, hb, truth_pos)
            for ev in getattr(coord, "events", []):
                log.event(Event(ev[0], ev[1], ev[2], ev[3]))
            if hasattr(coord, "events"):
                coord.events.clear()
            # ---- cameras + perception
            for i, s in enumerate(SCOUT_IDS):
                sc = scouts[i]
                if not fleet.controllable[i] or fleet.pos[i, 2] < 0.8 * cfg.dynamics.scout_alt_m:
                    continue
                if sc.status not in (Status.SWEEP, Status.TRANSIT, Status.CONFIRM, Status.HOLD_NO_LINK):
                    continue
                p = fleet.pos[i]
                ls = last_shot[i]
                if ls is not None and (t - ls[0] < cfg.camera.min_period_s or
                                       np.linalg.norm(p[:2] - ls[1]) < cfg.camera.trigger_dist_m):
                    continue
                last_shot[i] = (t, p[:2].copy())
                roll, pitch, yaw = fleet.attitude(i)
                fp = footprint_polygon(p, roll, pitch, yaw, self.K, cfg.camera.width, cfg.camera.height)
                if np.all(np.isfinite(fp)):
                    m = np.zeros_like(observed)
                    cv2.fillPoly(m, [np.round(fp / scn.cell_m - 0.5).astype(np.int32)], 1)
                    new = (m > 0) & (observed == 0)
                    first_seen[new] = t
                    observed |= m
                frame_id += 1
                n_frames += 1
                nv = navs[s]
                gsd = self.intr.gsd(max(p[2], 1.0))
                if self.frames_mode:
                    tr0 = time.perf_counter()
                    img, gt = self.renderer.render(p.copy(), roll, pitch, yaw, scn.targets, cam_rng[i])
                    timers["render"] += time.perf_counter() - tr0
                    fr = Frame(s, frame_id, t, img, nv, cfg.camera.width, cfg.camera.height, sc.look_id)
                    dets = None
                    if self.detector is not None:
                        td = time.perf_counter()
                        dets = self.detector(img)
                        timers["detect"] += time.perf_counter() - td
                    if frames_dir is not None and saved < self.save_frames and (gt or saved < 3):
                        cv2.imwrite(str(frames_dir / f"{s}_f{frame_id:05d}_t{t:07.1f}.jpg"), img)
                        saved += 1
                else:
                    dets, gt = self.sensor.detect(scn.targets, p, roll, pitch, yaw, gsd, sens_rng[i])
                    fr = Frame(s, frame_id, t, None, nv, cfg.camera.width, cfg.camera.height, sc.look_id)
                log.gt_frames.append(dict(frame_id=frame_id, scout=s, t=t, gt=gt,
                                          true_pose=[*map(lambda v: round(float(v), 4), p), round(roll, 6),
                                                     round(pitch, 6), round(yaw, 6)]))
                tp0 = time.perf_counter()
                tags, covs = percs[i].process(fr, dets if dets is not None else [], task_id=None)
                timers["perception"] += time.perf_counter() - tp0
                for tg in tags:
                    log.tags.append(tg.to_dict())
                    log.event(Event(t, "tag_created", s, {"tag_id": tg.tag_id, "confidence": round(tg.confidence, 3)}))
                sc.queue_tags(t, tags)
                for cv in covs:
                    chan.send(t, s, COORD_ID, cv, truth_pos)
            # ---- physics
            prev_pos[:] = fleet.pos
            fleet.step(v_cmd, dt)
            nav.step(dt)
            air = fleet.airborne() | (prev_pos[:, 2] > 0.3)
            for a, b in PAIRS:
                ia, ib = idx[a], idx[b]
                if air[ia] and air[ib]:
                    sep_min[(a, b)] = min(sep_min[(a, b)], cpa_distance(prev_pos[ia], fleet.pos[ia], prev_pos[ib], fleet.pos[ib]))
            for i in range(n):
                if not air[i]:
                    continue
                seg = LineString([tuple(prev_pos[i, :2]), tuple(fleet.pos[i, :2])]) if np.any(prev_pos[i, :2] != fleet.pos[i, :2]) else Point(*fleet.pos[i, :2])
                for poly in scn.nfz_polys:
                    if seg.intersects(poly):
                        sd = min(scn.nfz_signed_distance(*prev_pos[i, :2]), scn.nfz_signed_distance(*fleet.pos[i, :2]), 0.0)
                        if sd >= 0:
                            sd = -1e-3
                        log.event(Event(t, "nfz_violation", DRONE_IDS[i], {"sd": round(sd, 3)}))
                    else:
                        sd = seg.distance(poly)
                    nfz_min[i] = min(nfz_min[i], sd)
            # ---- 10 Hz trace row
            if k % log_every == 0:
                row = {"t": t}
                cov = float((observed.astype(bool) & scn.reach).sum() / reach_n)
                if t_cov95 is None and cov >= 0.95:
                    t_cov95 = t
                    log.event(Event(t, "coverage_95", "sim", {}))
                for i, d in enumerate(DRONE_IDS):
                    for j, ax in enumerate("xyz"):
                        row[f"{ax}_{d}"] = fleet.pos[i, j]
                        row[f"v{ax}_{d}"] = fleet.vel[i, j]
                    row[f"alive_{d}"] = float(fleet.controllable[i] and fleet.airborne()[i])
                for a, b in PAIRS:
                    row[f"sep_{idx[a]}{idx[b]}"] = sep_min[(a, b)] if np.isfinite(sep_min[(a, b)]) else NOT_AIRBORNE
                    sep_min[(a, b)] = np.inf
                for i, d in enumerate(DRONE_IDS):
                    row[f"nfz_sd_{d}"] = min(nfz_min[i], NOT_AIRBORNE) if np.isfinite(nfz_min[i]) else NOT_AIRBORNE
                nfz_min[:] = np.inf
                row["cov"] = cov
                row.update(coord.trace_signals(t))
                row["blackout"] = float(blk)
                row["pkt_loss"] = cfg.comms.p_loss
                row["since_blk_end"] = (t - blk_end_t) if blk_end_t is not None else -1.0
                for s in SCOUT_IDS:
                    row[f"truly_failed_{s}"] = float(truly_failed[s])
                log.row(row)
            # ---- end condition: every scout landed or dead, after takeoff
            if t > 30 and all((not fleet.controllable[i]) or scouts[i].status == Status.LANDED for i in range(len(SCOUT_IDS))):
                break
        # ---- flush perception, deliver what is still in flight
        for i, s in enumerate(SCOUT_IDS):
            if fleet.controllable[i]:
                tags, _ = percs[i].flush(t)
                for tg in tags:
                    log.tags.append(tg.to_dict())
                sc = scouts[i]
                sc.queue_tags(t, tags)
        wall = time.perf_counter() - wall0
        victims = coord.final_victims()
        meta = dict(
            config=cfg.to_dict(), config_digest=cfg.digest(), seed=cfg.seed, git=git_hash(),
            frames_mode=self.frames_mode, detector=("yolo" if self.detector is not None else
                                                    ("none" if self.frames_mode else "sensor_model")),
            sensor_model=None if self.frames_mode else self.sensor_params,
            calibrated=self.calibrator.calibrated, T_MAX=cfg.t_max, D_MIN=cfg.d_min,
            scenario=scn.meta(), crop_pool=cfg.crop_pool,
            sim_end_t=t, wall_s=round(wall, 3), load_s=round(self.t_load, 3), rtf=round(t / max(wall, 1e-9), 1),
            frames=n_frames, ms_per_frame={k2: round(1000 * v / max(n_frames, 1), 2) for k2, v in timers.items()},
            t_cov95=t_cov95, final_cov=float(log.rows[-1][log.cols.index("cov")]) if log.rows else 0.0,
            n_tags_emitted=len(log.tags), n_tags_received=len(getattr(coord, "tags", {})),
            final_victims=victims, comms_stats=chan.stats,
            tag_refs={k2: v for p_ in percs for k2, v in p_.tag_refs.items()},
        )
        meta["trace_sha256"] = log.trace_hash()
        log.write(meta)
        if self.out:
            np.savez_compressed(self.out / "coverage.npz", first_seen=first_seen, reach=scn.reach, grid=scn.grid,
                                cell_m=scn.cell_m)
            with open(self.out / "detections.jsonl", "w") as f:
                for p_ in percs:
                    for dl in p_.detections_log:
                        f.write(json.dumps(dl) + "\n")
        self.log = log
        return meta
