"""One command to run a scenario.

  .venv/bin/python -m swarm.sim.run --seed 0 --size small --out runs/sim_demo
  .venv/bin/python -m swarm.sim.run --seed 0 --size medium --out runs/x --no-frames --fault-level high

Outputs in --out: trace.csv (10 Hz, interfaces.trace_columns()), events.jsonl, meta.json, frames/ (sample PNGs, or
every frame as JPEG with --save-frames all), truth/ (ground-truth side channel: ground_truth.json, frames_gt.jsonl,
annotated samples, overview.png). Prints a one-line JSON summary.

Perception (needs the coordination controller, swarm.coordination.sim_adapter:make_controller):
  --perception onnx    every scout frame (in memory, at camera rate) -> ONNX detector -> geotag -> per-scout
                       tracker -> Tags over the sim radio -> coordinator. --model PATH.onnx (default the COCO dev
                       model), --det-mode tiled|onepass, --score-thr X, --det-threads N (ORT intra-op threads).
  --perception sensor  the measured stand-in detector (swarm.perception.sensor_model) for --no-frames runs. The
                       simulator side feeds it ground truth and the TRUE camera pose as arguments (TruthTap below);
                       perception and coordination code never import swarm.sim.truth.
  --perception none    (default) no tags.
With perception the run also writes detections.jsonl, tags.jsonl, perception_timing.json and score.json
(swarm.experiments.score: victims matched to truth within 5 m). Python API: run_mission(); evaluation-runner entries
run_config_onnx / run_config_sensor (cfg, out_dir) -> trace.csv; falsification entry run_scenario_sensor(cfg, opts).

Fitted perception settings (files written by swarm.experiments.fit_perception; no hand-typed values):
  --confidence-model F  confidence_model.json -> tag confidence (scout LookTracker; default: uncalibrated placeholder)
  --sensor-model F      sensor_model.json -> MeasuredDetectorParams for --perception sensor (default: research 03)
  --pixel-sigma-file F  centre_pixel_error.json -> GeotagNoise.sigma_px in the geotag covariance (default: 3 px)
  --fitted              all of the above from swarm/experiments/fitted/ plus model, det_mode, sprite_mode, score_thr
                        and camera_hz from the [perception] section of swarm/experiments/config.toml (the same source
                        the evaluation entries use; env SWARM_EXPERIMENT_CONFIG / SWARM_FITTED_DIR change the paths).
  If the config is frozen, a missing fitted file, a missing [perception] key, or a model / setting mismatch between
  the files, [perception] and the model actually loaded raises FittedConfigError (no fallback to placeholders).
  meta.json and perception.json record "perception_fitted": every file used (path + sha256) and every placeholder.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path

from swarm.interfaces import CameraSpec, CommsConfig, FaultConfig, NoiseProfile, ScenarioConfig
from swarm.sim import engine
from swarm.sim.engine import SimOptions, run_scenario

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = str(REPO / "swarm" / "perception" / "_dev" / "yolo11n.onnx")
COORD_FACTORY = "swarm.coordination.sim_adapter:make_controller"
FITTED_DIR = REPO / "swarm" / "experiments" / "fitted"
EXPERIMENT_CONFIG = REPO / "swarm" / "experiments" / "config.toml"
FITTED_FILES = {"confidence_model": "confidence_model.json", "sensor_model": "sensor_model.json",
                "pixel_sigma": "centre_pixel_error.json"}
PERCEPTION_KEYS = ("det_mode", "sprite_mode", "model", "model_sha256", "score_thr", "camera_hz")


def _load_factory(spec: str):
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr or "Controller")


def config_from_dict(d: dict) -> ScenarioConfig:
    d = dict(d)
    sub = {"camera": CameraSpec, "noise": NoiseProfile, "comms": CommsConfig, "faults": FaultConfig}
    for k, cls in sub.items():
        if isinstance(d.get(k), dict):
            d[k] = cls(**d[k])
    return ScenarioConfig(**d)


# ---------------------------------------------------------------- perception wiring

class TruthTap:
    """Simulator-side ground-truth feed for the stand-in detector (--perception sensor).

    While active it records, from inside swarm.sim.engine.run_scenario, the GroundTruth the engine generated and the
    TRUE camera pose of every frame (keyed by (scout_id, frame_idx)), by wrapping three engine-module names:
    generate_truth, camlib (footprint is called with the true pose right before each Frame is built) and Frame.
    Nothing outside this process-local wrapper changes; the names are restored on exit. A tested guard
    (swarm/tests/test_integration.py) checks every recorded pose against truth/frames_gt.jsonl, so an engine change
    that breaks the tap fails a test instead of silently feeding wrong poses.
    TODO(coordinator): a frame-callback field in SimOptions would replace this wrapper (engine.py is not ours)."""

    def __init__(self, keep: bool = False):
        self.truth = None
        self.poses: dict = {}
        self.kept: dict | None = {} if keep else None     # every recorded pose (tests)
        self._last = None
        self._saved = None

    def oracle(self, scout_id: str, frame_idx: int):
        import numpy as np
        pose = self.poses.pop((scout_id, frame_idx))
        vic = np.array([[o.x, o.y] for o in self.truth.victims], float).reshape(-1, 2)
        dis = np.array([[o.x, o.y] for o in self.truth.distractors], float).reshape(-1, 2)
        return pose, vic, dis

    def __enter__(self):
        tap = self
        cam = engine.camlib
        self._saved = (engine.generate_truth, engine.camlib, engine.Frame)
        gen, frame_cls = engine.generate_truth, engine.Frame

        def generate_truth(cfg, pub):
            tap.truth = gen(cfg, pub)
            return tap.truth

        class _Cam:
            def __getattr__(self, k):
                return getattr(cam, k)

            @staticmethod
            def footprint(c, pos, r, p, y):
                tap._last = (float(pos[0]), float(pos[1]), float(pos[2]), float(r), float(p), float(y))
                return cam.footprint(c, pos, r, p, y)

        def make_frame(*a, **k):
            fr = frame_cls(*a, **k)
            tap.poses[(fr.scout_id, fr.frame_idx)] = tap._last
            if tap.kept is not None:
                tap.kept[(fr.scout_id, fr.frame_idx)] = tap._last
            tap._last = None
            return fr

        engine.generate_truth, engine.camlib, engine.Frame = generate_truth, _Cam(), make_frame
        return self

    def __exit__(self, *exc):
        engine.generate_truth, engine.camlib, engine.Frame = self._saved
        return False


# ---------------------------------------------------------------- fitted perception settings

class FittedConfigError(RuntimeError):
    """The fitted perception settings are missing or inconsistent where they must not be (frozen config)."""


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(p) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


@dataclasses.dataclass
class FittedPerception:
    """Fitted perception side models plus where they came from (recorded in meta.json as "perception_fitted").

    confidence_model: callable LookEvidence -> [0, 1] (None = tracker placeholder); sensor_params:
    MeasuredDetectorParams (None = research 03 defaults); sigma_px: geotag box-centre error (None = 3 px).
    settings: the [perception] section used (empty for explicit CLI files)."""
    confidence_model: object = None
    sensor_params: object = None
    sigma_px: float | None = None
    files: dict = dataclasses.field(default_factory=dict)      # role -> {"path", "sha256", "model_sha256", "label"}
    settings: dict = dataclasses.field(default_factory=dict)
    source: str = "none"
    config_frozen: bool | None = None
    notes: list = dataclasses.field(default_factory=list)

    def record(self, perception: str) -> dict:
        used = {"confidence_model": True, "sensor_model": perception == "sensor", "pixel_sigma": True}
        files = {k: dict(v, applied=used[k]) for k, v in sorted(self.files.items())}
        placeholders = []
        if self.confidence_model is None:
            placeholders.append("confidence_model: UncalibratedConfidence placeholder")
        if perception == "sensor" and self.sensor_params is None:
            placeholders.append("sensor_model: MeasuredDetectorParams defaults (research 03)")
        if self.sigma_px is None:
            placeholders.append("pixel_sigma: GeotagNoise.sigma_px = 3.0 assumption")
        return {"source": self.source, "config_frozen": self.config_frozen, "settings": dict(self.settings),
                "files": files, "sigma_px": self.sigma_px, "placeholders": placeholders, "notes": list(self.notes)}


def _file_info(role: str, path) -> dict:
    d = json.loads(Path(path).read_text())
    return {"path": _rel(path), "sha256": sha256_file(path), "model_sha256": d.get("model_sha256"),
            "label": d.get("label"), "_doc": d}


def _load_role(role: str, path):
    if role == "confidence_model":
        from swarm.perception.calibration import load_model
        return load_model(path)
    if role == "sensor_model":
        from swarm.experiments.fit_perception import load_sensor_params
        return load_sensor_params(path)
    from swarm.perception.geotag import load_sigma_px
    return load_sigma_px(path)


def _assemble(paths: dict, source: str) -> FittedPerception:
    fp = FittedPerception(source=source)
    attr = {"confidence_model": "confidence_model", "sensor_model": "sensor_params", "pixel_sigma": "sigma_px"}
    for role, p in paths.items():
        if p is None:
            continue
        info = _file_info(role, p)
        info.pop("_doc")
        fp.files[role] = info
        setattr(fp, attr[role], _load_role(role, p))
    return fp


def load_fitted(confidence_model=None, sensor_model=None, pixel_sigma_file=None) -> FittedPerception:
    """Explicit fitted files (CLI --confidence-model / --sensor-model / --pixel-sigma-file). Any may be None."""
    return _assemble({"confidence_model": confidence_model, "sensor_model": sensor_model,
                      "pixel_sigma": pixel_sigma_file}, "files")


def fitted_from_config(config_path=None, fitted_dir=None, model_used=None) -> FittedPerception:
    """[perception] section of the experiment config + the fitted files in fitted_dir (defaults: env
    SWARM_EXPERIMENT_CONFIG / SWARM_FITTED_DIR, else swarm/experiments/config.toml and swarm/experiments/fitted/).

    model_used: the ONNX file the run will load (None for the stand-in detector). Guards:
      - any fitted file whose model_sha256 differs from [perception].model_sha256 -> FittedConfigError (always);
      - frozen config: a missing [perception] key, a missing fitted file, a fitted file made with another
        det_mode / sprite_mode / score_thr / camera_hz, or a model_used whose sha256 is not [perception].model_sha256
        -> FittedConfigError. Unfrozen: missing files fall back to placeholders and mismatches are noted (stderr and
        the meta record)."""
    from swarm.experiments import config as xcfg
    cpath = Path(config_path or os.environ.get("SWARM_EXPERIMENT_CONFIG") or EXPERIMENT_CONFIG)
    fdir = Path(fitted_dir or os.environ.get("SWARM_FITTED_DIR") or FITTED_DIR)
    cfg = xcfg.load(cpath)
    per = dict(cfg.get("perception") or {})
    frozen = bool(cfg.get("frozen"))
    errors, notes = [], []
    if frozen:
        miss = [k for k in PERCEPTION_KEYS if k not in per]
        if miss:
            errors.append(f"[perception] in {_rel(cpath)} lacks {miss}")
    want_sha = per.get("model_sha256")
    paths = {}
    for role, name in FITTED_FILES.items():
        p = fdir / name
        if not p.exists():
            (errors if frozen else notes).append(f"missing fitted file {_rel(p)}")
            paths[role] = None
            continue
        d = json.loads(p.read_text())
        if want_sha and d.get("model_sha256") != want_sha:
            errors.append(f"{_rel(p)}: model_sha256 {d.get('model_sha256')} != [perception].model_sha256 {want_sha}")
        for k in ("det_mode", "sprite_mode", "score_thr", "camera_hz"):
            if k in per and k in d and not _same(d[k], per[k]):
                (errors if frozen else notes).append(f"{_rel(p)}: {k} = {d[k]!r} but [perception].{k} = {per[k]!r}")
        paths[role] = p
    if model_used is not None and want_sha:
        got = sha256_file(model_used)
        if got != want_sha:
            (errors if frozen else notes).append(f"model {_rel(model_used)} sha256 {got} != [perception].model_sha256 "
                                                 f"{want_sha}")
    if errors:
        raise FittedConfigError(f"fitted perception settings rejected ({_rel(cpath)}, frozen={frozen}, fitted dir "
                                f"{_rel(fdir)}):\n  - " + "\n  - ".join(errors))
    fp = _assemble(paths, f"config:{_rel(cpath)}")
    fp.settings, fp.config_frozen, fp.notes = per, frozen, notes
    for n in notes:
        print(f"[swarm.sim.run] WARNING (config not frozen): {n}", file=sys.stderr)
    return fp


def perception_settings(fp: FittedPerception, env: bool = True) -> dict:
    """Run settings from [perception] (fp.settings), env overrides first when env=True:
    model (SWARM_MODEL), det_mode (SWARM_DET_MODE), score_thr (SWARM_SCORE_THR), det_threads (SWARM_DET_THREADS),
    plus sprite_mode and camera_hz (config only)."""
    per = fp.settings
    e = os.environ if env else {}
    model = e.get("SWARM_MODEL") or per.get("model") or None
    if model and not Path(model).is_absolute() and not Path(model).exists():
        model = str(REPO / model)                       # [perception].model is repo-relative
    out = {"model": model, "det_mode": e.get("SWARM_DET_MODE") or per.get("det_mode") or "tiled",
           "score_thr": float(e["SWARM_SCORE_THR"]) if e.get("SWARM_SCORE_THR") else
           (float(per["score_thr"]) if per.get("score_thr") is not None else None),
           "sprite_mode": per.get("sprite_mode"), "camera_hz": per.get("camera_hz")}
    if e.get("SWARM_DET_THREADS"):
        out["det_threads"] = int(e["SWARM_DET_THREADS"])
    return out


def _write_fitted_record(out: Path, rec: dict) -> None:
    mp = out / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
        meta["perception_fitted"] = rec
        mp.write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))


def run_mission(cfg: ScenarioConfig, opts: SimOptions, perception: str = "none", model: str | None = None,
                det_mode: str = "tiled", score_thr: float | None = None, det_threads: int = 4,
                controller: str | None = None, score: bool = True, confidence_model=None,
                tap: TruthTap | None = None, sensor_params=None, sigma_px: float | None = None,
                fitted: FittedPerception | None = None, coord_overrides: dict | None = None):
    """Run one mission with perception wired into the coordination controller.

    perception: "none" | "onnx" | "sensor". Returns (RunResult, controller or None, score dict or None).
    fitted (load_fitted / fitted_from_config) supplies confidence_model, sensor_params and sigma_px wherever the
    explicit argument is None, and its record (files + sha256, placeholders) goes to meta.json and perception.json.
    With perception and opts.out_dir set: writes detections.jsonl, tags.jsonl, perception_timing.json and
    (score=True) score.json next to trace.csv."""
    fitted = fitted or FittedPerception()
    confidence_model = confidence_model if confidence_model is not None else fitted.confidence_model
    sensor_params = sensor_params if sensor_params is not None else fitted.sensor_params
    sigma_px = sigma_px if sigma_px is not None else fitted.sigma_px
    rec_fp = dataclasses.replace(fitted, confidence_model=confidence_model, sensor_params=sensor_params,
                                 sigma_px=sigma_px)
    if perception == "none":
        if controller:
            opts.controller_factory = _load_factory(controller)
        return run_scenario(cfg, opts), None, None
    if controller and controller != COORD_FACTORY:
        raise ValueError(f"--perception {perception} needs the coordination controller ({COORD_FACTORY})")
    from swarm.coordination import sim_adapter as sa
    log = sa.IntegrationLog()
    holder: dict = {}
    if perception == "onnx":
        if not cfg.frames:
            raise ValueError("--perception onnx needs rendered frames (drop --no-frames)")
        model = model or DEFAULT_MODEL
        msha = sha256_file(model)
        for role, info in sorted(rec_fp.files.items()):
            if info.get("model_sha256") and info["model_sha256"] != msha:
                n = f"{info['path']} was fitted on model {info['model_sha256'][:12]}, this run uses {msha[:12]}"
                rec_fp.notes = list(rec_fp.notes) + [n]
                print(f"[swarm.sim.run] WARNING: {n}", file=sys.stderr)
        perc = sa.onnx_perception(model, confidence_model=confidence_model, mode=det_mode, score_threshold=score_thr,
                                  num_threads=det_threads, log=log, sigma_px=sigma_px)
        opts.controller_factory = sa.make_factory(perc, log=log, holder=holder, coord_overrides=coord_overrides)
        res = run_scenario(cfg, opts)
    elif perception == "sensor":
        tap = tap or TruthTap()
        perc = sa.sensor_perception(tap.oracle, params=sensor_params, confidence_model=confidence_model, log=log,
                                    sigma_px=sigma_px)
        opts.controller_factory = sa.make_factory(perc, log=log, holder=holder, coord_overrides=coord_overrides)
        with tap:
            res = run_scenario(cfg, opts)
    else:
        raise ValueError(f"unknown perception {perception!r}")
    ctrl = holder.get("controller")
    sc = None
    if opts.out_dir and ctrl is not None:
        out = Path(opts.out_dir)
        ctrl.write_outputs(out)
        rec = rec_fp.record(perception)
        info = {"perception": perception, "frames_mode": bool(cfg.frames), "perception_fitted": rec}
        if perception == "onnx":
            info.update(model=str(model), model_sha256=msha, det_mode=det_mode, score_thr=score_thr,
                        det_threads=det_threads)
        (out / "perception.json").write_text(json.dumps(info, indent=1, sort_keys=True))
        _write_fitted_record(out, rec)
        if score:
            from swarm.experiments import score as xscore
            sc = xscore.score_run(out)
    return res, ctrl, sc


def _config_run(cfg: ScenarioConfig, out_dir, perception: str, *, coord_overrides: dict | None = None,
                t_end_s: float | None = None) -> Path:
    """Shared body of the runner entries: settings from [perception] + swarm/experiments/fitted (guarded by
    fitted_from_config), env overrides SWARM_MODEL / SWARM_DET_MODE / SWARM_SCORE_THR / SWARM_DET_THREADS.
    coord_overrides / t_end_s are used only by swarm.experiments.ablation (CoordParams switches; stop the mission
    at exactly t_end_s so every variant is scored at the same time)."""
    st = perception_settings(FittedPerception(settings=_perception_section()))
    model = (st["model"] or DEFAULT_MODEL) if perception == "onnx" else None
    fp = fitted_from_config(model_used=model)
    if st["camera_hz"] is not None:
        cfg = dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, rate_hz=float(st["camera_hz"])))
    opts = SimOptions(out_dir=str(out_dir), quiet=True, save_frames=0)
    if st["sprite_mode"]:
        opts.sprite_mode = st["sprite_mode"]
    if t_end_s is not None:
        opts.t_end_s = float(t_end_s)
    if perception == "onnx":
        kw = {k: st[k] for k in ("det_mode", "score_thr", "det_threads") if k in st}
        run_mission(cfg, opts, perception="onnx", model=model, fitted=fp, coord_overrides=coord_overrides, **kw)
    else:
        run_mission(dataclasses.replace(cfg, frames=False), opts, perception="sensor", fitted=fp,
                    coord_overrides=coord_overrides)
    return Path(out_dir) / "trace.csv"


def _perception_section(config_path=None) -> dict:
    from swarm.experiments import config as xcfg
    cpath = Path(config_path or os.environ.get("SWARM_EXPERIMENT_CONFIG") or EXPERIMENT_CONFIG)
    return dict(xcfg.load(cpath).get("perception") or {})


def run_config_onnx(cfg: ScenarioConfig, out_dir) -> Path:
    """swarm.experiments.runner --sim entry: frames + ONNX detector, settings from [perception] in the experiment
    config and the fitted files in swarm/experiments/fitted (see fitted_from_config; env overrides as before)."""
    return _config_run(cfg, out_dir, "onnx")


def run_config_sensor(cfg: ScenarioConfig, out_dir) -> Path:
    """swarm.experiments.runner --sim entry: no frames + the measured stand-in detector with the fitted
    sensor_model.json, confidence model and pixel sigma from swarm/experiments/fitted (see fitted_from_config)."""
    return _config_run(cfg, out_dir, "sensor")


def _preflight(perception: str):
    def check(config_path=None) -> FittedPerception:
        """Run the fitted-settings guard once before a matrix starts (swarm.experiments.runner calls it)."""
        st = perception_settings(FittedPerception(settings=_perception_section(config_path)))
        model = (st["model"] or DEFAULT_MODEL) if perception == "onnx" else None
        return fitted_from_config(config_path, model_used=model)
    return check


run_config_onnx.preflight = _preflight("onnx")
run_config_sensor.preflight = _preflight("sensor")


def run_scenario_sensor(cfg: ScenarioConfig, opts: SimOptions):
    """Same signature as engine.run_scenario (for SWARM_SIM_ENTRY in swarm.formal.sim_adapter): coordination
    controller + stand-in detector, no frames. opts.controller_factory is replaced."""
    res, _, _ = run_mission(dataclasses.replace(cfg, frames=False), opts, perception="sensor")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML/JSON file with ScenarioConfig fields (CLI flags override)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--size", choices=["small", "medium", "large"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-frames", action="store_true", help="fast mode: no rendering (falsification)")
    ap.add_argument("--camera-hz", type=float, help="camera stream rate (default 1 Hz; demo 10 Hz)")
    ap.add_argument("--victims", type=int)
    ap.add_argument("--distractors", type=int)
    ap.add_argument("--nfz", type=int)
    ap.add_argument("--obstacle-density", type=float)
    ap.add_argument("--t-max", type=float, help="T_max (s); the trace then runs to at least 1.5 x T_max")
    ap.add_argument("--fault-level", choices=["none", "low", "high"])
    ap.add_argument("--kill-scout")
    ap.add_argument("--kill-time", type=float)
    ap.add_argument("--silent-drift", action="store_true")
    ap.add_argument("--blackout-start", type=float)
    ap.add_argument("--blackout-len", type=float)
    ap.add_argument("--loss", type=float)
    ap.add_argument("--delay", type=float)
    ap.add_argument("--jitter", type=float)
    ap.add_argument("--range", type=float, dest="range_m")
    ap.add_argument("--controller", help="package.module:factory (default: built-in lawnmower)")
    ap.add_argument("--sprite-mode", choices=["baked", "camera"], help="default baked (or [perception] with --fitted)")
    ap.add_argument("--save-frames", default="6", help="number of sample PNGs, or 'all' (every frame as JPEG)")
    ap.add_argument("--crops-person", help="dir of person crops (default data/crops/person)")
    ap.add_argument("--crops-distractor", help="dir of distractor crops (default data/crops/distractor)")
    ap.add_argument("--tiles", help="comma-separated LINZ tiles (large: NW,NE,SW,SE)")
    ap.add_argument("--t-cap", type=float)
    ap.add_argument("--t-end", type=float, help="stop at exactly this sim time")
    ap.add_argument("--perception", choices=["none", "onnx", "sensor"], default="none",
                    help="onnx: real detector on every frame; sensor: stand-in detector (no frames)")
    ap.add_argument("--model", help=f"ONNX model for --perception onnx (default {DEFAULT_MODEL})")
    ap.add_argument("--det-mode", choices=["tiled", "onepass"], help="default tiled (or [perception] with --fitted)")
    ap.add_argument("--score-thr", type=float, help="detector score threshold (default: DetectorConfig's)")
    ap.add_argument("--det-threads", type=int, default=4, help="ONNX Runtime intra-op threads (fixed for determinism)")
    ap.add_argument("--no-score", action="store_true", help="do not write score.json")
    ap.add_argument("--confidence-model", help="fitted confidence_model.json (swarm.experiments.fit_perception)")
    ap.add_argument("--sensor-model", help="fitted sensor_model.json for --perception sensor")
    ap.add_argument("--pixel-sigma-file", help="centre_pixel_error.json: measured sigma_px for the geotag covariance")
    ap.add_argument("--fitted", action="store_true",
                    help="fitted files from swarm/experiments/fitted + model/det_mode/sprite_mode/score_thr/camera_hz "
                         "from [perception] in swarm/experiments/config.toml (guarded; see module doc)")
    a = ap.parse_args(argv)
    if a.fitted:
        clash = [f for f, v in (("--model", a.model), ("--det-mode", a.det_mode), ("--score-thr", a.score_thr),
                                ("--sprite-mode", a.sprite_mode), ("--camera-hz", a.camera_hz),
                                ("--confidence-model", a.confidence_model), ("--sensor-model", a.sensor_model),
                                ("--pixel-sigma-file", a.pixel_sigma_file)) if v is not None]
        if clash:
            ap.error(f"--fitted takes its settings from config.toml [perception] and swarm/experiments/fitted; "
                     f"drop {clash}")
        if a.perception == "none":
            ap.error("--fitted needs --perception onnx or sensor")
        st = perception_settings(FittedPerception(settings=_perception_section()), env=False)
        a.model = (st["model"] or DEFAULT_MODEL) if a.perception == "onnx" else None
        a.det_mode, a.score_thr, a.sprite_mode, a.camera_hz = st["det_mode"], st["score_thr"], st["sprite_mode"], \
            st["camera_hz"]
        try:
            fitted = fitted_from_config(model_used=a.model)
        except FittedConfigError as e:
            ap.exit(2, f"error: {e}\n")
    else:
        if a.perception == "none" and (a.confidence_model or a.sensor_model or a.pixel_sigma_file):
            ap.error("--confidence-model / --sensor-model / --pixel-sigma-file need --perception onnx or sensor")
        fitted = load_fitted(a.confidence_model, a.sensor_model, a.pixel_sigma_file)
    a.det_mode = a.det_mode or "tiled"
    a.sprite_mode = a.sprite_mode or "baked"

    base: dict = {}
    if a.config:
        import yaml
        with open(a.config) as f:
            base = yaml.safe_load(f) or {}
    if a.seed is not None:
        base["seed"] = a.seed
    if "seed" not in base:
        ap.error("--seed is required (or give seed in --config)")
    if a.size:
        base["map_size"] = a.size
    for k, v in (("n_victims", a.victims), ("n_distractors", a.distractors), ("n_nfz", a.nfz),
                 ("obstacle_density", a.obstacle_density), ("t_max_s", a.t_max)):
        if v is not None:
            base[k] = v
    if a.no_frames:
        base["frames"] = False
    cfg = config_from_dict(base)
    if a.camera_hz is not None:
        cfg = dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, rate_hz=float(a.camera_hz)))
    cm = {k: v for k, v in (("loss", a.loss), ("delay_mean_s", a.delay), ("delay_jitter_s", a.jitter),
                            ("range_m", a.range_m)) if v is not None}
    if cm:
        cfg = dataclasses.replace(cfg, comms=dataclasses.replace(cfg.comms, **cm))
    fm = {k: v for k, v in (("level", a.fault_level), ("kill_scout", a.kill_scout), ("kill_time_s", a.kill_time),
                            ("blackout_start_s", a.blackout_start), ("blackout_len_s", a.blackout_len)) if v is not None}
    if a.silent_drift:
        fm["silent_drift"] = True
    if fm:
        cfg = dataclasses.replace(cfg, faults=dataclasses.replace(cfg.faults, **fm))
    opts = SimOptions(out_dir=a.out, sprite_mode=a.sprite_mode,
                      save_frames="all" if a.save_frames == "all" else int(a.save_frames),
                      crops_person=a.crops_person, crops_distractor=a.crops_distractor,
                      tiles=a.tiles.split(",") if a.tiles else None, t_cap_s=a.t_cap, t_end_s=a.t_end)
    if a.perception == "none":
        if a.controller:
            opts.controller_factory = _load_factory(a.controller)
        res, sc = run_scenario(cfg, opts), None
    else:
        if a.controller and a.controller != COORD_FACTORY:
            ap.error(f"--perception {a.perception} needs --controller {COORD_FACTORY}")
        if a.perception == "onnx" and a.no_frames:
            ap.error("--perception onnx needs frames (drop --no-frames)")
        if a.perception == "sensor" and cfg.frames:
            ap.error("--perception sensor is for --no-frames runs")
        res, _, sc = run_mission(cfg, opts, perception=a.perception, model=a.model, det_mode=a.det_mode,
                                 score_thr=a.score_thr, det_threads=a.det_threads, score=not a.no_score,
                                 fitted=fitted)
    s = {k: v for k, v in res.summary.items() if k != "sample_frames"}
    s["out"] = a.out
    if sc is not None:
        s["score"] = {k: sc.get(k) for k in ("recall", "precision", "false_victim_rate", "duplicates", "matched",
                                             "n_true", "n_reported", "geotag_err_median_m")}
    print(json.dumps(s, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
