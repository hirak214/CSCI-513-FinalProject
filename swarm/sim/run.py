"""One command to run a mission (T-SIM-1).

  python -m swarm.sim.run --config medium --seed 3 --out runs/medium_s3            # rendered frames + detector
  python -m swarm.sim.run --config medium --seed 3 --out runs/fast --no-frames      # sensor-model fast mode
  python -m swarm.sim.run --config small --seed 0 --kill s1 --kill-time 120         # scout failure
  python -m swarm.sim.run --config small --seed 0 --set comms.p_loss=0.3 --set comms.blackouts=[[100,130]]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="medium", help="small | medium | large or a YAML path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-frames", action="store_true", help="skip rendering; use the measured sensor model")
    ap.add_argument("--no-detector", action="store_true", help="render frames but do not run the detector")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=None, help="detector threshold (default: scout threshold)")
    ap.add_argument("--imgsz", type=int, default=None, help="detector inference size (default: camera frame width)")
    ap.add_argument("--save-frames", type=int, default=0, help="save up to N rendered frames")
    ap.add_argument("--kill", default=None, help="scout id to kill, e.g. s1")
    ap.add_argument("--kill-time", type=float, default=None)
    ap.add_argument("--kill-mode", default="land", choices=["land", "drift"])
    ap.add_argument("--set", action="append", default=[], help="override key=value (YAML value), e.g. comms.p_loss=0.3")
    ap.add_argument("--threads", type=int, default=None, help="OpenCV threads (1 when running missions in parallel)")
    a = ap.parse_args(argv)
    if a.threads is not None:
        import cv2
        cv2.setNumThreads(a.threads)
    from swarm.config import REPO, load_config
    from swarm.sim.engine import Mission
    from swarm.sim.scoring import score_run

    ov = {}
    for s in a.set:
        k, v = s.split("=", 1)
        ov[k] = yaml.safe_load(v)
    if a.kill:
        ov["faults.kill_scout"] = a.kill
        ov["faults.kill_time"] = a.kill_time if a.kill_time is not None else 120.0
        ov["faults.kill_mode"] = a.kill_mode
    cfg = load_config(a.config, seed=a.seed, **ov)
    detector = None
    if not a.no_frames and not a.no_detector:
        from swarm.perception.detector import DEFAULT_WEIGHTS, YoloDetector, scout_threshold
        conf = a.conf if a.conf is not None else scout_threshold()
        detector = YoloDetector(a.weights or DEFAULT_WEIGHTS, conf=conf, imgsz=a.imgsz or cfg.camera.width)
    out = a.out or os.path.join("runs", f"{cfg.name}_seed{cfg.seed}{'_fast' if a.no_frames else ''}")
    meta = Mission(cfg, out, frames=not a.no_frames, detector=detector, save_frames=a.save_frames).run()
    sc = score_run(out)
    Path(out).joinpath("score.json").write_text(json.dumps(sc, indent=2))
    print(json.dumps({k: sc[k] for k in ("seed", "map_size", "recall", "false_victim_rate", "t_cov95", "final_cov",
                                         "tag_geotag_err_median", "n_victim_tags", "rtf", "wall_s", "trace_sha256")},
                     indent=1))
    return meta


if __name__ == "__main__":
    main()
