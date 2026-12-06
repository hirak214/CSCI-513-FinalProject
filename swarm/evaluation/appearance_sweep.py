"""Tuning-seed sweep of the two settings that set how big and sharp a pasted person is when the detector sees it
(docs/PLAN.md section 2.1; TARGETS rule 3: tuning seeds only).

  appearance.blur_match_gsd_m   effective ground resolution pasted crops are degraded to (0 = no extra blur)
  camera frame size              pixels across the same field of view (more pixels = finer ground resolution)
  detection threshold            reported at several values

For each setting the same tuning-seed flight is rendered with 30 people and 30 distractors, and the real
detector runs at the validation-chosen threshold. Reported: per-object detection rate for people and for
distractors, and unmatched detections per frame. A setting is acceptable only if distractors stay rare
(the shortcut criterion: distractor rate < half the person rate).

  python -m swarm.evaluation.appearance_sweep --blur 0.06 0 --camera 1280x960 1920x1440
"""
from __future__ import annotations

import argparse
import itertools
import json

from swarm.config import REPO, load_config
from swarm.evaluation.shortcut_test import _rate
from swarm.sim.engine import Mission


def split_rates(run, thr=0.0):
    """Per-object detection rate for persons and for distractors in one run (same matching as the shortcut test),
    counting only detections with score >= thr."""
    gt_all = [json.loads(l) for l in open(run / "gt_frames.jsonl")]
    out = {}
    for kind, keep in (("person", True), ("distractor", False)):
        sub = run / f"_gt_{kind}.jsonl"
        with open(sub, "w") as f:
            for g in gt_all:
                f.write(json.dumps(dict(g, gt=[x for x in g["gt"] if x["is_person"] == keep])) + "\n")
        tmp = run / "_split"
        tmp.mkdir(exist_ok=True)
        (tmp / "gt_frames.jsonl").write_text(sub.read_text())
        (tmp / "detections.jsonl").write_text("".join(l for l in open(run / "detections.jsonl")
                                                       if json.loads(l)["score"] >= thr))
        out[kind] = _rate(tmp, kind)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="small")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--duration", type=float, default=260.0)
    ap.add_argument("--blur", type=float, nargs="+", default=[0.06, 0.045, 0.0])
    ap.add_argument("--camera", nargs="+", default=["1280x960"], help="frame sizes, same field of view")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    a = ap.parse_args()
    assert a.seed < 1000, "tuning seeds only"
    from swarm.perception.detector import YoloDetector, scout_threshold
    thr = scout_threshold()
    rows = []
    for blur, cam in itertools.product(a.blur, a.camera):
        w, h = map(int, cam.split("x"))
        det = YoloDetector(conf=min(a.thresholds + [thr]), imgsz=w)
        cfg = load_config(a.config, seed=a.seed, n_victims=30, n_distractors=30, duration_s=a.duration,
                          crop_pool="tuning", victim_min_sep_m=6.0,
                          **{"appearance.blur_match_gsd_m": blur, "camera.width": w, "camera.height": h})
        run = REPO / "runs" / "appearance_sweep" / f"blur{blur}_cam{cam}"
        Mission(cfg, run, frames=True, detector=det, save_frames=12).run()
        for t in sorted(set(a.thresholds + [thr])):
            r = split_rates(run, t)
            row = dict(blur_match_gsd_m=blur, camera=cam, thr=t,
                       person_rate=round(r["person"]["per_object_detection_rate"], 3),
                       distractor_rate=round(r["distractor"]["per_object_detection_rate"], 3),
                       person_instances=r["person"]["object_instances"],
                       distractor_instances=r["distractor"]["object_instances"])
            row["shortcut_ok"] = row["distractor_rate"] < 0.5 * row["person_rate"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = REPO / "results" / "perception"
    out.mkdir(parents=True, exist_ok=True)
    (out / "appearance_sweep.json").write_text(json.dumps(dict(config=a.config, seed=a.seed, rows=rows), indent=2))


if __name__ == "__main__":
    main()
