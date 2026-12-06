"""Shortcut test (docs/PLAN.md section 2.1, item 4).

Question: does the detector fire on "something pasted into the ground image" rather than on people?
We render the same flight three ways on a tuning seed and run the real detector on every frame:
  A  no composites at all (bare orthophoto)            -> background false-positive rate
  B  distractor crops only, blended exactly like people -> FP rate with pasted non-person objects
  C  person crops only                                  -> per-person detection rate (reference)
If B's FP rate per pasted object approaches C's detection rate, blending is the cue and the compositor
must be fixed. Results go to results/perception/shortcut_test.json.

  python -m swarm.evaluation.shortcut_test --config small --seed 2 --frames 150
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from swarm.config import REPO, load_config
from swarm.sim.engine import Mission


def _rate(run, n_targets_key):
    gt = {g["frame_id"]: g["gt"] for g in map(json.loads, open(run / "gt_frames.jsonl"))}
    dets = {}
    for dl in map(json.loads, open(run / "detections.jsonl")):
        dets.setdefault(dl["frame_id"], []).append(dl)
    inst = hit = unmatched = 0
    for fid, gl in gt.items():
        used = set()
        for g in gl:
            inst += 1
            b = g["bbox"]
            w, h = b[2] - b[0], b[3] - b[1]
            m = [k for k, d in enumerate(dets.get(fid, [])) if k not in used and
                 b[0] - .25 * w <= d["uv"][0] <= b[2] + .25 * w and b[1] - .25 * h <= d["uv"][1] <= b[3] + .25 * h]
            if m:
                hit += 1
                used.add(m[0])
        unmatched += len(dets.get(fid, [])) - len(used)
    return dict(frames=len(gt), object_instances=inst, objects_detected=hit,
                per_object_detection_rate=hit / max(inst, 1), unmatched_dets_per_frame=unmatched / max(len(gt), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="small")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--duration", type=float, default=260.0)
    a = ap.parse_args()
    assert a.seed < 1000, "shortcut test runs on tuning seeds"
    from swarm.perception.detector import YoloDetector
    thr = json.loads((REPO / "data" / "models" / "threshold.json").read_text())["conf"]
    det = YoloDetector(conf=thr)
    out = REPO / "results" / "perception"
    out.mkdir(parents=True, exist_ok=True)
    res = {"seed": a.seed, "config": a.config, "conf": thr}
    for name, nv, nd in (("A_bare", 0, 0), ("B_distractors_only", 0, 30), ("C_persons_only", 30, 0)):
        cfg = load_config(a.config, seed=a.seed, n_victims=nv, n_distractors=nd, duration_s=a.duration,
                          crop_pool="tuning", victim_min_sep_m=6.0)
        run = REPO / "runs" / "shortcut" / name
        Mission(cfg, run, frames=True, detector=det).run()
        res[name] = _rate(run, name)
        print(name, res[name])
    b, c = res["B_distractors_only"], res["C_persons_only"]
    res["verdict"] = ("PASS: pasted non-person objects are rarely detected"
                      if b["per_object_detection_rate"] < 0.5 * c["per_object_detection_rate"]
                      else "FAIL: detector fires on pasted objects; blending is a cue")
    (out / "shortcut_test.json").write_text(json.dumps(res, indent=2))
    print(res["verdict"])


if __name__ == "__main__":
    main()
