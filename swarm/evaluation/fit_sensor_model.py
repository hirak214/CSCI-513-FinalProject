"""Measure the detector's in-simulation behaviour on TUNING seeds and write
  data/sensor_model.json   per-frame detection statistics for --no-frames mode (team decision 6)
  data/calibration.json    logistic calibration of tag confidence (T-PER-4)

Both are fit on tuning seeds with the tuning crop pool only (TARGETS rule 3). This script is offline
analysis: it reads run folders (including the ground-truth side channel), never runs inside perception.

  python -m swarm.evaluation.fit_sensor_model --runs runs/tuning
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from swarm.config import REPO
from swarm.perception.tagger import Calibrator


def _inside(uv, b, pad=0.25):
    w, h = b[2] - b[0], b[3] - b[1]
    return b[0] - pad * w <= uv[0] <= b[2] + pad * w and b[1] - pad * h <= uv[1] <= b[3] + pad * h


def beta_fit(x):
    x = np.clip(np.asarray(x, float), 1e-3, 1 - 1e-3)
    if len(x) < 3:
        return [2.0, 2.0]
    m, v = x.mean(), max(x.var(), 1e-4)
    k = m * (1 - m) / v - 1
    return [float(max(m * k, 0.3)), float(max((1 - m) * k, 0.3))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs" / "tuning"))
    ap.add_argument("--conf", type=float, default=None)
    a = ap.parse_args()
    runs = sorted(p.parent for p in Path(a.runs).glob("*/meta.json"))
    per_person = per_distr = 0
    hit_person = hit_distr = 0
    s_person, s_distr, s_clutter, cpx = [], [], [], []
    n_frames = 0
    X, y = [], []
    conf_thr = None
    for d in runs:
        meta = json.loads((d / "meta.json").read_text())
        assert meta["seed"] < 1000, f"{d} is not a tuning seed"
        assert meta["frames_mode"] and meta["detector"] == "yolo", f"{d} has no real detector"
        gt = {g["frame_id"]: g["gt"] for g in map(json.loads, open(d / "gt_frames.jsonl"))}
        dets: dict = {}
        for dl in map(json.loads, open(d / "detections.jsonl")):
            dets.setdefault(dl["frame_id"], []).append(dl)
        n_frames += len(gt)
        for fid, gl in gt.items():
            used = set()
            for g in gl:
                m = [k for k, dl in enumerate(dets.get(fid, [])) if k not in used and _inside(dl["uv"], g["bbox"])]
                if g["is_person"]:
                    per_person += 1
                else:
                    per_distr += 1
                if m:
                    k = max(m, key=lambda k: dets[fid][k]["score"])
                    used.add(k)
                    dl = dets[fid][k]
                    if g["is_person"]:
                        hit_person += 1
                        s_person.append(dl["score"])
                        cpx.append(np.hypot(dl["uv"][0] - g["center_px"][0], dl["uv"][1] - g["center_px"][1]))
                    else:
                        hit_distr += 1
                        s_distr.append(dl["score"])
            for k, dl in enumerate(dets.get(fid, [])):
                if k not in used:
                    s_clutter.append(dl["score"])
        # calibration data: tag features -> is this tag a real victim?
        tags = {t["tag_id"]: t for t in map(json.loads, open(d / "tags.jsonl"))}
        targets = {t["id"]: t for t in meta["scenario"]["victims"] + meta["scenario"]["distractors"]}
        for tid, refs in meta["tag_refs"].items():
            hits = []
            for fid, u, v in refs:
                g = next((g for g in gt.get(fid, []) if _inside((u, v), g["bbox"])), None)
                hits.append(None if g is None else g["id"])
            top, cnt = Counter(hits).most_common(1)[0]
            label = int(top is not None and cnt >= 0.5 * len(hits) and targets[top]["is_person"])
            t = tags[tid]
            X.append(Calibrator.features(t["det_score_mean"], t["n_hits"] / max(t["n_frames_in_view"], 1), t["n_hits"]))
            y.append(label)
        conf_thr = meta.get("detector_conf", conf_thr)
    thr = a.conf if a.conf is not None else json.loads((REPO / "data" / "models" / "threshold.json").read_text())["conf"]
    sm = dict(source=f"measured on {len(runs)} tuning runs ({n_frames} frames), real detector, tuning crop pool",
              p_det_person=hit_person / max(per_person, 1), person_score_beta=beta_fit(s_person),
              p_det_distractor=hit_distr / max(per_distr, 1), distractor_score_beta=beta_fit(s_distr),
              clutter_per_frame=len(s_clutter) / max(n_frames, 1), clutter_score_beta=beta_fit(s_clutter),
              center_px_sigma=float(np.sqrt(np.mean(np.square(cpx)) / 2)) if cpx else 3.0, box_scale=1.0,
              conf_threshold=thr, counts=dict(person_instances=per_person, person_hits=hit_person,
                                              distractor_instances=per_distr, distractor_hits=hit_distr,
                                              clutter_dets=len(s_clutter), frames=n_frames))
    (REPO / "data" / "sensor_model.json").write_text(json.dumps(sm, indent=2))
    print(json.dumps(sm, indent=2))
    X, y = np.array(X), np.array(y)
    if len(set(y)) == 2:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1.0).fit(X, y)
        p = lr.predict_proba(X)[:, 1]
        cal = dict(intercept=float(lr.intercept_[0]), coef=[float(c) for c in lr.coef_[0]],
                   features=["logit(mean_score)", "hit_ratio", "log(n_hits)"], n_tags=int(len(y)),
                   base_rate=float(y.mean()), brier_train=float(np.mean((p - y) ** 2)),
                   source=f"tuning runs in {a.runs}")
        (REPO / "data" / "calibration.json").write_text(json.dumps(cal, indent=2))
        print(json.dumps(cal, indent=2))
    else:
        print("calibration skipped: only one class among tags", Counter(y))


if __name__ == "__main__":
    main()
