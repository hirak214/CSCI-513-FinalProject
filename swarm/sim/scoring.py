"""Score a finished run against ground truth (offline; reads the run folder).

- Victim list (T-COORD-1): Hungarian matching of reported victims to true victims within the match radius
  (5 m, team decision 5). recall = matched / true victims; false-victim rate = unmatched reports / reports.
- Geotag error (T-PER-3): each tag's detections are traced back to the ground-truth box they fell in
  (gt_frames.jsonl side channel). A tag whose detections mostly hit one true victim is scored by the
  distance from its estimate to that victim. Frame-level (single detection) errors are reported too.
- Coverage: time to 95% reachable coverage and final coverage, from trace.csv.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def _inside(uv, bbox, pad=0.25):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return (x1 - pad * w) <= uv[0] <= (x2 + pad * w) and (y1 - pad * h) <= uv[1] <= (y2 + pad * h)


def match_victims(reported: list[dict], truth: list[dict], radius: float):
    if not reported or not truth:
        return [], len(reported), len(truth)
    C = np.array([[np.hypot(r["x"] - v["x"], r["y"] - v["y"]) for v in truth] for r in reported])
    ri, ci = linear_sum_assignment(np.where(C <= radius, C, 1e6))
    pairs = [(int(i), int(j), float(C[i, j])) for i, j in zip(ri, ci) if C[i, j] <= radius]
    return pairs, len(reported), len(truth)


def score_run(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text())
    scn = meta["scenario"]
    victims = scn["victims"]
    targets = {t["id"]: t for t in victims + scn["distractors"]}
    radius = meta["config"]["match_radius_m"]
    reported = meta["final_victims"]
    pairs, n_rep, n_true = match_victims(reported, victims, radius)
    recall = len(pairs) / max(n_true, 1)
    fvr = (n_rep - len(pairs)) / max(n_rep, 1) if n_rep else 0.0

    gt_by_frame = {}
    for line in open(d / "gt_frames.jsonl"):
        g = json.loads(line)
        gt_by_frame[g["frame_id"]] = g["gt"]
    tags = {t["tag_id"]: t for t in map(json.loads, open(d / "tags.jsonl"))}
    tag_err, tag_kind = [], Counter()
    for tid, refs in meta.get("tag_refs", {}).items():
        hits = []
        for fid, u, v in refs:
            for g in gt_by_frame.get(fid, []):
                if _inside((u, v), g["bbox"]):
                    hits.append(g["id"])
                    break
            else:
                hits.append(None)
        top, cnt = Counter(hits).most_common(1)[0]
        if top is None or cnt < 0.5 * len(hits):
            tag_kind["clutter"] += 1
            continue
        tgt = targets[top]
        if not tgt["is_person"]:
            tag_kind["distractor"] += 1
            continue
        tag_kind["victim"] += 1
        t = tags.get(tid)
        if t is not None:
            tag_err.append(float(np.hypot(t["est_x"] - tgt["x"], t["est_y"] - tgt["y"])))
    det_err = []
    if (d / "detections.jsonl").exists() and gt_by_frame:
        for dl in map(json.loads, open(d / "detections.jsonl")):
            for g in gt_by_frame.get(dl["frame_id"], []):
                if g["is_person"] and _inside(dl["uv"], g["bbox"]):
                    tv = targets[g["id"]]
                    det_err.append(float(np.hypot(dl["est"][0] - tv["x"], dl["est"][1] - tv["y"])))
                    break
    # frame-level detection quality in simulation (only when frames were rendered)
    sim_det = None
    if meta.get("frames_mode") and (d / "detections.jsonl").exists():
        tp = fp = 0
        seen = set()
        n_gt = sum(1 for gl in gt_by_frame.values() for g in gl if g["is_person"])
        by_f = {}
        for dl in map(json.loads, open(d / "detections.jsonl")):
            by_f.setdefault(dl["frame_id"], []).append(dl)
        for fid, dls in by_f.items():
            for dl in dls:
                m = [g for g in gt_by_frame.get(fid, []) if g["is_person"] and _inside(dl["uv"], g["bbox"], 0.0)
                     and (fid, g["id"]) not in seen]
                if m:
                    tp += 1
                    seen.add((fid, m[0]["id"]))
                else:
                    fp += 1
        sim_det = dict(frame_precision=tp / max(tp + fp, 1), frame_recall=len(seen) / max(n_gt, 1),
                       tp=tp, fp=fp, gt_person_instances=n_gt)
    pct = lambda a, q: float(np.percentile(a, q)) if len(a) else None
    return dict(
        run=str(d), seed=meta["seed"], map_size=meta["config"]["map_size"], frames_mode=meta["frames_mode"],
        detector=meta["detector"], recall=recall, false_victim_rate=fvr, n_reported=n_rep, n_true=n_true,
        t_cov95=meta["t_cov95"], final_cov=meta["final_cov"], t_max=meta["T_MAX"],
        tag_geotag_err_median=pct(tag_err, 50), tag_geotag_err_p90=pct(tag_err, 90), n_victim_tags=len(tag_err),
        det_geotag_err_median=pct(det_err, 50), det_geotag_err_p90=pct(det_err, 90), n_victim_dets=len(det_err),
        tag_kinds=dict(tag_kind), sim_detection=sim_det, rtf=meta["rtf"], wall_s=meta["wall_s"],
        trace_sha256=meta["trace_sha256"], tag_confidences_ok=all(0 <= t["confidence"] <= 1 for t in tags.values()),
    )
