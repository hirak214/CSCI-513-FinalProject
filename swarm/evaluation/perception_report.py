"""Aggregate perception results into results/perception/summary.json and report figures.

Inputs
  runs/perception_heldout/*      rendered + real-detector missions on held-out seeds, held-out crop pool
  runs/detect_eval/test/metrics.json   T-PER-2 (official 101-photo HERIDAL test split, evaluated once)
  runs/detect_eval/val/metrics.json    threshold selection
Outputs
  results/perception/summary.json, results/perception/geotag_error.png

  python -m swarm.evaluation.perception_report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swarm.config import REPO
from swarm.sim.scoring import _inside

OUT = REPO / "results" / "perception"


def errors(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    targets = {t["id"]: t for t in meta["scenario"]["victims"] + meta["scenario"]["distractors"]}
    gt = {g["frame_id"]: g["gt"] for g in map(json.loads, open(run / "gt_frames.jsonl"))}
    tags = {t["tag_id"]: t for t in map(json.loads, open(run / "tags.jsonl"))}
    tag_err, det_err, cal = [], [], []
    for tid, refs in meta["tag_refs"].items():
        ids = []
        for fid, u, v in refs:
            g = next((g for g in gt.get(fid, []) if _inside((u, v), g["bbox"])), None)
            ids.append(None if g is None else g["id"])
        vals = [i for i in ids if i is not None]
        top = max(set(vals), key=lambda i: (vals.count(i), -i)) if vals else None
        real = top is not None and vals.count(top) >= 0.5 * len(ids) and targets[top]["is_person"]
        if tid in tags:
            cal.append((tags[tid]["confidence"], int(real)))
        if not real:
            continue
        t = tags[tid]
        tag_err.append(float(np.hypot(t["est_x"] - targets[top]["x"], t["est_y"] - targets[top]["y"])))
    for dl in map(json.loads, open(run / "detections.jsonl")):
        g = next((g for g in gt.get(dl["frame_id"], []) if g["is_person"] and _inside(dl["uv"], g["bbox"])), None)
        if g is not None:
            tv = targets[g["id"]]
            det_err.append(float(np.hypot(dl["est"][0] - tv["x"], dl["est"][1] - tv["y"])))
    return meta, tag_err, det_err, cal


def training_summary() -> dict:
    """Both training stages from Ultralytics results.csv (time column restarts after a resume)."""
    import csv
    out = {}
    for stage, name in (("stage1", "heridal_y11s_t1024"), ("stage2", "heridal_y11s_t1024_s2")):
        f = REPO / "runs" / "detect" / name / "results.csv"
        if not f.exists():
            continue
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(f))]
        secs, prev = 0.0, 0.0
        for r in rows:
            secs += r["time"] - prev if r["time"] >= prev else r["time"]
            prev = r["time"]
        best = max(rows, key=lambda r: r["metrics/mAP50(B)"])
        out[stage] = dict(epochs=len(rows), hours=round(secs / 3600, 2), best_tile_mAP50=best["metrics/mAP50(B)"],
                          best_tile_mAP50_epoch=int(best["epoch"]))
        sj = REPO / "data" / "models" / f"{name}_summary.json"
        if sj.exists():
            out[stage].update(json.loads(sj.read_text()))
    if out:
        out["total_epochs"] = sum(v["epochs"] for v in out.values() if isinstance(v, dict))
        out["total_hours"] = round(sum(v["hours"] for v in out.values() if isinstance(v, dict)), 2)
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for split in ("val", "test"):
        f = REPO / "runs" / "detect_eval" / split / "metrics.json"
        if f.exists():
            summary[f"heridal_{split}"] = json.loads(f.read_text())
    for key, f in (("threshold", "data/models/threshold.json"), ("scout_threshold", "data/models/scout_threshold.json"),
                   ("threshold_sweep", "results/perception/threshold_sweep_base.json"),
                   ("sensor_model", "data/sensor_model.json"),
                   ("calibration", "data/calibration.json"), ("shortcut", "results/perception/shortcut_test.json"),
                   ("selection", "data/models/selected.json")):
        if (REPO / f).exists():
            summary[key] = json.loads((REPO / f).read_text())
    summary["training"] = training_summary()
    t = summary.get("heridal_test", {})
    if "threshold" in summary and t:
        c = summary["threshold"]["conf"]
        t["precision_at_thr"], t["recall_at_thr"] = t.get(f"precision@{c}"), t.get(f"recall@{c}")
        t["T_PER_2_pass"] = bool(t["ap50_voc_allpoint"] >= 0.5)
    runs = sorted(p.parent for p in (REPO / "runs" / "perception_heldout").glob("*/meta.json"))
    all_tag, all_det, all_cal, per_run = [], [], [], []
    for r in runs:
        meta, te, de, ce = errors(r)
        all_cal += ce
        assert meta["seed"] >= 1000 and meta["crop_pool"] == "heldout" and meta["detector"] == "yolo", r
        sc = json.loads((r / "score.json").read_text())
        all_tag += te
        all_det += de
        per_run.append(dict(run=r.name, seed=meta["seed"], map=meta["config"]["map_size"], n_tags=len(te),
                            tag_err_median=float(np.median(te)) if te else None,
                            det_err_median=float(np.median(de)) if de else None,
                            frame_precision=sc["sim_detection"]["frame_precision"],
                            frame_recall=sc["sim_detection"]["frame_recall"],
                            ms_per_frame=meta["ms_per_frame"], frames=meta["frames"], wall_s=meta["wall_s"],
                            sim_s=meta["sim_end_t"], tag_kinds=sc["tag_kinds"]))
    if runs:
        tp = sum(json.loads((r / "score.json").read_text())["sim_detection"]["tp"] for r in runs)
        fp = sum(json.loads((r / "score.json").read_text())["sim_detection"]["fp"] for r in runs)
        summary["sim_heldout"] = dict(
            runs=len(runs), seeds=sorted({p["seed"] for p in per_run}),
            T_PER_3_tag_err_median=float(np.median(all_tag)), tag_err_p90=float(np.percentile(all_tag, 90)),
            n_victim_tags=len(all_tag), det_err_median=float(np.median(all_det)),
            det_err_p90=float(np.percentile(all_det, 90)), n_victim_dets=len(all_det),
            T_PER_3_pass=bool(np.median(all_tag) <= 3.0),
            frame_precision_pooled=tp / max(tp + fp, 1),
            frame_recall_mean=float(np.mean([p["frame_recall"] for p in per_run])),
            per_run=per_run)
        c, yv = np.array([x[0] for x in all_cal]), np.array([x[1] for x in all_cal])
        edges = np.linspace(0, 1, 6)
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (c >= lo) & ((c < hi) if hi < 1 else (c <= hi))
            if m.any():
                bins.append(dict(lo=round(lo, 1), hi=round(hi, 1), n=int(m.sum()), mean_conf=float(c[m].mean()),
                                 frac_real=float(yv[m].mean())))
        summary["sim_heldout"]["calibration"] = dict(
            n_tags=int(len(c)), real_frac=float(yv.mean()), brier=float(np.mean((c - yv) ** 2)),
            brier_base_rate=float(np.mean((yv.mean() - yv) ** 2)),
            ece=float(sum(b["n"] * abs(b["mean_conf"] - b["frac_real"]) for b in bins) / max(len(c), 1)),
            brier_skill=float(1 - np.mean((c - yv) ** 2) / max(np.mean((yv.mean() - yv) ** 2), 1e-12)),
            max_conf=float(c.max()), n_conf_ge_half=int((c >= 0.5).sum()),
            tags_per_run=float(len(c) / max(len(runs), 1)),
            conf_in_unit_interval=bool(((c >= 0) & (c <= 1)).all()), bins=bins)
        fig, ax = plt.subplots(figsize=(6, 3.4), dpi=160)
        bins = np.linspace(0, 10, 41)
        ax.hist(all_det, bins=bins, alpha=0.55, label=f"single detection (n={len(all_det)})", color="#90a4ae", density=True)
        ax.hist(all_tag, bins=bins, alpha=0.75, label=f"per-look tag (n={len(all_tag)})", color="#1c7ed6", density=True)
        ax.axvline(3.0, color="#c92a2a", ls="--", lw=1.2, label="T-PER-3 bound (median <= 3 m)")
        ax.axvline(np.median(all_tag), color="#1c7ed6", lw=1.5, label=f"tag median {np.median(all_tag):.2f} m")
        ax.set_xlabel("horizontal geotag error (m)")
        ax.set_ylabel("density")
        ax.set_title("Geotag error, held-out simulation runs (consumer GNSS + AHRS noise)", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "geotag_error.png")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.get("sim_heldout", {}).items() if k != "per_run"}, indent=2))


if __name__ == "__main__":
    main()
