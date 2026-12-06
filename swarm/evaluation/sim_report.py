"""Simulation figures and timing summary for the report and slides -> results/sim/.

  python -m swarm.evaluation.sim_report --fast-matrix runs/dev/matrix_fast_tuning \
      --frames-matrix runs/matrix_frames --overview-run runs/showcase/medium --frame-run runs/showcase/small

Writes
  results/sim/summary.json             matrix wall-clock times (fast mode and rendered + detector mode)
  results/sim/overview_medium.jpg      mission overview of one run
  results/sim/sample_frame_annotated.jpg   a saved scout frame with ground truth and detections drawn
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

from swarm.config import REPO

OUT = REPO / "results" / "sim"


def annotate(run: Path, out: Path) -> dict | None:
    frames = sorted((run / "frames").glob("*.jpg"))
    if not frames:
        return None
    gt = {g["frame_id"]: g for g in map(json.loads, open(run / "gt_frames.jsonl"))}
    dets: dict[int, list] = {}
    if (run / "detections.jsonl").exists():
        for d in map(json.loads, open(run / "detections.jsonl")):
            dets.setdefault(d["frame_id"], []).append(d)

    def fid(p):
        return int(p.stem.split("_f")[1].split("_")[0])

    # most informative saved frame: a detected person first, then most persons, distractors, detections
    def key(p):
        g = gt.get(fid(p), {}).get("gt", [])
        d = dets.get(fid(p), [])
        found = sum(1 for x in g if x["is_person"] and any(
            x["bbox"][0] - 10 <= q["uv"][0] <= x["bbox"][2] + 10 and x["bbox"][1] - 10 <= q["uv"][1] <= x["bbox"][3] + 10
            for q in d))
        return (found, sum(x["is_person"] for x in g), sum(not x["is_person"] for x in g), len(d))

    best = max(frames, key=key)
    img = cv2.imread(str(best))
    for g in gt[fid(best)]["gt"]:
        u0, v0, u1, v1 = g["bbox"]
        col = (60, 200, 60) if g["is_person"] else (0, 140, 255)
        cv2.rectangle(img, (u0 - 4, v0 - 4), (u1 + 4, v1 + 4), col, 2)
    for d in dets.get(fid(best), []):
        u, v = map(int, d["uv"])
        cv2.circle(img, (u, v), 26, (255, 120, 20), 2)
        cv2.putText(img, f"{d['score']:.2f}", (u + 28, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 20), 2)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    k = key(best)
    return dict(frame=best.name, persons_detected=k[0], persons=k[1], distractors=k[2], detections=k[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-matrix")
    ap.add_argument("--frames-matrix")
    ap.add_argument("--overview-run")
    ap.add_argument("--frame-run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "summary.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    if a.fast_matrix:
        t = json.loads((Path(a.fast_matrix) / "matrix_timing.json").read_text())
        s["fast_matrix"] = dict(source=a.fast_matrix, **t)
        s["fast_matrix_45_runs_s"] = round(t["wall_total_s"] * 45 / t["jobs"], 1)
    if a.frames_matrix:
        t = json.loads((Path(a.frames_matrix) / "matrix_timing.json").read_text())
        s["frames_matrix"] = dict(source=a.frames_matrix, **t)
        s["frames_matrix_45_runs_min"] = round(t["wall_total_s"] * 45 / t["jobs"] / 60, 1)
        s["T_SIM_4_pass"] = bool(t["errors"] == 0 and t["wall_total_s"] * 45 / t["jobs"] < 3 * 3600)
    if a.overview_run:
        from swarm.sim.overview import make_overview
        make_overview(a.overview_run, OUT / "overview_medium.jpg", show_score=False)
        s["overview_run"] = a.overview_run
    if a.frame_run:
        info = annotate(Path(a.frame_run), OUT / "sample_frame_annotated.jpg")
        s["sample_frame"] = dict(run=a.frame_run, **(info or {}))
    f.write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
