"""Choose the scouts' per-frame detector threshold on tuning seeds, at the mission level.

The HERIDAL threshold (best F1 on validation photos) is the right operating point for T-PER-2, but detector
scores on simulator frames run lower (docs: appearance_sweep). Scouts fuse several frames into one tag and the
tag confidence is calibrated afterwards, so the per-frame threshold should be chosen for what reaches the
tagger: victims that get at least one true tag (recall ceiling) against false tags per run.

A tag is true if most of its detections fall on one person's ground-truth box; otherwise it is false.

  python -m swarm.evaluation.threshold_sweep --thresholds 0.1 0.2 0.367 --seeds 0-4 --config small
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from swarm.config import REPO
from swarm.sim.scoring import _inside


def tag_stats(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    targets = {t["id"]: t for t in meta["scenario"]["victims"] + meta["scenario"]["distractors"]}
    gt = {g["frame_id"]: g["gt"] for g in map(json.loads, open(run / "gt_frames.jsonl"))}
    found, n_true, n_false = set(), 0, 0
    for refs in meta["tag_refs"].values():
        ids = [next((g["id"] for g in gt.get(fid, []) if _inside((u, v), g["bbox"])), None) for fid, u, v in refs]
        top, cnt = Counter(ids).most_common(1)[0]
        if top is not None and cnt >= 0.5 * len(ids) and targets[top]["is_person"]:
            n_true += 1
            found.add(top)
        else:
            n_false += 1
    nv = len(meta["scenario"]["victims"])
    return dict(victims=nv, victims_with_true_tag=len(found), recall_ceiling=len(found) / max(nv, 1),
                true_tags=n_true, false_tags=n_false)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.367])
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--config", default="small")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", action="append", default=[], help="scenario override key=value, as in swarm.sim.run")
    ap.add_argument("--imgsz", type=int, default=None, help="detector inference size (default: frame width)")
    ap.add_argument("--label", default="base")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    assert max(seeds) < 1000, "tuning seeds only"
    jobs = [(t, s) for t in a.thresholds for s in seeds]

    def run(job):
        t, s = job
        out = REPO / "runs" / "threshold_sweep" / (f"{a.config}_thr{t}_s{s}" if a.label == "base"
                                                   else f"{a.label}_{a.config}_thr{t}_s{s}")
        if not (out / "meta.json").exists():
            subprocess.run([sys.executable, "-m", "swarm.sim.run", "--config", a.config, "--seed", str(s), "--out",
                            str(out), "--conf", str(t), "--threads", "2", "--set", "crop_pool=tuning",
                            *[x for kv in a.set for x in ("--set", kv)],
                            *(["--imgsz", str(a.imgsz)] if a.imgsz else [])],
                           cwd=REPO, check=True, capture_output=True)
        return t, s, tag_stats(out)

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    summary = []
    for t in a.thresholds:
        rs = [r for tt, _, r in res if tt == t]
        v = sum(r["victims"] for r in rs)
        row = dict(label=a.label, overrides=a.set, thr=t, runs=len(rs), recall_ceiling=sum(r["victims_with_true_tag"] for r in rs) / max(v, 1),
                   true_tags_per_run=sum(r["true_tags"] for r in rs) / len(rs),
                   false_tags_per_run=sum(r["false_tags"] for r in rs) / len(rs))
        summary.append(row)
        print(json.dumps(row), flush=True)
    out = REPO / "results" / "perception"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"threshold_sweep_{a.label}.json").write_text(json.dumps(dict(config=a.config, seeds=seeds, summary=summary,
                                                              runs=[dict(thr=t, seed=s, **r) for t, s, r in res]),
                                                         indent=2))


if __name__ == "__main__":
    main()
