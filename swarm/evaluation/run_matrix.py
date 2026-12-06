"""Run a batch of missions in parallel and collect score.json rows into one CSV.

Used for T-SIM-4 (the full evaluation matrix must finish in < 3 h on this machine) and for the held-out
perception evaluation. Failure levels are the team's (agreed with Hirak Desai, 2026-12-06); kill time and
blackout start are drawn from the seed so every run is reproducible:
  none  no faults
  low   packet loss 10%, coordinator blackout of 10 s at U(0.1, 0.5) x T_max, no scout killed
  high  packet loss 30%, coordinator blackout of 30 s at U(0.1, 0.5) x T_max, one scout killed at U(0.2, 0.6) x T_max

  python -m swarm.evaluation.run_matrix --sizes small medium large --levels none low high \
      --seeds 1001-1005 --frames --workers 3 --out runs/matrix
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from swarm.config import REPO, load_config
from swarm.interfaces import SCOUT_IDS


def fault_args(size: str, level: str, seed: int) -> list[str]:
    if level == "none":
        return []
    cfg = load_config(size, seed=seed)
    r = np.random.default_rng(np.random.SeedSequence([seed, 77, ["none", "low", "high"].index(level)]))
    kill = SCOUT_IDS[int(r.integers(3))]
    kt = float(r.uniform(0.2, 0.6) * cfg.t_max)
    b0 = float(r.uniform(0.1, 0.5) * cfg.t_max)
    blackout_s = 10.0 if level == "low" else 30.0
    args = ["--set", f"faults.level={level}", "--set", f"comms.p_loss={0.1 if level == 'low' else 0.3}",
            "--set", f"comms.blackouts=[[{b0:.1f},{b0 + blackout_s:.1f}]]"]
    if level == "high":
        args += ["--kill", kill, "--kill-time", f"{kt:.1f}"]
    return args


def run_one(size, level, seed, frames, out_root, crop_pool):
    out = Path(out_root) / f"{size}_{level}_s{seed}"
    cmd = [sys.executable, "-m", "swarm.sim.run", "--config", size, "--seed", str(seed), "--out", str(out),
           "--threads", "2", "--set", f"crop_pool={crop_pool}", *fault_args(size, level, seed)]
    if not frames:
        cmd.append("--no-frames")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        return dict(size=size, level=level, seed=seed, error=p.stderr[-2000:], wall_total_s=wall)
    sc = json.loads((out / "score.json").read_text())
    sc.update(size=size, level=level, wall_total_s=round(wall, 2))
    return sc


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--levels", nargs="+", default=["none", "low", "high"])
    ap.add_argument("--seeds", default="1001-1005")
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--crop-pool", default="heldout")
    ap.add_argument("--out", default="runs/matrix")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    jobs = [(s, l, sd) for s in a.sizes for l in a.levels for sd in seeds]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, s, l, sd, a.frames, a.out, a.crop_pool) for s, l, sd in jobs]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"[{len(rows)}/{len(jobs)}] {r['size']} {r['level']} s{r['seed']} "
                  f"{'ERROR' if 'error' in r else 'cov95=%s recall=%.2f' % (r['t_cov95'], r['recall'])} "
                  f"{r['wall_total_s']:.0f}s", flush=True)
    total = time.perf_counter() - t0
    keys = sorted({k for r in rows for k in r if not isinstance(r[k], (dict, list))})
    with open(Path(a.out) / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["size"], r["level"], r["seed"])):
            w.writerow({k: r.get(k) for k in keys})
    summary = dict(jobs=len(jobs), errors=sum("error" in r for r in rows), wall_total_s=round(total, 1),
                   workers=a.workers, frames=a.frames, cpu_count=os.cpu_count())
    (Path(a.out) / "matrix_timing.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
