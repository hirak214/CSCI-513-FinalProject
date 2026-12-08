"""Coordination ablation (SIMULATION, fitted sensor model): does failure-triggered reassignment matter?

    python -m swarm.experiments.ablation --split tuning   --out runs/ablation/tuning_results   # validation first
    python -m swarm.experiments.ablation --split held_out --out results/ablation                 # reported

Variants (CoordParams switches, swarm/coordination/params.py; everything else identical):
  dynamic  the evaluated controller: global replan on a heartbeat-declared failure + idle rebalancing
  b0       no reassignment at all: the initial partition is never changed (replan_on_failure=False,
           rebalance=False). This is the "no-reassignment baseline" named in report section 6.1.
  b1       optional extension: no failure-triggered replan, idle rebalancing kept (replan_on_failure=False), so a
           failed scout's cells are only picked up when another scout runs out of work.

Fair-comparison rules:
  - same frozen config (swarm/experiments/config.toml, read only), same T_max file, same seeds: every variant
    runs the same (map size, failure level, seed) cells; fault times / killed scout / blackout come from the
    per-seed fault stream (swarm.sim.faults), independent of the controller. The script checks they are equal.
  - every run stops at the same horizon, 1.5 x T_max (the fault deadline), so victims are scored at the same time
    for every variant (the main matrix scores at the end of the mission, which a baseline never reaches).
    Coverage is read at the usual deadline (T_max without faults, 1.5 x T_max with faults).
  - perception is the fitted stand-in sensor model (swarm.sim.run:run_config_sensor, no camera frames), for ALL
    variants. These numbers are NOT comparable with the main ONNX evaluation (results/matrix.csv).
  - failure levels: high (one scout killed: the case the ablation is about) and none (control, dynamic and b0
    only: b0 also switches off rebalancing, so the no-fault control shows how much of b0's loss is not caused by
    the failure; b1 equals dynamic without faults).

Outputs in --out: ablation.csv (one row per run), ablation_summary.csv (per map size / level / variant, with
paired differences against dynamic on the same seed), ablation_coverage_high.png, ablation_paired_high.png
(+ .json provenance sidecars). Run directories go to runs/ablation/<split>/<variant>/<run_id>.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from swarm.experiments import config as xcfg
from swarm.experiments.metrics import COLUMNS
from swarm.experiments.runner import _job
from swarm.formal import trace_io
from swarm.formal.specs import COVERAGE_GOAL, FAULT_DEADLINE_FACTOR

VARIANTS: dict[str, dict] = {
    "dynamic": {},
    "b0": {"replan_on_failure": False, "rebalance": False},
    "b1": {"replan_on_failure": False},
}
LABELS = {"dynamic": "dynamic (evaluated)", "b0": "B0: no reassignment", "b1": "B1: no failure replan"}
COLORS = {"dynamic": "#0969da", "b0": "#cf222e", "b1": "#bf8700"}
HORIZON_FACTOR = FAULT_DEADLINE_FACTOR
PERCEPTION = "sensor_model"
EXTRA = ["horizon_s", "kill_scout", "kill_time_s", "declared_time_s", "reassign_time_s", "blackout_start_s",
         "max_orphan_age_s"]
CSV_COLUMNS = ["variant", "perception"] + COLUMNS + EXTRA


# ------------------------------------------------------------------ runner entries (module:function for _job)
def _run(variant: str, cfg, out_dir) -> Path:
    from swarm.sim.run import _config_run
    if cfg.t_max_s is None:
        raise ValueError("the ablation needs a calibrated T_max")
    horizon = round(HORIZON_FACTOR * cfg.t_max_s, 1)
    over = VARIANTS[variant]
    p = _config_run(cfg, out_dir, "sensor", coord_overrides=dict(over) or None, t_end_s=horizon)
    (Path(out_dir) / "ablation.json").write_text(json.dumps(
        {"variant": variant, "coord_overrides": over, "horizon_s": horizon, "perception": PERCEPTION},
        indent=1, sort_keys=True), encoding="utf-8")
    return p


def run_dynamic(cfg, out_dir) -> Path:
    return _run("dynamic", cfg, out_dir)


def run_b0(cfg, out_dir) -> Path:
    return _run("b0", cfg, out_dir)


def run_b1(cfg, out_dir) -> Path:
    return _run("b1", cfg, out_dir)


# ------------------------------------------------------------------ per-run fault columns
def fault_columns(run_dir: Path, trace: dict) -> dict:
    ev = []
    p = run_dir / "events.jsonl"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            ev = [json.loads(line) for line in f if line.strip()]
    first = lambda pred: next((e for e in ev if pred(e)), None)  # noqa: E731
    kill = first(lambda e: e["type"] == "scout_fail")
    out = {k: "" for k in EXTRA}
    if kill:
        out["kill_scout"], out["kill_time_s"] = kill["actor"], kill["t"]
        dec = first(lambda e: e["type"] == "scout_declared_failed" and e["details"].get("scout") == kill["actor"]
                    and e["t"] >= kill["t"])
        rea = first(lambda e: e["type"] == "reassigned" and e["details"].get("reason") == "failure"
                    and e["t"] >= kill["t"])
        out["declared_time_s"] = dec["t"] if dec else ""
        out["reassign_time_s"] = rea["t"] if rea else ""
    blk = first(lambda e: e["type"] == "blackout_start")
    out["blackout_start_s"] = blk["t"] if blk else ""
    out["max_orphan_age_s"] = round(float(np.max(trace["orphan_age"])), 1)
    return out


def _ablation_job(args):
    variant, cfg_path, run, t_max, runs_root, split = args
    row = _job((cfg_path, run, t_max, f"swarm.experiments.ablation:run_{variant}", runs_root, False, False, split))
    run_dir = Path(runs_root) / run.run_id
    tr = trace_io.read_trace(run_dir / "trace.csv")
    fc = fault_columns(run_dir, tr)
    fc["horizon_s"] = round(HORIZON_FACTOR * t_max[run.map_size], 1)
    row.update(variant=variant, perception=PERCEPTION, **fc)
    return row


# ------------------------------------------------------------------ checks and summary
def check_paired(rows: list[dict]) -> list[str]:
    """Same seed => same fault schedule for every variant (the controller must not change the fault draw)."""
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["map_size"], r["failure_level"], r["seed"])][r["variant"]] = (
            r["kill_scout"], r["kill_time_s"], r["blackout_start_s"])
    bad = [f"{k}: {v}" for k, v in sorted(groups.items()) if len(set(v.values())) > 1]
    return bad


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else ""


def _median(vals):
    return round(float(np.median(vals)), 2) if vals else ""


def _max(vals):
    return round(max(vals), 2) if vals else ""


def _min(vals):
    return round(min(vals), 2) if vals else ""


def sign_test_p(diffs) -> float | str:
    """Exact two-sided sign test on paired differences (ties dropped); '' when there is no non-zero pair."""
    from scipy.stats import binomtest
    nz = [d for d in diffs if abs(d) > 1e-9]
    if not nz:
        return ""
    return round(float(binomtest(sum(1 for d in nz if d > 0), len(nz), 0.5).pvalue), 6)


def seed_cluster(pairs) -> dict:
    """Paired differences averaged per seed first. One seed draws the same killed scout, kill-time fraction and
    blackout fraction on every map size (swarm.sim.faults uses stream(seed, "faults")), so the per-map pairs of one
    seed are not independent; the seed is the independent unit. Sign test over the per-seed mean differences."""
    by_seed = defaultdict(lambda: ([], []))
    for a, b in pairs:
        ca, cb = _f(a["cov_at_deadline"]), _f(b["cov_at_deadline"])
        ra, rb = _f(a["victim_recall"]), _f(b["victim_recall"])
        by_seed[a["seed"]][0].append(ca - cb)
        if ra is not None and rb is not None:
            by_seed[a["seed"]][1].append(ra - rb)
    dc = [sum(c) / len(c) for c, _ in by_seed.values() if c]
    dr = [sum(r) / len(r) for _, r in by_seed.values() if r]
    return {"n_seeds": len(by_seed), "n_seeds_cov_lower": sum(1 for d in dc if d < -1e-9),
            "p_sign_cov_seed": sign_test_p(dc), "n_seeds_recall_lower": sum(1 for d in dr if d < -1e-9),
            "n_seeds_recall_higher": sum(1 for d in dr if d > 1e-9), "p_sign_recall_seed": sign_test_p(dr)}


def summarise(rows: list[dict]) -> list[dict]:
    by_key = {(r["variant"], r["map_size"], r["failure_level"], r["seed"]): r for r in rows}
    out = []
    levels = sorted({r["failure_level"] for r in rows})
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    for lvl in levels:
        for size in ("small", "medium", "large", "all"):
            for v in variants:
                rs = [r for r in rows if r["variant"] == v and r["failure_level"] == lvl
                      and (size == "all" or r["map_size"] == size)]
                if not rs:
                    continue
                cov = [_f(r["cov_at_deadline"]) for r in rs]
                pairs = [(r, by_key.get(("dynamic", r["map_size"], lvl, r["seed"]))) for r in rs]
                pairs = [(a, b) for a, b in pairs if b is not None]
                d_cov = [_f(a["cov_at_deadline"]) - _f(b["cov_at_deadline"]) for a, b in pairs]
                d_rec = [_f(a["victim_recall"]) - _f(b["victim_recall"]) for a, b in pairs
                         if _f(a["victim_recall"]) is not None and _f(b["victim_recall"]) is not None]
                matched = sum(_f(r["victim_matched"]) or 0 for r in rs)
                n_true = sum(_f(r["victim_n_true"]) or 0 for r in rs)
                n_rep = sum(_f(r["victim_n_reported"]) or 0 for r in rs)
                rho_re = [_f(r["rho_reassign"]) for r in rs]
                out.append({
                    "failure_level": lvl, "map_size": size, "variant": v, "perception": PERCEPTION, "n_runs": len(rs),
                    "cov_dl_mean": _mean(cov), "cov_dl_min": round(min(c for c in cov if c is not None), 4),
                    "pct_cov_ok": round(100.0 * sum(1 for c in cov if c is not None and c >= COVERAGE_GOAL) / len(rs), 1),
                    "n_t95_reached": sum(1 for r in rs if _f(r["t95_s"]) is not None),
                    "recall_mean": _mean([_f(r["victim_recall"]) for r in rs]),
                    "precision_mean": _mean([_f(r["victim_precision"]) for r in rs]),
                    "recall_pooled": round(matched / n_true, 4) if n_true else "",
                    "precision_pooled": round(matched / n_rep, 4) if n_rep else "",
                    "n_reported_sum": int(n_rep), "matched_sum": int(matched), "n_true_sum": int(n_true),
                    "pct_reassign_rho_pos": (round(100.0 * sum(1 for x in rho_re if x is not None and x > 0) / len(rs), 1)
                                             if lvl == "high" else ""),
                    "pct_sep_nfz_pass": round(100.0 * sum(1 for r in rs if str(r["t_form_2_pass"]) == "1") / len(rs), 1),
                    "max_orphan_age_mean_s": _mean([_f(r["max_orphan_age_s"]) for r in rs]),
                    "detect_latency_median_s": _median([_f(r["declared_time_s"]) - _f(r["kill_time_s"]) for r in rs
                                                        if _f(r["declared_time_s"]) is not None
                                                        and _f(r["kill_time_s"]) is not None]),
                    "detect_latency_max_s": _max([_f(r["declared_time_s"]) - _f(r["kill_time_s"]) for r in rs
                                                  if _f(r["declared_time_s"]) is not None
                                                  and _f(r["kill_time_s"]) is not None]),
                    "kill_frac_min": _min([_f(r["kill_time_s"]) / _f(r["t_max_s"]) for r in rs
                                           if _f(r["kill_time_s"]) is not None]),
                    "kill_frac_max": _max([_f(r["kill_time_s"]) / _f(r["t_max_s"]) for r in rs
                                           if _f(r["kill_time_s"]) is not None]),
                    "reassign_after_declare_max_s": _max([_f(r["reassign_time_s"]) - _f(r["declared_time_s"])
                                                          for r in rs if _f(r["reassign_time_s"]) is not None
                                                          and _f(r["declared_time_s"]) is not None]),
                    "n_trace_equal_dynamic": sum(1 for a, b in pairs if a["trace_sha256"] == b["trace_sha256"]),
                    "n_trace_equal_b0": sum(1 for r in rs if (o := by_key.get(("b0", r["map_size"], lvl, r["seed"])))
                                            and o["trace_sha256"] == r["trace_sha256"]),
                    "n_pairs": len(pairs), "d_cov_mean": _mean(d_cov),
                    "d_cov_min": round(min(d_cov), 4) if d_cov else "",
                    "n_pairs_cov_lower": sum(1 for d in d_cov if d < -1e-9),
                    "p_sign_cov": sign_test_p(d_cov),
                    "d_recall_mean": _mean(d_rec),
                    "n_pairs_recall_lower": sum(1 for d in d_rec if d < -1e-9),
                    "n_pairs_recall_higher": sum(1 for d in d_rec if d > 1e-9),
                    "p_sign_recall": sign_test_p(d_rec),
                    **seed_cluster(pairs),
                })
    return out


def write_rows(rows: list[dict], cols: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    return path


# ------------------------------------------------------------------ plots
def plots(rows: list[dict], runs_root: Path, split: str, out_dir: Path, csv_path: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from swarm.experiments.plots import sidecar

    hi = [r for r in rows if r["failure_level"] == "high"]
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in hi)]
    sizes = [s for s in ("small", "medium", "large") if any(r["map_size"] == s for r in hi)]
    paths = []

    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.0), sharey=True, squeeze=False)
    for ax, size in zip(axes[0], sizes):
        tmax = next(_f(r["t_max_s"]) for r in hi if r["map_size"] == size)
        for v in variants:
            curves = []
            for r in hi:
                if r["variant"] == v and r["map_size"] == size:
                    tr = trace_io.read_trace(runs_root / v / r["run_id"] / "trace.csv")
                    curves.append((np.asarray(tr["t"]), np.asarray(tr["cov"])))
            n = min(len(t) for t, _ in curves)
            t = curves[0][0][:n]
            C = np.vstack([c[:n] for _, c in curves])
            ax.fill_between(t, C.min(0), C.max(0), color=COLORS[v], alpha=0.15, lw=0)
            ax.plot(t, C.mean(0), color=COLORS[v], lw=1.6, ls="--" if v == "b1" else "-",
                    label=f"{LABELS[v]} (mean, min-max band)")
        kills = sorted(_f(r["kill_time_s"]) for r in hi if r["map_size"] == size and r["variant"] == "dynamic"
                       and _f(r["kill_time_s"]) is not None)
        for k in kills:
            ax.axvline(k, color="k", lw=0.5, alpha=0.35, ls=":")
        ax.axhline(COVERAGE_GOAL, color="k", lw=0.8, ls=":")
        ax.axvline(tmax, color="k", lw=0.8, ls="--")
        ax.axvline(FAULT_DEADLINE_FACTOR * tmax, color="grey", lw=1.0, ls="--")
        ax.set_title(f"{size} map, high faults ({len(kills)} seeds)", fontsize=10)
        ax.set_xlabel("simulation time [s]  (dashed: T_max, 1.5 T_max; dotted: scout kill)", fontsize=8)
    axes[0][0].set_ylabel("reachable coverage [fraction]")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Coordination ablation, coverage over time ({split} seeds; simulation, fitted sensor model)",
                 fontsize=10)
    fig.tight_layout()
    p = out_dir / "ablation_coverage_high.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    sidecar(p, csv_path, {"generator": "swarm.experiments.ablation"})
    paths.append(p)

    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.8), sharey=True, squeeze=False)
    for ax, size in zip(axes[0], sizes):
        seeds = sorted({r["seed"] for r in hi if r["map_size"] == size})
        get = {(r["variant"], r["seed"]): _f(r["cov_at_deadline"]) for r in hi if r["map_size"] == size}
        for s in seeds:
            ys = [get.get((v, s)) for v in variants]
            ax.plot(range(len(variants)), ys, color="grey", lw=0.8, alpha=0.7)
        for i, v in enumerate(variants):
            ax.scatter([i] * len(seeds), [get.get((v, s)) for s in seeds], color=COLORS[v], s=22, zorder=3)
        ax.axhline(COVERAGE_GOAL, color="k", lw=0.8, ls=":")
        ax.set_xticks(range(len(variants)), [v if v == "dynamic" else v.upper() for v in variants])
        ax.set_title(f"{size} map ({len(seeds)} seeds)", fontsize=10)
    axes[0][0].set_ylabel("coverage at 1.5 x T_max [fraction]")
    fig.suptitle(f"Paired by seed (same fault schedule), high faults ({split} seeds; simulation, fitted sensor "
                 "model)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "ablation_paired_high.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    sidecar(p, csv_path, {"generator": "swarm.experiments.ablation"})
    paths.append(p)
    return paths


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["tuning", "held_out"], required=True)
    ap.add_argument("--out", required=True, help="directory for the CSVs and plots")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--levels", nargs="+", default=["high", "none"], choices=["none", "high"])
    ap.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--runs-root", default=None, help="default runs/ablation/<split>")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--from-csv", action="store_true",
                    help="no simulation: rebuild the summary and plots from <out>/ablation.csv and its run dirs")
    a = ap.parse_args(argv)
    if a.from_csv:
        out = Path(a.out)
        csv_p = out / "ablation.csv"
        with csv_p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return _finish(rows, out, csv_p, Path(a.runs_root or f"runs/ablation/{a.split}"), a.split)

    cfg = xcfg.load(str(xcfg.DEFAULT_CONFIG))
    if a.split == "held_out" and not cfg.get("frozen"):
        raise xcfg.ConfigError("config.toml is not frozen; the ablation only runs held-out seeds on a frozen config")
    t_max = xcfg.load_t_max(cfg, None)
    from swarm.sim.run import run_config_sensor
    run_config_sensor.preflight(cfg["_path"])          # fitted sensor model files present and consistent
    runs_root = Path(a.runs_root or f"runs/ablation/{a.split}")
    jobs = []
    for spec in xcfg.matrix_runs(cfg, a.split):
        if spec.failure_level not in a.levels or spec.map_size not in a.sizes:
            continue
        for v in a.variants:
            if v == "b1" and spec.failure_level == "none":
                continue                                # identical to dynamic without faults
            jobs.append((v, cfg["_path"], spec, t_max, str(runs_root / v), a.split))
    jobs.sort(key=lambda j: {"large": 0, "medium": 1, "small": 2}[j[2].map_size])   # longest first
    print(f"{len(jobs)} runs, {a.procs} processes, runs in {runs_root}", flush=True)
    if a.procs > 1:
        with Pool(a.procs) as pool:
            rows = pool.map(_ablation_job, jobs, chunksize=1)
    else:
        rows = [_ablation_job(j) for j in jobs]
    rows.sort(key=lambda r: (r["failure_level"], r["map_size"], r["seed"], list(VARIANTS).index(r["variant"])))

    bad = check_paired(rows)
    if bad:
        print("FAULT SCHEDULES DIFFER BETWEEN VARIANTS (not a paired comparison):\n  " + "\n  ".join(bad))
        return 2
    out = Path(a.out)
    csv_p = write_rows(rows, CSV_COLUMNS, out / "ablation.csv")
    print(f"paired check: {len({(r['map_size'], r['failure_level'], r['seed']) for r in rows})} cells, "
          "same fault schedule for every variant")
    return _finish(rows, out, csv_p, runs_root, a.split)


def _finish(rows: list[dict], out: Path, csv_p: Path, runs_root: Path, split: str) -> int:
    summ = summarise(rows)
    sum_p = write_rows(summ, list(summ[0].keys()), out / "ablation_summary.csv")
    figs = plots(rows, runs_root, split, out, csv_p) if any(r["failure_level"] == "high" for r in rows) else []
    print(f"wrote {csv_p}, {sum_p}" + "".join(f", {p}" for p in figs))
    for s in summ:
        if s["map_size"] == "all" or s["failure_level"] == "high":
            print(f"  {s['failure_level']:4s} {s['map_size']:6s} {s['variant']:7s} n={s['n_runs']:2d} "
                  f"cov@dl mean {s['cov_dl_mean']} min {s['cov_dl_min']} ok {s['pct_cov_ok']}%  "
                  f"recall {s['recall_mean']} prec {s['precision_mean']}  d_cov {s['d_cov_mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
