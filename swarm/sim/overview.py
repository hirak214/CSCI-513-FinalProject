"""Mission overview figure from a run folder: orthophoto, NFZs, obstacles, coverage, trails, victims vs reports.

  python -m swarm.sim.overview runs/dev/small_fast            -> runs/dev/small_fast/overview.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly, Rectangle

from swarm.config import ScenarioConfig, _merge
from swarm.interfaces import DRONE_IDS

COLORS = {"s0": "#e8590c", "s1": "#1c7ed6", "s2": "#2f9e44", "c": "#ae3ec9"}


def make_overview(run_dir: str | Path, out: str | Path | None = None, t_cut: float | None = None,
                  show_score: bool = True):
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text())
    scn = meta["scenario"]
    cols = (d / "trace.csv").read_text().split("\n", 1)[0].split(",")
    tr = np.loadtxt(d / "trace.csv", delimiter=",", skiprows=1)
    if t_cut is not None:
        tr = tr[tr[:, 0] <= t_cut]
    W, H = scn["width_m"], scn["height_m"]
    fig, ax = plt.subplots(figsize=(7.5, 7.5 * H / W * 0.85 + 0.8), dpi=150)
    try:
        from swarm.sim.imagery import load_ortho
        cfg = ScenarioConfig()
        cfg = _merge(cfg, {k: v for k, v in meta["config"].items() if not isinstance(v, dict)})
        o = load_ortho(cfg)
        step = max(1, int(round(W / o.gsd / 1600)))
        ax.imshow(o.map_view(step)[..., ::-1], extent=[0, W, 0, H], origin="upper", alpha=0.85)
    except Exception as e:  # imagery not available: plain background
        ax.set_facecolor("#dee2e6")
    for poly in scn["nfz_polys"]:
        ax.add_patch(MplPoly(poly, closed=True, fc="#fa5252", ec="#c92a2a", alpha=0.35, lw=1.5))
    for poly in scn["obstacle_polys"]:
        ax.add_patch(MplPoly(poly, closed=True, fc="#343a40", ec="none", alpha=0.55))
    for dr in DRONE_IDS:
        x, y = tr[:, cols.index(f"x_{dr}")], tr[:, cols.index(f"y_{dr}")]
        ax.plot(x, y, color=COLORS[dr], lw=1.2 if dr != "c" else 2.0, alpha=0.9,
                label={"c": "coordinator"}.get(dr, f"scout {dr}"))
        ax.plot(x[-1], y[-1], "o", color=COLORS[dr], ms=5)
    v = np.array([[t["x"], t["y"]] for t in scn["victims"]])
    dd = np.array([[t["x"], t["y"]] for t in scn["distractors"]]).reshape(-1, 2)
    ax.scatter(v[:, 0], v[:, 1], marker="x", c="#ffd43b", s=60, lw=2.2, label="true victim", zorder=5)
    if len(dd):
        ax.scatter(dd[:, 0], dd[:, 1], marker="+", c="#f8f9fa", s=40, lw=1.2, label="distractor", zorder=5)
    fv = meta["final_victims"]
    if fv:
        r = np.array([[f["x"], f["y"]] for f in fv])
        ax.scatter(r[:, 0], r[:, 1], marker="o", facecolors="none", edgecolors="#00e5ff", s=140, lw=1.6,
                   label="reported victim", zorder=6)
    bx, by = scn["base_xy"]
    ax.add_patch(Rectangle((bx - 8, by - 8), 16, 16, fc="none", ec="white", lw=1.5))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_xlabel("x East (m)")
    ax.set_ylabel("y North (m)")
    sc = json.loads((d / "score.json").read_text()) if (d / "score.json").exists() else {}
    ttl = f"{meta['config']['map_size']} map, seed {meta['seed']} ({'rendered + detector' if meta['frames_mode'] else 'sensor-model fast mode'})"
    if sc and show_score:
        ttl += f"\nrecall {sc['recall']:.2f}, false-victim rate {sc['false_victim_rate']:.2f}, " \
               f"95% coverage at {sc['t_cov95']} s"
    ax.set_title(ttl, fontsize=9)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.8)
    fig.tight_layout()
    out = Path(out) if out else d / "overview.png"
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(make_overview(*sys.argv[1:]))
