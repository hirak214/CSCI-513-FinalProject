"""Simulation tests: T-SIM-1 (one command, 4 drones), T-SIM-2 (determinism), T-COORD-4 (comms model),
geometry round trips, scenario validity."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from swarm.config import load_config
from swarm.geometry import Intrinsics, ground_to_pixel, pixel_to_ground
from swarm.interfaces import DRONE_IDS
from swarm.sim.comms import Channel
from swarm.sim.engine import Mission
from swarm.sim.scenario import FREE, generate, rng_for

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def test_geometry_round_trip():
    K = Intrinsics().K
    rng = np.random.default_rng(0)
    for _ in range(50):
        pos = np.r_[rng.uniform(0, 100, 2), rng.uniform(20, 60)]
        r, p, y = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(-np.pi, np.pi)
        uv = rng.uniform([0, 0], [1280, 960], size=(5, 2))
        g = pixel_to_ground(uv, pos, r, p, y, K)
        uv2, ok = ground_to_pixel(np.c_[g, np.zeros(5)], pos, r, p, y, K, 1280, 960)
        assert ok.all()
        assert np.abs(uv2 - uv).max() < 1e-6


def test_camera_spec():
    it = Intrinsics()
    assert abs(it.hfov_deg - 62.4) < 0.1
    assert abs(it.gsd(40.0) - 0.0378) < 0.0005


def test_scenario_deterministic_and_valid():
    cfg = load_config("small", seed=3)
    a, b = generate(cfg), generate(cfg)
    assert [t.to_dict() for t in a.targets] == [t.to_dict() for t in b.targets]
    assert (a.grid == b.grid).all()
    assert len(a.victims) == cfg.n_victims and len(a.distractors) == cfg.n_distractors
    for t in a.targets:
        assert a.reach[a.cell_of(t.x, t.y)]
        assert a.nfz_signed_distance(t.x, t.y) > 0
    assert a.grid[a.cell_of(*a.base_xy)] == FREE


@pytest.mark.parametrize("size", ["small", "medium"])
def test_scenario_parametric(size):
    cfg = load_config(size, seed=0, n_nfz=3, n_victims=5, obstacle_density=0.08)
    s = generate(cfg)
    assert len(s.nfz_polys) == 3 and len(s.victims) == 5
    assert (s.grid == 1).mean() >= 0.07


def _run(tmp, seed, extra=(), env=None):
    out = tmp / f"run_{seed}_{len(extra)}_{(env or {}).get('PYTHONHASHSEED', 'x')}"
    cmd = [PY, "-m", "swarm.sim.run", "--config", "small", "--seed", str(seed), "--no-frames", "--out", str(out), *extra]
    e = dict(os.environ, **(env or {}))
    subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, env=e)
    return out, json.loads((out / "meta.json").read_text())


def test_one_command_four_drones_and_determinism(tmp_path):
    """T-SIM-1 + T-SIM-2: one command; 3 scouts + coordinator fly; same seed -> identical trace hash, also
    across Python hash seeds."""
    o1, m1 = _run(tmp_path, 4, env={"PYTHONHASHSEED": "0"})
    o2, m2 = _run(tmp_path, 4, env={"PYTHONHASHSEED": "999"})
    assert m1["trace_sha256"] == m2["trace_sha256"]
    assert (o1 / "trace.csv").read_bytes() == (o2 / "trace.csv").read_bytes()
    cols = (o1 / "trace.csv").read_text().split("\n", 1)[0].split(",")
    a = np.loadtxt(o1 / "trace.csv", delimiter=",", skiprows=1)
    for d in DRONE_IDS:  # every drone took off and moved
        assert a[:, cols.index(f"z_{d}")].max() > 30
    assert np.allclose(np.diff(a[:, 0]), 0.1)                      # exact 10 Hz grid
    _, m3 = _run(tmp_path, 5)
    assert m3["trace_sha256"] != m1["trace_sha256"]


def test_comms_loss_takes_effect():
    """T-COORD-4: the configured loss rate is what the channel drops."""
    cfg = load_config("small").comms
    for p in (0.0, 0.3):
        cfg.p_loss = p
        ch = Channel(cfg, {("s0", "c"): rng_for(0, "comms", 0, 3)})
        for k in range(5000):
            ch.send(k * 0.2, "s0", "c", k, {"s0": (0, 0, 40), "c": (0, 0, 60)})
        rate = ch.stats["dropped_loss"] / ch.stats["sent"]
        assert abs(rate - p) < 0.02


def test_comms_blackout_and_range():
    cfg = load_config("small").comms
    cfg.blackouts = [[10.0, 20.0]]
    cfg.range_m = 100.0
    ch = Channel(cfg, {("s0", "c"): rng_for(0, "comms", 0, 3)})
    ch.send(15.0, "s0", "c", "x", {"s0": (0, 0, 40), "c": (0, 0, 60)})
    ch.send(25.0, "s0", "c", "y", {"s0": (0, 0, 40), "c": (500, 0, 60)})
    ch.send(30.0, "s0", "c", "z", {"s0": (0, 0, 40), "c": (0, 0, 60)})
    assert ch.stats["dropped_blackout"] == 1 and ch.stats["dropped_range"] == 1
    assert ch.deliver(31.0)["c"] == ["z"]


def test_scout_kill_lands(tmp_path):
    out, meta = _run(tmp_path, 2, extra=("--kill", "s1", "--kill-time", "60"))
    cols = (out / "trace.csv").read_text().split("\n", 1)[0].split(",")
    a = np.loadtxt(out / "trace.csv", delimiter=",", skiprows=1)
    after = a[a[:, 0] > 90]
    assert after[:, cols.index("alive_s1")].max() == 0
    assert after[:, cols.index("z_s1")].max() < 0.5                 # team decision 2: lands
    assert after[:, cols.index("truly_failed_s1")].min() == 1
    ev = [json.loads(l) for l in open(out / "events.jsonl")]
    assert any(e["type"] == "scout_fail" for e in ev) and any(e["type"] == "hb_timeout" and e["actor"] == "s1" for e in ev)
