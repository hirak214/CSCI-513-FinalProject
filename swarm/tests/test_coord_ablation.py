"""Coordination ablation switches (swarm/experiments/ablation.py): defaults unchanged, B0 never reassigns, the
fault schedule does not depend on the controller variant. Tuning seed 0, small map, sensor model, no frames."""
import json

import pytest

from swarm.coordination.params import CoordParams
from swarm.experiments import ablation
from swarm.experiments import config as xcfg


def test_defaults_are_the_evaluated_controller():
    p = CoordParams()
    assert p.replan_on_failure is True and p.rebalance is True
    assert ablation.VARIANTS["dynamic"] == {}


def _events(run_dir):
    with open(run_dir / "events.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    cfg = xcfg.load(str(xcfg.DEFAULT_CONFIG))
    t_max = xcfg.load_t_max(cfg, None)
    spec = xcfg.RunSpec("small", "high", 0, "tuning")
    scen = xcfg.scenario_for(cfg, spec, t_max, frames=False)
    out = {}
    for v in ("dynamic", "b0"):
        d = tmp_path_factory.mktemp(v)
        ablation._run(v, scen, d)
        out[v] = d
    return out, 1.5 * t_max["small"]


def test_b0_never_reassigns_and_dynamic_does(runs):
    dirs, _ = runs
    dyn = [e for e in _events(dirs["dynamic"]) if e["type"] == "reassigned"]
    b0 = [e for e in _events(dirs["b0"]) if e["type"] == "reassigned"]
    assert any(e["details"]["reason"] == "failure" for e in dyn)
    assert b0 == []


def test_same_fault_schedule_and_horizon(runs):
    dirs, horizon = runs
    kills = {v: [(e["actor"], e["t"]) for e in _events(d) if e["type"] == "scout_fail"] for v, d in dirs.items()}
    assert kills["dynamic"] and kills["dynamic"] == kills["b0"]
    for d in dirs.values():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["summary"]["stop_reason"] == "t_end"
        assert abs(float(meta["summary"]["sim_seconds"]) - horizon) < 0.2
        assert json.loads((d / "ablation.json").read_text(encoding="utf-8"))["horizon_s"] == round(horizon, 1)
