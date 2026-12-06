"""Perception tests: T-PER-1 (no ground-truth access), T-PER-4 (tag schema), geotag sanity."""
import ast
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from swarm.geometry import Intrinsics, ground_to_pixel
from swarm.interfaces import Detection, Frame, NavEstimate, Tag
from swarm.perception.tagger import ScoutPerception

REPO = Path(__file__).resolve().parents[1]
SIG = dict(sigma_xy=2.12, sigma_z=0.5, sigma_rp=math.radians(1), sigma_yaw=math.radians(2), sigma_px=3.0)


def _imports(py: Path) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(py.read_text())):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_perception_cannot_import_simulator():
    """T-PER-1: no perception module imports the simulator (where ground truth lives)."""
    for py in (REPO / "swarm" / "perception").glob("*.py"):
        bad = {m for m in _imports(py) if m.startswith("swarm.sim") or m.startswith("swarm.coordination")}
        assert not bad, f"{py.name} imports {bad}"


def test_frame_carries_no_ground_truth():
    """T-PER-1: the only inputs perception gets are the image, the NAV ESTIMATE and bookkeeping ids."""
    names = {f.name for f in dataclasses.fields(Frame)}
    assert names == {"scout_id", "frame_id", "t", "image", "nav", "width", "height", "look_id"}
    assert {f.name for f in dataclasses.fields(NavEstimate)} == {"x", "y", "z", "roll", "pitch", "yaw"}


def test_detector_gets_only_the_image():
    src = (REPO / "swarm" / "perception" / "detector.py").read_text()
    tree = ast.parse(src)
    call = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__call__"][0]
    assert [a.arg for a in call.args.args] == ["self", "image_bgr"]


def _synthetic_pass(n_frames=8, victim=(30.0, 40.0)):
    K = Intrinsics().K
    p = ScoutPerception("s0", K, 1280, 960, SIG)
    tags = []
    rng = np.random.default_rng(1)
    for k in range(n_frames):
        pos = np.array([30.0, 10.0 + 6.0 * k, 40.0])
        uv, ok = ground_to_pixel(np.array([[*victim, 0.0]]), pos, 0.0, 0.0, np.pi / 2, K, 1280, 960)
        nav = NavEstimate(pos[0] + 1.0, pos[1] - 0.5, 40.0, 0.0, 0.0, np.pi / 2)  # constant GPS bias
        dets = []
        if ok[0]:
            u, v = uv[0] + rng.normal(0, 2, 2)
            dets.append(Detection(u - 20, v - 20, u + 20, v + 20, 0.8))
        fr = Frame("s0", k, float(k), None, nav, 1280, 960, "s0-L0")
        tg, _ = p.process(fr, dets)
        tags += tg
    tg, cov = p.flush(100.0)
    return tags + tg, cov


def test_tags_merge_one_per_look_and_schema():
    """T-PER-4: one tag per look, confidence in [0,1], finite estimate, PSD covariance."""
    tags, cov = _synthetic_pass()
    assert len(tags) == 1
    t = tags[0]
    assert isinstance(t, Tag) and 0.0 <= t.confidence <= 1.0
    assert all(math.isfinite(v) for v in (t.est_x, t.est_y, t.cov_xx, t.cov_yy, t.cov_xy))
    assert t.cov_xx > 0 and t.cov_yy > 0 and t.cov_xx * t.cov_yy >= t.cov_xy ** 2
    assert t.n_hits >= 4 and t.n_frames_in_view >= t.n_hits
    # error is the injected nav bias (1.0, -0.5) plus pixel noise, not more
    assert math.hypot(t.est_x - 31.0, t.est_y - 39.5) < 0.6
    assert cov and len(cov[0].footprint_polys) > 0
    json.dumps(t.to_dict())


def test_logged_tags_schema():
    """T-PER-4 on real logged runs, if any exist."""
    for f in list((REPO / "runs").glob("**/tags.jsonl"))[:20]:
        for line in open(f):
            t = json.loads(line)
            assert 0.0 <= t["confidence"] <= 1.0
            assert math.isfinite(t["est_x"]) and math.isfinite(t["est_y"])
            assert t["cov_xx"] * t["cov_yy"] >= t["cov_xy"] ** 2 - 1e-9
