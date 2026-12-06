"""Trace logging for STL monitoring (docs/research/05-formal.md section 5).

10 Hz rows on an exact 0.1 s grid. Separation and NFZ distance are the MINIMUM over each logging interval
(closest point of approach of linear motion between physics substeps), so 10 Hz sampling cannot hide a
near miss. Outputs per run:
  trace.csv      10 Hz signals (column order from swarm.interfaces.trace_columns)
  events.jsonl   event log
  meta.json      config, seed, scenario, git hash, timings, trace hash
  gt_frames.jsonl  ground-truth boxes per frame (side channel, never read by perception)
  tags.jsonl     every Tag emitted by a scout (before the comms channel)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from swarm.interfaces import trace_columns

NOT_AIRBORNE = 1000.0


def cpa_distance(p0a, p1a, p0b, p1b) -> float:
    """Min distance between two points moving linearly from p0 to p1 over the same interval."""
    d0 = np.asarray(p0a) - np.asarray(p0b)
    dd = (np.asarray(p1a) - np.asarray(p1b)) - d0
    den = float(dd @ dd)
    s = 0.0 if den < 1e-12 else float(np.clip(-(d0 @ dd) / den, 0.0, 1.0))
    return float(np.linalg.norm(d0 + s * dd))


class TraceLogger:
    def __init__(self, out_dir: Path | None):
        self.out = Path(out_dir) if out_dir else None
        self.cols = trace_columns()
        self.rows: list[list[float]] = []
        self.events: list[dict] = []
        self.gt_frames: list[dict] = []
        self.tags: list[dict] = []

    def event(self, ev):
        self.events.append(ev.to_dict())

    def row(self, values: dict):
        self.rows.append([float(values[c]) for c in self.cols])

    def array(self) -> np.ndarray:
        return np.array(self.rows, float)

    def trace_hash(self) -> str:
        a = np.round(self.array(), 6)
        h = hashlib.sha256(a.tobytes())
        h.update(json.dumps(self.events, sort_keys=True).encode())
        h.update(json.dumps(self.tags, sort_keys=True).encode())
        return h.hexdigest()

    def write(self, meta: dict):
        if self.out is None:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        a = self.array()
        np.savetxt(self.out / "trace.csv", a, delimiter=",", header=",".join(self.cols), comments="", fmt="%.6g")
        with open(self.out / "events.jsonl", "w") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")
        with open(self.out / "gt_frames.jsonl", "w") as f:
            for g in self.gt_frames:
                f.write(json.dumps(g) + "\n")
        with open(self.out / "tags.jsonl", "w") as f:
            for t in self.tags:
                f.write(json.dumps(t) + "\n")
        (self.out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
