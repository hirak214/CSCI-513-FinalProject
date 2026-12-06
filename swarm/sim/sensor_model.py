"""Detector sensor model for --no-frames mode (team decision 6).

Instead of rendering a frame and running the detector, sample detections from per-frame statistics that
were MEASURED by running the real detector on rendered frames of tuning seeds
(swarm/perception/fit_sensor_model.py -> data/sensor_model.json). This module sits on the simulator side:
it reads ground truth to decide what is in view, exactly as the renderer does. Perception still only
receives pixel-space detections and the noisy navigation estimate.

If no fitted file exists, documented PLACEHOLDER values from docs/research/03-geotagging.md section 7 are
used and the run metadata says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from swarm.config import REPO
from swarm.geometry import ground_to_pixel
from swarm.interfaces import Detection

PLACEHOLDER = dict(source="placeholder (docs/research/03-geotagging.md s7)", p_det_person=0.87,
                   person_score_beta=[6.0, 2.0], p_det_distractor=0.35, distractor_score_beta=[3.0, 3.0],
                   clutter_per_frame=0.05, clutter_score_beta=[2.0, 5.0], center_px_sigma=3.0,
                   box_scale=1.0, conf_threshold=0.25)


def load_sensor_model(path=None) -> dict:
    cands = [Path(path)] if path is not None else [REPO / "data" / "sensor_model.json",
                                                    REPO / "configs" / "perception" / "sensor_model.json"]
    for p in cands:          # local fit first, then the committed copy of the team's fit
        if p.exists():
            return json.loads(p.read_text())
    return dict(PLACEHOLDER)


class SensorModel:
    def __init__(self, params: dict, K, width: int, height: int):
        self.p = params
        self.K, self.w, self.h = K, width, height

    def detect(self, targets, pos, roll, pitch, yaw, gsd: float, rng: np.random.Generator):
        """Returns (detections, gt) where gt lists in-view targets with approximate boxes (side channel)."""
        p = self.p
        out, gt = [], []
        if targets:
            P = np.array([[t.x, t.y, 0.0] for t in targets])
            uv, ok = ground_to_pixel(P, pos, roll, pitch, yaw, self.K, self.w, self.h)
            for t, (u, v), inview in zip(targets, uv, ok):
                if not inview:
                    continue
                half = 0.5 * t.length_m / gsd * p.get("box_scale", 1.0)
                gt.append(dict(id=t.id, is_person=t.is_person, bbox=[float(u - half), float(v - half),
                                                                     float(u + half), float(v + half)],
                               center_px=[float(u), float(v)]))
                pd = p["p_det_person"] if t.is_person else p["p_det_distractor"]
                if rng.random() >= pd:
                    continue
                a, b = p["person_score_beta"] if t.is_person else p["distractor_score_beta"]
                s = float(rng.beta(a, b))
                if s < p["conf_threshold"]:
                    continue
                u += rng.normal(0, p["center_px_sigma"])
                v += rng.normal(0, p["center_px_sigma"])
                out.append(Detection(u - half, v - half, u + half, v + half, s))
        for _ in range(int(rng.poisson(p["clutter_per_frame"]))):
            u, v = rng.uniform(0, self.w), rng.uniform(0, self.h)
            a, b = p["clutter_score_beta"]
            s = float(rng.beta(a, b))
            if s >= p["conf_threshold"]:
                half = 0.5 * 1.2 / gsd
                out.append(Detection(u - half, v - half, u + half, v + half, s))
        return out, gt
