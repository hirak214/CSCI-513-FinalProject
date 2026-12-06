"""Person detector wrapper (T-PER-1, T-PER-2).

Our own YOLO11 model, fine-tuned on HERIDAL train tiles (training/train_detector.py). A full 1280 x 960
sim frame is run at imgsz = frame width without slicing; 4000 x 3000 HERIDAL photos use SAHI slicing
(training/eval_person.py). People are ~40 px long in sim frames (3.8 cm/px) vs ~66 px in HERIDAL.

The detector receives an image and nothing else. It cannot see ground truth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from swarm.config import REPO
from swarm.interfaces import Detection

DEFAULT_WEIGHTS = REPO / "data" / "models" / "heridal_y11s_t1024_best.pt"
HERIDAL_THRESHOLD_FILE = REPO / "data" / "models" / "threshold.json"      # best F1 on HERIDAL val (T-PER-2)
SCOUT_THRESHOLD_FILE = REPO / "data" / "models" / "scout_threshold.json"  # per-frame threshold on scouts


def scout_threshold() -> float:
    """Per-frame detection threshold used on the scouts. Detector scores on simulator frames run lower than on
    HERIDAL photos, and a scout fuses several frames into one calibrated tag, so this threshold is chosen at
    the mission level on tuning seeds (swarm/evaluation/threshold_sweep.py). Falls back to the HERIDAL one."""
    import json
    committed = REPO / "configs" / "perception"
    for f in (SCOUT_THRESHOLD_FILE, committed / "scout_threshold.json", HERIDAL_THRESHOLD_FILE,
              committed / "threshold.json"):
        if f.exists():
            return float(json.loads(f.read_text())["conf"])
    return 0.25


class YoloDetector:
    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, conf: float = 0.25, imgsz: int = 1280,
                 device: str | None = None):
        from ultralytics import YOLO
        import torch
        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"

    def __call__(self, image_bgr: np.ndarray) -> list[Detection]:
        r = self.model.predict(image_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, half=self.half,
                               verbose=False, max_det=300)[0]
        out = []
        for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            out.append(Detection(float(x1), float(y1), float(x2), float(y2), float(s)))
        return out
