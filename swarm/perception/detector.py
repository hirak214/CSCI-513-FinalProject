"""Person detector wrapper (T-PER-1, T-PER-2).

Our own YOLO11 model, fine-tuned on HERIDAL train tiles (training/train_detector.py). The sim camera has
the same ground resolution as the training tiles (people ~45 px), so a full 1280 x 960 frame is run at
imgsz 1280 without slicing; for 4000 x 3000 HERIDAL photos use SAHI slicing (training/eval_person.py).

The detector receives an image and nothing else. It cannot see ground truth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from swarm.config import REPO
from swarm.interfaces import Detection

DEFAULT_WEIGHTS = REPO / "data" / "models" / "heridal_y11s_t1024_best.pt"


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
