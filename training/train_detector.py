"""Fine-tune YOLO11 on HERIDAL train tiles (CUDA). Recipe follows docs/research/02-perception-data.md s6
(Sightline-style augmentation: full rotation, vertical and horizontal flips), single class.

  python training/train_detector.py --model yolo11s.pt --epochs 1 --fraction 0.1 --name timing   # timing run
  python training/train_detector.py --model yolo11s.pt --epochs 40 --name heridal_y11s_t1024
"""
import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data", default=str(REPO / "data" / "heridal_tiles1024" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default="heridal_y11s_t1024")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", action="store_true", help="continue runs/detect/<name>/weights/last.pt after a crash")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra Ultralytics train argument, e.g. --set optimizer=AdamW --set lr0=0.0005 --set cos_lr=True")
    a = ap.parse_args()
    import yaml
    extra = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    import time
    t0 = time.time()
    from ultralytics import YOLO
    last = REPO / "runs" / "detect" / a.name / "weights" / "last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.model).train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch, device=0,
                workers=a.workers, single_cls=True, seed=a.seed, deterministic=False, degrees=180, flipud=0.5,
                fliplr=0.5, fraction=a.fraction, project=str(REPO / "runs" / "detect"), name=a.name,
                exist_ok=True, plots=True, amp=True, cache=False, **extra)
    best = REPO / "runs" / "detect" / a.name / "weights" / "best.pt"
    if best.exists() and a.epochs > 1:
        dst = REPO / "data" / "models"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst / f"{a.name}_best.pt")
        print("copied", best, "->", dst / f"{a.name}_best.pt")
        import csv
        import json
        import torch
        rows = list(csv.DictReader(open(REPO / "runs" / "detect" / a.name / "results.csv")))
        rows = [{k.strip(): v for k, v in r.items()} for r in rows]
        b = max(rows, key=lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]))
        (dst / f"{a.name}_summary.json").write_text(json.dumps(dict(
            name=a.name, base_model=a.model, extra_args=a.set, imgsz=a.imgsz, epochs_requested=a.epochs, epochs_run=len(rows),
            best_epoch=int(float(b["epoch"])), val_tile_mAP50=float(b["metrics/mAP50(B)"]),
            val_tile_mAP50_95=float(b["metrics/mAP50-95(B)"]), wall_h=round((time.time() - t0) / 3600, 2),
            gpu=torch.cuda.get_device_name(0)), indent=2))


if __name__ == "__main__":
    main()
