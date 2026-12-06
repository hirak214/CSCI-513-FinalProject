"""Evaluate a YOLO person detector on an aerial dataset in YOLO label format.

Adapted from spikes/perception/code/eval_person.py (adds --device). Computes AP50 with pycocotools (iouThrs=[0.5]) and an
independent VOC all-point AP50 as a cross-check, plus precision/recall at a fixed confidence
threshold and at the best-F1 threshold. Saves annotated PNGs (GT green, predictions red).

Usage:
  python -I eval_person.py --weights W.pt --images DIR --labels DIR --out DIR \
      [--mode full|sahi] [--imgsz 640] [--slice 1024] [--overlap 0.2] [--classes 0] \
      [--limit N] [--vis 6] [--conf-report 0.25]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_gt(label_path: Path, w: int, h: int, keep_classes):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            if keep_classes is not None and c not in keep_classes:
                continue
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def iou_one_to_many(b, bs):
    if len(bs) == 0:
        return np.zeros(0)
    x1 = np.maximum(b[0], bs[:, 0]); y1 = np.maximum(b[1], bs[:, 1])
    x2 = np.minimum(b[2], bs[:, 2]); y2 = np.minimum(b[3], bs[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[2] - b[0]) * (b[3] - b[1]); a2 = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / (a + a2 - inter + 1e-12)


def voc_eval(preds, gts, iou_thr=0.5):
    """preds: list of (img_id, score, box); gts: dict img_id -> array. Returns AP, rec, prec, scores, tp."""
    npos = sum(len(g) for g in gts.values())
    preds = sorted(preds, key=lambda t: -t[1])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
    for i, (img, s, b) in enumerate(preds):
        g = gts[img]
        ious = iou_one_to_many(np.array(b), g)
        j = int(np.argmax(ious)) if len(ious) else -1
        if j >= 0 and ious[j] >= iou_thr and not used[img][j]:
            tp[i] = 1; used[img][j] = True
        else:
            fp[i] = 1
    ctp = np.cumsum(tp); cfp = np.cumsum(fp)
    rec = ctp / max(npos, 1); prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    scores = np.array([p[1] for p in preds])
    return ap, rec, prec, scores, npos


def pr_at(scores, rec, prec, thr):
    k = np.where(scores >= thr)[0]
    if len(k) == 0:
        return 0.0, 0.0
    i = k[-1]
    return float(prec[i]), float(rec[i])


def coco_ap50(preds, gts, sizes, maxdet):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    images, anns, aid = [], [], 1
    for img_id, (w, h) in sizes.items():
        images.append({"id": img_id, "width": w, "height": h, "file_name": str(img_id)})
        for b in gts[img_id]:
            anns.append({"id": aid, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "area": float((b[2] - b[0]) * (b[3] - b[1]))}); aid += 1
    gt = COCO(); gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dets = [{"image_id": i, "category_id": 1, "score": float(s), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
                for i, s, b in preds]
        if not dets:
            return 0.0
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.iouThrs = np.array([0.5]); E.params.maxDets = [1, 10, maxdet]
        E.evaluate(); E.accumulate()
    p = E.eval["precision"][0, :, 0, 0, -1]  # iou=0.5, all recall pts, cat, area=all, maxdet
    p = p[p > -1]
    return float(p.mean()) if len(p) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="full", choices=["full", "sahi"])
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--slice", type=int, default=1024)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--classes", default=None, help="comma list of model class ids to keep as person")
    ap.add_argument("--gt-classes", default=None, help="comma list of GT class ids to keep")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--vis", type=int, default=6)
    ap.add_argument("--conf", type=float, default=0.01); ap.add_argument("--conf-report", type=float, default=0.25)
    ap.add_argument("--maxdet", type=int, default=1000); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    out = Path(a.out); (out / "vis").mkdir(parents=True, exist_ok=True)
    keep = None if a.classes is None else [int(c) for c in a.classes.split(",")]
    gkeep = None if a.gt_classes is None else [int(c) for c in a.gt_classes.split(",")]
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if a.limit:
        imgs = imgs[: a.limit]

    if a.mode == "sahi":
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        dm = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=a.weights,
                                                confidence_threshold=a.conf, device=a.device, image_size=a.imgsz)
    else:
        model = YOLO(a.weights)

    preds, gts, sizes, times = [], {}, {}, []
    for i, p in enumerate(imgs):
        im = Image.open(p).convert("RGB"); w, h = im.size
        sizes[i] = (w, h)
        gts[i] = load_gt(Path(a.labels) / (p.stem + ".txt"), w, h, gkeep)
        t0 = time.perf_counter()
        boxes = []
        if a.mode == "sahi":
            r = get_sliced_prediction(im, dm, slice_height=a.slice, slice_width=a.slice,
                                      overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                                      postprocess_type="NMS", postprocess_match_threshold=0.5, verbose=0)
            for o in r.object_prediction_list:
                if keep is None or o.category.id in keep:
                    boxes.append((float(o.score.value), list(o.bbox.to_xyxy())))
        else:
            r = model.predict(im, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False, max_det=a.maxdet)[0]
            for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                if keep is None or int(c) in keep:
                    boxes.append((float(s), b))
        times.append(time.perf_counter() - t0)
        for s, b in boxes:
            preds.append((i, s, b))
        if i < a.vis:
            scale = 1600 / max(w, h) if max(w, h) > 1600 else 1.0
            v = im.resize((int(w * scale), int(h * scale))) if scale != 1.0 else im.copy()
            d = ImageDraw.Draw(v)
            for g in gts[i]:
                d.rectangle([c * scale for c in g], outline=(0, 255, 0), width=3)
            for s, b in boxes:
                if s >= a.conf_report:
                    bb = [c * scale for c in b]
                    d.rectangle([bb[0] - 3, bb[1] - 3, bb[2] + 3, bb[3] + 3], outline=(255, 0, 0), width=2)
                    d.text((bb[0], max(0, bb[1] - 12)), f"{s:.2f}", fill=(255, 0, 0))
            d.text((10, 10), f"GT green ({len(gts[i])}), pred red conf>={a.conf_report} | {Path(a.weights).name} {a.mode}",
                   fill=(255, 255, 0))
            v.save(out / "vis" / f"{p.stem}.png")
        print(f"[{i+1}/{len(imgs)}] {p.name} gt={len(gts[i])} dets={len(boxes)} t={times[-1]:.2f}s", flush=True)

    ap50, rec, prec, scores, npos = voc_eval(preds, gts)
    c_ap = coco_ap50(preds, gts, sizes, a.maxdet)
    p_r, r_r = pr_at(scores, rec, prec, a.conf_report)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    bi = int(np.argmax(f1)) if len(f1) else 0
    res = {
        "weights": a.weights, "mode": a.mode, "imgsz": a.imgsz, "slice": a.slice if a.mode == "sahi" else None,
        "overlap": a.overlap if a.mode == "sahi" else None, "images": len(imgs), "gt_boxes": int(npos),
        "detections": len(preds), "ap50_voc_allpoint": round(ap50, 4), "ap50_pycocotools": round(c_ap, 4),
        f"precision@{a.conf_report}": round(p_r, 4), f"recall@{a.conf_report}": round(r_r, 4),
        "best_f1": round(float(f1[bi]) if len(f1) else 0, 4),
        "best_f1_conf": round(float(scores[bi]) if len(scores) else 0, 4),
        "best_f1_precision": round(float(prec[bi]) if len(prec) else 0, 4),
        "best_f1_recall": round(float(rec[bi]) if len(rec) else 0, 4),
        "max_recall": round(float(rec[-1]) if len(rec) else 0, 4),
        "sec_per_image_mean": round(float(np.mean(times)), 3), "sec_per_image_median": round(float(np.median(times)), 3),
        "threads": a.threads, "device": a.device, "images_dir": a.images,
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
