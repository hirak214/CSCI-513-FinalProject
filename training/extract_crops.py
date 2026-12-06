"""Cut RGBA person crops and person-sized distractor crops for the simulator's compositor.

Source: HERIDAL photos in the 'crops_tuning' / 'crops_heldout' splits made by heridal_prep.py. These photos
are never used to train, validate or test the detector, so composited victims are new to the detector.

Person crops: bounding box + 20% padding, alpha from OpenCV GrabCut initialised with the box, intersected
with a soft ellipse and feathered (avoids the hard halos seen in the VisDrone spike).
Distractor crops: patches of the same photos, the same size distribution as the person boxes, at least
one box-size away from any person, found as compact blobs that differ from their smoothed surroundings in Lab colour (rocks, debris,
bags, clothing, vegetation), boxed tightly like a person box and cut out with the same alpha procedure. They make "a pasted object" a non-person cue,
which the shortcut test relies on.

Ground resolution of the source photos: HERIDAL was flown at 40-65 m (docs/research/02-perception-data.md);
the per-photo GSD is not published. We assume 0.022 m/px [UNCERTAIN, estimate], so a median HERIDAL person
(66 px long side) is ~1.45 m. The value is written into meta.json and used by the compositor for scale.

  python training/extract_crops.py --split-dir data/heridal_yolo/crops_tuning --out data/crops/tuning
  python training/extract_crops.py --split-dir data/heridal_yolo/crops_heldout --out data/crops/heldout
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERIDAL_GSD_M = 0.022


def alpha_mask(crop: np.ndarray, rect: tuple) -> np.ndarray | None:
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, mask, rect, bg, fg, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    a = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    ell = np.zeros_like(a)
    x, y, rw, rh = rect
    cv2.ellipse(ell, (x + rw // 2, y + rh // 2), (int(rw * 0.62), int(rh * 0.62)), 0, 0, 360, 255, -1)
    a = cv2.bitwise_and(a, ell)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(a)
    if n <= 1:
        return None
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    a = np.where(lab == keep, 255, 0).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    a = cv2.GaussianBlur(a, (0, 0), 1.0)
    frac = (a > 127).mean()
    if frac < 0.12 or frac > 0.85:
        return None
    return a


def salient_blobs(im: np.ndarray, sizes: list, persons: list, thr: float = 16.0) -> list:
    """Compact blobs that stand out from their surroundings, of person-like size, away from people.
    Returns [(contrast, (x, y, w, h)), ...] in full-resolution pixels, most salient first."""
    small = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab - cv2.GaussianBlur(lab, (0, 0), 12), axis=2)
    m = (diff > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    longs = np.array([max(w, h) for w, h in sizes], float)
    lo, hi = np.percentile(longs, 10), np.percentile(longs, 90)
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in st[k])
        X, Y, Wd, Ht = 2 * x, 2 * y, 2 * w, 2 * h
        if not (lo <= max(Wd, Ht) <= hi) or min(Wd, Ht) < 8 or area / max(w * h, 1) < 0.3:
            continue
        if any(abs((X + Wd / 2) - (bx + bw / 2)) < Wd + bw and abs((Y + Ht / 2) - (by + bh / 2)) < Ht + bh
               for bx, by, bw, bh in persons):
            continue
        out.append((float(diff[lab_ == k].mean()), (X, Y, Wd, Ht)))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-persons", type=int, default=400)
    ap.add_argument("--distractors-per-image", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    sd, out = Path(a.split_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    meta, n_p, n_d, sizes = {}, 0, 0, []
    imgs = sorted(p for p in (sd / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for img_path in imgs:
        im = cv2.imread(str(img_path))
        H, W = im.shape[:2]
        boxes = []
        for l in (sd / "labels" / f"{img_path.stem}.txt").read_text().split("\n"):
            p = l.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append((int((cx - bw / 2) * W), int((cy - bh / 2) * H), int(bw * W), int(bh * H)))
        for (x, y, bw, bh) in boxes:
            if n_p >= a.max_persons or bw < 12 or bh < 12:
                continue
            px, py = int(0.2 * bw) + 2, int(0.2 * bh) + 2
            x0, y0, x1, y1 = max(0, x - px), max(0, y - py), min(W, x + bw + px), min(H, y + bh + py)
            crop = im[y0:y1, x0:x1].copy()
            al = alpha_mask(crop, (x - x0, y - y0, bw, bh))
            if al is None:
                continue
            name = f"person_{n_p:04d}.png"
            cv2.imwrite(str(out / name), np.dstack([crop, al]))
            meta[name] = {"source": img_path.name, "box": [x, y, bw, bh], "gsd_m": HERIDAL_GSD_M, "kind": "person"}
            sizes.append((bw, bh))
            n_p += 1
        # distractors: real compact objects (rocks, bags, clothing, debris, shrubs) far from any person. Blobs
        # that differ from their smoothed surroundings in Lab colour are found at half resolution; those of
        # person-like size and fill get a tight box, exactly like a person box, and the same GrabCut alpha.
        if not sizes:
            continue
        for score, (x, y, bw, bh) in salient_blobs(im, sizes, boxes)[: 4 * a.distractors_per_image]:
            if sum(1 for v in meta.values() if v.get("source") == img_path.name and v.get("kind") == "distractor")                     >= a.distractors_per_image:
                break
            px, py = int(0.2 * bw) + 2, int(0.2 * bh) + 2
            x0, y0, x1, y1 = max(0, x - px), max(0, y - py), min(W, x + bw + px), min(H, y + bh + py)
            crop = im[y0:y1, x0:x1].copy()
            al = alpha_mask(crop, (x - x0, y - y0, bw, bh))
            if al is None:
                continue
            name = f"distractor_{n_d:04d}.png"
            cv2.imwrite(str(out / name), np.dstack([crop, al]))
            meta[name] = {"source": img_path.name, "box": [x, y, bw, bh], "gsd_m": HERIDAL_GSD_M,
                          "contrast": round(score, 1), "kind": "distractor"}
            n_d += 1
    meta["_summary"] = {"persons": n_p, "distractors": n_d, "source_split": str(sd),
                        "gsd_assumption_m": HERIDAL_GSD_M}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{out}: {n_p} person crops, {n_d} distractor crops")


if __name__ == "__main__":
    main()
