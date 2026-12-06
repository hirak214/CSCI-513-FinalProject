"""Prepare HERIDAL (Zenodo record 5662351, VOC copy) for detector training and for the simulator's crop pool.

Adapted from spikes/perception/code/heridal_prep.py. Image-level split of the official train/val photos
(the 101 official test photos are untouched and only used once, for T-PER-2):

  train  ~75%  detector training tiles
  val    ~10%  detector validation; the confidence threshold is chosen here
  crops  ~15%  NEVER seen by the detector; person/distractor crops for the simulator,
               split again into a 'tuning' pool and a 'heldout' pool (TARGETS rule 3)

Photos whose annotation file has no person are dropped from train/val/crops (the Zenodo copy has ~560
empty annotation stubs, some showing unlabelled people; docs/research/02-perception-data.md risk 2).

  python training/heridal_prep.py convert --voc <VOC_ROOT> --out data/heridal_yolo --seed 7
  python training/heridal_prep.py tile --split-dir data/heridal_yolo/train --out data/heridal_tiles1024/train --tile 1024
"""
import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw


def read_ids(root: Path, name: str) -> list[str]:
    f = root / "ImageSets" / "Main" / f"{name}.txt"
    return [l.strip() for l in f.read_text().split() if l.strip()] if f.exists() else []


def find_image(root: Path, i: str) -> Path:
    for ext in (".jpg", ".JPG", ".jpeg", ".png"):
        p = root / "JPEGImages" / f"{i}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(i)


def convert(a):
    root, out = Path(a.voc), Path(a.out)
    trainval, test = read_ids(root, "trainval"), read_ids(root, "test")
    if not trainval:
        trainval = read_ids(root, "train") + read_ids(root, "val")
    print(f"VOC lists: trainval {len(trainval)}, test {len(test)}")
    rng = random.Random(a.seed)
    tv = sorted(set(trainval))
    rng.shuffle(tv)
    n_val, n_crop = int(len(tv) * a.val_frac), int(len(tv) * a.crop_frac)
    crop_ids = tv[n_val:n_val + n_crop]
    splits = {"val": tv[:n_val], "crops_tuning": crop_ids[: len(crop_ids) // 2],
              "crops_heldout": crop_ids[len(crop_ids) // 2:], "train": tv[n_val + n_crop:], "test": test}
    manifest = {}
    for name, lst in splits.items():
        (out / name / "images").mkdir(parents=True, exist_ok=True)
        (out / name / "labels").mkdir(parents=True, exist_ok=True)
        kept = boxes = empty = 0
        kept_ids = []
        for i in lst:
            x = ET.parse(root / "Annotations" / f"{i}.xml").getroot()
            img = find_image(root, i)
            W, H = Image.open(img).size  # trust the pixels, not the XML <size>
            rows = []
            for o in x.iter("object"):
                b = o.find("bndbox")
                x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
                x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
                y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                rows.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            if not rows and name != "test":
                empty += 1
                continue
            dst = out / name / "images" / img.name
            if not dst.exists():
                try:
                    dst.hardlink_to(img)
                except OSError:
                    import shutil
                    shutil.copy2(img, dst)
            (out / name / "labels" / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            kept += 1
            boxes += len(rows)
            kept_ids.append(i)
        manifest[name] = kept_ids
        print(f"{name}: {kept} images, {boxes} boxes, {empty} dropped (no person annotated)")
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=1))


def tile(a):
    sd, out = Path(a.split_dir), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    T = a.tile
    step = int(T * (1 - a.overlap))
    npos = nneg = 0
    for img in sorted(p for p in (sd / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        im = Image.open(img).convert("RGB")
        W, H = im.size
        boxes = []
        lf = sd / "labels" / f"{img.stem}.txt"
        for l in (lf.read_text().split("\n") if lf.exists() else []):
            p = l.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append(((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        xs = list(range(0, max(W - T, 0) + 1, step))
        ys = list(range(0, max(H - T, 0) + 1, step))
        if xs[-1] + T < W:
            xs.append(W - T)
        if ys[-1] + T < H:
            ys.append(H - T)
        for ty in ys:
            for tx in xs:
                rows, partial = [], []
                for (x1, y1, x2, y2) in boxes:
                    ix1, iy1, ix2, iy2 = max(x1, tx), max(y1, ty), min(x2, tx + T), min(y2, ty + T)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    frac = (ix2 - ix1) * (iy2 - iy1) / ((x2 - x1) * (y2 - y1))
                    if frac >= 0.5 and (ix2 - ix1) >= 8 and (iy2 - iy1) >= 8:
                        rows.append(f"0 {((ix1 + ix2) / 2 - tx) / T:.6f} {((iy1 + iy2) / 2 - ty) / T:.6f} "
                                    f"{(ix2 - ix1) / T:.6f} {(iy2 - iy1) / T:.6f}")
                    else:
                        partial.append((ix1 - tx, iy1 - ty, ix2 - tx, iy2 - ty))
                if not rows and rng.random() > a.neg_frac:
                    continue
                crop = im.crop((tx, ty, tx + T, ty + T))
                if partial:  # grey out people cut by the tile edge so they are not learned as background
                    d = ImageDraw.Draw(crop)
                    for r in partial:
                        d.rectangle(r, fill=(114, 114, 114))
                name = f"{img.stem}_{tx}_{ty}"
                crop.save(out / "images" / f"{name}.jpg", quality=95)
                (out / "labels" / f"{name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                npos += bool(rows)
                nneg += not rows
    print(f"tiles: {npos} with people, {nneg} empty")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--voc", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--val-frac", type=float, default=0.10)
    c.add_argument("--crop-frac", type=float, default=0.15)
    c.add_argument("--seed", type=int, default=7)
    t = sub.add_parser("tile")
    t.add_argument("--split-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--tile", type=int, default=1024)
    t.add_argument("--overlap", type=float, default=0.2)
    t.add_argument("--neg-frac", type=float, default=0.25)
    t.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    convert(a) if a.cmd == "convert" else tile(a)
