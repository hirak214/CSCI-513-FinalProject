"""Ground imagery (LINZ orthophotos) and RGBA crop pools used by the compositor.

Ground: LINZ "Hawke's Bay - Cyclone Gabrielle 0.1m Aerial Photos (2023)", CC BY 4.0. Tiles are placed with
their GeoTIFF tie points (NZTM2000 metres) into one mosaic, then cut to the map size. The decoded mosaic is
cached as .npy (memory-mapped) so a mission loads in well under a second.

Crops: data/crops/<pool>/{person,distractor}_*.png (RGBA), produced by training/extract_crops.py from
HERIDAL photos that are neither detector-training, detector-validation nor test images.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from swarm.config import MAP_SIZES_M, REPO, ScenarioConfig

CACHE = REPO / "data" / "cache"


def _tile_georef(path: Path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        tie = pg.tags["ModelTiepointTag"].value          # (I, J, K, X, Y, Z)
        scale = pg.tags["ModelPixelScaleTag"].value      # (sx, sy, sz)
        h, w = pg.shape[:2]
    return float(tie[3]), float(tie[4]), float(scale[0]), int(w), int(h)


def _read_tile(path: Path) -> np.ndarray:
    import tifffile
    a = tifffile.imread(path, key=0)
    if a.shape[-1] == 4:
        rgb, alpha = a[..., :3], a[..., 3]
        rgb = rgb.copy()
        rgb[alpha == 0] = 0
    else:
        rgb = a[..., :3]
    return np.ascontiguousarray(rgb[..., ::-1])            # BGR for OpenCV


def build_mosaic(tiles: list[str]) -> tuple[np.ndarray, float]:
    """Place tiles by tie point (top-left X, Y) into one BGR mosaic (row 0 = north)."""
    refs = [(_tile_georef(REPO / t), REPO / t) for t in tiles]
    gsd = refs[0][0][2]
    x0 = min(r[0][0] for r in refs)
    y_top = max(r[0][1] for r in refs)
    x1 = max(r[0][0] + r[0][3] * gsd for r in refs)
    y_bot = min(r[0][1] - r[0][4] * gsd for r in refs)
    W, H = int(round((x1 - x0) / gsd)), int(round((y_top - y_bot) / gsd))
    mosaic = np.zeros((H, W, 3), np.uint8)
    for (tx, ty, _, w, h), p in refs:
        c, r = int(round((tx - x0) / gsd)), int(round((y_top - ty) / gsd))
        mosaic[r:r + h, c:c + w] = _read_tile(p)
    return mosaic, gsd


@dataclass
class Ortho:
    img: np.ndarray       # BGR uint8 mosaic (may extend beyond the map), row 0 = north edge of the mosaic
    gsd: float            # m/px
    width_m: float        # map size
    height_m: float
    c0: int = 0           # mosaic pixel column of the map's west edge
    r0: int = 0           # mosaic pixel row of the map's north edge

    @property
    def A(self) -> np.ndarray:
        """World (x east, y north, 1) -> mosaic pixel (col, row, 1)."""
        g = self.gsd
        return np.array([[1 / g, 0, self.c0], [0, -1 / g, self.r0 + self.height_m / g], [0, 0, 1]])

    def valid(self, x: float, y: float) -> bool:
        c, r = self.c0 + int(x / self.gsd), self.r0 + int((self.height_m - y) / self.gsd)
        if not (0 <= r < self.img.shape[0] and 0 <= c < self.img.shape[1]):
            return False
        return bool(np.asarray(self.img[r, c]).any())

    def map_view(self, step: int = 1) -> np.ndarray:
        h, w = int(round(self.height_m / self.gsd)), int(round(self.width_m / self.gsd))
        return np.asarray(self.img[self.r0:self.r0 + h:step, self.c0:self.c0 + w:step])


def load_ortho(cfg: ScenarioConfig) -> Ortho:
    """The map is a window of the 2 x 2 tile mosaic (see below). Outside the mosaic the camera sees mirrored
    imagery (only possible at the edges of the large map)."""
    W, H = MAP_SIZES_M[cfg.map_size]
    CACHE.mkdir(parents=True, exist_ok=True)
    key = "_".join(Path(t).stem for t in cfg.ortho_tiles)
    cache = CACHE / f"mosaic_{key}.npy"
    if not cache.exists():
        mosaic, _ = build_mosaic(cfg.ortho_tiles)
        np.save(cache, mosaic)
        del mosaic
    mosaic = np.load(cache, mmap_mode="r")
    gsd = cfg.ortho_gsd_m
    w_px, h_px = int(round(W / gsd)), int(round(H / gsd))
    if w_px > mosaic.shape[1] or h_px > mosaic.shape[0]:
        raise ValueError(f"map {cfg.map_size} ({W}x{H} m) is larger than the mosaic of {cfg.ortho_tiles}")
    # medium = a tile-sized window centred in the 2 x 2 mosaic, small = one quadrant of it (by seed), large =
    # the whole mosaic; small and medium maps therefore have real imagery on every side
    mh, mw = int(round(MAP_SIZES_M["medium"][1] / gsd)), int(round(MAP_SIZES_M["medium"][0] / gsd))
    mc0, mr0 = max(0, (mosaic.shape[1] - mw) // 2), max(0, (mosaic.shape[0] - mh) // 2)
    if cfg.map_size == "small":
        q = cfg.seed % 4
        c0 = mc0 + (0 if q % 2 == 0 else w_px)
        r0 = mr0 + (h_px if q < 2 else 0)
    elif cfg.map_size == "medium":
        c0, r0 = mc0, mr0
    else:
        c0, r0 = 0, 0
    return Ortho(img=mosaic, gsd=gsd, width_m=W, height_m=H, c0=int(c0), r0=int(r0))


@dataclass
class CropPool:
    persons: list          # RGBA uint8 arrays; person head is at the top of the crop
    distractors: list
    gsd_m: list            # native ground resolution of each person crop (m/px), for scale
    dgsd_m: list
    name: str


def load_crops(pool: str) -> CropPool:
    d = REPO / "data" / "crops" / pool
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    persons, pg, distractors, dg = [], [], [], []
    for f in sorted(d.glob("person_*.png")):
        persons.append(cv2.imread(str(f), cv2.IMREAD_UNCHANGED))
        pg.append(meta.get(f.name, {}).get("gsd_m", 0.025))
    for f in sorted(d.glob("distractor_*.png")):
        distractors.append(cv2.imread(str(f), cv2.IMREAD_UNCHANGED))
        dg.append(meta.get(f.name, {}).get("gsd_m", 0.025))
    if not persons:
        raise FileNotFoundError(f"no person crops in {d}; run training/extract_crops.py first")
    return CropPool(persons=persons, distractors=distractors, gsd_m=pg, dgsd_m=dg, name=pool)
