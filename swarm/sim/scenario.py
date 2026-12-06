"""Parametric, deterministic scenario generator (T-SIM-2).

Inputs: ScenarioConfig (map size, obstacle density, victim count, NFZ count, seed).
Outputs: a Scenario with the coverage grid, reachable cells, NFZ polygons, launch base, and the
ground-truth victims/distractors. Ground truth lives here, on the simulator side only; perception never
receives this object (T-PER-1).

Determinism: every random draw comes from numpy Generators derived from (seed, purpose) with
SeedSequence, never from Python's hash() or set iteration order.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.prepared import prep

from swarm.config import MAP_SIZES_M, ScenarioConfig

FREE, OBST, NFZ = 0, 1, 2
_PURPOSES = {"map": 1, "victims": 2, "dyn": 3, "nav": 4, "cam": 5, "comms": 6, "faults": 7, "sensor": 8, "crop": 9}


def rng_for(seed: int, purpose: str, *extra: int) -> np.random.Generator:
    """Independent, reproducible RNG stream per (seed, purpose, extra...)."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), _PURPOSES[purpose], *[int(e) for e in extra]]))


@dataclass
class Target:
    """A victim (is_person=True) or a person-like distractor (debris, clothing)."""
    id: int
    x: float
    y: float
    yaw: float
    length_m: float
    crop_index: int
    is_person: bool

    def to_dict(self) -> dict:
        return dict(id=self.id, x=round(self.x, 4), y=round(self.y, 4), yaw=round(self.yaw, 5),
                    length_m=round(self.length_m, 4), crop_index=self.crop_index, is_person=self.is_person)


@dataclass
class Scenario:
    cfg: ScenarioConfig
    width_m: float
    height_m: float
    cell_m: float
    grid: np.ndarray                  # (rows, cols) int8: FREE / OBST / NFZ ; row 0 = south
    reach: np.ndarray                 # bool, cells that must be covered and may be flown over
    base_xy: tuple                    # launch pad (m)
    nfz_polys: list                   # shapely Polygons (m)
    obstacle_polys: list
    targets: list = field(default_factory=list)   # victims + distractors (GROUND TRUTH)
    valid_mask: np.ndarray | None = None          # per-cell: ortho has image data

    @property
    def victims(self) -> list[Target]:
        return [t for t in self.targets if t.is_person]

    @property
    def distractors(self) -> list[Target]:
        return [t for t in self.targets if not t.is_person]

    @property
    def n_reachable(self) -> int:
        return int(self.reach.sum())

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return int(np.clip(y // self.cell_m, 0, self.grid.shape[0] - 1)), int(np.clip(x // self.cell_m, 0, self.grid.shape[1] - 1))

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        r, c = np.mgrid[0:self.grid.shape[0], 0:self.grid.shape[1]]
        return (c + 0.5) * self.cell_m, (r + 0.5) * self.cell_m

    def nfz_signed_distance(self, x: float, y: float) -> float:
        """Euclidean distance to the nearest NFZ boundary, positive outside every NFZ, negative inside."""
        if not self.nfz_polys:
            return 1000.0
        p = Point(x, y)
        best = 1e9
        for poly in self.nfz_polys:
            d = poly.exterior.distance(p)
            d = -d if poly.contains(p) else d
            best = min(best, d)
        return float(best)

    def meta(self) -> dict:
        return dict(width_m=self.width_m, height_m=self.height_m, cell_m=self.cell_m,
                    grid_shape=list(self.grid.shape), n_reachable=self.n_reachable, base_xy=list(self.base_xy),
                    nfz_polys=[[list(map(float, p)) for p in poly.exterior.coords] for poly in self.nfz_polys],
                    obstacle_polys=[[list(map(float, p)) for p in poly.exterior.coords] for poly in self.obstacle_polys],
                    victims=[t.to_dict() for t in self.victims], distractors=[t.to_dict() for t in self.distractors])


def reachable_cells(grid: np.ndarray, base_cell: tuple[int, int]) -> np.ndarray:
    """Free cells 4-connected to the base cell. The ONE definition shared by the planner and the coverage
    scorer (docs/PLAN.md section 5)."""
    rows, cols = grid.shape
    reach = np.zeros_like(grid, dtype=bool)
    if grid[base_cell] != FREE:
        return reach
    q = deque([base_cell])
    reach[base_cell] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols and not reach[rr, cc] and grid[rr, cc] == FREE:
                reach[rr, cc] = True
                q.append((rr, cc))
    return reach


def _convex_poly(rng, cx, cy, rad) -> Polygon:
    k = int(rng.integers(5, 9))
    ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
    pts = [(cx + rad * np.cos(a) * rng.uniform(0.7, 1.0), cy + rad * np.sin(a) * rng.uniform(0.7, 1.0)) for a in ang]
    return Polygon(pts).convex_hull


def generate(cfg: ScenarioConfig, valid_fn=None, n_person_crops: int = 1, n_distractor_crops: int = 1) -> Scenario:
    """Build the scenario. valid_fn(x, y) -> bool says whether the orthophoto has image data at (x, y)."""
    W, H = MAP_SIZES_M[cfg.map_size]
    cm = cfg.cell_m
    rows, cols = int(round(H / cm)), int(round(W / cm))
    grid = np.zeros((rows, cols), np.int8)
    rng = rng_for(cfg.seed, "map")
    base_xy = (cm * 2.5, cm * 2.5)                 # south-west corner launch pad
    pad = box(0, 0, 50.0, 30.0)

    # no-fly zones: convex polygons away from the pad, with a 1-cell safety margin when rasterised
    nfz_polys: list[Polygon] = []
    tries = 0
    while len(nfz_polys) < cfg.n_nfz and tries < 500:
        tries += 1
        rad = rng.uniform(0.06, 0.11) * min(W, H)
        cx, cy = rng.uniform(0.2 * W, 0.8 * W), rng.uniform(0.2 * H, 0.8 * H)
        poly = _convex_poly(rng, cx, cy, rad)
        if poly.intersects(pad.buffer(30)) or any(poly.buffer(25).intersects(p) for p in nfz_polys):
            continue
        nfz_polys.append(poly)
    # obstacles: rectangles (tall structures / hazards) until the density target is met
    obstacle_polys: list[Polygon] = []
    target = cfg.obstacle_density * rows * cols
    n_obst = 0
    tries = 0
    while n_obst < target and tries < 5000:
        tries += 1
        h, w = rng.integers(2, max(3, min(rows, cols) // 12), size=2)
        r, c = int(rng.integers(0, rows - h)), int(rng.integers(0, cols - w))
        rect = box(c * cm, r * cm, (c + w) * cm, (r + h) * cm)
        if rect.intersects(pad.buffer(10)):
            continue
        sub = grid[r:r + h, c:c + w]
        n_obst += int((sub == FREE).sum())
        sub[sub == FREE] = OBST
        obstacle_polys.append(rect)
    # rasterise NFZs with a 1.25-cell (5 m) margin so flying over reachable cell centres keeps NFZ distance > 0
    xc, yc = (np.arange(cols) + 0.5) * cm, (np.arange(rows) + 0.5) * cm
    for poly in nfz_polys:
        pp = prep(poly.buffer(cm * 1.25))
        minx, miny, maxx, maxy = poly.bounds
        for r in range(max(0, int(miny // cm) - 2), min(rows, int(maxy // cm) + 3)):
            for c in range(max(0, int(minx // cm) - 2), min(cols, int(maxx // cm) + 3)):
                if pp.intersects(box(c * cm, r * cm, (c + 1) * cm, (r + 1) * cm)):
                    grid[r, c] = NFZ
    base_cell = (int(base_xy[1] // cm), int(base_xy[0] // cm))
    grid[base_cell] = FREE
    reach = reachable_cells(grid, base_cell)

    valid = np.ones_like(reach)
    if valid_fn is not None:
        XX, YY = np.meshgrid(xc, yc)
        valid = np.vectorize(valid_fn)(XX, YY).astype(bool)

    # victims and distractors on reachable, imaged cells, kept apart from each other
    vr = rng_for(cfg.seed, "victims")
    cand = np.argwhere(reach & valid)
    targets: list[Target] = []
    n_total = cfg.n_victims + cfg.n_distractors
    tries = 0
    while len(targets) < n_total and tries < 20000:
        tries += 1
        r, c = cand[int(vr.integers(len(cand)))]
        x = (c + vr.uniform(0.1, 0.9)) * cm
        y = (r + vr.uniform(0.1, 0.9)) * cm
        if any((x - t.x) ** 2 + (y - t.y) ** 2 < cfg.victim_min_sep_m ** 2 for t in targets):
            continue
        if valid_fn is not None and not valid_fn(x, y):
            continue
        is_person = len(targets) < cfg.n_victims
        n_crops = n_person_crops if is_person else n_distractor_crops
        lo, hi = cfg.appearance.person_length_m
        length = vr.uniform(lo, hi) if is_person else vr.uniform(1.0, 1.4)
        targets.append(Target(id=len(targets), x=float(x), y=float(y), yaw=float(vr.uniform(0, 2 * np.pi)),
                              length_m=float(length), crop_index=int(vr.integers(max(n_crops, 1))),
                              is_person=is_person))
    if len(targets) < n_total:
        raise RuntimeError(f"could only place {len(targets)} of {n_total} targets")
    return Scenario(cfg=cfg, width_m=W, height_m=H, cell_m=cm, grid=grid, reach=reach, base_xy=base_xy,
                    nfz_polys=nfz_polys, obstacle_polys=obstacle_polys, targets=targets, valid_mask=valid)
