"""BASELINE controllers: static sectors + lawnmower, no task allocation, no reassignment.

Written by the simulation owner so the simulator runs end to end and so experiments have the
"static allocation / lawnmower without allocation" baseline from the report outline (section 7). The real
coordinator (tag fusion, allocation, confirmation tasks, failure replanning, CBF) is owned by Hirak and
Abhinav and plugs into the same controller interface (see swarm/sim/engine.py).

Baseline behaviour
- Planner: reachable cells split into 3 vertical strips of equal reachable-cell count; boustrophedon lanes
  inside each strip at 80% of the camera's across-track footprint; every leg is a 4-connected BFS path over
  reachable cells, so the scouts never enter NFZ/obstacle cells by construction.
- Scouts: take off, fly their lanes, resend un-ACKed tags every 1 s (store and forward), return to base and
  land. Simple priority-based repulsion keeps scouts apart (lower id has priority).
- Coordinator: station-keeps at 60 m over the reachable cell nearest the map centre, collects tags, detects
  heartbeat timeouts (logged), and merges tags greedily within the match radius (baseline B,
  docs/research/03-geotagging.md section 7). It never reassigns work.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from swarm.interfaces import COORD_ID, SCOUT_IDS, Ack, Heartbeat, Status, Tag, Telemetry, VelocityCommand

HB_TIMEOUT = 3.0


# --------------------------------------------------------------------------- planning helpers
def bfs_path(reach: np.ndarray, a: tuple, b: tuple) -> list[tuple]:
    if a == b:
        return [a]
    rows, cols = reach.shape
    prev = {a: None}
    q = deque([a])
    while q:
        cur = q.popleft()
        if cur == b:
            break
        r, c = cur
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < rows and 0 <= n[1] < cols and reach[n] and n not in prev:
                prev[n] = cur
                q.append(n)
    if b not in prev:
        return []
    path, cur = [], b
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]


def simplify(cells: list[tuple]) -> list[tuple]:
    if len(cells) <= 2:
        return cells
    out = [cells[0]]
    for i in range(1, len(cells) - 1):
        d1 = (cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1])
        d2 = (cells[i + 1][0] - cells[i][0], cells[i + 1][1] - cells[i][1])
        if d1 != d2:
            out.append(cells[i])
    out.append(cells[-1])
    return out


def nearest_reachable(reach, cell):
    rr, cc = np.nonzero(reach)
    k = int(np.argmin((rr - cell[0]) ** 2 + (cc - cell[1]) ** 2))
    return (int(rr[k]), int(cc[k]))


def plan_static_sectors(scn, n_scouts: int, lane_m: float) -> list[list[tuple]]:
    """Return per-scout waypoint lists [(x, y, kind, lane_idx)], kind in {'transit','sweep'}."""
    reach = scn.reach
    cm = scn.cell_m
    counts = reach.sum(axis=0)
    cum = np.cumsum(counts) / counts.sum()
    bounds = [0] + [int(np.searchsorted(cum, (k + 1) / n_scouts)) + 1 for k in range(n_scouts - 1)] + [reach.shape[1]]
    lane_cells = max(1, int(lane_m // cm))
    base = scn.cell_of(*scn.base_xy)
    plans = []
    for k in range(n_scouts):
        c0, c1 = bounds[k], bounds[k + 1]
        n_lanes = max(1, int(np.ceil((c1 - c0) / lane_cells)))
        spacing = (c1 - c0) / n_lanes
        lanes = [min(c1 - 1, int(c0 + (k + 0.5) * spacing)) for k in range(n_lanes)]
        seq, cur, flip = [], base, False
        for li, c in enumerate(lanes):
            rows = np.nonzero(reach[:, c])[0]
            if len(rows) == 0:
                continue
            # straight runs of reachable cells along the lane column; detour (BFS) only between runs
            runs = np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)
            runs = [(int(r[0]), int(r[-1])) for r in runs]
            if flip:
                runs = [(b, a) for a, b in runs[::-1]]
            flip = not flip
            for a_row, b_row in runs:
                for j, tgt in enumerate(((a_row, c), (b_row, c))):
                    path = bfs_path(reach, cur, tgt) if j == 0 else [cur, tgt]
                    if not path:
                        continue
                    kind = "sweep" if j == 1 else "transit"
                    seq += [(p, kind, li) for p in simplify(path)[1:]]
                    cur = tgt
        plans.append([((p[1] + 0.5) * cm, (p[0] + 0.5) * cm, kind, li) for p, kind, li in seq])
    return plans


# --------------------------------------------------------------------------- scout
class BaselineScout:
    def __init__(self, drone_id: str, idx: int, waypoints: list, base_xy, reach, cell_m, alt: float,
                 takeoff_delay: float = 0.0):
        self.id = drone_id
        self.idx = idx
        self.wps = waypoints
        self.base_xy = base_xy
        self.reach, self.cell_m = reach, cell_m
        self.alt = alt
        self.takeoff_delay = takeoff_delay
        self.path_index = 0
        self.status = Status.IDLE
        self.task_id = f"{drone_id}-sector"
        self.epoch = 0
        self.look_id = f"{drone_id}-L0"
        self.unacked: dict[str, tuple[float, Tag]] = {}
        self.rtl_path: list | None = None

    def queue_tags(self, t: float, tags: list[Tag]):
        for tg in tags:
            self.unacked[tg.tag_id] = (t - 10.0, tg)       # send at the next step

    def step(self, t, nav, inbox, neighbours):
        out = []
        for m in inbox:
            if isinstance(m, Ack):
                self.unacked.pop(m.tag_id, None)
        for tid in sorted(self.unacked):
            ts, tg = self.unacked[tid]
            if t - ts >= 1.0:
                out.append(tg)
                self.unacked[tid] = (t, tg)
        pos = np.array([nav.x, nav.y, nav.z])
        if t < self.takeoff_delay:
            self.status = Status.IDLE
            return VelocityCommand(0, 0, 0), out
        if self.status in (Status.IDLE, Status.TAKEOFF) and nav.z < self.alt - 1.0:
            self.status = Status.TAKEOFF
            return VelocityCommand(0, 0, 2.5), out
        if self.status == Status.LANDED:
            return VelocityCommand(0, 0, 0), out
        if self.path_index < len(self.wps):
            x, y, kind, li = self.wps[self.path_index]
            self.status = Status.SWEEP if kind == "sweep" else Status.TRANSIT
            self.look_id = f"{self.id}-L{li}"
            tgt = np.array([x, y, self.alt])
            if np.linalg.norm(tgt[:2] - pos[:2]) < 2.5:
                self.path_index += 1
        else:
            if self.rtl_path is None:
                me = (int(np.clip(nav.y // self.cell_m, 0, self.reach.shape[0] - 1)),
                      int(np.clip(nav.x // self.cell_m, 0, self.reach.shape[1] - 1)))
                if not self.reach[me]:
                    me = nearest_reachable(self.reach, me)
                b = (int(self.base_xy[1] // self.cell_m), int(self.base_xy[0] // self.cell_m))
                self.rtl_path = [((c + 0.5) * self.cell_m, (r + 0.5) * self.cell_m)
                                 for r, c in simplify(bfs_path(self.reach, me, b))] or [tuple(self.base_xy)]
                self.rtl_path[-1] = (self.base_xy[0] + 15.0 * self.idx, self.base_xy[1])
            self.status = Status.RTL
            if self.rtl_path:
                tgt = np.array([*self.rtl_path[0], self.alt])
                if np.linalg.norm(tgt[:2] - pos[:2]) < 2.5 and len(self.rtl_path) > 1:
                    self.rtl_path.pop(0)
                if len(self.rtl_path) == 1 and np.linalg.norm(tgt[:2] - pos[:2]) < 2.0:
                    if nav.z < 0.5:
                        self.status = Status.LANDED
                        return VelocityCommand(0, 0, 0), out
                    return VelocityCommand(0, 0, -2.0), out
        v = tgt - pos
        d = np.linalg.norm(v[:2])
        sp = min(8.0, 0.9 * d + 0.5)
        vxy = v[:2] / max(d, 1e-6) * sp
        vz = np.clip(0.8 * v[2], -2, 2)
        # priority repulsion: yield to lower-id neighbours that are close
        for nb in neighbours:
            if nb.drone_id == COORD_ID:
                continue
            dvec = np.array([nav.x - nb.x, nav.y - nb.y])
            dist = np.linalg.norm(dvec)
            if dist < 15.0 and abs(nav.z - nb.z) < 8.0 and SCOUT_IDS.index(nb.drone_id) < self.idx:
                push = dvec / max(dist, 1e-3) * (15.0 - dist) * 0.8
                vxy = vxy * (dist / 15.0) + push
        return VelocityCommand(float(vxy[0]), float(vxy[1]), float(vz)), out


# --------------------------------------------------------------------------- coordinator
class BaselineCoordinator:
    def __init__(self, station_xy, alt: float, match_radius: float = 5.0, route=None):
        self.id = COORD_ID
        self.station = np.array(station_xy, float)
        self.route = list(route or [])          # NFZ-free transit waypoints from the pad to the station
        self.alt = alt
        self.status = Status.IDLE
        self.epoch = 0
        self.tags: dict[str, Tag] = {}
        self.last_heard = {s: 0.0 for s in SCOUT_IDS}
        self.declared_failed = {s: False for s in SCOUT_IDS}
        self.fail_time = {s: None for s in SCOUT_IDS}
        self.fault_det = False
        self.match_radius = match_radius
        self.events: list = []

    def step(self, t, nav, inbox):
        out = []
        for m in inbox:
            if isinstance(m, Telemetry):
                self.last_heard[m.drone_id] = t
                if self.declared_failed[m.drone_id] and m.status not in (Status.FAILED,):
                    self.declared_failed[m.drone_id] = False
                    self.events.append((t, "scout_rejoined", m.drone_id, {}))
            elif isinstance(m, Tag):
                self.last_heard[m.scout_id] = t
                if m.tag_id not in self.tags:
                    self.tags[m.tag_id] = m
                    self.events.append((t, "tag_received", m.scout_id, {"tag_id": m.tag_id,
                                                                         "confidence": round(m.confidence, 3)}))
                out.append((m.scout_id, Ack(tag_id=m.tag_id)))
        if t > 10.0:
            heard_recent = [s for s in SCOUT_IDS if t - self.last_heard[s] <= HB_TIMEOUT]
            for s in SCOUT_IDS:
                if not self.declared_failed[s] and t - self.last_heard[s] > HB_TIMEOUT and heard_recent:
                    self.declared_failed[s] = True
                    self.fault_det = True
                    self.fail_time[s] = t
                    self.events.append((t, "hb_timeout", s, {"last_heard": round(self.last_heard[s], 2)}))
        pos = np.array([nav.x, nav.y, nav.z])
        if nav.z < self.alt - 2.0 and not getattr(self, "_climbed", False):
            v = np.array([0.0, 0.0, 2.5])                 # climb over the pad first
        else:
            self._climbed = True
            while self.route and np.linalg.norm(np.array(self.route[0]) - pos[:2]) < 3.0:
                self.route.pop(0)
            nxt = np.array(self.route[0]) if self.route else self.station
            v = np.array([*nxt, self.alt]) - pos
        d = np.linalg.norm(v)
        v = v / max(d, 1e-6) * min(6.0, 0.8 * d)
        self.status = Status.TRANSIT if d > 3 else Status.SWEEP
        return VelocityCommand(*map(float, v)), out

    def heartbeat(self, t, seq) -> Heartbeat:
        return Heartbeat(drone_id=COORD_ID, timestamp=t, seq=seq, epoch=self.epoch,
                         station_x=float(self.station[0]), station_y=float(self.station[1]))

    def trace_signals(self, t) -> dict:
        orphan_age = max([t - self.fail_time[s] for s in SCOUT_IDS if self.declared_failed[s]] or [0.0])
        sig = {"fault_det": float(self.fault_det), "orphans": float(sum(self.declared_failed.values())),
               "orphan_age": float(orphan_age),
               "link_age_max": float(max(t - self.last_heard[s] for s in SCOUT_IDS if not self.declared_failed[s])
                                     if not all(self.declared_failed.values()) else 0.0)}
        for s in SCOUT_IDS:
            sig[f"declared_failed_{s}"] = float(self.declared_failed[s])
        return sig

    def final_victims(self, min_conf: float = 0.5) -> list[dict]:
        """Greedy merge (baseline): tags sorted by confidence join the first cluster within match_radius."""
        clusters: list[dict] = []
        for tg in sorted(self.tags.values(), key=lambda g: (-g.confidence, g.tag_id)):
            for c in clusters:
                if np.hypot(c["x"] - tg.est_x, c["y"] - tg.est_y) <= self.match_radius:
                    n = len(c["tags"])
                    c["x"] = (c["x"] * n + tg.est_x) / (n + 1)
                    c["y"] = (c["y"] * n + tg.est_y) / (n + 1)
                    c["tags"].append(tg.tag_id)
                    c["confidence"] = max(c["confidence"], tg.confidence)
                    break
            else:
                clusters.append({"x": tg.est_x, "y": tg.est_y, "confidence": tg.confidence, "tags": [tg.tag_id]})
        return [c for c in clusters if c["confidence"] >= min_conf]
