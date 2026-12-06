"""Comms channel model (T-COORD-4): range gate, Bernoulli or Gilbert-Elliott loss, base delay + jitter,
scheduled coordinator blackouts. Every link has its own seeded RNG, so runs are deterministic (T-SIM-2).
Design: docs/research/04-coordination.md section 4.1.
"""
from __future__ import annotations

import heapq

import numpy as np

from swarm.config import CommsCfg
from swarm.interfaces import COORD_ID, DRONE_IDS


class Channel:
    def __init__(self, cfg: CommsCfg, link_rngs: dict):
        self.cfg = cfg
        self.rngs = link_rngs                      # (src, dst) -> Generator
        self.bad = {k: False for k in link_rngs}   # Gilbert-Elliott state per link
        self.queue: list = []                      # heap of (t_arrive, seq, dst, msg)
        self.seq = 0
        self.stats = {"sent": 0, "dropped_loss": 0, "dropped_range": 0, "dropped_blackout": 0, "delivered": 0}

    def blackout(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.cfg.blackouts)

    def _lost(self, link) -> bool:
        p = self.cfg.p_loss
        if p <= 0:
            return False
        r = self.rngs[link]
        if self.cfg.loss_model == "gilbert_elliott":
            # two-state burst model with mean loss p and mean bad-state duration burst_s (per 0.2 s packet)
            dt = 0.2
            p_bg = min(1.0, dt / max(self.cfg.burst_s, dt))
            p_gb = min(1.0, p * p_bg / max(1 - p, 1e-6))
            if self.bad[link]:
                self.bad[link] = r.random() >= p_bg
            else:
                self.bad[link] = r.random() < p_gb
            return self.bad[link]
        return r.random() < p

    def send(self, t: float, src: str, dst: str, msg, pos: dict):
        self.stats["sent"] += 1
        link = (src, dst)
        if (src == COORD_ID or dst == COORD_ID) and self.blackout(t):
            self.stats["dropped_blackout"] += 1
            return
        if np.linalg.norm(np.asarray(pos[src]) - np.asarray(pos[dst])) > self.cfg.range_m:
            self.stats["dropped_range"] += 1
            return
        if self._lost(link):
            self.stats["dropped_loss"] += 1
            return
        delay = self.cfg.d_base + self.rngs[link].uniform(0, self.cfg.jitter)
        self.seq += 1
        heapq.heappush(self.queue, (t + delay, self.seq, dst, msg))

    def deliver(self, t: float) -> dict:
        out = {d: [] for d in DRONE_IDS}
        while self.queue and self.queue[0][0] <= t:
            _, _, dst, msg = heapq.heappop(self.queue)
            out[dst].append(msg)
            self.stats["delivered"] += 1
        return out
