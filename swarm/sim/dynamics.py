"""Kinematic multirotor model (2.5D sim): point mass tracking a commanded velocity with a first-order lag,
|a| <= a_max, |v_xy| <= v_max, plus Ornstein-Uhlenbeck wind-gust acceleration. Attitude (roll, pitch) is
derived from the horizontal acceleration (small-angle quadrotor tilt). Not rotor dynamics: see
docs/research/01-simulator.md "Fidelity note".

Navigation estimate (what the drone believes): first-order Gauss-Markov GNSS error per drone, white baro
error, white roll/pitch error and a per-drone yaw bias plus white yaw error (consumer GNSS + AHRS profile,
team decision 3).
"""
from __future__ import annotations

import numpy as np

from swarm.config import DynamicsCfg, NavNoiseCfg
from swarm.interfaces import NavEstimate

G = 9.81


class Fleet:
    def __init__(self, n: int, start_xy: np.ndarray, cfg: DynamicsCfg, rng: np.random.Generator):
        self.n = n
        self.cfg = cfg
        self.rng = rng
        self.pos = np.c_[start_xy, np.zeros(n)].astype(float)
        self.vel = np.zeros((n, 3))
        self.acc = np.zeros((n, 3))
        self.wind = np.zeros((n, 3))
        self.yaw = np.full(n, np.pi / 2)
        self.controllable = np.ones(n, bool)
        self.mode = ["ok"] * n          # ok | land | drift | landed

    def airborne(self) -> np.ndarray:
        return self.pos[:, 2] > 0.3

    def attitude(self, i: int) -> tuple[float, float, float]:
        """(roll, pitch, yaw) of drone i from its acceleration (FLU body, intrinsic Z-Y-X)."""
        a = self.acc[i]
        c, s = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        a_fwd, a_left = c * a[0] + s * a[1], -s * a[0] + c * a[1]
        return float(np.arctan2(-a_left, G)), float(np.arctan2(a_fwd, G)), float(self.yaw[i])

    def kill(self, i: int, mode: str):
        self.controllable[i] = False
        self.mode[i] = mode

    def step(self, v_cmd: np.ndarray, dt: float):
        cfg = self.cfg
        v_cmd = np.array(v_cmd, float)
        for i in range(self.n):
            if self.mode[i] == "land":
                v_cmd[i] = [0.0, 0.0, -2.0]
            elif self.mode[i] == "drift":
                v_cmd[i] = self.vel[i]          # silent drifting scout: holds its last velocity
            elif self.mode[i] == "landed":
                v_cmd[i] = 0.0
        hs = np.linalg.norm(v_cmd[:, :2], axis=1, keepdims=True)
        v_cmd[:, :2] = np.where(hs > cfg.v_max, v_cmd[:, :2] / np.maximum(hs, 1e-9) * cfg.v_max, v_cmd[:, :2])
        v_cmd[:, 2] = np.clip(v_cmd[:, 2], -3.0, 3.0)
        a_cmd = (v_cmd - self.vel) / cfg.tau_v
        an = np.linalg.norm(a_cmd, axis=1, keepdims=True)
        a_cmd = np.where(an > cfg.a_max, a_cmd / np.maximum(an, 1e-9) * cfg.a_max, a_cmd)
        self.wind += (-self.wind / cfg.wind_tau) * dt + cfg.wind_sigma * np.sqrt(dt) * \
            self.rng.standard_normal((self.n, 3)) * np.array([1.0, 1.0, 0.2])
        air = self.airborne()[:, None]
        self.acc = a_cmd + np.where(air, self.wind, 0.0)
        self.vel += self.acc * dt
        self.pos += self.vel * dt
        ground = self.pos[:, 2] <= 0.0
        self.pos[ground, 2] = 0.0
        self.vel[ground & (self.vel[:, 2] < 0), 2] = 0.0
        for i in range(self.n):
            if self.mode[i] == "land" and self.pos[i, 2] <= 0.05:
                self.mode[i] = "landed"
                self.vel[i] = 0.0
        hv = np.linalg.norm(self.vel[:, :2], axis=1)
        self.yaw = np.where(hv > 0.5, np.arctan2(self.vel[:, 1], self.vel[:, 0]), self.yaw)


class NavNoise:
    """Per-drone navigation error processes. Each drone has its own RNG stream (independent receivers)."""

    def __init__(self, n: int, cfg: NavNoiseCfg, rngs: list[np.random.Generator]):
        self.cfg = cfg
        self.rngs = rngs
        self.gps = np.array([r.standard_normal(2) * cfg.sigma_xy for r in rngs])   # stationary start
        self.yaw_bias = np.array([r.standard_normal() * np.radians(cfg.sigma_yaw_deg) / np.sqrt(2) for r in rngs])

    def step(self, dt: float):
        a = np.exp(-dt / self.cfg.gps_tau_s)
        q = self.cfg.sigma_xy * np.sqrt(1 - a * a)
        for i, r in enumerate(self.rngs):
            self.gps[i] = a * self.gps[i] + q * r.standard_normal(2)

    def estimate(self, i: int, pos: np.ndarray, roll: float, pitch: float, yaw: float) -> NavEstimate:
        r = self.rngs[i]
        c = self.cfg
        rp = np.radians(c.sigma_rp_deg)
        return NavEstimate(
            x=float(pos[0] + self.gps[i, 0]), y=float(pos[1] + self.gps[i, 1]),
            z=float(pos[2] + r.standard_normal() * c.sigma_z),
            roll=float(roll + r.standard_normal() * rp), pitch=float(pitch + r.standard_normal() * rp),
            yaw=float(yaw + self.yaw_bias[i] + r.standard_normal() * np.radians(c.sigma_yaw_deg) / np.sqrt(2)))

    def sigmas(self) -> dict:
        c = self.cfg
        return dict(sigma_xy=c.sigma_xy, sigma_z=c.sigma_z, sigma_rp=np.radians(c.sigma_rp_deg),
                    sigma_yaw=np.radians(c.sigma_yaw_deg), sigma_px=c.sigma_px)
