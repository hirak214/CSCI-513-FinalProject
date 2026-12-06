"""Per-scout perception pipeline: detections -> geotags -> one Tag per look (Stage A of
docs/research/03-geotagging.md section 6.2).

Inputs per frame: the image (or sensor-model detections in --no-frames mode) and the scout's NAVIGATION
ESTIMATE (noisy GNSS/baro/AHRS). No ground truth enters this module (T-PER-1; tests/test_isolation.py).

1. Each detection's box centre is back-projected through the pinhole model to the ground plane.
2. Detections are associated with this scout's open tracklets: Mahalanobis gate 9.21 (chi2, 2 dof, 99%) on
   the non-GPS covariance, Hungarian assignment, static Kalman update.
3. A tracklet not seen for `close_after_s` is closed and emitted as a Tag whose covariance adds the GPS term
   back once, with a calibrated confidence (T-PER-4).
4. Imaged footprints are batched into LookCoverage messages so the coordinator can use negative evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from swarm.config import REPO
from swarm.geometry import footprint_polygon, geotag_covariance, ground_to_pixel, pixel_to_ground
from swarm.interfaces import SCHEMA_VERSION, Detection, Frame, LookCoverage, Tag

GATE = 9.21


class Calibrator:
    """P(real person | look) from [logit(mean score), hit ratio, log n_hits]; logistic regression fitted on
    tuning seeds only (swarm/perception/calibrate.py). Without a fit file the mean detector score is used and
    the run metadata records `calibrated: false`."""

    def __init__(self, path=None):
        cands = [Path(path)] if path is not None else [REPO / "data" / "calibration.json",
                                                        REPO / "configs" / "perception" / "calibration.json"]
        p = next((c for c in cands if c.exists()), None)   # local fit first, then the committed copy
        self.params = json.loads(p.read_text()) if p is not None else None

    @property
    def calibrated(self) -> bool:
        return self.params is not None

    @staticmethod
    def features(mean_score, hit_ratio, n_hits):
        m = float(np.clip(mean_score, 1e-4, 1 - 1e-4))
        return np.array([np.log(m / (1 - m)), float(hit_ratio), float(np.log(max(n_hits, 1)))])

    def __call__(self, mean_score, hit_ratio, n_hits) -> float:
        if self.params is None:
            return float(np.clip(mean_score, 0.0, 1.0))
        z = float(self.params["intercept"] + np.dot(self.params["coef"], self.features(mean_score, hit_ratio, n_hits)))
        return float(1 / (1 + np.exp(-z)))


@dataclass
class Tracklet:
    x: np.ndarray
    P: np.ndarray
    t_first: float
    t_last: float
    look_id: str
    task_id: str | None
    scores: list = field(default_factory=list)
    n_in_view: int = 0
    alts: list = field(default_factory=list)
    uv_last: tuple = (0.0, 0.0)
    refs: list = field(default_factory=list)      # (frame_id, u, v) of every associated detection


class ScoutPerception:
    def __init__(self, scout_id: str, K, width: int, height: int, nav_sigmas: dict, detector=None,
                 calibrator: Calibrator | None = None, close_after_s: float = 3.0, look_window_s: float = 10.0):
        self.scout_id = scout_id
        self.K, self.w, self.h = K, width, height
        self.sig = nav_sigmas
        self.detector = detector
        self.cal = calibrator or Calibrator()
        self.close_after = close_after_s
        self.look_window = look_window_s
        self.tracks: list[Tracklet] = []
        self.seq = 0
        self.detections_log: list[dict] = []
        self.tag_refs: dict = {}                       # tag_id -> [(frame_id, u, v)] for offline scoring
        self._cov_polys: list = []
        self._cov_t0: float | None = None
        self._cov_look: str | None = None
        self._cov_alt: list = []

    # ------------------------------------------------------------------ main entry
    def process(self, frame: Frame, detections: list[Detection] | None = None,
                task_id: str | None = None) -> tuple[list[Tag], list[LookCoverage]]:
        nav = frame.nav
        if detections is None:
            detections = self.detector(frame.image) if (self.detector is not None and frame.image is not None) else []
        cam = np.array([nav.x, nav.y, nav.z])
        tags: list[Tag] = []
        covs: list[LookCoverage] = []

        # coverage record for negative evidence
        fp = footprint_polygon(cam, nav.roll, nav.pitch, nav.yaw, self.K, self.w, self.h)
        if self._cov_look is not None and (frame.look_id != self._cov_look or frame.t - self._cov_t0 >= self.look_window):
            covs.append(self._flush_cov(frame.t))
        if self._cov_look is None:
            self._cov_look, self._cov_t0 = frame.look_id, frame.t
        self._cov_polys.append(tuple(tuple(round(float(v), 3) for v in p) for p in fp))
        self._cov_alt.append(nav.z)

        # tracklets in view of this frame (for the hit ratio)
        if self.tracks:
            P3 = np.array([[t.x[0], t.x[1], 0.0] for t in self.tracks])
            _, ok = ground_to_pixel(P3, cam, nav.roll, nav.pitch, nav.yaw, self.K, self.w, self.h)
            for t, o in zip(self.tracks, ok):
                if o:
                    t.n_in_view += 1

        # geotag each detection with its non-GPS covariance
        meas = []
        for d in detections:
            uv = d.center
            z = pixel_to_ground([uv], cam, nav.roll, nav.pitch, nav.yaw, self.K)[0]
            if not np.all(np.isfinite(z)):
                continue
            R = geotag_covariance(uv, cam, nav.roll, nav.pitch, nav.yaw, self.K, self.sig, include_gps=False)
            meas.append((z, R, d, uv))
            self.detections_log.append(dict(scout=self.scout_id, frame_id=frame.frame_id, t=round(frame.t, 3),
                                            uv=[round(uv[0], 2), round(uv[1], 2)], score=round(d.score, 4),
                                            est=[round(float(z[0]), 3), round(float(z[1]), 3)]))
        # Hungarian association on Mahalanobis distance, gated
        assigned = set()
        if meas and self.tracks:
            C = np.full((len(self.tracks), len(meas)), 1e6)
            for i, t in enumerate(self.tracks):
                for j, (z, R, _, _) in enumerate(meas):
                    S = t.P + R
                    e = z - t.x
                    d2 = float(e @ np.linalg.solve(S, e))
                    if d2 < GATE:
                        C[i, j] = d2
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] >= 1e6:
                    continue
                t = self.tracks[i]
                z, R, d, uv = meas[j]
                Kg = t.P @ np.linalg.inv(t.P + R)
                t.x = t.x + Kg @ (z - t.x)
                t.P = (np.eye(2) - Kg) @ t.P
                t.t_last = frame.t
                t.scores.append(d.score)
                t.alts.append(nav.z)
                t.uv_last = uv
                t.refs.append((frame.frame_id, round(uv[0], 2), round(uv[1], 2)))
                assigned.add(j)
        for j, (z, R, d, uv) in enumerate(meas):
            if j in assigned:
                continue
            self.tracks.append(Tracklet(x=z.copy(), P=R.copy(), t_first=frame.t, t_last=frame.t,
                                        look_id=frame.look_id, task_id=task_id, scores=[d.score], n_in_view=1,
                                        alts=[nav.z], uv_last=uv,
                                        refs=[(frame.frame_id, round(uv[0], 2), round(uv[1], 2))]))
        tags += self._close(frame.t)
        return tags, covs

    def flush(self, t: float) -> tuple[list[Tag], list[LookCoverage]]:
        tags = self._close(t, force=True)
        covs = [self._flush_cov(t)] if self._cov_look is not None else []
        return tags, covs

    # ------------------------------------------------------------------ helpers
    def _flush_cov(self, t_end: float) -> LookCoverage:
        lc = LookCoverage(scout_id=self.scout_id, look_id=self._cov_look, t_start=self._cov_t0, t_end=t_end,
                          altitude_agl_m=float(np.mean(self._cov_alt)), footprint_polys=tuple(self._cov_polys))
        self._cov_polys, self._cov_alt, self._cov_look, self._cov_t0 = [], [], None, None
        return lc

    def _close(self, t: float, force: bool = False) -> list[Tag]:
        out, keep = [], []
        for tr in self.tracks:
            if force or t - tr.t_last > self.close_after:
                out.append(self._to_tag(tr))
            else:
                keep.append(tr)
        self.tracks = keep
        return out

    def _to_tag(self, tr: Tracklet) -> Tag:
        self.seq += 1
        cov = tr.P + np.eye(2) * self.sig["sigma_xy"] ** 2
        n_hits = len(tr.scores)
        n_view = max(tr.n_in_view, n_hits)
        mean_s = float(np.mean(tr.scores))
        self.tag_refs[f"{self.scout_id}-{self.seq}"] = list(tr.refs)
        conf = self.cal(mean_s, n_hits / n_view, n_hits)
        return Tag(schema_version=SCHEMA_VERSION, tag_id=f"{self.scout_id}-{self.seq}", scout_id=self.scout_id,
                   look_id=tr.look_id, task_id=tr.task_id, t_first=round(tr.t_first, 3), t_last=round(tr.t_last, 3),
                   frame="ENU", est_x=float(tr.x[0]), est_y=float(tr.x[1]), est_z=0.0,
                   cov_xx=float(cov[0, 0]), cov_xy=float(cov[0, 1]), cov_yy=float(cov[1, 1]),
                   sigma_gps_m=float(self.sig["sigma_xy"]), confidence=float(np.clip(conf, 0, 1)),
                   det_score_mean=mean_s, det_score_max=float(np.max(tr.scores)), n_hits=n_hits,
                   n_frames_in_view=n_view, altitude_agl_m=float(np.mean(tr.alts)), geotag_method="flat")
