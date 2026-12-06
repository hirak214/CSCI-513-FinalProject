"""Camera geometry shared by the simulator (rendering) and perception (geotagging).

One camera spec everywhere (docs/PLAN.md section 2): 1280 x 960 px, f = 1057.4 px (HFOV 62.4 deg), nadir,
image "up" = body forward. Frames: world ENU, body FLU, camera OpenCV optical. Rotation convention and
projection math follow docs/research/03-geotagging.md section 1 (cross-checked there against OpenCV and
cameratransform to ~1e-11).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# camera axes expressed in the body frame (columns): x_cam = -y_body, y_cam = -x_body, z_cam = -z_body
R_BODY_CAM_NADIR = np.array([[0.0, -1.0, 0.0],
                             [-1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0]])


@dataclass(frozen=True)
class Intrinsics:
    width: int = 1280
    height: int = 960
    f_mm: float = 3.04
    sensor_w_mm: float = 3.68

    @property
    def f_px(self) -> float:
        return self.f_mm * self.width / self.sensor_w_mm

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f_px, 0, self.width / 2.0],
                         [0, self.f_px, self.height / 2.0],
                         [0, 0, 1.0]])

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.width / 2 / self.f_px)))

    def gsd(self, h: float) -> float:
        """Ground sample distance (m/px) at nadir from height h."""
        return h / self.f_px

    def footprint(self, h: float) -> tuple[float, float]:
        return self.width * self.gsd(h), self.height * self.gsd(h)


def R_world_cam(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Camera-to-world rotation; yaw is the body heading in ENU (0 = East), intrinsic Z-Y-X."""
    return Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix() @ R_BODY_CAM_NADIR


def ground_homography(K: np.ndarray, cam_pos, R_wc: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """H maps homogeneous ground-plane points (x, y, 1) at z = ground_z to image pixels (u, v, 1)."""
    Rcw = R_wc.T
    C = np.asarray(cam_pos, float) - np.array([0.0, 0.0, ground_z])
    t = -Rcw @ C
    return K @ np.column_stack([Rcw[:, 0], Rcw[:, 1], t])


def pixel_to_ground(uv, cam_pos, roll, pitch, yaw, K: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """Back-project pixels (N,2) to the plane z = ground_z. Returns (N,2); NaN where the ray misses."""
    uv = np.atleast_2d(np.asarray(uv, float))
    n = len(uv)
    d_c = (np.linalg.inv(K) @ np.c_[uv, np.ones(n)].T).T
    roll, pitch, yaw = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (roll, pitch, yaw))
    R_wc = Rot.from_euler("ZYX", np.c_[yaw, pitch, roll]).as_matrix() @ R_BODY_CAM_NADIR
    d_w = np.einsum("nij,nj->ni", R_wc, d_c)
    C = np.broadcast_to(np.asarray(cam_pos, float), (n, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ground_z - C[:, 2]) / d_w[:, 2]
    s = np.where(s > 0, s, np.nan)
    return (C + s[:, None] * d_w)[:, :2]


def ground_to_pixel(P_w, cam_pos, roll, pitch, yaw, K: np.ndarray, width: int, height: int):
    """Forward projection of world points (N,3) -> pixels (N,2) and an in-view mask."""
    P_w = np.atleast_2d(np.asarray(P_w, float))
    R_wc = R_world_cam(roll, pitch, yaw)
    p_c = (P_w - np.asarray(cam_pos, float)) @ R_wc          # rows: R_wc^T (P - C)
    uvw = (K @ p_c.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    ok = (p_c[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, ok


def footprint_polygon(cam_pos, roll, pitch, yaw, K: np.ndarray, width: int, height: int,
                      ground_z: float = 0.0) -> np.ndarray:
    """Ground footprint corners (4,2) of the image, in ENU."""
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    return pixel_to_ground(corners, cam_pos, roll, pitch, yaw, K, ground_z)


def geotag_covariance(uv, cam_pos, roll, pitch, yaw, K, sig: dict, ground_z: float = 0.0,
                      include_gps: bool = True) -> np.ndarray:
    """First-order 2x2 covariance of one geotag (central differences over
    [Cx, Cy, Cz, roll, pitch, yaw, u, v]). sig keys: sigma_xy, sigma_z, sigma_rp, sigma_yaw, sigma_px (SI/rad/px)."""
    theta0 = np.r_[np.asarray(cam_pos, float), roll, pitch, yaw, np.asarray(uv, float)]
    steps = np.r_[0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5, 0.1, 0.1]
    J = np.zeros((2, 8))
    for i in range(8):
        e = np.zeros(8)
        e[i] = steps[i]
        fp = pixel_to_ground(theta0[6:8] + e[6:8], theta0[0:3] + e[0:3], theta0[3] + e[3], theta0[4] + e[4],
                             theta0[5] + e[5], K, ground_z)[0]
        fm = pixel_to_ground(theta0[6:8] - e[6:8], theta0[0:3] - e[0:3], theta0[3] - e[3], theta0[4] - e[4],
                             theta0[5] - e[5], K, ground_z)[0]
        J[:, i] = (fp - fm) / (2 * steps[i])
    sxy = sig["sigma_xy"] if include_gps else 0.0
    var = np.r_[sxy ** 2, sxy ** 2, sig["sigma_z"] ** 2, sig["sigma_rp"] ** 2, sig["sigma_rp"] ** 2,
                sig["sigma_yaw"] ** 2, sig["sigma_px"] ** 2, sig["sigma_px"] ** 2]
    return J @ np.diag(var) @ J.T
