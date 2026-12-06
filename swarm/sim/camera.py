"""Downward camera renderer and victim compositor (T-SIM-3).

Image = exact plane-induced homography of the real orthophoto, seen from the TRUE pose, plus real aerial
person crops (and person-sized distractor crops) composited at their world positions at native camera
resolution. Appearance matching (docs/PLAN.md section 2.1): partial colour transfer toward the local
background, a soft sun-aligned shadow, blur-matching of the crop to the ground's effective resolution,
then whole-frame camera blur, seeded read noise and JPEG compression.

Ground truth boxes are returned separately (side channel); perception only ever receives the image.
"""
from __future__ import annotations

import cv2
import numpy as np

from swarm.config import AppearanceCfg, CameraCfg
from swarm.geometry import Intrinsics, R_world_cam, ground_homography


PERSON_MEAN_LEN, DISTRACTOR_MEAN_LEN = 1.675, 1.2


def _target_corners(t, crop_shape, m_per_px, sun_offset=(0.0, 0.0)):
    """World corners of a target's crop, rotated by the target's yaw. Scale = the crop's native ground
    resolution times a +-10% size jitter (t.length_m / mean length)."""
    ch, cw = crop_shape[:2]
    L, Wd = ch * m_per_px, cw * m_per_px          # crop rows map along `ax`
    ax = np.array([np.cos(t.yaw), np.sin(t.yaw)])
    pr = np.array([-ax[1], ax[0]])
    c = np.array([t.x + sun_offset[0], t.y + sun_offset[1]])
    # crop pixel corners (0,0),(w,0),(w,h),(0,h) -> world
    return np.array([c + ax * L / 2 - pr * Wd / 2, c + ax * L / 2 + pr * Wd / 2,
                     c - ax * L / 2 + pr * Wd / 2, c - ax * L / 2 - pr * Wd / 2])


def _project(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def _colour_transfer(rgb, alpha, bg, k):
    if k <= 0:
        return rgb
    m = alpha > 0.5
    if m.sum() < 4:
        return rgb
    src = rgb.astype(np.float32)
    out = src.copy()
    for ch in range(3):
        mu_c, sd_c = src[..., ch][m].mean(), src[..., ch][m].std() + 1e-3
        mu_b, sd_b = float(bg[..., ch].mean()), float(bg[..., ch].std()) + 1e-3
        mu_t = (1 - k) * mu_c + k * mu_b
        sd_t = (1 - k) * sd_c + k * min(sd_b, 2 * sd_c)
        out[..., ch] = (src[..., ch] - mu_c) / sd_c * sd_t + mu_t
    return np.clip(out, 0, 255)


def _blur_match(patch: np.ndarray, factor: float) -> np.ndarray:
    """Down- then up-sample so the patch has the same effective resolution as the upsampled ground."""
    if factor <= 1.05:
        return patch
    h, w = patch.shape[:2]
    sh, sw = max(1, int(round(h / factor))), max(1, int(round(w / factor)))
    small = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class CameraRenderer:
    def __init__(self, ortho, cam_cfg: CameraCfg, app: AppearanceCfg, crops):
        self.ortho = ortho
        self.cfg = cam_cfg
        self.app = app
        self.crops = crops
        self.intr = Intrinsics(cam_cfg.width, cam_cfg.height, cam_cfg.f_mm, cam_cfg.sensor_w_mm)
        self.K = self.intr.K

    def _crop_for(self, t):
        """(RGBA crop, metres per crop pixel) for a target."""
        if t.is_person or not self.crops.distractors:
            k = t.crop_index % len(self.crops.persons)
            return self.crops.persons[k], self.crops.gsd_m[k] * t.length_m / PERSON_MEAN_LEN
        k = t.crop_index % len(self.crops.distractors)
        return self.crops.distractors[k], self.crops.dgsd_m[k] * t.length_m / DISTRACTOR_MEAN_LEN

    def render(self, pos, roll, pitch, yaw, targets, rng: np.random.Generator, ground_z: float = 0.0):
        """Return (image BGR uint8, gt list). gt = [{id, is_person, bbox:[x1,y1,x2,y2]}] for targets in view."""
        w, h = self.cfg.width, self.cfg.height
        R_wc = R_world_cam(roll, pitch, yaw)
        H = ground_homography(self.K, pos, R_wc, ground_z)
        M = self.ortho.A @ np.linalg.inv(H)            # image px -> ortho px
        img = cv2.warpPerspective(self.ortho.img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT)
        gsd_cam = self.intr.gsd(max(pos[2] - ground_z, 1.0))
        blur_factor = self.app.blur_match_gsd_m / gsd_cam
        sun = np.radians(self.app.sun_azimuth_deg)
        sun_off = (-np.sin(sun) * self.app.shadow_offset_m, -np.cos(sun) * self.app.shadow_offset_m)
        gt = []
        for t in targets:
            uc = _project(H, np.array([[t.x, t.y]]))[0]
            if not (-80 < uc[0] < w + 80 and -80 < uc[1] < h + 80):
                continue
            crop, mpp = self._crop_for(t)
            ch, cw = crop.shape[:2]
            src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
            boxes = {}
            for kind, off in (("shadow", sun_off), ("body", (0.0, 0.0))):
                cpx = _project(H, _target_corners(t, crop.shape, mpp, off))
                x0, y0 = np.floor(cpx.min(0)).astype(int) - 2
                x1, y1 = np.ceil(cpx.max(0)).astype(int) + 2
                X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
                if X1 - X0 < 2 or Y1 - Y0 < 2:
                    continue
                P = cv2.getPerspectiveTransform(src, np.float32(cpx - [X0, Y0]))
                patch = cv2.warpPerspective(crop, P, (X1 - X0, Y1 - Y0), flags=cv2.INTER_AREA,
                                            borderMode=cv2.BORDER_CONSTANT)
                patch = _blur_match(patch, blur_factor)
                al = patch[..., 3].astype(np.float32) / 255.0
                roi = img[Y0:Y1, X0:X1].astype(np.float32)
                if kind == "shadow":
                    al = cv2.GaussianBlur(al, (0, 0), 1.5) * self.app.shadow_strength
                    img[Y0:Y1, X0:X1] = (roi * (1 - al[..., None])).astype(np.uint8)
                    continue
                rgb = _colour_transfer(patch[..., :3], al, roi, self.app.colour_transfer)
                img[Y0:Y1, X0:X1] = (rgb * al[..., None] + roi * (1 - al[..., None])).astype(np.uint8)
                ys, xs = np.nonzero(al > 0.35)
                if len(xs):
                    boxes = dict(bbox=[int(X0 + xs.min()), int(Y0 + ys.min()), int(X0 + xs.max() + 1),
                                       int(Y0 + ys.max() + 1)], center_px=[float(uc[0]), float(uc[1])])
            if boxes:
                b = boxes["bbox"]
                if b[2] > 0 and b[3] > 0 and b[0] < w and b[1] < h:
                    gt.append(dict(id=t.id, is_person=t.is_person, **boxes))
        # sensor model: optics blur, seeded read noise, JPEG
        if self.app.frame_blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.app.frame_blur_sigma)
        if self.cfg.read_noise_sigma > 0:
            cv2.setRNGSeed(int(rng.integers(2 ** 31 - 1)))
            nz = np.empty(img.shape, np.int16)
            cv2.randn(nz, 0, self.cfg.read_noise_sigma)
            img = cv2.add(img.astype(np.int16), nz, dtype=cv2.CV_8U)
        if self.cfg.jpeg_quality < 100:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img, gt
