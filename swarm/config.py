"""Scenario configuration: one YAML file per map size, plus a seed and optional overrides.

Defaults implement the team decisions in docs/PLAN.md section 9:
3 scouts + 1 coordinator; a killed scout lands; consumer-GNSS noise profile; 5 m match radius.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml

REPO = Path(__file__).resolve().parents[1]

MAP_SIZES_M = {               # (width x, height y) in metres; docs/PLAN.md section 2
    "small": (240.0, 360.0),
    "medium": (480.0, 720.0),
    "large": (960.0, 1440.0),
}

# Seeds: tuning seeds may be looked at while tuning; held-out seeds only for reported numbers (TARGETS rule 3).
TUNING_SEEDS = tuple(range(0, 20))
HELDOUT_SEEDS = tuple(range(1000, 1050))   # team evaluation matrix uses 1001-1005


@dataclass
class CameraCfg:
    width: int = 1280
    height: int = 960
    f_mm: float = 3.04            # Raspberry Pi Camera v2 optics (docs/research/03-geotagging.md 1.1)
    sensor_w_mm: float = 3.68     # -> f = 1057.4 px, HFOV 62.4 deg
    trigger_dist_m: float = 12.0  # survey-geometry trigger: a new frame every 12 m of travel (~67% overlap)
    min_period_s: float = 1.0
    jpeg_quality: int = 90
    read_noise_sigma: float = 2.0


@dataclass
class AppearanceCfg:
    """Compositing realism (docs/PLAN.md section 2.1). Tuned on tuning seeds only."""
    blur_match_gsd_m: float = 0.06     # crops are resampled to this effective ground resolution
    colour_transfer: float = 0.35      # 0 = none, 1 = full mean/std transfer toward local background
    shadow_strength: float = 0.35
    shadow_offset_m: float = 0.35
    sun_azimuth_deg: float = 135.0
    frame_blur_sigma: float = 0.6
    person_length_m: tuple = (1.5, 1.85)


@dataclass
class DynamicsCfg:
    dt: float = 0.05              # physics step (s); trace is logged at 10 Hz
    v_max: float = 8.0
    a_max: float = 4.0
    tau_v: float = 0.6            # velocity tracking time constant
    wind_sigma: float = 0.3       # OU gust acceleration intensity (m/s^2 / sqrt(s))
    wind_tau: float = 5.0
    wind_mean: tuple = (0.0, 0.0)
    scout_alt_m: float = 40.0
    coord_alt_m: float = 60.0
    takeoff_s: float = 6.0


@dataclass
class NavNoiseCfg:
    """Consumer GNSS + AHRS profile (team decision 3; docs/research/03-geotagging.md section 3)."""
    profile: str = "consumer_ahrs"
    sigma_xy: float = 2.12        # NEO-M8N 2.5 m CEP -> 2.12 m per axis
    gps_tau_s: float = 60.0       # first-order Gauss-Markov correlation time
    sigma_z: float = 0.5          # baro
    sigma_rp_deg: float = 1.0     # VN-100 dynamic roll/pitch
    sigma_yaw_deg: float = 2.0    # VN-100 heading; half bias, half white
    sigma_px: float = 3.0         # assumed detection-centre error (geotag covariance only)


@dataclass
class CommsCfg:
    p_loss: float = 0.0
    loss_model: str = "bernoulli"     # or "gilbert_elliott"
    burst_s: float = 4.0
    d_base: float = 0.05
    jitter: float = 0.25
    range_m: float = 1200.0           # scout <-> coordinator radio range
    blackouts: list = field(default_factory=list)   # [[t_start, t_end], ...] coordinator link down
    telemetry_hz: float = 5.0
    local_sensing_range_m: float = 50.0


@dataclass
class FaultCfg:
    kill_scout: Optional[str] = None   # e.g. "s1"
    kill_time: Optional[float] = None
    kill_mode: str = "land"            # team decision 2: killed scout lands; "drift" kept for falsification
    level: str = "none"                # none | low | high (bookkeeping for the evaluation matrix)


@dataclass
class ScenarioConfig:
    name: str = "medium"
    map_size: str = "medium"
    seed: int = 0
    ortho_tiles: list = field(default_factory=lambda: ["data/linz/BJ39_1000_3512.tiff", "data/linz/BJ39_1000_3513.tiff",
                                                      "data/linz/BJ39_1000_3412.tiff", "data/linz/BJ39_1000_3413.tiff"])
    ortho_gsd_m: float = 0.1
    cell_m: float = 4.0                # coverage grid cell
    n_victims: int = 12
    n_distractors: int = 12
    victim_min_sep_m: float = 8.0
    obstacle_density: float = 0.04     # fraction of cells marked as obstacles (tall structures, no-fly for scouts)
    n_nfz: int = 2
    t_max: float = 900.0               # coverage deadline T_max, fixed per map size before held-out runs
    duration_s: float = 1500.0         # hard stop
    d_min: float = 2.0                 # minimum separation spec (m), team value; controllers keep a 5 m margin
    match_radius_m: float = 5.0        # team decision 5
    crop_pool: str = "tuning"          # tuning | heldout  (which person-crop pool to composite)
    camera: CameraCfg = field(default_factory=CameraCfg)
    appearance: AppearanceCfg = field(default_factory=AppearanceCfg)
    dynamics: DynamicsCfg = field(default_factory=DynamicsCfg)
    nav: NavNoiseCfg = field(default_factory=NavNoiseCfg)
    comms: CommsCfg = field(default_factory=CommsCfg)
    faults: FaultCfg = field(default_factory=FaultCfg)

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


_SUB = {"camera": CameraCfg, "appearance": AppearanceCfg, "dynamics": DynamicsCfg, "nav": NavNoiseCfg,
        "comms": CommsCfg, "faults": FaultCfg}


def _merge(cfg: ScenarioConfig, d: dict) -> ScenarioConfig:
    for k, v in d.items():
        if k in _SUB and isinstance(v, dict):
            sub = getattr(cfg, k)
            for kk, vv in v.items():
                if not hasattr(sub, kk):
                    raise KeyError(f"unknown config key {k}.{kk}")
                setattr(sub, kk, tuple(vv) if isinstance(getattr(sub, kk), tuple) else vv)
        else:
            if not hasattr(cfg, k):
                raise KeyError(f"unknown config key {k}")
            setattr(cfg, k, v)
    return cfg


def load_config(path: Optional[str | Path] = None, seed: Optional[int] = None, **overrides) -> ScenarioConfig:
    cfg = ScenarioConfig()
    if path is not None:
        p = Path(path)
        if not p.exists() and (REPO / "configs" / "scenarios" / f"{path}.yaml").exists():
            p = REPO / "configs" / "scenarios" / f"{path}.yaml"
        cfg = _merge(cfg, yaml.safe_load(p.read_text()) or {})
    if seed is not None:
        cfg.seed = int(seed)
    nested: dict = {}
    for k, v in overrides.items():
        if "." in k:
            a, b = k.split(".", 1)
            nested.setdefault(a, {})[b] = v
        else:
            nested[k] = v
    return _merge(cfg, copy.deepcopy(nested))
