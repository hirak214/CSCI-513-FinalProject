"""Shared data formats between simulation, perception and coordination.

Owner: simulation (Shubham Kulkarni). Coordination and formal code import from here; change a field
only after telling the other owners, because traces and tests depend on it.

Conventions
- World frame: local ENU, metres (x East, y North, z Up). Origin = south-west corner of the map.
- Body frame FLU; camera frame OpenCV optical (x right, y down, z along the optical axis).
- Time: simulation seconds from the takeoff command (t = 0).
- Every message is a frozen dataclass and serialises to JSON with `to_dict`.

Schemas follow docs/research/03-geotagging.md section 8 (Tag, LookCoverage),
docs/research/04-coordination.md section 4.2 (Telemetry, Heartbeat, Task, TaskAck, Ack) and
docs/research/05-formal.md section 5 (trace columns, events).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Literal, Optional

import numpy as np

SCHEMA_VERSION = 1

SCOUT_IDS = ("s0", "s1", "s2")
COORD_ID = "c"
DRONE_IDS = SCOUT_IDS + (COORD_ID,)


class Status(str, Enum):
    IDLE = "IDLE"
    TAKEOFF = "TAKEOFF"
    TRANSIT = "TRANSIT"
    SWEEP = "SWEEP"
    CONFIRM = "CONFIRM"
    HOLD_NO_LINK = "HOLD_NO_LINK"
    RTL = "RTL"
    LANDED = "LANDED"
    FAILED = "FAILED"


def _to_dict(obj) -> dict:
    d = asdict(obj)
    for k, v in d.items():
        if isinstance(v, Enum):
            d[k] = v.value
    d["msg"] = type(obj).__name__
    return d


class Msg:
    """Mixin: JSON-friendly dict and the sender id used by the comms channel."""

    def to_dict(self) -> dict:
        return _to_dict(self)

    @property
    def src(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError


# --------------------------------------------------------------------------- perception -> scout
@dataclass(frozen=True)
class NavEstimate:
    """The drone's own navigation estimate (GNSS + baro + AHRS), NOT ground truth.
    This is the only pose perception is allowed to see (T-PER-1, T-PER-3)."""
    x: float
    y: float
    z: float           # height above the ground plane, from baro
    roll: float        # rad, intrinsic Z-Y-X Euler (yaw, pitch, roll)
    pitch: float
    yaw: float


@dataclass(frozen=True)
class Frame:
    """One downward camera frame as delivered to perception. Contains no ground truth."""
    scout_id: str
    frame_id: int
    t: float
    image: Optional[np.ndarray]   # HxWx3 uint8 BGR; None in --no-frames mode (sensor-model detections instead)
    nav: NavEstimate
    width: int
    height: int
    look_id: str                  # survey lane or task id the scout was executing


@dataclass(frozen=True)
class Detection:
    """Detector output in pixel space."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float                  # raw detector score in [0, 1]

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))


# --------------------------------------------------------------------------- scout -> coordinator
@dataclass(frozen=True)
class Tag(Msg):
    """One tag per look (per-scout tracklet), scout -> coordinator. T-PER-4: confidence in [0,1]."""
    schema_version: int
    tag_id: str                   # f"{scout_id}-{seq}", unique, used to drop duplicates over lossy comms
    scout_id: str
    look_id: str
    task_id: Optional[str]
    t_first: float
    t_last: float
    frame: Literal["ENU"]
    est_x: float
    est_y: float
    est_z: float
    cov_xx: float
    cov_xy: float
    cov_yy: float
    sigma_gps_m: float
    confidence: float             # calibrated P(real person | this look)
    det_score_mean: float
    det_score_max: float
    n_hits: int
    n_frames_in_view: int
    altitude_agl_m: float
    geotag_method: Literal["flat", "dem"]

    @property
    def src(self) -> str:
        return self.scout_id


@dataclass(frozen=True)
class LookCoverage(Msg):
    """Ground footprints a scout imaged during one look window; gives the coordinator negative evidence."""
    scout_id: str
    look_id: str
    t_start: float
    t_end: float
    altitude_agl_m: float
    footprint_polys: tuple = field(default_factory=tuple)   # tuple of ((x,y),(x,y),(x,y),(x,y)) in ENU

    @property
    def src(self) -> str:
        return self.scout_id


@dataclass(frozen=True)
class Telemetry(Msg):
    """Scout -> coordinator at 5 Hz; doubles as the heartbeat (timeout 3 s). Position is the nav estimate."""
    drone_id: str
    timestamp: float
    seq: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    status: Status
    task_id: Optional[str]
    path_index: int
    battery: float
    epoch: int = 0

    @property
    def src(self) -> str:
        return self.drone_id


@dataclass(frozen=True)
class TaskAck(Msg):
    task_id: str
    epoch: int
    drone_id: str
    timestamp: float
    accepted: bool

    @property
    def src(self) -> str:
        return self.drone_id


# --------------------------------------------------------------------------- coordinator -> scouts
@dataclass(frozen=True)
class Heartbeat(Msg):
    drone_id: str
    timestamp: float
    seq: int
    epoch: int
    station_x: float
    station_y: float

    @property
    def src(self) -> str:
        return self.drone_id


@dataclass(frozen=True)
class Task(Msg):
    """Coordinator -> scout. `waypoints` is the path the scout should fly (ENU, metres)."""
    task_id: str
    epoch: int
    type: Literal["search", "confirm", "rtl", "hold"]
    assigned_scout: str
    waypoints: tuple              # ((x, y, z), ...)
    target_xy: Optional[tuple] = None   # for confirm tasks
    target_track_id: Optional[str] = None
    deadline: Optional[float] = None
    issued_at: float = 0.0
    sender: str = COORD_ID

    @property
    def src(self) -> str:
        return self.sender


@dataclass(frozen=True)
class Ack(Msg):
    tag_id: str
    sender: str = COORD_ID

    @property
    def src(self) -> str:
        return self.sender


# --------------------------------------------------------------------------- local sensing (not over comms)
@dataclass(frozen=True)
class NeighbourState:
    """Neighbour position/velocity from onboard local sensing within range (not the lossy channel).
    See docs/research/04-coordination.md section 4.1: collision avoidance must not depend on comms."""
    drone_id: str
    t: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float


@dataclass(frozen=True)
class VelocityCommand:
    """What a scout/coordinator controller asks the flight controller for (ENU, m/s)."""
    vx: float
    vy: float
    vz: float


# --------------------------------------------------------------------------- events and trace
@dataclass(frozen=True)
class Event:
    t: float
    type: str          # scout_fail, hb_timeout, reassigned, task_assigned, tag_created, tag_confirmed,
                       # blackout_start, blackout_end, nfz_violation, frame, landed, ...
    actor: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"t": round(self.t, 3), "type": self.type, "actor": self.actor, "details": self.details}


PAIRS = tuple((a, b) for i, a in enumerate(DRONE_IDS) for b in DRONE_IDS[i + 1:])


def trace_columns() -> list[str]:
    """Column order of the 10 Hz trace CSV (docs/research/05-formal.md section 5)."""
    cols = ["t"]
    for d in DRONE_IDS:
        cols += [f"x_{d}", f"y_{d}", f"z_{d}", f"vx_{d}", f"vy_{d}", f"vz_{d}", f"alive_{d}"]
    idx = {d: i for i, d in enumerate(DRONE_IDS)}
    for a, b in PAIRS:
        cols.append(f"sep_{idx[a]}{idx[b]}")
    for d in DRONE_IDS:
        cols.append(f"nfz_sd_{d}")
    cols += ["cov", "fault_det", "orphans", "orphan_age", "blackout", "pkt_loss", "link_age_max",
             "since_blk_end"]
    for s in SCOUT_IDS:
        cols += [f"declared_failed_{s}", f"truly_failed_{s}"]
    return cols
