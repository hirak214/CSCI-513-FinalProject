# 4. System architecture

*Owners: Shubham Kulkarni (4.1, 4.2, 4.4, figure), Abhinav Vadhera (4.3). Draft by Shubham, Dec 6.*

Figure 4.1 shows the system. It has three parts: a simulator that owns all ground truth, three scout
drones that each run an onboard perception pipeline, and a coordinator drone. Scouts and the coordinator
talk only through a lossy channel model. One design rule underlies the rest: **perception and
coordination never read ground truth.** They receive only camera images, each drone's own noisy
navigation estimate, and messages. Ground truth reaches only the 10 Hz trace, the STL monitors and the
offline scorer. A unit test checks this rule (`tests/test_perception.py`, target T-PER-1).

![Figure 4.1: system architecture](../figures/architecture.png)

*Figure 4.1. Data flow. Solid arrows are what the onboard software sees; the dashed red path is ground
truth, which only the monitors and the scorer read.*

## 4.1 Simulator and scenario generation

**Why a custom simulator.** We need about 45 evaluation missions and at least 200 falsification runs per
specification. The research phase measured the alternatives (`docs/research/01-simulator.md`):
- Gazebo with HD cameras runs at about 1x real time and is not bit-deterministic with an asynchronous
  controller.
- gym-pybullet-drones takes 877 ms per 1280x960 camera frame and models a 27 g Crazyflie.
- Unity, Unreal/AirSim and Isaac Sim are not open source or need an NVIDIA RTX GPU stack we did not
  want to depend on.

We therefore wrote a 2.5D simulator in Python (numpy, OpenCV, shapely). A mission is a pure function of
the scenario file and the seed.

**Scenario generator** (`swarm/sim/scenario.py`). The inputs are map size, obstacle density, victim and
distractor counts, the number of no-fly zones (NFZs) and a seed. The three map sizes are:

| Map | Size (m) | Imagery | Victims | Distractors | NFZs |
|---|---|---|---|---|---|
| small | 240 x 360 | quarter of one LINZ tile | 8 | 8 | 1 |
| medium | 480 x 720 | one tile | 14 | 14 | 2 |
| large | 960 x 1440 | 2 x 2 tiles | 24 | 24 | 3 |

The generator produces:
- a 4 m coverage grid of free, obstacle and NFZ cells;
- convex NFZ polygons, rasterised onto the grid with a 5 m margin;
- rectangular obstacles (tall structures that scouts must not overfly);
- the set of *reachable cells*: free cells 4-connected to the launch pad. This is the one definition
  used both by the planners and by the coverage metric;
- victims and person-sized distractors on reachable, imaged ground, at least 8 m apart.

Every random draw comes from a separate numpy stream keyed by (seed, purpose): map, victims, dynamics,
navigation noise per drone, camera noise per scout, each radio link, faults. Python's `hash()` and set
ordering are never used. As a result:
- changing one module's random draws does not shift any other module's draws;
- two runs of the same configuration give a byte-identical trace, including under different
  `PYTHONHASHSEED` values (T-SIM-2, `tests/test_sim.py`).

**Ground imagery.** The ground texture is real post-disaster aerial photography: LINZ "Hawke's Bay –
Cyclone Gabrielle 0.1 m Aerial Photos (2023)", CC BY 4.0. Tiles are placed by their GeoTIFF tie points,
so the large map is a seamless 2 x 2 mosaic of flooded farmland, river channel, orchards and buildings.

**Drones** (`swarm/sim/dynamics.py`). Each drone is a kinematic point mass that tracks a commanded
velocity with a 0.6 s lag, |a| ≤ 4 m/s² and |v| ≤ 8 m/s, plus Ornstein–Uhlenbeck wind-gust
acceleration. Roll and pitch come from the horizontal acceleration and tilt the camera. This is a
mission-level model, not rotor dynamics. Our specifications concern trajectories (separation, NFZ
distance, coverage time), and the model's acceleration bound is what the separation argument in
section 5 relies on. Scouts fly at 40 m and the coordinator at 60 m.

**Navigation estimate** (team decision 3, "consumer GNSS + AHRS"):

| Term | Model (1-sigma) | Basis |
|---|---|---|
| GNSS horizontal | 2.12 m per axis, first-order Gauss–Markov, τ = 60 s, independent per drone | u-blox NEO-M8N, 2.5 m CEP |
| Barometric height | 0.5 m | BMP388 |
| Roll and pitch | 1.0° | VN-100 class, dynamic |
| Yaw | 2.0° (half constant per-drone bias, half white) | VN-100 class |

GNSS error is time-correlated, not white. Averaging frames from one pass therefore does not reduce it,
just as on real hardware (`docs/research/03-geotagging.md` section 3).

**Camera and compositor** (`swarm/sim/camera.py`). Every scout carries one nadir camera with these
properties:
- 1280 x 960 px, f = 1057 px (HFOV 62.4°);
- 3.78 cm/px and a 48 x 36 m footprint at 40 m;
- triggered by survey geometry: a new frame every 12 m of travel, about 67% along-track overlap.

Each frame is rendered from the *true* pose in two steps:
1. **Ground.** The orthophoto is warped with the exact plane-induced homography H = K [r₁ r₂ t].
2. **People and distractors.** Real aerial person crops from HERIDAL are warped into the image at their
   world positions at native camera resolution. These crops come from photos the detector never saw in
   training, validation or test (section 4.2). Person-sized distractor crops are added the same way:
   rocks, debris, bags, clothing.

Rendering then applies appearance matching:
- partial colour transfer toward the local background;
- a soft shadow aligned with the sun direction;
- down- and up-sampling of each crop so that it is no sharper than the 10 cm ground;
- whole-frame optical blur, seeded read noise and JPEG compression.

Distractors matter for two reasons:
- they make false positives realistic, which the false-victim limit in T-COORD-1 needs;
- they let us run a *shortcut test*: if the detector fired on "anything pasted", distractors would be
  detected as often as people. Section 8 reports the result.

Per-frame ground-truth boxes go to a side file (`gt_frames.jsonl`) that only the scorer reads.

**Radio** (`swarm/sim/comms.py`). Every directed link has its own seeded loss process:
- Bernoulli or Gilbert–Elliott burst loss;
- base delay plus uniform jitter, so messages can arrive out of order;
- a range gate;
- scheduled coordinator blackouts.

Neighbour positions used for collision avoidance come from simulated onboard sensing within 50 m, not
from this channel. A comms-loss experiment therefore stays a comms experiment and does not turn into a
collision experiment.

**Fault injection.** A scout can be killed at a chosen time. Per team decision 2 the default failure is
"lands and leaves the airspace". A "silent drifting scout" mode is kept for falsification.

**Trace** (`swarm/sim/trace.py`). The simulator logs a 10 Hz trace with the schema agreed with the
formal-methods side (`docs/research/05-formal.md` section 5): positions, velocities, alive flags,
pairwise separation, signed NFZ distance, coverage, fault and comms signals. It also writes an event log
and run metadata (configuration, seed, git hash, trace SHA-256).

Two signals are logged so that sampling cannot hide a violation:
- **Separation.** Physics runs at 20 Hz. Between substeps each drone moves on a straight line, and we
  log the exact closest-point-of-approach distance over each 0.1 s interval, not the distance at the
  sample instant. Within the model, the logged separation is therefore a lower bound on the continuous
  separation, and a positive robustness value for the separation formula in section 5 is sound for
  the simulated trajectory. Plain 10 Hz sampling could overstate separation by up to
  v_rel·Δt/2 = 16 m/s · 0.1 s / 2 = 0.8 m.
- **NFZ distance.** We log the minimum over each substep segment; any segment that crosses an NFZ is
  logged as negative and also raises an `nfz_violation` event.

**Speed** (T-SIM-4):

| Mode | Measured speed | Use |
|---|---|---|
| Fast (`--no-frames`) | the full 45-mission matrix in {{sim:fast_matrix.wall_total_s|.0f}} s on {{sim:fast_matrix.workers}} workers | falsification |
| Rendered + detector | the full 45-mission matrix in {{sim:frames_matrix_45_runs_min|.0f}} min on {{sim:frames_matrix.workers}} workers (T-SIM-4: < 180 min, {{sim:T_SIM_4_pass}}) | perception evaluation |

In fast mode the image and detector are replaced by a detection sensor model *measured* from the real
detector on tuning seeds (team decision 6; section 4.2). All perception numbers in this report come
from rendered frames and the real detector.

## 4.2 Scout drones: flight, vision-based person detection, tags

Each scout runs three onboard components: a detector, a geotagger and tagger, and a flight/task
controller.

**Detector** (`swarm/perception/detector.py`).
- Model: YOLO11 fine-tuned by us on HERIDAL, a real wilderness search-and-rescue dataset of nadir drone
  photos taken at 40–65 m.
- Data split by photo: 75% training, 10% validation (the confidence threshold is chosen here), and 15%
  held back as the simulator's crop pool. The crop pool is split again into tuning and held-out halves.
  The official 101-photo test split is used once, for the real-world number in section 8.
- Training uses 1024 px tiles at native resolution with rotation and flip augmentation. Because the sim
  camera resolves people at about the same pixel size as HERIDAL (people are 40–100 px), a full sim
  frame is run at 1280 px without slicing.
- Its only input is the image (`__call__(self, image_bgr)`; enforced by a test).

**Geotagging** (`swarm/perception/tagger.py`, `swarm/geometry.py`). For each detection:
1. The box centre (u, v) is back-projected through the pinhole model, using the scout's
   *estimated* pose, to the ground plane: d = R_wc K⁻¹[u v 1]ᵀ, P = C + s·d with s = (z_g − C_z)/d_z.
2. A first-order covariance Σ = J diag(σ²) Jᵀ is computed over the eight inputs
   (C_x, C_y, C_z, roll, pitch, yaw, u, v). The research phase checked that this covariance is
   statistically consistent: normalised error ≈ 1.96 against an ideal 2.0.

**Per-look tags** (Stage A of `docs/research/03-geotagging.md` section 6). The same person appears in
several consecutive frames, so the scout first merges its own sightings:
1. Associate each detection with an open tracklet: Mahalanobis gate χ²₂(0.99) = 9.21 on the covariance
   *without* the GNSS term (GNSS error is common to the whole pass), solved with the Hungarian
   algorithm, followed by a static Kalman update.
2. Close a tracklet once it has not been seen for 3 s. Emit one **Tag** whose covariance adds the
   GNSS term back once.
3. Set the tag's **confidence** from logistic regression on (logit of mean detector score, hit ratio,
   log hit count), fitted on tuning seeds only. Confidence is a probability in [0, 1] (T-PER-4).
4. Batch footprint polygons into **LookCoverage** messages, so the coordinator can use "looked here and
   saw nothing" as negative evidence.

One tag per look rather than one per frame cuts traffic over the lossy channel. Scouts keep un-ACKed
tags and resend them every second (store and forward), so tags found during a blackout are delivered
when the link returns.

**Flight.** Scouts receive velocity-level control from their controller (section 4.3). The baseline
controller in `swarm/coordination/baseline.py` gives each scout a static sector with boustrophedon
lanes 36 m apart (80% of the 48 m across-track footprint). Every lane leg and transit is a shortest
path over reachable cells, so the planned path never enters an NFZ or obstacle cell. This baseline is
the "static allocation, no reassignment" comparison system for section 7.

## 4.3 Coordinator: tag merging, coverage tracking, task assignment

*To be written by Abhinav and Hirak.* Interface the simulator expects (`swarm/sim/engine.py`):
`step(t, nav, inbox) -> (velocity command, [(scout id, message)])`, `heartbeat(t, seq)`,
`trace_signals(t)` (fault_det, orphans, orphan_age, link_age_max, declared_failed_*) and
`final_victims()`.

## 4.4 Interfaces between simulation, detection and search

All messages are frozen dataclasses in `swarm/interfaces.py`, serialised as JSON.

| Message | Direction | Rate | Key fields |
|---|---|---|---|
| `Frame` | simulator → scout perception | per trigger (every 12 m) | image, `NavEstimate` (x, y, z, roll, pitch, yaw), frame id, look id. No ground truth |
| `Detection` | detector → tagger | per frame | box (x1, y1, x2, y2), raw score |
| `Tag` | scout → coordinator | one per look; resent until ACK | tag id, estimate (x, y), 2x2 covariance, GNSS sigma, calibrated confidence, hit counts, first/last time, look/task id |
| `LookCoverage` | scout → coordinator | every 10 s per scout | footprint polygons imaged in that window |
| `Telemetry` | scout → coordinator | 5 Hz (heartbeat) | estimated position and velocity, status, task id, path index, epoch |
| `Heartbeat` | coordinator → scouts | 5 Hz | epoch, station position |
| `Task` / `TaskAck` | coordinator ↔ scout | on (re)assignment, resent until ACK | type (search, confirm, rtl), waypoints, epoch, deadline |
| `Ack` | coordinator → scout | per Tag | tag id |
| trace row | simulator → monitors | 10 Hz | see section 5 and `docs/research/05-formal.md` section 5 |

**Run command** (T-SIM-1):

```bash
python -m swarm.sim.run --config medium --seed 1003 --out runs/m1003 --kill s1 --kill-time 300
```

The command writes the following files to the output folder:
- `trace.csv`
- `events.jsonl`
- `tags.jsonl`
- `detections.jsonl`
- `gt_frames.jsonl`
- `coverage.npz`
- `meta.json`
- `score.json`

`python -m swarm.sim.overview <run>` draws the mission map.
