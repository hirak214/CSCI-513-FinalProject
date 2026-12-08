# Heterogeneous UAV Swarm for Simulated Search and Rescue

CSCI 513 (Autonomous Cyber-Physical Systems), USC, Fall 2026.

Team: Hirak Desai, Jaanaki Dave, Abhinav Vadhera, Shubham Kulkarni, Skyler Wang.

Three scout drones search a simulated disaster area and use a person detector to tag victims with a
location and confidence score. A coordinator drone merges duplicate tags, tracks which area has been
covered, and assigns follow-up search or confirmation tasks. Safety and liveness requirements
(minimum separation, time to coverage, no-fly zones, recovery from comms loss or a scout failure)
are written in Signal Temporal Logic and tested by searching for violating scenarios. Simulation
only, open-source tools only.

## Status (2026-12-06)

Built and running end to end on a Mac (CPU only for the simulator; detector trained on Apple MPS).

| Part | State | Where |
|---|---|---|
| Simulator | 4 drones on real LINZ aerial photos, pasted HERIDAL people, rendered 1280 x 960 cameras, faults (packet loss, blackout, scout kill) | `swarm/sim` |
| Detector | YOLO11n on 640 px HERIDAL tiles, exported to ONNX. Scored once on the 101 HERIDAL test photos at the threshold picked on val: AP50 0.779, precision 0.79, recall 0.76 | `training/`, `results/detector_test.csv` |
| Perception in the sim | ONNX detector on camera frames, geotagging, tracking, calibrated confidence (fitted on tuning seeds only) | `swarm/perception`, `swarm/experiments/fitted/` |
| Coordination | sectors, tag fusion, confirmation re-looks, heartbeat failure detection and reassignment, CBF separation filter, no-fly-zone planning | `swarm/coordination` |
| Formal methods | STL specs monitored with RTAMT (checked against a numpy reference); falsification with PSY-TaLiRo + Optuna TPE vs random on the real simulator; defects found, fixed and re-falsified | `swarm/formal`, `results/falsification*` |
| T_max | 1.1 x slowest no-fault time to 95 % coverage on tuning seeds 0-4, rounded up: small 240 s, medium 710 s, large 2460 s | `swarm/experiments/t_max.json` |
| Held-out evaluation | Done. 45 runs (3 map sizes x 3 failure levels x seeds 1001-1005), config frozen before the first run. Separation and no-fly zones held in 45/45 runs, every run met its coverage rule; pooled no-fault victim recall 0.17, false-victim rate 0.26 (simulation) | `results/matrix.csv`, `results/plots/`, `swarm/experiments/config.toml` |
| Report, slides | Results, analysis and conclusion written; 15-slide deck built. Every number in the report is checked against the result CSVs by `make report-check`. Still needed from the team: author names, per-member contributions and AI statements, 5 references | `docs/report/`, `docs/slides/` |
| Demo | One small-map mission with a scout failure, trained detector (tuning seed 0, demo only): `make demo` writes `runs/demo/demo.mp4` (not in git) | `swarm/demo` |

All simulator numbers are simulation results. Running status and open items: `docs/STATE.md`.
Requirements: `docs/TARGETS.md` (v2, 2026-12-05: course requirements and pitch scope only, no
pass/fail accuracy bars).

## Setup

Python 3.12 (RTAMT and PSY-TaLiRo do not import on 3.13). Two virtual environments:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python -r requirements-train.txt
```

`.venv` runs the simulator, perception runtime, coordination, monitors, falsification, figures and
tests. `.venv-train` is only for training and scoring the detector.

Data and weights are not in git (`/data` is ignored). Download steps: `docs/HANDOFF.md` section 5.
The ONNX detector the evaluation expects is `data/weights/heridal_y11n_640.onnx`; its sha256 is
pinned in `swarm/experiments/config.toml`.

## Commands

```bash
make check      # unit tests + monitors on sample traces + report numbers vs result CSVs
make demo DEMO_FLAGS="--perception onnx --fitted"   # one small mission with a scout failure -> runs/demo/demo.mp4
make calibrate  # T_max on tuning seeds -> swarm/experiments/t_max.json
make eval       # held-out matrix -> results/matrix.csv, results/plots/
make falsify    # real-simulator falsification -> results/falsification*.csv
make figures    # report and slide figures -> results/figures/
```

`python scripts/verify_plan.py` checks the done condition of every work stream in `docs/FINAL_PLAN.md`.

## Repository

| Path | Contents |
|---|---|
| `swarm/sim` | Simulator: scenarios, imagery, compositor, cameras, sensors, comms, faults, trace output |
| `swarm/perception` | ONNX detector runtime, geotagging, tracker, confidence calibration |
| `swarm/coordination` | Coordinator and scout logic, tag store, heartbeat, CBF, path planning |
| `swarm/formal` | STL specs, monitors, falsification, counterexample replay |
| `swarm/experiments` | Frozen eval config, T_max calibration, matrix runner, scoring, report-number checker |
| `swarm/figures`, `swarm/demo` | Figure scripts and the demo video renderer |
| `swarm/tests` | Tests (`make test`) |
| `training/` | HERIDAL prep, crop extraction, SAHI evaluation, detector CSV |
| `results/` | Generated result CSVs, summaries and figures |
| `docs/FINAL_PLAN.md` | Work streams and their script-checked done conditions |
| `docs/TARGETS.md` | Course requirements and project scope (v2) |
| `docs/STATE.md` | Running status and open items |
| `docs/report/`, `docs/slides/` | Report draft and slide deck (with their build scripts) |
| `docs/explainer/` | One-page project explainer |
| `docs/media/` | Presentation screenshots, one folder per topic; gallery with captions in `docs/media/index.md` (videos not in git) |
| `docs/BUILD_PLAN.md`, `docs/PLAN.md`, `docs/HANDOFF.md` | Build plan, detailed plan and team decisions, setup |
| `docs/research/` | Research notes behind each decision, and `references.bib` |
| `spikes/` | Prototype code from the research phase (reference only) |
| `AI_LOG.md` | Record of AI tool use, as the course requires |

## Data and licences

- Ground imagery: LINZ, Hawke's Bay Cyclone Gabrielle 0.1 m aerial photos (2023), CC BY 4.0.
- Person detection data: HERIDAL (reported as CC BY 3.0), downloaded separately.
