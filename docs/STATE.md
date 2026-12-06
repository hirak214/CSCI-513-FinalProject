# Project state (for resuming in another session)

Last updated: 2026-12-06 afternoon, by Shubham's local Claude Code session (Windows, RTX 4070 Ti SUPER), branch `shubham/sim-perception`.

## How to resume on a local machine

```bash
git clone https://github.com/hirak214/CSCI-513-FinalProject.git
cd CSCI-513-FinalProject
claude
```

Then follow `docs/HANDOFF.md` (complete handoff, written at the end of the research phase).

## Working rules (from the user)

- Claude acts as coordinator. Specialist subagents do the work and report only to the coordinator; they do not talk to each other.
- Targets in `docs/TARGETS.md` were locked before research. They are never lowered to match results; misses lead to change requests to the owning agent, or are reported honestly. Only the team can change a target, via its change log.
- The coordinator verifies every agent's work from real outputs (images, logs, metrics), not from the agent's summary.
- No invented facts or sources. Reuse existing open-source tools and data where they fit.
- Real-world validity matters: perception must be trained and tested on real aerial person / SAR data, not only simulated imagery.
- Every AI contribution is recorded in `AI_LOG.md` (course rule).

## Key dates

- Team presentation: before Dec 10, 2026 (exact date to be confirmed; the team did not present on Dec 1).
- Dec 10, 2026: hard deadline for the final report. Team aim: finish everything by Dec 7.

## Phase 1: research (done; plan in docs/PLAN.md)

| # | Area | Report | Status |
|---|---|---|---|
| 01 | Simulator platform (incl. macOS Apple Silicon support) | `docs/research/01-simulator.md` | done |
| 02 | Real aerial person / SAR datasets, detectors, training cost (CPU and Mac MPS) | `docs/research/02-perception-data.md` | done |
| 03 | Geotagging: pixel + camera model + drone pose to ground; tolerance table; tag fusion | `docs/research/03-geotagging.md` | done |
| 04 | Swarm coordination: roles, coverage, allocation, comms, failures, separation | `docs/research/04-coordination.md` | done |
| 05 | Formal methods: STL tools, specs, falsification, course alignment | `docs/research/05-formal.md` | done |
| 06 | Dashboard, slide deck, narrated video pipeline | `docs/research/06-dashboard-video.md` | done |
| 07 | Related work, course info, verified references | `docs/research/07-related-work.md`, `references.bib` | done |

Prototype code, result files and key plots from the research agents are in `spikes/` (see `spikes/README.md`).

## Phase 2: build (not started as of 2026-12-06)

All team decisions are made (`docs/PLAN.md` section 9). The build runs in a local Claude Code session
on the Mac, in `~/Developer/USC/CSCI-513-FinalProject`, following `docs/BUILD_PLAN.md`.

### Simulation + perception branch (`shubham/sim-perception`, Shubham's areas)

Built and tested (14 tests pass, `pytest tests/`):
- `swarm/sim/`: 2.5D simulator on LINZ Cyclone Gabrielle orthophotos, HERIDAL compositing, kinematic
  flight, consumer GNSS/AHRS noise, lossy comms, faults, 10 Hz trace, scoring. Deterministic across
  PYTHONHASHSEED. Fast mode: 45-run matrix in 111 s (tuning seeds, baseline coordinator).
- `swarm/perception/`: YOLO11 detector wrapper, geotagging with covariance, per-look tag fusion,
  calibrated confidence. Perception never imports the simulator (unit test).
- `swarm/coordination/baseline.py`: static-sector baseline only. The real coordinator is Hirak's and
  Abhinav's; the interface is in the docstring of `swarm/sim/engine.py`.
- `swarm/evaluation/`: run_matrix, shortcut_test, fit_sensor_model, perception_report, sim_report.
- Report: `report/sections/*.tmpl.md` filled by `report/fill_numbers.py` from `results/*/summary.json`.
  Slides: `report/slides/make_slides.py`.

Results (Dec 6, all produced by scripts; numbers in `results/*/summary.json`):
- T-PER-2 PASS: HERIDAL official test split (101 photos, evaluated once) AP50 0.751, P 0.801 / R 0.715
  at the validation-chosen threshold 0.367. Detector: YOLO11-s, two-stage fine-tune, chosen on val.
- T-PER-3 PASS: held-out sim (45 missions, seeds 1000-1004) per-look tag geotag median 2.35 m.
- T-PER-4 PASS: all 18,269 held-out tags have confidence in [0, 1].
- T-SIM-4 PASS: 45 rendered + detector missions in 18.7 min (4 workers).
- Finding: detection drops on simulated frames (people ~40 px vs ~66 px in HERIDAL). Scout per-frame
  threshold 0.2 chosen on tuning seeds; ~68% of victims reach a true tag in one look; ~400 tags per
  mission, 3% real; calibrated confidence max 0.39. The static-sector baseline (report if one tag
  >= 0.5) therefore reports no victims. **The real coordinator must fuse evidence across tags and
  looks and use confirmation looks (T-COORD-1, T-COORD-3).**
- Fitted perception files are committed in `configs/perception/` (loaders fall back to them).
  Detector weights are not in git; share separately for rendered-frame runs.

Team settings (agreed by email with Hirak Desai, 2026-12-06): T_max 240 / 710 / 2460 s (measured on
Hirak's stack with the PLAN section 5 rule), held-out seeds 1001-1005, failure levels none / low (10%
loss + 10 s blackout, no kill) / high (30% loss + 30 s blackout + one scout killed), separation spec 2 m
(controllers keep 5 m). Configs on this branch now match. The team's 45-run evaluation matrix runs on
Hirak's stack. Note: the held-out runs in `results/` on this branch were made earlier with provisional
settings (seeds 1000-1004, T_max 400/900/3000, a kill at both fault levels); the perception numbers
(geotag error, detection, timing) do not depend on those settings. Both detectors were scored once on
the HERIDAL test split (this branch: YOLO11s/1024, AP50 0.751; Hirak's: YOLO11n/640, AP50 0.78); the
team picks one on shared validation photos and reports both.

## Next steps

1. Clone into `~/Developer/USC` on the Mac and start Claude Code there (`docs/HANDOFF.md` section 0).
2. Step 0-1 of `docs/BUILD_PLAN.md`: set up the environment, download HERIDAL, start YOLO11n training.
3. Steps 2-11 with the build agents (`docs/HANDOFF.md` section 6).

## Open questions for the team

- Exact presentation date.
- Source of the 15-page report limit (not found on the public course site).
