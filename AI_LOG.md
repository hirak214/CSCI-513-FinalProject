# AI-use log

CSCI 513 allows AI tools if their use is declared and explained. This log records what AI agents
produced in this repo, so each team member can review and defend it.

| Date | Agent / role | What it produced | Reviewed by |
|---|---|---|---|
| 2026-10-31 | Coordinator (Claude Code) | `docs/TARGETS.md` acceptance targets, written before research or code | |
| 2026-10-31 | Research agents x7 (Claude Code subagents) | `docs/research/01` to `07` and `references.bib`: simulator, datasets/detectors, geotagging, coordination, formal methods, dashboard/video, related work. Hands-on spikes run in the cloud container; coordinator checked each report's images and metrics | |
| 2026-10-31 | Coordinator (Claude Code) | `docs/PLAN.md` build plan synthesised from the research reports | |
| 2026-10-31 | Coordinator (Claude Code) | `docs/HANDOFF.md`, `CLAUDE.md`, `.gitignore`, `spikes/` (research prototypes copied from the cloud session) | |
| 2026-12-06 | Coordinator (Claude Code, cloud) | Recorded team decisions (asked as multiple-choice questions, answered by Hirak Desai) in `docs/PLAN.md` §9 and `docs/HANDOFF.md`; wrote `docs/BUILD_PLAN.md` (simple build plan and order); updated `CLAUDE.md` and `docs/STATE.md` dates and status | |
| 2026-12-06 | Claude Code (Opus 5.5), local session on Shubham's Windows PC (RTX 4070 Ti SUPER) | Branch `shubham/sim-perception`: `swarm/interfaces.py`, `swarm/geometry.py`, `swarm/config.py`, `swarm/sim/*` (scenario generator, LINZ mosaic, camera renderer + compositor, kinematic fleet + nav noise, comms channel, fault injection, 10 Hz trace, scoring, overview plot), `swarm/perception/*` (YOLO detector wrapper, geotag + per-look tagger), `swarm/coordination/baseline.py` (static-sector baseline only), `swarm/evaluation/*` (matrix runner, shortcut test, sensor-model/calibration fit, perception report), `training/*` (HERIDAL split/tiling, crop extraction, CUDA training, evaluation adapted from the spikes), tests, architecture figure, report section 4 draft. Shubham directed the work and reviews every result file. | Shubham Kulkarni |
