# Project state (for resuming in another session)

Last updated: 2026-12-06 (all streams S1-S10 DONE per scripts/verify_plan.py; held-out eval, figures, slides and report filled; pushed to main via PR #3), by the coordinating agent.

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

## Phase 2: build (in progress, local Mac session, worktree branch `claude/project-decisions-review-97e3e6`)

Verified by the coordinator this session (commands rerun, outputs looked at):

| Area | Where | Evidence |
|---|---|---|
| Shared formats | `swarm/interfaces.py` | schema tests pass |
| Data | `data/` (git-ignored; symlink in worktrees) | HERIDAL 1,546 trainval / 101 test; splits val 95, croppool 104, train 786 labelled photos, test 101; 0 overlap. 11,603 train / 1,500 val tiles at 640 px. LINZ tiles 3512, 3513, 3612, 3613 (adjacency checked from GeoTIFF tiepoints) |
| Sim crops | `data/crops/person` (262), `data/crops/distractor` (200) | all from croppool photos, none from train/val/test; person-tight grabCut masks |
| Simulator | `swarm/sim` | one command runs 4 drones; trace sha256 identical across reruns and PYTHONHASHSEED; large map uses the real 2x2 mosaic |
| Perception runtime | `swarm/perception` | ONNX CPU detector (tiled ~100 ms/frame, one-pass ~53 ms, dev COCO model); geotag Monte Carlo 95.1% inside 95% ellipse, median 2.75 m (simulation) |
| Coordination | `swarm/coordination` | runs in the sim via `--controller swarm.coordination.sim_adapter:make_controller`; medium seed 2 high fault: kill 282.0 s, declared 285.0 s, coverage 1.0, all applicable STL specs pass |
| Formal / eval | `swarm/formal`, `swarm/experiments`, `Makefile` | RTAMT == numpy reference on every spec; report-number checker self-test passes; falsification so far on a TOY model only |
| Tests | `swarm/tests` | 159 passed |
| Detector training | `runs/heridal_y11n_t640` | YOLO11n, 640 tiles, 80 epochs, patience 15, started 18:25, ~5.3 min/epoch, expected done ~01:40 Dec 6. YOLO11s projected ~11 h, over the 8 h rule |

Requirements cut on 2026-12-05: `docs/TARGETS.md` v2 keeps only course requirements and the pitch scope (no Linux/Docker check, no accuracy bars, no run minimums, no dashboard or explainer video). Course documents: `docs/course/presentation_rubric.pdf`, `docs/course/final_report_template.pdf`.

Not done yet: perception not wired into sim missions (no victims scored in the sim); evaluation runs; real-sim falsification; HERIDAL test-split evaluation; slides and recorded 10-minute talk (students narrate; no AI voice); report.

## Next steps

Streams S1-S10 and their done checks: `docs/FINAL_PLAN.md`, run `.venv/bin/python scripts/verify_plan.py`.
Presentation media is collected every 10 min into `docs/media/` (gallery `docs/media/index.md`, captions + source + numbers per item; binaries git-ignored, rebuild with `python scripts/media_collector.py collect`). Training timelapse: `python scripts/media_collector.py timelapse`.
Open items found by stream agents (coordinator to handle):
- 2026-12-06 16:10: S6 DONE. results/matrix.csv 45 held-out runs (SIMULATION). Separation and NFZ pass 45/45; every run meets its coverage rule (coverage_ok 45/45; cov_final 1.0 except large none/low s1005 at 0.9995); no-fault runs reach 95 % by T_max. Pooled no-fault victim recall 0.173, false-victim rate 0.257 (swarm.experiments.numbers). Detection-time spec fails in 2/15 high-fault runs (small_high_s1004, medium_high_s1004): scout killed inside the 30 s blackout, declared ~3 s after it ended; same mechanism as the falsification counterexample 'detection masked by blackout'. Report as a spec limitation.
- Dashboard no longer prints v1 target IDs (swarm/experiments/dashboard.py). Figure 08b legend moved below the axes.
- 2026-12-06 11:55 (corrected 16:40 after all 45 runs): none and low give identical victim scores on 12 of 15 seed pairs and identical t95 on all 15; they differ slightly on small s1002, large s1002, large s1004. Earlier note (medium only): medium held-out victim scores are identical for failure levels none and low (same seed). Checked: not a wiring bug; low runs have blackout and link-outage events and different trace.csv/tags.jsonl hashes (medium_none_s1001 vs medium_low_s1001), the 10% loss + 10 s blackout just never change which victims get confirmed. Say so in the report.
- 2026-12-06 10:45, held-out eval in progress, config frozen (not changed after this). First two small held-out runs report few victims (s1001: 4 reported, recall 0.2, precision 1.0; s1003: 6 reported, recall 0.25, precision 0.83; SIMULATION). Tuning-seed fit runs reported 15-18 per small run (recall 0.35-0.55). Two known differences, both decided before any held-out run: (a) the fitted Platt confidence model is applied in eval (base rate 0.20 pushes confidences down, fewer tracks reach report_p 0.5); (b) small map only: eval missions ended at 360-452 s while small fit runs ran to 510-542 s (medium: fit runs 997-1073 s, eval 1065 s, so (b) does not explain medium; corrected 16:55 from runs/fit/tiled_camera traces and matrix t_end_s). confirm_min_conf / report_p were not re-tuned with the fitted model on tuning seeds. Do NOT retune now; explain in the report as a precision/recall trade-off and limitation.
- 2026-12-06 (Skyler, branch `skyler/coord-ablation`, rebased on 46d8ceb, not merged): coordination ablation with the fitted sensor model (`results/ablation/`, report section 6.7; Analysis/Limitations now 6.8/6.9). Held-out, high faults: B0 (no reassignment) coverage at 1.5 x T_max below dynamic in 15/15 pairs, 5/5 seeds (seed-level sign test p = 0.0625); B1 identical to B0. Not comparable with the ONNX matrix. Note for the matrix too: one seed shares its fault draw across map sizes (both detection violations are seed 1004).
- S4: `eval_person.py` now also writes `pr_curve.csv`. Still to do: write `results/detector_test.csv` from `runs/test_eval/metrics.json` (stats_check reads CSV only) and a PR-curve CSV `runs/test_eval/pr_curve.csv` for figure 07a; add `--csv detector=` to `make report-check`.
- RESOLVED: HERIDAL split counts. `splits.json` lists all photos (val 154, croppool 154, train 1238, test 101); `heridal_prep.py convert` skips photos with no labelled person (empty annotation stubs), leaving 95 / 104 / 786 photos with people on disk; all 101 test photos are kept. Report both, with that reason.
- FIXED 2026-12-05: missions with perception never finished. New rules in `swarm/coordination/params.py` (no confirm detours while sweeping, `confirm_min_conf` 0.35, `confirm_drain_s` 240 s); 20/20 tuning runs end by controller_done. Re-check floor and window on tuning seeds once the HERIDAL detector is fitted (precision spread grew, worst medium s3 high 0.645, simulation, stand-in params).
- Full-pipeline geotag covariance is optimistic (75.9 % inside the 95 % ellipse on the dev-model run; Monte Carlo gives 95.1 %); redo with the HERIDAL model and report as a limitation.
- DONE 2026-12-06: Makefile `DEMO_FLAGS` default is `--perception onnx --fitted`; runs/demo/demo.mp4 rendered with the trained model (seed 0, tuning seed, demo only).
- Falsification uses the stand-in detector (`run_scenario_sensor`), not the fitted sensor model; the safety specs it targets do not depend on detection quality. State this in the report.
- Falsification campaigns straddled the 21:06-21:20 coordination fix: agent told to move old outputs to `runs/falsify_real_pre_fix/`, key the cache by a code hash and rerun.
- S3 DONE (clean run, code 56f260ebdad9abb3): falsified nfz (failed scout flies home through NFZs in silent-drift mode: outside controller authority, sim models it as lost-link return to launch; report recommends an onboard geofence), detection (failure masked by blackout: not observable), separation (real CBF defect vs uncontrolled neighbour) and no_false_failure (real heartbeat defect after short blackouts). Fix + re-falsification running into `runs/falsify_real_postfix/` (before results kept). `make falsify` still defaults to the toy sim: point it at `swarm.formal.sim_adapter` before the final run.
- Report and slides need team member names and per-member contributions (team input).
- `no_false_failure` will be falsified by any blackout longer than the 3 s heartbeat timeout: a known limit of the spec, framed as such in the report.



1. When training ends: pick threshold on val photos (eval_person.py SAHI), then evaluate ONCE on the 101 test photos and report AP50, precision, recall. Export ONNX for the sim.
2. Wire perception into sim missions (`onnx_perception` in `swarm/coordination/sim_adapter.py`); add a look flush (`max_look_s`) to the tracker; fit the sensor model and confidence calibration on tuning seeds only.
3. Decide detector mode in the sim (tiled vs one-pass; baked vs sharp sprites) on tuning seeds, then freeze `camera.rate_hz`.
4. Set `frozen=true`, `make calibrate`, `make eval`, real-sim falsification.
5. Slides and the recorded talk, built around the rubric (formal reasoning, novelty, difficulty); then the report on the course template.

## Open questions for the team

- D7 teammate availability (the rubric says teams of five).
- Exact presentation date.
- Source of the 15-page report limit (not found on the public course site).
