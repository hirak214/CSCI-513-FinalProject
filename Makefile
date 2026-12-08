# Top-level targets. Formal & evaluation agent owns: check, monitor, falsify, eval (+ calibrate, selftest helpers).
# All Python runs in the project venv (Python 3.12; RTAMT and PSY-TaLiRo do not import on 3.13).

PY        ?= .venv/bin/python
CHECK_DIR ?= runs/check
REPORT    ?= docs/report/report.md
RESULTS   ?= results/matrix.csv
FALSIFY_CSV ?= results/falsification.csv
TRACE     ?= $(CHECK_DIR)/synth/fault_ok/trace.csv
SIM       ?= swarm.formal.sim_adapter
# calibrate: coordination controller + fitted stand-in detector, no frames (coverage does not depend on the detector)
# eval: coordination controller + frames + the trained ONNX detector, settings from [perception] in config.toml
CAL_RUNNER ?= swarm.sim.run:run_config_sensor
SIM_RUNNER ?= swarm.sim.run:run_config_onnx
OUT       ?= runs/falsify_real_postfix
BUDGET    ?= 200
REPEATS   ?= 3
SIM_SEED  ?= 0
PROCS     ?= 4
SPLIT     ?= held_out
EVAL_FLAGS ?=

.PHONY: check test monitor-sample selftest report-check monitor falsify calibrate eval

## check: unit tests + monitors on sample traces + stats-check self-test + stats check of the real report (T-EVAL-2)
check: test monitor-sample selftest report-check
	@echo "make check: all steps passed"

test:
	$(PY) -m pytest -q -p no:warnings swarm/tests

# Monitors on synthetic sample traces (one satisfying and one violating per spec). Exit != 0 on a numpy mismatch.
monitor-sample:
	rm -rf $(CHECK_DIR)/synth
	$(PY) -m swarm.formal.synth $(CHECK_DIR)/synth > /dev/null
	$(PY) -m swarm.formal.monitor $(CHECK_DIR)/synth/fault_ok/trace.csv
	$(PY) -m swarm.formal.monitor $(CHECK_DIR)/synth/separation_violation/trace.csv
	@for d in $(CHECK_DIR)/synth/*/; do $(PY) -m swarm.formal.monitor $$d/trace.csv --quiet || exit 1; done
	@echo "monitors: all synthetic sample traces evaluated, RTAMT == numpy reference"

# Synthetic end-to-end run of the evaluation pipeline: must pass on a correct report and fail on a corrupted one.
selftest:
	$(PY) -m swarm.experiments.selftest $(CHECK_DIR)/selftest

# Stats check of the real report against the real results CSVs. Skipped (with a loud note) until the report exists.
report-check:
	@if [ -f "$(REPORT)" ]; then \
	  srcs="--csv matrix=$(RESULTS)"; [ -f "$(FALSIFY_CSV)" ] && srcs="$$srcs --csv falsify=$(FALSIFY_CSV)"; \
	  [ -f results/detector_test.csv ] && srcs="$$srcs --csv detector=results/detector_test.csv"; \
	  [ -f results/ablation/ablation.csv ] && srcs="$$srcs --csv ablation=results/ablation/ablation.csv --csv ablation_sum=results/ablation/ablation_summary.csv"; \
	  [ -f results/falsification_prefix/falsification.csv ] && srcs="$$srcs --csv falsify_prefix=results/falsification_prefix/falsification.csv"; \
	  [ -f results/falsification_counterexamples.csv ] && srcs="$$srcs --csv falsify_cex=results/falsification_counterexamples.csv"; \
	  [ -f results/falsification_nodrift.csv ] && srcs="$$srcs --csv falsify_nodrift=results/falsification_nodrift.csv"; \
	  [ -f swarm/experiments/fitted/mode_comparison.csv ] && srcs="$$srcs --csv modes=swarm/experiments/fitted/mode_comparison.csv"; \
	  $(PY) -m swarm.experiments.stats_check $(REPORT) $$srcs; \
	else echo "NOTE: $(REPORT) does not exist yet; the real report was NOT checked (only the self-test report)."; fi

## monitor: make monitor TRACE=runs/X/trace.csv   -> runs/X/robustness.json + robustness_signals.csv
monitor:
	$(PY) -m swarm.formal.monitor $(TRACE)

## falsify: real-sim falsification (all specs, TPE + random, 3x200) + no-drift check + report -> results/falsification*. Toy model: make falsify SIM=swarm.formal.toy_sim OUT=runs/falsify_toy
##          make falsify SIM=swarm.formal.sim_adapter OUT=runs/falsify_sim SIM_SEED=<tuning seed>
falsify:
	$(PY) -m swarm.formal.falsify --sim $(SIM) --out $(OUT) --budget $(BUDGET) --repeats $(REPEATS) \
	  --sim-seed $(SIM_SEED) --procs $(PROCS) --cache-dir $(OUT)/cache
	$(PY) -m swarm.formal.falsify --sim swarm.formal.sim_adapter_nodrift --out $(OUT)_nodrift --specs separation nfz \
	  --budget $(BUDGET) --repeats $(REPEATS) --sim-seed $(SIM_SEED) --procs $(PROCS) --cache-dir $(OUT)_nodrift/cache
	$(PY) -m swarm.formal.falsify_report --runs $(OUT) --extra-runs $(OUT)_nodrift --results results --procs $(PROCS) --reuse-replays

## calibrate: T_max per map size on tuning seeds (writes swarm/experiments/t_max.json)
calibrate:
	$(PY) -m swarm.experiments.calibrate --sim $(CAL_RUNNER) --procs $(PROCS)

## eval: the 45-run matrix on held-out seeds -> results/matrix.csv, results/plots/, results/dashboard.html
eval:
	$(PY) -m swarm.experiments.runner --split $(SPLIT) --sim $(SIM_RUNNER) --procs $(PROCS) $(EVAL_FLAGS)

## demo: one small mission with a scout failure, then the demo video  -> runs/demo/demo.mp4 + runs/demo/stills/
##       make demo DEMO_FLAGS="--perception onnx --model <path>"   (flags for swarm.sim.run; default: trained HERIDAL model + fitted files from config.toml)
##       make demo DEMO_RENDER_FLAGS="--speed 4 --feed s2"          (flags for swarm.demo.render)
DEMO_OUT          ?= runs/demo
DEMO_SEED         ?= 0
DEMO_FLAGS        ?= --perception onnx --fitted
DEMO_RENDER_FLAGS ?=
.PHONY: demo
demo:
	rm -rf $(DEMO_OUT)
	$(PY) -m swarm.sim.run --seed $(DEMO_SEED) --size small --controller swarm.coordination.sim_adapter:make_controller \
	  --fault-level high --save-frames all --out $(DEMO_OUT) $(DEMO_FLAGS)
	$(PY) -m swarm.demo.render $(DEMO_OUT) --out $(DEMO_OUT)/demo.mp4 $(DEMO_RENDER_FLAGS)

## figures: every report/slide figure that has its inputs -> results/figures/ (+ csv/*.csv and <png>.json sidecars)
##          make figures FIG_FLAGS="--trace-run runs/X --only 03 04"
FIG_OUT   ?= results/figures
FIG_FLAGS ?=
.PHONY: figures
figures:
	$(PY) -m swarm.figures --out $(FIG_OUT) $(FIG_FLAGS)
