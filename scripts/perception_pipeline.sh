#!/usr/bin/env bash
# Perception evaluation chain, in the order the rules require (TARGETS rule 3):
#   1. threshold chosen on HERIDAL validation photos
#   2. official test split evaluated once (T-PER-2)
#   3. sensor model + confidence calibration fitted on TUNING seeds, tuning crop pool
#   4. shortcut test on a tuning seed
#   5. held-out runs (seeds >= 1000, held-out crop pool), rendered frames + real detector (T-PER-3, T-SIM-4)
#   6. summaries, figures, report numbers, slides
# Steps can be run one at a time: bash scripts/perception_pipeline.sh <step>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"; [ -x "$PY" ] || PY=".venv/bin/python"
W=data/models/heridal_y11s_t1024_best.pt
step=${1:-all}

if [[ $step == all || $step == val ]]; then
  "$PY" training/select_model.py --candidates data/models/stage1_best_e4.pt       runs/detect/heridal_y11s_t1024_s2/weights/best.pt runs/detect/heridal_y11s_t1024_s2/weights/last.pt
fi
if [[ $step == all || $step == test ]]; then
  [ -f runs/detect_eval/test/metrics.json ] && { echo "test split already evaluated once; refusing to rerun"; exit 1; }
  C=$("$PY" -c "import json; print(json.load(open('data/models/threshold.json'))['conf'])")
  TEST=data/heridal_yolo/test
  "$PY" training/eval_person.py --weights $W --images $TEST/images --labels $TEST/labels --out runs/detect_eval/test \
      --mode sahi --slice 1024 --overlap 0.2 --imgsz 1024 --device cuda:0 --conf-report "$C" --vis 101
fi
if [[ $step == all || $step == tuning ]]; then
  "$PY" -m swarm.evaluation.run_matrix --sizes small medium --levels none --seeds 0-4 --frames --workers 4 \
      --crop-pool tuning --out runs/tuning_frames
  "$PY" -m swarm.evaluation.fit_sensor_model --runs runs/tuning_frames
  "$PY" -m swarm.evaluation.shortcut_test --config small --seed 2
fi
if [[ $step == all || $step == heldout ]]; then
  "$PY" -m swarm.evaluation.run_matrix --sizes small medium large --levels none low high --seeds 1001-1005 --frames \
      --workers 4 --crop-pool heldout --out runs/perception_heldout
fi
if [[ $step == all || $step == report ]]; then
  "$PY" -m swarm.evaluation.perception_report
  "$PY" -m swarm.evaluation.sim_report --fast-matrix runs/dev/matrix_fast_tuning --frames-matrix runs/perception_heldout \
      --overview-run runs/perception_heldout/medium_none_s1000 --frame-run runs/showcase
  "$PY" report/fill_numbers.py
  "$PY" report/slides/make_slides.py
fi
