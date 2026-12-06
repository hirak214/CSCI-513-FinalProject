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
  "$PY" training/eval_person.py --weights $W --images data/heridal_yolo/val/images --labels data/heridal_yolo/val/labels \
      --out runs/detect_eval/val --mode sahi --slice 1024 --overlap 0.2 --device cuda:0 --vis 6
  "$PY" -c "import json; m=json.load(open('runs/detect_eval/val/metrics.json')); c=round(m['best_f1_conf'],3); \
json.dump(dict(conf=c, source='best F1 on HERIDAL validation photos', val_best_f1=m['best_f1']), open('data/models/threshold.json','w'), indent=2); print('threshold', c)"
fi
if [[ $step == all || $step == test ]]; then
  [ -f runs/detect_eval/test/metrics.json ] && { echo "test split already evaluated once; refusing to rerun"; exit 1; }
  C=$("$PY" -c "import json; print(json.load(open('data/models/threshold.json'))['conf'])")
  TEST=data/heridal_yolo/test
  "$PY" training/eval_person.py --weights $W --images $TEST/images --labels $TEST/labels --out runs/detect_eval/test \
      --mode sahi --slice 1024 --overlap 0.2 --device cuda:0 --conf-report "$C" --vis 101
fi
if [[ $step == all || $step == tuning ]]; then
  "$PY" -m swarm.evaluation.run_matrix --sizes small medium --levels none --seeds 0-4 --frames --workers 4 \
      --crop-pool tuning --out runs/tuning_frames
  "$PY" -m swarm.evaluation.fit_sensor_model --runs runs/tuning_frames
  "$PY" -m swarm.evaluation.shortcut_test --config small --seed 2
fi
if [[ $step == all || $step == heldout ]]; then
  "$PY" -m swarm.evaluation.run_matrix --sizes small medium large --levels none low high --seeds 1000-1004 --frames \
      --workers 4 --crop-pool heldout --out runs/perception_heldout
fi
if [[ $step == all || $step == report ]]; then
  "$PY" -m swarm.evaluation.perception_report
  "$PY" -m swarm.evaluation.sim_report --fast-matrix runs/dev/matrix_fast_tuning --frames-matrix runs/perception_heldout \
      --overview-run runs/perception_heldout/medium_none_s1000 --frame-run runs/showcase
  "$PY" report/fill_numbers.py
  "$PY" report/slides/make_slides.py
fi
