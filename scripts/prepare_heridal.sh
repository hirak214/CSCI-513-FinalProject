#!/usr/bin/env bash
# HERIDAL (Zenodo 5662351, VOC copy) -> photo-level splits -> 1024 px training tiles -> simulator crop pools.
#   bash scripts/prepare_heridal.sh data/heridal_dl/heridal_keras_retinanet_voc.zip
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"; [ -x "$PY" ] || PY=".venv/bin/python"
ZIP="$1"
RAW=data/heridal_raw
if [ ! -d "$RAW" ]; then
  mkdir -p "$RAW"
  "$PY" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$ZIP" "$RAW"
fi
VOC=$(dirname "$(find "$RAW" -type d -name Annotations | head -1)")
echo "VOC root: $VOC"
"$PY" -I training/heridal_prep.py convert --voc "$VOC" --out data/heridal_yolo --seed 7
"$PY" -I training/heridal_prep.py tile --split-dir data/heridal_yolo/train --out data/heridal_tiles1024/train &
"$PY" -I training/heridal_prep.py tile --split-dir data/heridal_yolo/val --out data/heridal_tiles1024/val &
"$PY" -I training/extract_crops.py --split-dir data/heridal_yolo/crops_tuning --out data/crops/tuning &
"$PY" -I training/extract_crops.py --split-dir data/heridal_yolo/crops_heldout --out data/crops/heldout &
wait
cat > data/heridal_tiles1024/data.yaml <<EOF
path: $(cd data/heridal_tiles1024 && pwd -W 2>/dev/null || pwd)
train: train/images
val: val/images
names:
  0: person
EOF
echo "prep done"
