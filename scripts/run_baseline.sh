#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/ppe-project
source .venv/bin/activate
mkdir -p runs
find data/ppe -name 'labels.cache' -delete
python train.py \
  --variant baseline \
  --epochs 200 \
  --batch 16 \
  --device 0 \
  --name yolov8s_baseline_e200_seed88 \
  2>&1 | tee runs/baseline_console.log
