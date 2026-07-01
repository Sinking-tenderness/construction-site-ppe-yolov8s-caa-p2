#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate
mkdir -p runs

python train.py \
  --variant caa_p2 \
  --epochs 200 \
  --batch 16 \
  --device 0 \
  --name yolov8s_caa_p2_e200_seed88 \
  2>&1 | tee runs/caa_p2_console.log
