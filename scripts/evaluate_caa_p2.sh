#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

MODEL=runs/train/yolov8s_caa_p2_e200_seed88/weights/best.pt

python evaluate.py \
  --model "$MODEL" \
  --split test \
  --imgsz 640 \
  --batch 16 \
  --tag caa_p2 \
  --output artifacts/evaluation

python evaluate_coco.py \
  --model "$MODEL" \
  --imgsz 640 \
  --tag caa_p2 \
  --output artifacts/coco_standard

python summarize_experiments.py
