#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

MODEL=runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt

python evaluate.py \
  --model "$MODEL" \
  --split test \
  --imgsz 640 \
  --batch 16 \
  --tag caa_p2_locft_test \
  --output artifacts/localization_finetune_test

python evaluate_coco.py \
  --model "$MODEL" \
  --images data/ppe/test/images \
  --annotations data/ppe/annotations/instances_test.json \
  --imgsz 640 \
  --tag caa_p2_locft_test \
  --output artifacts/localization_finetune_test_coco
