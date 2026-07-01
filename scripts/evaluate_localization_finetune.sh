#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

ORIGINAL=runs/train/yolov8s_caa_p2_e200_seed88/weights/best.pt
FINETUNED=runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt

mkdir -p artifacts/localization_finetune artifacts/localization_finetune_coco

python evaluate.py \
  --model "$ORIGINAL" \
  --split val \
  --imgsz 640 \
  --batch 16 \
  --tag caa_p2_original_val \
  --output artifacts/localization_finetune

python evaluate.py \
  --model "$FINETUNED" \
  --split val \
  --imgsz 640 \
  --batch 16 \
  --tag caa_p2_locft_val \
  --output artifacts/localization_finetune

python evaluate_coco.py \
  --model "$ORIGINAL" \
  --images data/ppe/valid/images \
  --annotations data/ppe/annotations/instances_valid.json \
  --imgsz 640 \
  --tag caa_p2_original_val \
  --output artifacts/localization_finetune_coco

python evaluate_coco.py \
  --model "$FINETUNED" \
  --images data/ppe/valid/images \
  --annotations data/ppe/annotations/instances_valid.json \
  --imgsz 640 \
  --tag caa_p2_locft_val \
  --output artifacts/localization_finetune_coco
