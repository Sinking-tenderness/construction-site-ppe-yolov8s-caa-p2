#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

MODEL=runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt
ENGINE=runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.engine

python - <<'PY'
from ultralytics import YOLO

from ppe_modules import register_custom_modules

register_custom_modules()
model = YOLO("runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt")
print(
    model.export(
        format="engine",
        imgsz=640,
        batch=1,
        half=True,
        device=0,
        workspace=4,
    )
)
PY

python evaluate.py \
  --model "$MODEL" \
  --split test \
  --imgsz 640 \
  --batch 1 \
  --tag caa_p2_locft_pytorch_fp32 \
  --output artifacts/localization_finetune_deployment

python evaluate.py \
  --model "$ENGINE" \
  --split test \
  --imgsz 640 \
  --batch 1 \
  --tag caa_p2_locft_tensorrt_fp16 \
  --output artifacts/localization_finetune_deployment
