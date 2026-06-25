#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU is not available. Start the AutoDL GPU instance first.")
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA runtime:", torch.version.cuda)
PY

mkdir -p runs artifacts

bash scripts/run_baseline.sh
bash scripts/run_caa.sh

python evaluate.py \
  --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt \
  --output artifacts/evaluation
python evaluate.py \
  --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt \
  --output artifacts/evaluation

python evaluate_coco.py \
  --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt \
  --output artifacts/coco_standard
python evaluate_coco.py \
  --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt \
  --output artifacts/coco_standard

python evaluate_sahi.py \
  --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt \
  --output artifacts/sahi
python evaluate_sahi.py \
  --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt \
  --output artifacts/sahi

python summarize_experiments.py

