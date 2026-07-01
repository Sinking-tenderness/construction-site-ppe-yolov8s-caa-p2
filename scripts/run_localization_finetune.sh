#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

python finetune_localization.py \
  --epochs 30 \
  --batch 16 \
  --device 0 \
  --name yolov8s_caa_p2_locft_e30_seed88 \
  2>&1 | tee runs/localization_finetune_console.log

bash scripts/evaluate_localization_finetune.sh \
  2>&1 | tee localization_finetune_evaluation.log
