#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

BASELINE=runs/train/yolov8s_baseline_e200_seed88/weights/best.pt
CAA=runs/train/yolov8s_caa_e200_seed88/weights/best.pt

mkdir -p artifacts/evaluation artifacts/coco_standard artifacts/sahi

python evaluate.py --model "$BASELINE" --tag baseline --output artifacts/evaluation
python evaluate.py --model "$CAA" --tag caa --output artifacts/evaluation

python evaluate_coco.py --model "$BASELINE" --tag baseline --output artifacts/coco_standard
python evaluate_coco.py --model "$CAA" --tag caa --output artifacts/coco_standard

python evaluate_sahi.py --model "$BASELINE" --tag baseline --conf 0.001 --output artifacts/sahi
python evaluate_sahi.py --model "$CAA" --tag caa --conf 0.001 --output artifacts/sahi

python summarize_experiments.py
