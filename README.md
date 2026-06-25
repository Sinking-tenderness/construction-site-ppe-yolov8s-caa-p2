# PPE Safety Detection: YOLOv8s + CAA + SAHI

This project reproduces the YOLOv8s PPE baseline, evaluates a CVPR 2024
Context Anchor Attention ablation, and compares normal inference with SAHI
sliced inference.

## Experiment matrix

| ID | Model | Inference |
|---|---|---|
| A | YOLOv8s | normal |
| B | YOLOv8s-CAA | normal |
| C | YOLOv8s | SAHI |
| D | YOLOv8s-CAA | SAHI |

Training settings are shared between A and B: 200 epochs, 640 image size,
batch 16, seed 88, AMP, validation every epoch, and the same data split.

Place the COCO-pretrained `yolov8s.pt` at `weights/yolov8s.pt`. The published
author checkpoint may optionally be stored as `weights/author_best.pt` for
reference-only evaluation.

On AutoDL, `scripts/prepare_remote.sh` reuses the CUDA-enabled PyTorch already
provided by the image and installs the remaining pinned training packages.

## Data layout

```text
data/ppe/
├── train/images + labels
├── valid/images + labels
└── test/images + labels
```

## Verify data

```bash
python verify_dataset.py --make-coco
```

## Smoke tests before paid GPU training

```bash
python train.py --variant baseline --epochs 1 --imgsz 320 --batch 2 --device cpu --fraction 0.01 --workers 0 --name smoke_baseline
python train.py --variant caa --epochs 1 --imgsz 320 --batch 2 --device cpu --fraction 0.01 --workers 0 --name smoke_caa
```

## Full training

```bash
bash scripts/run_baseline.sh
bash scripts/run_caa.sh
```

Run each command inside a separate `tmux` session.

To run training and all evaluations sequentially:

```bash
bash scripts/run_full_pipeline.sh
```

## Evaluation

```bash
python evaluate.py --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt
python evaluate.py --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt

python evaluate_coco.py --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt
python evaluate_coco.py --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt

python evaluate_sahi.py --model runs/train/yolov8s_baseline_e200_seed88/weights/best.pt
python evaluate_sahi.py --model runs/train/yolov8s_caa_e200_seed88/weights/best.pt
```

`evaluate_coco.py` and `evaluate_sahi.py` report the same COCO metrics,
including AP-small, AP-medium, AP-large and inference speed.

## Website

```bash
streamlit run web_app.py
```

GPU telemetry is sampled every five seconds during training. Each run stores
its environment, requested configuration, Ultralytics results, plots, weights,
and a JSON summary.
