# Construction Site PPE Detection with YOLOv8s-CAA-P2

This repository contains a reproducible course-project implementation for construction-site personal protective equipment (PPE) detection. The project starts from a YOLOv8s baseline, integrates Context Anchor Attention (CAA) into deeper backbone stages, adds a high-resolution P2 detection branch for small targets, applies a localization fine-tuning stage, and provides a lightweight Streamlit demo website.

> Note: datasets, trained weights and training runs are intentionally not included in this repository. Put them under `data/`, `weights/` and `runs/` following the structure below.

## Highlights

- YOLOv8s baseline for 10-class construction-site PPE detection.
- CAA attention module adapted from PKINet-style Context Anchor Attention.
- P2 high-resolution detection branch for small objects such as helmets, masks and safety cones.
- Localization fine-tuning script for improving strict-IoU box quality.
- COCO-style evaluation scripts including AP-small and AR-small.
- TensorRT FP16 benchmark scripts for deployment acceleration.
- Streamlit web demo with image upload, camera input, quality pre-check, violation warning and result download.

## Project Structure

```text
ppe-project/
├── configs/                 # data and experiment configuration
├── models/                  # YOLOv8s-CAA and YOLOv8s-CAA-P2 YAML files
├── paper_assets/            # reproducible figures and source metrics
├── ppe_modules/             # custom CAA and C2fCAA modules
├── scripts/                 # training/evaluation/benchmark shell scripts
├── utils/                   # config, dataset and telemetry helpers
├── train.py                 # unified training entry point
├── finetune_localization.py # localization fine-tuning
├── evaluate.py              # Ultralytics mAP evaluation
├── evaluate_coco.py         # COCO AP/AR evaluation
├── verify_dataset.py        # dataset validation and COCO annotation export
└── web_app.py               # Streamlit demo application
```

Expected local data layout:

```text
data/ppe/
├── train/images + train/labels
├── valid/images + valid/labels
└── test/images + test/labels
```

The dataset config is stored in `configs/data.yaml`.

## Classes

The project uses 10 detection classes:

```text
Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest,
Person, Safety Cone, Safety Vest, machinery, vehicle
```

The violation classes used by the web demo are:

```text
NO-Hardhat, NO-Mask, NO-Safety Vest
```

## Installation

Training environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Windows web-demo usage:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-web.txt
```

## Dataset Check

```bash
python verify_dataset.py --make-coco
```

This checks label integrity and can generate COCO-format annotations for AP-small/AP-medium/AP-large evaluation.

## Training

Place the COCO-pretrained YOLOv8s weight at:

```text
weights/yolov8s.pt
```

Run the three main models:

```bash
python train.py --variant baseline --name yolov8s_baseline_e200_seed88
python train.py --variant caa --name yolov8s_caa_e200_seed88
python train.py --variant caa_p2 --name yolov8s_caa_p2_e200_seed88
```

Shared training settings are stored in `configs/experiment.yaml`:

- 200 epochs
- image size 640
- batch size 16
- seed 88
- AMP enabled
- validation every epoch

Localization fine-tuning:

```bash
python finetune_localization.py \
  --model runs/train/yolov8s_caa_p2_e200_seed88/weights/best.pt
```

## Evaluation

Standard YOLO metrics:

```bash
python evaluate.py --model runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt
```

COCO-style metrics:

```bash
python evaluate_coco.py --model runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt
```

## Reported Results

Main ablation results on the held-out test split:

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8s | 0.9190 | 0.7635 | 0.8309 | 0.5642 |
| YOLOv8s-CAA | 0.9209 | 0.7775 | 0.8427 | 0.5823 |
| YOLOv8s-CAA-P2 | 0.9270 | 0.7944 | 0.8652 | 0.5788 |
| YOLOv8s-CAA-P2-LocFT | 0.9244 | 0.8100 | 0.8653 | 0.5923 |

TensorRT FP16 deployment benchmark:

| Backend | Precision | Recall | mAP50 | mAP50-95 | Inference ms | End-to-end ms |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.9245 | 0.8101 | 0.8654 | 0.5920 | 6.35 | 7.98 |
| TensorRT FP16 | 0.9331 | 0.7932 | 0.8603 | 0.5822 | 1.10 | 3.35 |

Figure scripts and source metrics are available in `paper_assets/`.

## Web Demo

Put your final model at one of the following paths:

```text
weights/yolov8s_caa_p2_locft_best.pt
weights/yolov8s_caa_p2_best.pt
weights/author_best.pt
```

Alternatively, set an environment variable:

```powershell
$env:PPE_MODEL_PATH="D:\path\to\best.pt"
```

Start the demo:

```bash
streamlit run web_app.py
```

Open:

```text
http://localhost:8501
```

## TensorRT Export

TensorRT engines are hardware/runtime dependent. Export on the same GPU/CUDA/TensorRT environment where you plan to deploy:

```python
from ultralytics import YOLO
from ppe_modules import register_custom_modules

register_custom_modules()
model = YOLO("runs/train/yolov8s_caa_p2_locft_e30_seed88/weights/best.pt")
model.export(format="engine", imgsz=640, batch=1, half=True, device=0)
```

## License

This project is released under the MIT License. Dataset and pretrained model licenses should be checked separately before redistribution.
