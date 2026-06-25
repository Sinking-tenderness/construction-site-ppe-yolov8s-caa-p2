#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/root/autodl-tmp/ppe-project}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"

cd "$PROJECT_DIR"
"$PYTHON_BIN" -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

# Do not let pip replace the CUDA-enabled torch supplied by the AutoDL image.
# The listed packages are installed without dependency resolution; required
# scientific base packages are already present in the official image.
python -m pip install \
  --no-deps \
  --prefer-binary \
  -i http://mirrors.aliyun.com/pypi/simple \
  --trusted-host mirrors.aliyun.com \
  -r requirements-train.txt
python -m pip freeze > requirements-lock.txt

python - <<'PY'
import torch
import ultralytics
import cv2
import pandas
import sahi
print("torch:", torch.__version__)
print("cuda runtime:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("ultralytics:", ultralytics.__version__)
print("opencv:", cv2.__version__)
print("pandas:", pandas.__version__)
print("sahi:", sahi.__version__)
PY
