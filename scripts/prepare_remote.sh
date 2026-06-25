#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/root/autodl-tmp/ppe-project}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"

cd "$PROJECT_DIR"
"$PYTHON_BIN" -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

# Do not reinstall torch: use the CUDA-enabled torch supplied by the AutoDL image.
python -m pip install -r requirements.txt
python -m pip freeze > requirements-lock.txt

python - <<'PY'
import torch
import ultralytics
print("torch:", torch.__version__)
print("cuda runtime:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("ultralytics:", ultralytics.__version__)
PY
