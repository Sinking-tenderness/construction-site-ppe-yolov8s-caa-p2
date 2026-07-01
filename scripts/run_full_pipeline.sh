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
bash scripts/run_evaluation_pipeline.sh
