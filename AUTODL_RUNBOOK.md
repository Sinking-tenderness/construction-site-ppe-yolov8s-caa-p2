# AutoDL / Remote GPU Runbook

This document records the recommended remote-GPU workflow. It intentionally avoids hard-coded SSH hosts, ports or passwords.

## 1. Remote Project Directory

Use a data-disk path such as:

```bash
/root/autodl-tmp/ppe-project
```

## 2. Environment Check

```bash
cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 3. Full Pipeline

Use `tmux` or `screen` for long-running training:

```bash
tmux new -s ppe
cd /root/autodl-tmp/ppe-project
source .venv/bin/activate
bash scripts/run_full_pipeline.sh 2>&1 | tee full_pipeline.log
```

Detach without stopping:

```text
Ctrl+B, then D
```

Reattach:

```bash
tmux attach -t ppe
```

## 4. Individual Runs

```bash
bash scripts/run_baseline.sh
bash scripts/run_caa.sh
bash scripts/run_caa_p2.sh
bash scripts/run_localization_finetune.sh
```

Avoid running several full training jobs on the same GPU at the same time; this affects speed and fairness.

## 5. Saved Artifacts

Each training directory stores:

- `results.csv`: per-epoch losses and metrics.
- `results.png`: training curves.
- `weights/best.pt` and `weights/last.pt`.
- `gpu_telemetry.csv`: GPU usage sampled during training.
- `environment.json`: Python, PyTorch, CUDA and GPU information.
- `requested_config.yaml` or `.json`: resolved hyperparameters.
- `training_summary.json` or `finetune_summary.json`: elapsed time and final metrics.

## 6. Download Results

Use your own AutoDL SSH host and port:

```powershell
scp -P <PORT> -r root@<HOST>:/root/autodl-tmp/ppe-project/runs <LOCAL_RESULTS_DIR>
scp -P <PORT> -r root@<HOST>:/root/autodl-tmp/ppe-project/artifacts <LOCAL_RESULTS_DIR>
```

Do not commit downloaded weights or datasets to git.
