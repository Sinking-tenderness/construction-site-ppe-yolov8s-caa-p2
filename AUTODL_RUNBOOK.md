# AutoDL 4090运行手册

远程工程目录：

```text
/root/autodl-tmp/ppe-project
```

## 开卡后检查

```bash
cd /root/autodl-tmp/ppe-project
source .venv/bin/activate

nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 正式运行

推荐在 `tmux` 中顺序运行完整流程：

```bash
tmux new -s ppe
cd /root/autodl-tmp/ppe-project
source .venv/bin/activate
bash scripts/run_full_pipeline.sh 2>&1 | tee full_pipeline.log
```

退出但保持任务：

```text
Ctrl+B，然后按D
```

重新进入：

```bash
tmux attach -t ppe
```

## 只运行训练

```bash
bash scripts/run_baseline.sh
bash scripts/run_caa.sh
```

不要同时运行两个训练任务，否则显存竞争会影响速度和公平性。

## 记录内容

每个训练目录会保存：

- `results.csv`：每轮损失、Precision、Recall、mAP；
- `results.png`：训练曲线；
- `weights/best.pt` 和 `last.pt`；
- `gpu_telemetry.csv`：每5秒GPU利用率、显存、温度和功耗；
- `environment.json`：Python、PyTorch、CUDA和GPU信息；
- `requested_config.yaml`：实验超参数；
- `training_summary.json`：总用时和最终指标；
- 混淆矩阵、PR曲线、F1曲线和验证可视化。

## 下载结果

在本地PowerShell运行：

```powershell
scp -P 11932 -r root@connect.bjb1.seetacloud.com:/root/autodl-tmp/ppe-project/runs D:\ML\ppe-results\
scp -P 11932 -r root@connect.bjb1.seetacloud.com:/root/autodl-tmp/ppe-project/artifacts D:\ML\ppe-results\
```

