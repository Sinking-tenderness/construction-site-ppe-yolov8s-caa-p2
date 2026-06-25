# 报告需要保留的实验数据

## 训练阶段

- 每轮 train/val box loss；
- 每轮 train/val classification loss；
- 每轮 train/val DFL loss；
- Precision、Recall、mAP50、mAP50-95；
- 最佳轮次与早停情况；
- 总训练时间和单轮平均时间；
- 峰值显存、平均GPU利用率、温度和功耗。

## 模型复杂度

- 参数量；
- GFLOPs；
- 权重文件大小；
- 普通推理FPS。

## CAA消融

| 模型 | 参数量 | GFLOPs | Precision | Recall | mAP50 | mAP50-95 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s |  |  |  |  |  |  |  |
| YOLOv8s-CAA |  |  |  |  |  |  |  |

## SAHI推理消融

统一使用COCO评估代码，比较：

- AP、AP50、AP75；
- AP-small、AP-medium、AP-large；
- AR-small；
- 平均每张推理时间；
- FPS。

| 模型 | 推理方式 | AP | AP50 | AP-small | AP-medium | AP-large | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s | 普通 |  |  |  |  |  |  |
| YOLOv8s | SAHI |  |  |  |  |  |  |
| YOLOv8s-CAA | 普通 |  |  |  |  |  |  |
| YOLOv8s-CAA | SAHI |  |  |  |  |  |  |

## 定性结果

保留以下案例：

- 远距离安全帽；
- 密集人员；
- 遮挡；
- 低光照；
- 基线漏检但CAA/SAHI检出的案例；
- SAHI产生误检或速度明显下降的失败案例。

