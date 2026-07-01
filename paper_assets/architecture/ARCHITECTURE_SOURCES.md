# 模型架构图依据

## 官方与论文来源

1. Ultralytics YOLOv8官方模型说明  
   https://docs.ultralytics.com/models/yolov8/  
   YOLOv8采用C2f骨干、SPPF、PAN-FPN式多尺度融合和Anchor-Free解耦检测头。YOLOv8没有单独的正式论文，应按软件仓库引用。

2. Ultralytics官方YOLOv8-P2配置  
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8-p2.yaml  
   官方P2版本增加P2/4高分辨率检测分支，最终执行Detect(P2, P3, P4, P5)。

3. CAA原始论文  
   Xinhao Cai et al., “Poly Kernel Inception Network for Remote Sensing Detection,” CVPR 2024.  
   https://openaccess.thecvf.com/content/CVPR2024/html/Cai_Poly_Kernel_Inception_Network_for_Remote_Sensing_Detection_CVPR_2024_paper.html

4. CAA官方实现  
   https://github.com/PKINet/PKINet

## 本项目实际实现

- 网络配置：`models/yolov8s-caa-p2.yaml`
- CAA实现：`ppe_modules/caa.py`
- CAA位置：骨干网络P4/16和P5/32阶段的C2f之后。
- P2改进：新增P2/4特征融合和检测分支，形成P2、P3、P4、P5四尺度检测。
- 类别数：10类施工现场PPE目标。
- 输入尺寸：640×640。
- 定位精修：AdamW，初始学习率1e-4，关闭Mosaic，Box Loss权重9.0，DFL权重2.0。
- 最终部署：TensorRT FP16，测试环境纯推理约1.10 ms/图。

## 图中颜色语义

- 蓝色：卷积、C2f与常规特征提取。
- 紫色：CAA上下文锚定注意力。
- 粉色：P2小目标增强路径和定位精修。
- 橙色：多尺度检测头。
- 绿色：输入与最终输出。
