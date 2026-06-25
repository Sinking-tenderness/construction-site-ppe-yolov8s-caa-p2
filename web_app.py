from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from ppe_modules import register_custom_modules


ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS = {
    "作者公开模型": ROOT / "weights" / "author_best.pt",
    "复现基线模型": ROOT / "runs" / "train" / "yolov8s_baseline_e200_seed88" / "weights" / "best.pt",
    "CAA改进模型": ROOT / "runs" / "train" / "yolov8s_caa_e200_seed88" / "weights" / "best.pt",
}
VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}


st.set_page_config(page_title="施工现场PPE智能检测", page_icon="🦺", layout="wide")
st.title("🦺 施工现场 PPE 智能检测系统")
st.caption("支持基线模型、CAA改进模型与作者公开模型的统一演示。")


@st.cache_resource(show_spinner=False)
def load_model(path: str) -> YOLO:
    register_custom_modules()
    return YOLO(path)


with st.sidebar:
    st.header("检测设置")
    model_name = st.selectbox("模型", list(DEFAULT_MODELS))
    default_path = DEFAULT_MODELS[model_name]
    model_path = Path(st.text_input("模型路径", str(default_path))).expanduser()
    confidence = st.slider("置信度阈值", 0.05, 0.95, 0.30, 0.05)
    image_size = st.select_slider("推理尺寸", [320, 416, 512, 640, 960], value=640)
    st.info("SAHI模式将在训练完成后接入最终模型，用于远距离小目标检测。")

source = st.radio("图片来源", ["上传图片", "摄像头拍照"], horizontal=True)
uploaded = (
    st.file_uploader("上传施工现场图片", type=["jpg", "jpeg", "png", "webp"])
    if source == "上传图片"
    else st.camera_input("拍摄施工现场")
)

if uploaded is None:
    st.info("请上传或拍摄一张施工现场图片。")
    st.stop()
if not model_path.exists():
    st.error(f"模型不存在：{model_path}")
    st.stop()

image = Image.open(uploaded).convert("RGB")
left, right = st.columns(2, gap="large")
with left:
    st.subheader("输入图片")
    st.image(image, width="stretch")

with st.spinner("正在检测……"):
    model = load_model(str(model_path))
    started_at = time.perf_counter()
    result = model.predict(
        image,
        conf=confidence,
        imgsz=image_size,
        device="cpu",
        verbose=False,
    )[0]
    elapsed = time.perf_counter() - started_at

detections = []
if result.boxes is not None:
    for box in result.boxes:
        class_id = int(box.cls.item())
        label = str(result.names[class_id])
        detections.append(
            {
                "类别": label,
                "置信度": float(box.conf.item()),
                "是否违规": "是" if label in VIOLATION_CLASSES else "否",
            }
        )

with right:
    st.subheader("检测结果")
    st.image(result.plot()[..., ::-1], width="stretch")

metric_columns = st.columns(4)
counts = Counter(item["类别"] for item in detections)
metric_columns[0].metric("检测目标", len(detections))
metric_columns[1].metric("人员", counts.get("Person", 0))
metric_columns[2].metric(
    "违规目标",
    sum(item["是否违规"] == "是" for item in detections),
)
metric_columns[3].metric("推理耗时", f"{elapsed * 1000:.0f} ms")

if detections:
    frame = pd.DataFrame(detections)
    frame["置信度"] = frame["置信度"].map(lambda value: f"{value * 100:.1f}%")
    st.dataframe(frame, hide_index=True, width="stretch")
    if any(item["是否违规"] == "是" for item in detections):
        st.error("检测到安全装备违规，请进行人工复核。")
    else:
        st.success("当前画面未检测到明确的PPE违规目标。")
else:
    st.warning("未检测到目标，请降低阈值或使用更清晰的图片。")

