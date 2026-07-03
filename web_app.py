from __future__ import annotations

import io
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageFilter, ImageStat
from ultralytics import YOLO

from ppe_modules import register_custom_modules


ROOT = Path(__file__).resolve().parent


def build_model_options() -> dict[str, Path]:
    """Return portable model candidates.

    The repository does not contain trained weights. Users can either set
    PPE_MODEL_PATH or put weights in the local weights/ directory.
    """

    options: dict[str, Path] = {}
    env_path = os.environ.get("PPE_MODEL_PATH")
    if env_path:
        options["环境变量 PPE_MODEL_PATH"] = Path(env_path)

    options.update(
        {
            "YOLOv8s-CAA-P2-LocFT（最终模型）": ROOT
            / "weights"
            / "yolov8s_caa_p2_locft_best.pt",
            "YOLOv8s-CAA-P2（结构改进模型）": ROOT
            / "weights"
            / "yolov8s_caa_p2_best.pt",
            "公开/演示权重": ROOT / "weights" / "author_best.pt",
        }
    )
    return options


MODEL_OPTIONS = build_model_options()

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
CLASS_NAMES_ZH = {
    "Hardhat": "安全帽",
    "Mask": "口罩",
    "NO-Hardhat": "未佩戴安全帽",
    "NO-Mask": "未佩戴口罩",
    "NO-Safety Vest": "未穿安全背心",
    "Person": "人员",
    "Safety Cone": "安全锥",
    "Safety Vest": "安全背心",
    "machinery": "机械设备",
    "vehicle": "车辆",
}


st.set_page_config(
    page_title="施工现场 PPE 智能检测",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --ink: #111111;
        --muted: #666b73;
        --line: #d9dde3;
        --paper: #ffffff;
        --wash: #f7f7f8;
        --signal: #e4002b;
    }
    .stApp {
        background: var(--paper);
        color: var(--ink);
        font-family: "Helvetica Neue", "Microsoft YaHei", Arial, sans-serif;
    }
    [data-testid="stSidebar"] {
        background: var(--wash);
        border-right: 1px solid var(--line);
    }
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    .masthead {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto;
        gap: 2rem;
        align-items: end;
        padding-bottom: 1.4rem;
        margin-bottom: 1.8rem;
        border-bottom: 1px solid var(--ink);
    }
    .masthead h1 {
        margin: 0;
        font-size: clamp(2.3rem, 5vw, 5.2rem);
        line-height: 0.95;
        letter-spacing: -0.055em;
        font-weight: 750;
    }
    .masthead h1 span { color: var(--signal); }
    .masthead-meta {
        min-width: 210px;
        color: var(--muted);
        font-size: 0.78rem;
        line-height: 1.65;
        text-align: right;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .section-index {
        color: var(--signal);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin: 1.1rem 0 0.35rem;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin-bottom: 0.7rem;
    }
    .status-strip {
        display: grid;
        grid-template-columns: 1fr auto;
        gap: 1rem;
        padding: 0.9rem 1rem;
        border: 1px solid var(--line);
        border-left: 4px solid var(--signal);
        margin: 0.6rem 0 1.4rem;
        background: var(--paper);
    }
    .status-strip strong { display: block; }
    .status-strip small { color: var(--muted); }
    .quality-row {
        display: grid;
        grid-template-columns: 96px 1fr;
        gap: 0.8rem;
        padding: 0.55rem 0;
        border-bottom: 1px solid var(--line);
        font-size: 0.92rem;
    }
    .quality-row span:first-child { color: var(--muted); }
    .verdict {
        padding: 1rem 1.1rem;
        margin: 1rem 0;
        border: 1px solid var(--line);
        background: var(--wash);
    }
    .verdict.danger {
        border-color: var(--signal);
        background: #fff5f6;
    }
    .verdict strong {
        display: block;
        margin-bottom: 0.25rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 0;
        border: 1px dashed var(--ink);
        background: var(--wash);
    }
    img { border-radius: 0 !important; }
    footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


def first_available_model() -> str:
    for name, path in MODEL_OPTIONS.items():
        if path.exists():
            return name
    return next(iter(MODEL_OPTIONS))


@st.cache_resource(show_spinner=False)
def load_model(path: str) -> YOLO:
    """Load YOLO model once and reuse it across Streamlit reruns."""

    register_custom_modules()
    return YOLO(path)


def inspect_image_quality(image: Image.Image) -> dict[str, object]:
    """Compute simple pre-check metrics for input quality."""

    width, height = image.size
    gray = image.convert("L")
    brightness = ImageStat.Stat(gray).mean[0]
    edge_variance = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]

    warnings: list[str] = []
    score = 100
    if min(width, height) < 480:
        warnings.append("图像分辨率偏低，远处小目标可能丢失。")
        score -= 25
    if brightness < 55:
        warnings.append("画面偏暗，建议补光或提高曝光。")
        score -= 20
    elif brightness > 215:
        warnings.append("画面可能过曝，浅色安全帽边缘容易丢失。")
        score -= 20
    if edge_variance < 500:
        warnings.append("画面清晰度偏低，建议重新对焦拍摄。")
        score -= 25

    if score >= 85:
        level = "良好"
    elif score >= 60:
        level = "可用"
    else:
        level = "建议重拍"

    return {
        "width": width,
        "height": height,
        "brightness": brightness,
        "sharpness": edge_variance,
        "score": max(score, 0),
        "level": level,
        "warnings": warnings,
    }


def plotted_image(result) -> Image.Image:
    """Convert Ultralytics BGR plot result to a PIL RGB image."""

    array_bgr = result.plot(line_width=3, font_size=13)
    return Image.fromarray(array_bgr[..., ::-1])


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.markdown(
    """
<div class="masthead">
  <h1>施工现场<br><span>PPE 智能检测</span></h1>
  <div class="masthead-meta">
    YOLOv8s · CAA · P2<br>
    10 类目标检测<br>
    图片 / 摄像头输入
  </div>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("检测设置")
    option_names = list(MODEL_OPTIONS)
    default_name = first_available_model()
    model_name = st.selectbox(
        "模型",
        option_names,
        index=option_names.index(default_name),
    )
    selected_default = MODEL_OPTIONS[model_name]
    model_path_text = st.text_input("权重路径", str(selected_default))
    model_path = Path(model_path_text).expanduser()
    confidence = st.slider("置信度阈值", 0.05, 0.95, 0.30, 0.05)
    image_size = st.select_slider("推理尺寸", options=[416, 512, 640, 960], value=640)
    device_label = st.selectbox("计算设备", ["自动选择", "CPU", "CUDA:0"])
    st.divider()
    st.caption(
        "仓库不包含权重文件。可将模型放到 weights/ 目录，或设置 PPE_MODEL_PATH 环境变量。"
    )

if model_path.exists():
    model_state = "权重已就绪"
    model_detail = str(model_path)
else:
    model_state = "等待权重文件"
    model_detail = str(model_path)

st.markdown(
    f"""
<div class="status-strip">
  <div>
    <strong>{model_name}</strong>
    <small>{model_detail}</small>
  </div>
  <div><strong>{model_state}</strong></div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="section-index">01 / 图像输入</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">获取待检测现场图像</div>', unsafe_allow_html=True)

source = st.radio(
    "图像来源",
    ["上传图片", "摄像头拍照"],
    horizontal=True,
    label_visibility="collapsed",
)
uploaded = (
    st.file_uploader(
        "上传施工现场图片",
        type=["jpg", "jpeg", "png", "webp"],
        help="支持 JPG、PNG、WEBP，建议图像短边不低于 640 像素。",
    )
    if source == "上传图片"
    else st.camera_input("拍摄施工现场")
)

if uploaded is None:
    st.info("请上传或拍摄一张施工现场图片。页面会先进行质量预检，再调用模型检测。")
    st.stop()

image = Image.open(uploaded).convert("RGB")
quality = inspect_image_quality(image)

input_column, quality_column = st.columns([1.65, 1], gap="large")
with input_column:
    # Streamlit 1.32 uses use_column_width for images.
    # Newer versions also support use_container_width, but this keeps the
    # demo compatible with the Anaconda Streamlit environment used locally.
    st.image(image, caption="待检测图像", use_column_width=True)
with quality_column:
    st.markdown('<div class="section-title">质量预检</div>', unsafe_allow_html=True)
    st.metric("图像质量", f"{quality['score']} / 100", quality["level"])
    st.markdown(
        f"""
<div class="quality-row"><span>分辨率</span><strong>{quality["width"]} × {quality["height"]}</strong></div>
<div class="quality-row"><span>平均亮度</span><strong>{quality["brightness"]:.1f} / 255</strong></div>
<div class="quality-row"><span>边缘清晰度</span><strong>{quality["sharpness"]:.0f}</strong></div>
""",
        unsafe_allow_html=True,
    )
    for warning in quality["warnings"]:
        st.warning(warning)
    if not quality["warnings"]:
        st.success("画面亮度、分辨率和清晰度满足当前检测要求。")

if not model_path.exists():
    st.error("所选模型权重不存在。请将权重复制到 weights/ 目录，或设置 PPE_MODEL_PATH。")
    st.stop()

if device_label == "CPU":
    device: str | int = "cpu"
elif device_label == "CUDA:0":
    if not torch.cuda.is_available():
        st.error("当前环境未检测到可用 CUDA 设备，请改为 CPU 或自动选择。")
        st.stop()
    device = 0
else:
    device = 0 if torch.cuda.is_available() else "cpu"

st.markdown('<div class="section-index">02 / 模型推理</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">识别与安全装备合规分析</div>', unsafe_allow_html=True)

with st.spinner("模型正在分析图像，请稍候……"):
    try:
        model = load_model(str(model_path))
        started_at = time.perf_counter()
        result = model.predict(
            image,
            conf=confidence,
            imgsz=image_size,
            device=device,
            verbose=False,
        )[0]
        elapsed_ms = (time.perf_counter() - started_at) * 1000
    except Exception as exc:
        st.error(f"模型加载或推理失败：{exc}")
        st.stop()

detections: list[dict[str, object]] = []
if result.boxes is not None:
    for box in result.boxes:
        class_id = int(box.cls.item())
        label_en = str(result.names[class_id])
        detections.append(
            {
                "类别": CLASS_NAMES_ZH.get(label_en, label_en),
                "英文标签": label_en,
                "置信度": float(box.conf.item()),
                "状态": "违规" if label_en in VIOLATION_CLASSES else "正常",
            }
        )

counts = Counter(str(item["英文标签"]) for item in detections)
violation_count = sum(item["状态"] == "违规" for item in detections)
result_image = plotted_image(result)

metrics = st.columns(4)
metrics[0].metric("检测目标", len(detections))
metrics[1].metric("人员", counts.get("Person", 0))
metrics[2].metric("违规目标", violation_count)
metrics[3].metric("端到端耗时", f"{elapsed_ms:.0f} ms")

result_column, checklist_column = st.columns([1.7, 1], gap="large")
with result_column:
    st.image(result_image, caption="模型检测结果", use_column_width=True)
    st.download_button(
        "下载标注结果",
        data=image_to_png_bytes(result_image),
        file_name="ppe_detection_result.png",
        mime="image/png",
        use_container_width=True,
    )

with checklist_column:
    st.markdown('<div class="section-title">合规检查</div>', unsafe_allow_html=True)
    if not detections:
        st.markdown(
            """
<div class="verdict">
  <strong>未检测到已知目标</strong>
  请降低置信度阈值，或换用更清晰、更接近目标的图像再次检测。
</div>
""",
            unsafe_allow_html=True,
        )
    elif violation_count:
        violation_types = Counter(
            str(item["类别"]) for item in detections if item["状态"] == "违规"
        )
        summary = "；".join(f"{name} {count} 处" for name, count in violation_types.items())
        st.markdown(
            f"""
<div class="verdict danger">
  <strong>发现安全装备违规</strong>
  {summary}。建议由现场管理人员结合原图进行人工复核。
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<div class="verdict">
  <strong>未发现预设违规类别</strong>
  当前图像中未检测到未戴安全帽、未戴口罩或未穿安全背心目标。
</div>
""",
            unsafe_allow_html=True,
        )

    if detections:
        table = pd.DataFrame(detections)
        table["置信度"] = table["置信度"].map(lambda value: f"{value:.3f}")
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button(
            "下载检测明细 CSV",
            data=table.to_csv(index=False).encode("utf-8-sig"),
            file_name="ppe_detection_detail.csv",
            mime="text/csv",
            use_container_width=True,
        )
