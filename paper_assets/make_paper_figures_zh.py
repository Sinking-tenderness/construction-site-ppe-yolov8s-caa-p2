from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_data"
FIGURES = ROOT / "figures_zh"
FIGURES.mkdir(parents=True, exist_ok=True)

METHODS = ["YOLOv8s", "YOLOv8s-CAA", "YOLOv8s-CAA-P2"]
COLORS = ["#7884B4", "#B4C0E4", "#F0C0CC"]
EDGE = "#303030"
POS = "#2E9E44"
NEG = "#E53935"

CLASS_ZH = {
    "Hardhat": "安全帽",
    "Mask": "口罩",
    "NO-Hardhat": "未戴安全帽",
    "NO-Mask": "未戴口罩",
    "NO-Safety Vest": "未穿背心",
    "Person": "人员",
    "Safety Cone": "安全锥",
    "Safety Vest": "安全背心",
    "machinery": "机械",
    "vehicle": "车辆",
}


def configure_fonts() -> None:
    zh_font = None
    for name in ["msyh.ttc", "simhei.ttf", "simsun.ttc"]:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            zh_font = font_manager.FontProperties(fname=str(path)).get_name()
            break
    candidates = []
    if zh_font:
        candidates.append(zh_font)
    candidates += ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = candidates
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False


def load_csv(name: str, index_col: str | int | None = 0) -> pd.DataFrame:
    return pd.read_csv(SOURCE / name, index_col=index_col, encoding="utf-8-sig")


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def grouped_bars(
    ax: plt.Axes,
    frame: pd.DataFrame,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
    legend: bool = False,
    value_rotation: int = 90,
) -> None:
    x = np.arange(len(frame.columns))
    width = 0.24
    for i, (method, color) in enumerate(zip(frame.index, COLORS)):
        bars = ax.bar(
            x + (i - 1) * width,
            frame.loc[method],
            width,
            color=color,
            edgecolor=EDGE,
            linewidth=0.55,
            label=method,
        )
        for bar, value in zip(bars, frame.loc[method]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.65,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.4,
                rotation=value_rotation,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.columns)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(length=2.5, width=0.7)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3, fontsize=6.3)


def figure_1_complete_ablation() -> None:
    overall = load_csv("model_overall_metrics.csv")
    coco = load_csv("coco_complete_metrics.csv")
    complexity = load_csv("model_complexity.csv")
    metric_names = {"Precision": "精确率", "Recall": "召回率", "mAP50": "mAP50", "mAP50-95": "mAP50-95"}

    fig, axes = plt.subplots(2, 3, figsize=(8.0, 6.1))
    plt.subplots_adjust(wspace=0.38, hspace=0.56)

    grouped_bars(
        axes[0, 0],
        overall[["Precision", "Recall", "mAP50", "mAP50-95"]].rename(columns=metric_names),
        "测试集得分（%）",
        (50, 100),
        legend=True,
    )
    axes[0, 0].set_title("整体检测性能")
    axes[0, 0].tick_params(axis="x", labelrotation=15, labelsize=6.2)
    panel_label(axes[0, 0], "a")

    grouped_bars(
        axes[0, 1],
        coco[["AP", "AP50", "AP75"]],
        "COCO AP（%）",
        (45, 90),
    )
    axes[0, 1].set_title("不同 IoU 阈值下的定位精度")
    panel_label(axes[0, 1], "b")

    grouped_bars(
        axes[0, 2],
        coco[["AP_small", "AP_medium", "AP_large"]].rename(
            columns={"AP_small": "小目标", "AP_medium": "中目标", "AP_large": "大目标"}
        ),
        "COCO AP（%）",
        (25, 75),
    )
    axes[0, 2].set_title("不同目标尺度的 AP")
    panel_label(axes[0, 2], "c")

    grouped_bars(
        axes[1, 0],
        coco[["AR_1", "AR_10", "AR_100"]].rename(
            columns={"AR_1": "AR@1", "AR_10": "AR@10", "AR_100": "AR@100"}
        ),
        "COCO AR（%）",
        (20, 65),
    )
    axes[1, 0].set_title("最大检测数量下的召回")
    panel_label(axes[1, 0], "d")

    grouped_bars(
        axes[1, 1],
        coco[["AR_small", "AR_medium", "AR_large"]].rename(
            columns={"AR_small": "小目标", "AR_medium": "中目标", "AR_large": "大目标"}
        ),
        "COCO AR（%）",
        (35, 78),
    )
    axes[1, 1].set_title("不同目标尺度的召回")
    panel_label(axes[1, 1], "e")

    ax = axes[1, 2]
    for method, color in zip(METHODS, COLORS):
        row = complexity.loc[method]
        ax.scatter(
            row["GFLOPs"],
            row["mAP50"],
            s=row["Parameters_M"] * 16,
            color=color,
            edgecolor=EDGE,
            linewidth=0.7,
            zorder=3,
        )
        ax.annotate(method.replace("YOLOv8s-", "+"), (row["GFLOPs"], row["mAP50"]), xytext=(4, 4), textcoords="offset points", fontsize=6)
    ax.set_xlabel("计算量（GFLOPs）")
    ax.set_ylabel("mAP50（%）")
    ax.set_xlim(26, 41)
    ax.set_ylim(80, 88)
    ax.set_title("精度—复杂度权衡")
    panel_label(ax, "f")
    save_all(fig, "图1_三组模型消融对比")


def figure_2_classwise() -> None:
    classwise = pd.read_csv(SOURCE / "classwise_map50_95.csv", encoding="utf-8-sig")
    classwise["类别"] = classwise["Class"].map(CLASS_ZH)
    frame = classwise.pivot(index="Method", columns="类别", values="mAP50-95").loc[METHODS]
    ordered = [CLASS_ZH[k] for k in CLASS_ZH]
    frame = frame[ordered]
    delta = pd.DataFrame(
        [
            frame.loc["YOLOv8s-CAA"] - frame.loc["YOLOv8s"],
            frame.loc["YOLOv8s-CAA-P2"] - frame.loc["YOLOv8s-CAA"],
        ],
        index=["CAA 相对基线", "P2 相对 CAA"],
    )

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.8), gridspec_kw={"height_ratios": [1.35, 1]})
    plt.subplots_adjust(hspace=0.86)

    ax = axes[0]
    im = ax.imshow(frame.to_numpy(), cmap="Blues", aspect="auto", vmin=20, vmax=75)
    for (i, j), value in np.ndenumerate(frame.to_numpy()):
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=5.6, color="white" if value > 55 else "#202020")
    ax.set_xticks(range(frame.shape[1]))
    ax.set_xticklabels(frame.columns, rotation=32, ha="right", fontsize=6.3)
    ax.set_yticks(range(frame.shape[0]))
    ax.set_yticklabels(frame.index)
    ax.set_title("各类别 mAP50-95（%）")
    ax.set_frame_on(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cbar.set_label("mAP50-95（%）")
    panel_label(ax, "a")

    ax = axes[1]
    norm = mpl.colors.TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7)
    im = ax.imshow(delta.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(delta.to_numpy()):
        ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=5.6, color="white" if abs(value) > 4.5 else "#202020")
    ax.set_xticks(range(delta.shape[1]))
    ax.set_xticklabels(delta.columns, rotation=32, ha="right", fontsize=6.3)
    ax.set_yticks(range(delta.shape[0]))
    ax.set_yticklabels(delta.index)
    ax.set_title("逐步改进带来的类别增益（百分点）")
    ax.set_frame_on(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cbar.set_label("Δ mAP50-95")
    panel_label(ax, "b")
    save_all(fig, "图2_类别指标与增益热力图")


def load_training() -> pd.DataFrame:
    return pd.read_csv(SOURCE / "training_history_all_models.csv", encoding="utf-8-sig")


def figure_3_training_dynamics() -> None:
    hist = load_training()
    panels = [
        ("metrics/precision(B)", "精确率（%）"),
        ("metrics/recall(B)", "召回率（%）"),
        ("metrics/mAP50(B)", "mAP50（%）"),
        ("metrics/mAP50-95(B)", "mAP50-95（%）"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.8), sharex=True)
    plt.subplots_adjust(wspace=0.28, hspace=0.36)
    for label, ax, (column, ylabel) in zip("abcd", axes.flat, panels):
        for method, color in zip(METHODS, COLORS):
            frame = hist[hist["Method"] == method]
            y = frame[column] * 100
            smooth = y.rolling(7, min_periods=1, center=True).mean()
            ax.plot(frame["epoch"], y, color=color, alpha=0.16, lw=0.55)
            ax.plot(frame["epoch"], smooth, color=color, lw=1.35, label=method)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("训练轮次")
        ax.set_xlim(1, 200)
        ax.tick_params(length=2.5)
        panel_label(ax, label)
    axes[0, 0].legend(loc="lower right", fontsize=6.2)
    save_all(fig, "图3_训练过程性能变化")


def figure_4_loss_curves() -> None:
    hist = load_training()
    loss_names = [("box", "边框回归损失"), ("cls", "分类损失"), ("dfl", "分布焦点损失")]
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 4.7), sharex=True)
    plt.subplots_adjust(wspace=0.3, hspace=0.38)
    for col, (key, title) in enumerate(loss_names):
        for row, prefix in enumerate(["train", "val"]):
            ax = axes[row, col]
            for method, color in zip(METHODS, COLORS):
                frame = hist[hist["Method"] == method]
                y = frame[f"{prefix}/{key}_loss"]
                ax.plot(frame["epoch"], y, color=color, alpha=0.18, lw=0.5)
                ax.plot(frame["epoch"], y.rolling(7, min_periods=1, center=True).mean(), color=color, lw=1.25, label=method)
            ax.set_title(("训练集 " if row == 0 else "验证集 ") + title)
            ax.set_xlabel("训练轮次")
            ax.set_ylabel("损失")
            ax.set_xlim(1, 200)
            panel_label(ax, "abcdef"[row * 3 + col])
    axes[0, 0].legend(fontsize=5.8)
    save_all(fig, "图4_训练与验证损失曲线")


def figure_5_inference_ablation() -> None:
    frame = load_csv("inference_ablation.csv")
    frame.index = ["640", "960", "1280", "640+TTA"]
    colors = ["#7884B4", "#A8A8A8", "#606060", "#E4CCD8"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.8))
    plt.subplots_adjust(wspace=0.3)

    ax = axes[0]
    x = np.arange(len(frame))
    bars = ax.bar(x, frame["mAP50-95"], color=colors, edgecolor=EDGE, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.set_ylabel("验证集 mAP50-95（%）")
    ax.set_ylim(35, 66)
    for bar, value in zip(bars, frame["mAP50-95"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.7, f"{value:.1f}", ha="center", fontsize=6)
    ax.set_title("推理配置对精度的影响")
    panel_label(ax, "a")

    ax = axes[1]
    bars = ax.bar(x, frame["Inference_ms"], color=colors, edgecolor=EDGE, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.set_ylabel("推理耗时（ms/图）")
    ax.set_ylim(0, 20)
    for bar, value in zip(bars, frame["Inference_ms"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.1f}", ha="center", fontsize=6)
    ax.set_title("推理配置对速度的影响")
    panel_label(ax, "b")
    save_all(fig, "图5_推理参数消融")


def figure_6_deployment() -> None:
    frame = load_csv("deployment_metrics.csv")
    deploy_colors = ["#7884B4", "#F0C0CC"]
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.95))
    plt.subplots_adjust(wspace=0.38)

    ax = axes[0]
    metric_frame = frame[["Precision", "Recall", "mAP50", "mAP50-95"]].rename(columns={"Precision": "精确率", "Recall": "召回率"})
    x = np.arange(len(metric_frame.columns))
    width = 0.34
    for i, (backend, color) in enumerate(zip(metric_frame.index, deploy_colors)):
        bars = ax.bar(x + (i - 0.5) * width, metric_frame.loc[backend], width, color=color, edgecolor=EDGE, linewidth=0.6, label=backend)
        for bar, value in zip(bars, metric_frame.loc[backend]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.7, f"{value:.1f}", ha="center", fontsize=5.4, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_frame.columns)
    ax.tick_params(axis="x", labelrotation=15, labelsize=6)
    ax.set_ylabel("测试集得分（%）")
    ax.set_ylim(50, 98)
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title("部署前后精度对比")
    panel_label(ax, "a")

    ax = axes[1]
    bottoms = np.zeros(len(frame))
    for column, label, color in zip(
        ["Preprocess_ms", "Inference_ms", "Postprocess_ms"],
        ["预处理", "模型推理", "后处理"],
        ["#B4C0E4", "#484878", "#D8D8D8"],
    ):
        ax.bar(frame.index, frame[column], bottom=bottoms, color=color, edgecolor=EDGE, linewidth=0.55, label=label)
        bottoms += frame[column].to_numpy()
    for i, value in enumerate(frame["End_to_end_ms"]):
        ax.text(i, value + 0.25, f"{value:.2f}", ha="center", fontsize=6)
    ax.set_ylabel("端到端耗时（ms/图）")
    ax.set_title("端到端延迟分解")
    ax.legend(fontsize=5.4)
    ax.tick_params(axis="x", rotation=18)
    panel_label(ax, "b")

    ax = axes[2]
    pt = frame.loc["PyTorch FP32"]
    trt = frame.loc["TensorRT FP16"]
    values = [pt["Inference_ms"] / trt["Inference_ms"], pt["End_to_end_ms"] / trt["End_to_end_ms"]]
    bars = ax.bar(["模型推理", "端到端"], values, color=["#484878", "#F0C0CC"], edgecolor=EDGE, linewidth=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15, f"{value:.1f}×", ha="center", fontsize=8, fontweight="bold")
    ax.set_ylabel("加速倍数")
    ax.set_ylim(0, max(values) + 1.2)
    ax.set_title("TensorRT FP16 加速效果")
    panel_label(ax, "c")
    save_all(fig, "图6_TensorRT部署加速")


def figure_7_localization() -> None:
    overall = load_csv("localization_finetune_test_overall.csv")
    coco = load_csv("localization_finetune_test_coco.csv")
    colors = ["#E4CCD8", "#D98FA8"]

    def paired(ax: plt.Axes, frame: pd.DataFrame, ylabel: str, ylim: tuple[float, float]) -> None:
        x = np.arange(len(frame.columns))
        width = 0.34
        for i, (label, color) in enumerate(zip(frame.index, colors)):
            bars = ax.bar(x + (i - 0.5) * width, frame.loc[label], width, color=color, edgecolor=EDGE, linewidth=0.6, label=label)
            for bar, value in zip(bars, frame.loc[label]):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.65, f"{value:.1f}", ha="center", fontsize=5.7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(frame.columns, rotation=15, ha="right", fontsize=6.2)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    plt.subplots_adjust(wspace=0.32)
    paired(
        axes[0],
        overall.rename(columns={"Precision": "精确率", "Recall": "召回率"}),
        "测试集检测指标（%）",
        (55, 98),
    )
    axes[0].set_title("定位精修前后检测指标")
    axes[0].legend(fontsize=6)
    panel_label(axes[0], "a")

    paired(axes[1], coco.rename(columns={"AP-small": "AP-small"}), "测试集 COCO AP（%）", (38, 90))
    axes[1].set_title("定位精修前后定位指标")
    panel_label(axes[1], "b")
    save_all(fig, "图7_定位精修消融")


def main() -> None:
    configure_fonts()
    figure_1_complete_ablation()
    figure_2_classwise()
    figure_3_training_dynamics()
    figure_4_loss_curves()
    figure_5_inference_ablation()
    figure_6_deployment()
    figure_7_localization()
    print(f"已保存中文图表到：{FIGURES}")


if __name__ == "__main__":
    main()
