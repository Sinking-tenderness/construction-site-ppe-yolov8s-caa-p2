from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
SOURCE = ROOT / "source_data"
FIGURES = ROOT / "figures"
SOURCE.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

METHODS = ["YOLOv8s", "YOLOv8s-CAA", "YOLOv8s-CAA-P2"]
COLORS = ["#7884B4", "#B4C0E4", "#F0C0CC"]
EDGE = "#303030"


def load_json(name: str) -> dict:
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
    )


def grouped_bars(
    ax: plt.Axes,
    frame: pd.DataFrame,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
    legend: bool = False,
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
                value + 0.7,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.2,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.columns)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(length=2.5, width=0.7)
    if legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.24),
            ncol=3,
            fontsize=6.3,
        )


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(
        FIGURES / f"{stem}.tiff",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def build_source_data() -> dict[str, pd.DataFrame]:
    test_files = ["baseline_test.json", "caa_test.json", "caa_p2_test.json"]
    coco_files = ["baseline_coco.json", "caa_coco.json", "caa_p2_coco.json"]

    overall_rows = []
    class_rows = []
    coco_rows = []
    for method, test_name, coco_name in zip(METHODS, test_files, coco_files):
        test = load_json(test_name)
        metrics = test["metrics"]
        overall_rows.append(
            {
                "Method": method,
                "Precision": metrics["metrics/precision(B)"] * 100,
                "Recall": metrics["metrics/recall(B)"] * 100,
                "mAP50": metrics["metrics/mAP50(B)"] * 100,
                "mAP50-95": metrics["metrics/mAP50-95(B)"] * 100,
                "Inference_ms": test["speed_ms_per_image"]["inference"],
            }
        )
        for cls, value in test["per_class_map50_95"].items():
            class_rows.append(
                {"Method": method, "Class": cls, "mAP50-95": value * 100}
            )
        coco = load_json(coco_name)["metrics"]
        coco_rows.append({"Method": method, **{k: v * 100 for k, v in coco.items()}})

    overall = pd.DataFrame(overall_rows).set_index("Method")
    coco = pd.DataFrame(coco_rows).set_index("Method")
    classwise = pd.DataFrame(class_rows)
    complexity = pd.DataFrame(
        {
            "Method": METHODS,
            "Parameters_M": [11.139470, 11.814798, 11.314904],
            "GFLOPs": [28.7, 29.5, 37.9],
            "Inference_ms": overall["Inference_ms"].to_numpy(),
            "mAP50": overall["mAP50"].to_numpy(),
        }
    ).set_index("Method")

    deployment_rows = []
    for label, filename in [
        ("PyTorch FP32", "caa_p2_locft_pytorch_fp32.json"),
        ("TensorRT FP16", "caa_p2_locft_tensorrt_fp16.json"),
    ]:
        data = load_json(filename)
        speed = data["speed_ms_per_image"]
        metrics = data["metrics"]
        deployment_rows.append(
            {
                "Backend": label,
                "Precision": metrics["metrics/precision(B)"] * 100,
                "Recall": metrics["metrics/recall(B)"] * 100,
                "mAP50": metrics["metrics/mAP50(B)"] * 100,
                "mAP50-95": metrics["metrics/mAP50-95(B)"] * 100,
                "Preprocess_ms": speed["preprocess"],
                "Inference_ms": speed["inference"],
                "Postprocess_ms": speed["postprocess"],
                "End_to_end_ms": speed["preprocess"]
                + speed["inference"]
                + speed["postprocess"],
            }
        )
    deployment = pd.DataFrame(deployment_rows).set_index("Backend")

    inference_rows = []
    for label, filename in [
        ("640", "caa_val_640.json"),
        ("960", "caa_val_960.json"),
        ("1280", "caa_val_1280.json"),
        ("640 + TTA", "caa_val_640_tta.json"),
    ]:
        data = load_json(filename)
        m = data["metrics"]
        s = data["speed_ms_per_image"]
        inference_rows.append(
            {
                "Configuration": label,
                "Precision": m["metrics/precision(B)"] * 100,
                "Recall": m["metrics/recall(B)"] * 100,
                "mAP50": m["metrics/mAP50(B)"] * 100,
                "mAP50-95": m["metrics/mAP50-95(B)"] * 100,
                "Inference_ms": s["inference"],
            }
        )
    inference = pd.DataFrame(inference_rows).set_index("Configuration")

    overall.to_csv(SOURCE / "model_overall_metrics.csv", encoding="utf-8-sig")
    coco.to_csv(SOURCE / "coco_complete_metrics.csv", encoding="utf-8-sig")
    classwise.to_csv(SOURCE / "classwise_map50_95.csv", index=False, encoding="utf-8-sig")
    complexity.to_csv(SOURCE / "model_complexity.csv", encoding="utf-8-sig")
    deployment.to_csv(SOURCE / "deployment_metrics.csv", encoding="utf-8-sig")
    inference.to_csv(SOURCE / "inference_ablation.csv", encoding="utf-8-sig")
    return {
        "overall": overall,
        "coco": coco,
        "classwise": classwise,
        "complexity": complexity,
        "deployment": deployment,
        "inference": inference,
    }


def figure_complete_ablation(data: dict[str, pd.DataFrame]) -> None:
    overall = data["overall"]
    coco = data["coco"]
    complexity = data["complexity"]

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.7))
    plt.subplots_adjust(wspace=0.36, hspace=0.52)

    grouped_bars(
        axes[0, 0],
        overall[["Precision", "Recall", "mAP50", "mAP50-95"]],
        "Score (%)",
        (50, 100),
        legend=True,
    )
    axes[0, 0].set_title("Overall detection performance")
    axes[0, 0].tick_params(axis="x", labelrotation=15, labelsize=6)
    panel_label(axes[0, 0], "a")

    grouped_bars(
        axes[0, 1],
        coco[["AP", "AP50", "AP75"]],
        "COCO AP (%)",
        (45, 90),
    )
    axes[0, 1].set_title("IoU-dependent precision")
    panel_label(axes[0, 1], "b")

    grouped_bars(
        axes[0, 2],
        coco[["AP_small", "AP_medium", "AP_large"]].rename(
            columns={"AP_small": "Small", "AP_medium": "Medium", "AP_large": "Large"}
        ),
        "COCO AP (%)",
        (25, 75),
    )
    axes[0, 2].set_title("Object-scale precision")
    panel_label(axes[0, 2], "c")

    grouped_bars(
        axes[1, 0],
        coco[["AR_1", "AR_10", "AR_100"]].rename(
            columns={"AR_1": "AR@1", "AR_10": "AR@10", "AR_100": "AR@100"}
        ),
        "COCO AR (%)",
        (20, 65),
    )
    axes[1, 0].set_title("Recall by max detections")
    panel_label(axes[1, 0], "d")

    grouped_bars(
        axes[1, 1],
        coco[["AR_small", "AR_medium", "AR_large"]].rename(
            columns={"AR_small": "Small", "AR_medium": "Medium", "AR_large": "Large"}
        ),
        "COCO AR (%)",
        (35, 78),
    )
    axes[1, 1].set_title("Object-scale recall")
    panel_label(axes[1, 1], "e")

    ax = axes[1, 2]
    for method, color in zip(METHODS, COLORS):
        row = complexity.loc[method]
        ax.scatter(
            row["GFLOPs"],
            row["mAP50"],
            s=row["Parameters_M"] * 15,
            color=color,
            edgecolor=EDGE,
            linewidth=0.7,
            zorder=3,
        )
        ax.annotate(
            method.replace("YOLOv8s-", "+"),
            (row["GFLOPs"], row["mAP50"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=5.8,
        )
    ax.set_xlabel("Complexity (GFLOPs)")
    ax.set_ylabel("mAP50 (%)")
    ax.set_xlim(26, 41)
    ax.set_ylim(80, 88)
    ax.set_title("Accuracy–complexity trade-off")
    panel_label(ax, "f")

    save_all(fig, "figure_1_complete_ablation")


def figure_classwise(data: dict[str, pd.DataFrame]) -> None:
    frame = data["classwise"].pivot(index="Method", columns="Class", values="mAP50-95")
    frame = frame.loc[METHODS]
    delta = pd.DataFrame(
        [
            frame.loc["YOLOv8s-CAA"] - frame.loc["YOLOv8s"],
            frame.loc["YOLOv8s-CAA-P2"] - frame.loc["YOLOv8s-CAA"],
        ],
        index=["CAA − baseline", "P2 − CAA"],
    )
    frame.to_csv(SOURCE / "classwise_map50_95_matrix.csv", encoding="utf-8-sig")
    delta.to_csv(SOURCE / "classwise_delta_matrix.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 4.1),
        gridspec_kw={"height_ratios": [1.35, 1]},
    )
    plt.subplots_adjust(hspace=1.05)

    ax = axes[0]
    im = ax.imshow(frame.to_numpy(), cmap="Blues", aspect="auto", vmin=20, vmax=75)
    for (i, j), value in np.ndenumerate(frame.to_numpy()):
        ax.text(
            j,
            i,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=5.4,
            color="white" if value > 55 else "#202020",
        )
    ax.set_xticks(range(frame.shape[1]))
    ax.set_xticklabels(frame.columns, rotation=35, ha="right", fontsize=5.8)
    ax.set_yticks(range(frame.shape[0]))
    ax.set_yticklabels(frame.index)
    ax.set_title("Per-class mAP50–95 (%)")
    ax.set_frame_on(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cbar.set_label("mAP50–95 (%)")
    panel_label(ax, "a")

    ax = axes[1]
    norm = mpl.colors.TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7)
    im = ax.imshow(delta.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(delta.to_numpy()):
        ax.text(
            j,
            i,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=5.4,
            color="white" if abs(value) > 4.5 else "#202020",
        )
    ax.set_xticks(range(delta.shape[1]))
    ax.set_xticklabels(delta.columns, rotation=35, ha="right", fontsize=5.8)
    ax.set_yticks(range(delta.shape[0]))
    ax.set_yticklabels(delta.index)
    ax.set_title("Incremental class-wise change (percentage points)")
    ax.set_frame_on(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cbar.set_label("Δ mAP50–95")
    panel_label(ax, "b")

    save_all(fig, "figure_2_classwise_analysis")


def load_training_frames() -> dict[str, pd.DataFrame]:
    files = {
        "YOLOv8s": "baseline_results.csv",
        "YOLOv8s-CAA": "caa_results.csv",
        "YOLOv8s-CAA-P2": "caa_p2_results.csv",
    }
    frames = {}
    long_parts = []
    for method, filename in files.items():
        frame = pd.read_csv(RAW / filename)
        frame.columns = frame.columns.str.strip()
        frames[method] = frame
        copy = frame.copy()
        copy.insert(0, "Method", method)
        long_parts.append(copy)
    pd.concat(long_parts, ignore_index=True).to_csv(
        SOURCE / "training_history_all_models.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return frames


def figure_training_metrics(frames: dict[str, pd.DataFrame]) -> None:
    panels = [
        ("metrics/precision(B)", "Precision (%)"),
        ("metrics/recall(B)", "Recall (%)"),
        ("metrics/mAP50(B)", "mAP50 (%)"),
        ("metrics/mAP50-95(B)", "mAP50–95 (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.5), sharex=True)
    plt.subplots_adjust(wspace=0.28, hspace=0.35)
    for label, ax, (column, ylabel) in zip("abcd", axes.flat, panels):
        for method, color in zip(METHODS, COLORS):
            frame = frames[method]
            y = frame[column] * 100
            smooth = y.rolling(7, min_periods=1, center=True).mean()
            ax.plot(frame["epoch"], y, color=color, alpha=0.18, lw=0.55)
            ax.plot(frame["epoch"], smooth, color=color, lw=1.35, label=method)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 200)
        ax.tick_params(length=2.5)
        panel_label(ax, label)
    axes[0, 0].legend(loc="lower right", fontsize=6.1)
    save_all(fig, "figure_3_training_dynamics")


def figure_losses(frames: dict[str, pd.DataFrame]) -> None:
    loss_names = [("box", "Box loss"), ("cls", "Classification loss"), ("dfl", "DFL")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True)
    plt.subplots_adjust(wspace=0.3, hspace=0.36)
    for col, (key, title) in enumerate(loss_names):
        for row, prefix in enumerate(["train", "val"]):
            ax = axes[row, col]
            for method, color in zip(METHODS, COLORS):
                frame = frames[method]
                y = frame[f"{prefix}/{key}_loss"]
                ax.plot(frame["epoch"], y, color=color, alpha=0.2, lw=0.5)
                ax.plot(
                    frame["epoch"],
                    y.rolling(7, min_periods=1, center=True).mean(),
                    color=color,
                    lw=1.25,
                    label=method,
                )
            ax.set_title(f"{'Training' if row == 0 else 'Validation'} {title.lower()}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_xlim(1, 200)
            panel_label(ax, "abcdef"[row * 3 + col])
    axes[0, 0].legend(fontsize=5.8)
    save_all(fig, "figure_4_loss_curves")


def figure_inference_ablation(data: dict[str, pd.DataFrame]) -> None:
    frame = data["inference"]
    colors = ["#7884B4", "#A8A8A8", "#606060", "#E4CCD8"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    plt.subplots_adjust(wspace=0.32)

    ax = axes[0]
    x = np.arange(len(frame))
    bars = ax.bar(
        x,
        frame["mAP50-95"],
        color=colors,
        edgecolor=EDGE,
        linewidth=0.6,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.set_ylabel("Validation mAP50–95 (%)")
    ax.set_ylim(35, 66)
    for bar, value in zip(bars, frame["mAP50-95"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.1f}",
            ha="center",
            fontsize=6,
        )
    ax.set_title("Inference configuration accuracy")
    panel_label(ax, "a")

    ax = axes[1]
    bars = ax.bar(
        x,
        frame["Inference_ms"],
        color=colors,
        edgecolor=EDGE,
        linewidth=0.6,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.set_ylabel("Inference time (ms/image)")
    ax.set_ylim(0, 20)
    for bar, value in zip(bars, frame["Inference_ms"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.5,
            f"{value:.1f}",
            ha="center",
            fontsize=6,
        )
    ax.set_title("Inference configuration latency")
    panel_label(ax, "b")
    save_all(fig, "figure_5_inference_ablation")


def figure_deployment(data: dict[str, pd.DataFrame]) -> None:
    frame = data["deployment"]
    deploy_colors = ["#7884B4", "#F0C0CC"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    plt.subplots_adjust(wspace=0.38)

    ax = axes[0]
    metric_frame = frame[["Precision", "Recall", "mAP50", "mAP50-95"]]
    x = np.arange(len(metric_frame.columns))
    width = 0.34
    for i, (backend, color) in enumerate(zip(metric_frame.index, deploy_colors)):
        bars = ax.bar(
            x + (i - 0.5) * width,
            metric_frame.loc[backend],
            width,
            color=color,
            edgecolor=EDGE,
            linewidth=0.6,
            label=backend,
        )
        for bar, value in zip(bars, metric_frame.loc[backend]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.7,
                f"{value:.1f}",
                ha="center",
                fontsize=5.3,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_frame.columns)
    ax.tick_params(axis="x", labelrotation=15, labelsize=6)
    ax.set_ylabel("Test score (%)")
    ax.set_ylim(50, 98)
    ax.legend(
        fontsize=5.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
    )
    ax.set_title("Deployment accuracy")
    panel_label(ax, "a")

    ax = axes[1]
    bottoms = np.zeros(len(frame))
    segment_colors = ["#B4C0E4", "#484878", "#D8D8D8"]
    for column, label, color in zip(
        ["Preprocess_ms", "Inference_ms", "Postprocess_ms"],
        ["Preprocess", "Inference", "Postprocess"],
        segment_colors,
    ):
        ax.bar(
            frame.index,
            frame[column],
            bottom=bottoms,
            color=color,
            edgecolor=EDGE,
            linewidth=0.55,
            label=label,
        )
        bottoms += frame[column].to_numpy()
    for i, value in enumerate(frame["End_to_end_ms"]):
        ax.text(i, value + 0.25, f"{value:.2f}", ha="center", fontsize=6)
    ax.set_ylabel("Time (ms/image)")
    ax.set_title("End-to-end latency")
    ax.legend(fontsize=5.4)
    ax.tick_params(axis="x", rotation=20)
    panel_label(ax, "b")

    ax = axes[2]
    pt = frame.loc["PyTorch FP32"]
    trt = frame.loc["TensorRT FP16"]
    values = [
        pt["Inference_ms"] / trt["Inference_ms"],
        pt["End_to_end_ms"] / trt["End_to_end_ms"],
    ]
    bars = ax.bar(
        ["Inference", "End-to-end"],
        values,
        color=["#484878", "#F0C0CC"],
        edgecolor=EDGE,
        linewidth=0.6,
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{value:.1f}×",
            ha="center",
            fontsize=7,
            fontweight="bold",
        )
    ax.set_ylabel("Speed-up")
    ax.set_ylim(0, max(values) + 1.2)
    ax.set_title("TensorRT acceleration")
    panel_label(ax, "c")
    save_all(fig, "figure_6_tensorrt_deployment")


def figure_localization_finetune() -> None:
    labels = ["Original P2", "P2 + LocFT"]
    colors = ["#E4CCD8", "#D98FA8"]

    def overall_frame(original_name: str, finetuned_name: str) -> pd.DataFrame:
        rows = []
        for label, filename in zip(labels, [original_name, finetuned_name]):
            metrics = load_json(filename)["metrics"]
            rows.append(
                {
                    "Strategy": label,
                    "Precision": metrics["metrics/precision(B)"] * 100,
                    "Recall": metrics["metrics/recall(B)"] * 100,
                    "mAP50": metrics["metrics/mAP50(B)"] * 100,
                    "mAP50-95": metrics["metrics/mAP50-95(B)"] * 100,
                }
            )
        return pd.DataFrame(rows).set_index("Strategy")

    def coco_frame(original_name: str, finetuned_name: str) -> pd.DataFrame:
        rows = []
        for label, filename in zip(labels, [original_name, finetuned_name]):
            metrics = load_json(filename)["metrics"]
            rows.append(
                {
                    "Strategy": label,
                    "AP": metrics["AP"] * 100,
                    "AP50": metrics["AP50"] * 100,
                    "AP75": metrics["AP75"] * 100,
                    "AP-small": metrics["AP_small"] * 100,
                }
            )
        return pd.DataFrame(rows).set_index("Strategy")

    val_overall = overall_frame("caa_p2_original_val.json", "caa_p2_locft_val.json")
    val_coco = coco_frame(
        "caa_p2_original_val_coco.json", "caa_p2_locft_val_coco.json"
    )
    test_overall = overall_frame("caa_p2_test.json", "caa_p2_locft_test.json")
    test_coco = coco_frame("caa_p2_coco.json", "caa_p2_locft_coco.json")

    val_overall.to_csv(
        SOURCE / "localization_finetune_validation_overall.csv", encoding="utf-8-sig"
    )
    val_coco.to_csv(
        SOURCE / "localization_finetune_validation_coco.csv", encoding="utf-8-sig"
    )
    test_overall.to_csv(
        SOURCE / "localization_finetune_test_overall.csv", encoding="utf-8-sig"
    )
    test_coco.to_csv(
        SOURCE / "localization_finetune_test_coco.csv", encoding="utf-8-sig"
    )

    def paired(ax: plt.Axes, frame: pd.DataFrame, ylabel: str, ylim) -> None:
        x = np.arange(len(frame.columns))
        width = 0.34
        for i, (label, color) in enumerate(zip(frame.index, colors)):
            bars = ax.bar(
                x + (i - 0.5) * width,
                frame.loc[label],
                width,
                color=color,
                edgecolor=EDGE,
                linewidth=0.6,
                label=label,
            )
            for bar, value in zip(bars, frame.loc[label]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.65,
                    f"{value:.1f}",
                    ha="center",
                    fontsize=5.5,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(frame.columns, rotation=15, ha="right", fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    plt.subplots_adjust(wspace=0.3, hspace=0.45)
    paired(axes[0, 0], val_overall, "Validation score (%)", (55, 98))
    axes[0, 0].set_title("Validation: detector metrics")
    axes[0, 0].legend(fontsize=6)
    panel_label(axes[0, 0], "a")

    paired(axes[0, 1], val_coco, "Validation COCO AP (%)", (40, 92))
    axes[0, 1].set_title("Validation: localization metrics")
    panel_label(axes[0, 1], "b")

    paired(axes[1, 0], test_overall, "Test score (%)", (55, 98))
    axes[1, 0].set_title("Held-out test: detector metrics")
    panel_label(axes[1, 0], "c")

    paired(axes[1, 1], test_coco, "Test COCO AP (%)", (38, 90))
    axes[1, 1].set_title("Held-out test: localization metrics")
    panel_label(axes[1, 1], "d")
    save_all(fig, "figure_7_localization_finetune")


def main() -> None:
    data = build_source_data()
    frames = load_training_frames()
    figure_complete_ablation(data)
    figure_classwise(data)
    figure_training_metrics(frames)
    figure_losses(frames)
    figure_inference_ablation(data)
    figure_deployment(data)
    figure_localization_finetune()
    print(f"Saved figures to {FIGURES}")
    print(f"Saved source data to {SOURCE}")


if __name__ == "__main__":
    main()
