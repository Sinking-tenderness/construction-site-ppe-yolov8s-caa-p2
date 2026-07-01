from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

from ppe_modules import register_custom_modules
from utils.config import resolve_project_path
from utils.telemetry import GpuTelemetry, save_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="runs/train/yolov8s_caa_p2_e200_seed88/weights/best.pt",
    )
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="yolov8s_caa_p2_locft_e30_seed88")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    register_custom_modules()

    project = resolve_project_path(args.project)
    run_dir = project / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": str(resolve_project_path(args.model)),
        "data": str(resolve_project_path(args.data)),
        "epochs": args.epochs,
        "imgsz": 640,
        "batch": args.batch,
        "device": args.device,
        "optimizer": "AdamW",
        "lr0": 0.0001,
        "lrf": 0.1,
        "cos_lr": True,
        "warmup_epochs": 1,
        "box": 9.0,
        "dfl": 2.0,
        "cls": 0.5,
        "mosaic": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "scale": 0.2,
        "translate": 0.05,
        "fliplr": 0.5,
        "patience": 10,
        "seed": 88,
        "deterministic": True,
    }
    (run_dir / "requested_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    save_environment(run_dir / "environment.json")

    telemetry = GpuTelemetry(run_dir / "gpu_telemetry.csv")
    telemetry.start()
    started_at = time.time()
    try:
        model = YOLO(config["model"])
        results = model.train(
            data=config["data"],
            epochs=config["epochs"],
            imgsz=config["imgsz"],
            batch=config["batch"],
            device=config["device"],
            optimizer=config["optimizer"],
            lr0=config["lr0"],
            lrf=config["lrf"],
            cos_lr=config["cos_lr"],
            warmup_epochs=config["warmup_epochs"],
            box=config["box"],
            dfl=config["dfl"],
            cls=config["cls"],
            mosaic=config["mosaic"],
            mixup=config["mixup"],
            cutmix=config["cutmix"],
            scale=config["scale"],
            translate=config["translate"],
            fliplr=config["fliplr"],
            patience=config["patience"],
            seed=config["seed"],
            deterministic=config["deterministic"],
            val=True,
            plots=True,
            save=True,
            project=str(project),
            name=args.name,
            exist_ok=True,
            verbose=True,
        )
        summary = {
            "strategy": "localization_finetune",
            "elapsed_seconds": time.time() - started_at,
            "save_dir": str(results.save_dir),
            "results_dict": {
                key: float(value) for key, value in results.results_dict.items()
            },
        }
        (run_dir / "finetune_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    finally:
        telemetry.stop()


if __name__ == "__main__":
    main()
