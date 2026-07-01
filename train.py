from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from ppe_modules import register_custom_modules
from utils.config import ROOT, load_yaml, resolve_project_path
from utils.telemetry import GpuTelemetry, save_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=["baseline", "caa", "caa_p2"],
        required=True,
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--weights", default="weights/yolov8s.pt")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def build_model(variant: str, pretrained_weights: str) -> YOLO:
    pretrained_path = resolve_project_path(pretrained_weights)
    if variant == "baseline":
        return YOLO(str(pretrained_path))

    register_custom_modules()
    model_config = {
        "caa": "yolov8s-caa.yaml",
        "caa_p2": "yolov8s-caa-p2.yaml",
    }[variant]
    model = YOLO(str(ROOT / "models" / model_config))
    model.load(str(pretrained_path))
    return model


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_project_path(args.config))
    for key in ("epochs", "imgsz", "batch", "device", "workers"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    name = args.name or f"yolov8s_{args.variant}_e{config['epochs']}_seed{config['seed']}"
    project = resolve_project_path(args.project)
    run_dir = project / name
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved = {
        **config,
        "variant": args.variant,
        "data": str(resolve_project_path(args.data)),
        "weights": args.weights,
        "fraction": args.fraction,
        "project": str(project),
        "name": name,
        "resume": args.resume,
    }
    (run_dir / "requested_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False),
        encoding="utf-8",
    )
    save_environment(run_dir / "environment.json")

    telemetry = GpuTelemetry(run_dir / "gpu_telemetry.csv")
    telemetry.start()
    started_at = time.time()
    try:
        model = build_model(args.variant, args.weights)
        model.info(verbose=True)
        results = model.train(
            data=resolved["data"],
            epochs=config["epochs"],
            imgsz=config["imgsz"],
            batch=config["batch"],
            workers=config["workers"],
            patience=config["patience"],
            optimizer=config["optimizer"],
            lr0=config["lr0"],
            lrf=config["lrf"],
            weight_decay=config["weight_decay"],
            dropout=config["dropout"],
            device=config["device"],
            amp=config["amp"],
            seed=config["seed"],
            deterministic=config["deterministic"],
            cache=config["cache"],
            close_mosaic=config["close_mosaic"],
            fraction=args.fraction,
            val=True,
            plots=True,
            save=True,
            project=str(project),
            name=name,
            exist_ok=True,
            resume=args.resume,
            verbose=True,
        )
        summary = {
            "variant": args.variant,
            "elapsed_seconds": time.time() - started_at,
            "save_dir": str(results.save_dir),
            "results_dict": {
                key: float(value) for key, value in results.results_dict.items()
            },
        }
        (run_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    finally:
        telemetry.stop()


if __name__ == "__main__":
    main()
