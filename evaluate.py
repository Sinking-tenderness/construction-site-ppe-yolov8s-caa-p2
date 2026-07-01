from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

from ppe_modules import register_custom_modules
from utils.config import resolve_project_path
from utils.telemetry import save_environment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="artifacts/evaluation")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    register_custom_modules()
    tag = args.tag or Path(args.model).parent.parent.name
    output = resolve_project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_environment(output / "environment.json")

    model_path = resolve_project_path(args.model)
    model = YOLO(str(model_path), task="detect")
    if model_path.suffix == ".pt":
        model.info(verbose=True)
    started_at = time.time()
    metrics = model.val(
        data=str(resolve_project_path(args.data)),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(output),
        name=tag,
        exist_ok=True,
    )
    summary = {
        "model": args.model,
        "tag": tag,
        "split": args.split,
        "elapsed_seconds": time.time() - started_at,
        "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
        "per_class_map50_95": {
            metrics.names[index]: float(value)
            for index, value in enumerate(metrics.box.maps)
        },
        "speed_ms_per_image": metrics.speed,
    }
    (output / f"{tag}_{args.split}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
