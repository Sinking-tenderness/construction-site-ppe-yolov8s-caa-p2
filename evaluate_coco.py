from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from ppe_modules import register_custom_modules
from utils.config import resolve_project_path


METRIC_NAMES = [
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR_1",
    "AR_10",
    "AR_100",
    "AR_small",
    "AR_medium",
    "AR_large",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", default="data/ppe/test/images")
    parser.add_argument("--annotations", default="data/ppe/annotations/instances_test.json")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--output", default="artifacts/coco_standard")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    register_custom_modules()
    model_path = resolve_project_path(args.model)
    tag = args.tag or model_path.parent.parent.name
    image_dir = resolve_project_path(args.images)
    annotation_path = resolve_project_path(args.annotations)
    output_dir = resolve_project_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco_gt = COCO(str(annotation_path))
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])
    model = YOLO(str(model_path))
    predictions: list[dict[str, object]] = []
    timings: list[float] = []

    for image_info in coco_gt.dataset["images"]:
        image_path = image_dir / image_info["file_name"]
        started_at = time.perf_counter()
        result = model.predict(
            str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )[0]
        timings.append(time.perf_counter() - started_at)
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            predictions.append(
                {
                    "image_id": image_info["id"],
                    "category_id": int(box.cls.item()),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf.item()),
                }
            )

    prediction_json = output_dir / f"{tag}_standard_predictions.json"
    prediction_json.write_text(json.dumps(predictions), encoding="utf-8")
    coco_dt = coco_gt.loadRes(str(prediction_json))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    summary = {
        "model": str(model_path),
        "tag": tag,
        "method": "standard",
        "imgsz": args.imgsz,
        "metrics": dict(zip(METRIC_NAMES, [float(value) for value in evaluator.stats])),
        "mean_seconds_per_image": sum(timings) / len(timings),
        "fps": len(timings) / sum(timings),
    }
    summary_path = output_dir / f"{tag}_standard_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
