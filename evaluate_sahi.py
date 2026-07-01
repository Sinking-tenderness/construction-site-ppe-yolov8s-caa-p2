from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from ppe_modules import register_custom_modules
from utils.config import resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", default="data/ppe/test/images")
    parser.add_argument("--annotations", default="data/ppe/annotations/instances_test.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--postprocess", choices=["NMS", "NMM"], default="NMM")
    parser.add_argument("--output", default="artifacts/sahi")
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
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(model_path),
        confidence_threshold=args.conf,
        device=args.device,
    )

    predictions: list[dict[str, object]] = []
    timings: list[float] = []
    for image_info in coco_gt.dataset["images"]:
        image_path = image_dir / image_info["file_name"]
        started_at = time.perf_counter()
        result = get_sliced_prediction(
            str(image_path),
            detection_model,
            slice_height=args.slice,
            slice_width=args.slice,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
            postprocess_type=args.postprocess,
            postprocess_match_threshold=0.5,
            verbose=0,
        )
        timings.append(time.perf_counter() - started_at)
        for prediction in result.object_prediction_list:
            x1, y1, x2, y2 = prediction.bbox.to_xyxy()
            predictions.append(
                {
                    "image_id": image_info["id"],
                    "category_id": int(prediction.category.id),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(prediction.score.value),
                }
            )

    prediction_json = output_dir / f"{tag}_sahi_predictions.json"
    prediction_json.write_text(json.dumps(predictions), encoding="utf-8")
    coco_dt = coco_gt.loadRes(str(prediction_json))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    labels = [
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
    summary = {
        "model": args.model,
        "tag": tag,
        "slice": args.slice,
        "overlap": args.overlap,
        "postprocess": args.postprocess,
        "metrics": dict(zip(labels, [float(value) for value in evaluator.stats])),
        "mean_seconds_per_image": sum(timings) / len(timings),
        "fps": len(timings) / sum(timings),
    }
    summary_path = output_dir / f"{tag}_sahi_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
