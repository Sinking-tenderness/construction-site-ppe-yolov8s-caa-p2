from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def verify_yolo_split(split_dir: Path, class_count: int) -> dict[str, Any]:
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    missing_labels: list[str] = []
    invalid_rows: list[str] = []
    class_instances: Counter[int] = Counter()
    backgrounds = 0

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            backgrounds += 1
        for row_index, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                invalid_rows.append(f"{label_path.name}:{row_index}: expected 5 columns")
                continue
            try:
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
            except ValueError:
                invalid_rows.append(f"{label_path.name}:{row_index}: non-numeric value")
                continue
            if not 0 <= class_id < class_count:
                invalid_rows.append(f"{label_path.name}:{row_index}: class {class_id} out of range")
            if any(value < 0 or value > 1 for value in values):
                invalid_rows.append(f"{label_path.name}:{row_index}: coordinate outside [0, 1]")
            class_instances[class_id] += 1

    return {
        "images": len(images),
        "background_images": backgrounds,
        "missing_labels": missing_labels,
        "invalid_rows": invalid_rows,
        "class_instances": dict(sorted(class_instances.items())),
    }


def yolo_split_to_coco(
    split_dir: Path,
    output_json: Path,
    class_names: list[str],
) -> dict[str, Any]:
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    image_paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    coco: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index, "name": name, "supercategory": "ppe"}
            for index, name in enumerate(class_names)
        ],
    }
    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, cx, cy, box_width, box_height = map(float, line.split())
            absolute_width = box_width * width
            absolute_height = box_height * height
            x = cx * width - absolute_width / 2
            y = cy * height - absolute_height / 2
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": int(class_id),
                    "bbox": [x, y, absolute_width, absolute_height],
                    "area": absolute_width * absolute_height,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    return coco

