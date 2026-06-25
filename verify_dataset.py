from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from utils.dataset import verify_yolo_split, yolo_split_to_coco


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--make-coco", action="store_true")
    args = parser.parse_args()

    data_config_path = Path(args.data).resolve()
    config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    project_root = data_config_path.parent.parent
    root = (project_root / config["path"]).resolve()
    names_value = config["names"]
    class_names = (
        [names_value[index] for index in sorted(names_value)]
        if isinstance(names_value, dict)
        else list(names_value)
    )

    report = {}
    failed = False
    for split_name, config_key in (("train", "train"), ("valid", "val"), ("test", "test")):
        split_dir = root / Path(config[config_key]).parent
        split_report = verify_yolo_split(split_dir, len(class_names))
        report[split_name] = split_report
        failed |= bool(split_report["missing_labels"] or split_report["invalid_rows"])
        if args.make_coco:
            yolo_split_to_coco(
                split_dir,
                root / "annotations" / f"instances_{split_name}.json",
                class_names,
            )

    output = root / "dataset_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report saved to {output}")
    if failed:
        raise SystemExit("Dataset verification failed")


if __name__ == "__main__":
    main()
