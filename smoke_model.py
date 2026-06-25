from __future__ import annotations

import argparse

import torch
from ultralytics import YOLO

from ppe_modules import register_custom_modules


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()

    torch.set_num_threads(1)

    baseline = YOLO("weights/yolov8s.pt")
    print("BASELINE_BUILD_OK", sum(parameter.numel() for parameter in baseline.model.parameters()))

    register_custom_modules()
    caa = YOLO("models/yolov8s-caa.yaml")
    caa.load("weights/yolov8s.pt")
    print(
        "CAA_BUILD_OK",
        sum(parameter.numel() for parameter in caa.model.parameters()),
        type(caa.model.model[6]).__name__,
        type(caa.model.model[8]).__name__,
    )

    if args.forward:
        sample = torch.zeros(1, 3, args.size, args.size)
        baseline.model.eval()
        caa.model.eval()
        with torch.no_grad():
            baseline.model(sample)
            caa.model(sample)
        print("FORWARD_OK", tuple(sample.shape))


if __name__ == "__main__":
    main()
