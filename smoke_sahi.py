from __future__ import annotations

import argparse
from pathlib import Path

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="weights/author_best.pt")
    args = parser.parse_args()

    image_path = next(Path("data/ppe/test/images").glob("*"))
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.model,
        confidence_threshold=0.25,
        device="cpu",
    )
    result = get_sliced_prediction(
        str(image_path),
        model,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        postprocess_type="NMM",
        verbose=0,
    )
    print("SAHI_OK", image_path.name, len(result.object_prediction_list))


if __name__ == "__main__":
    main()
