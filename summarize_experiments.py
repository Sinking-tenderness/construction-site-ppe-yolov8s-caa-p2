from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from utils.config import resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts")
    parser.add_argument("--output", default="artifacts/experiment_summary.csv")
    args = parser.parse_args()

    records = []
    for path in resolve_project_path(args.root).rglob("*.json"):
        if path.name == "environment.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        record = {"file": str(path)}
        for key, value in data.items():
            if isinstance(value, dict):
                for child_key, child_value in value.items():
                    if isinstance(child_value, (int, float, str, bool)):
                        record[f"{key}.{child_key}"] = child_value
            elif isinstance(value, (int, float, str, bool)):
                record[key] = value
        records.append(record)

    frame = pd.DataFrame(records)
    output = resolve_project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(frame.to_string(index=False))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
