from __future__ import annotations

import csv
import json
import platform
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


GPU_FIELDS = [
    "timestamp",
    "index",
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
]


def _run_text(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def collect_environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "git_commit": _run_text(["git", "rev-parse", "HEAD"]),
        "nvidia_smi": _run_text(["nvidia-smi"]) if shutil.which("nvidia-smi") else "not found",
    }
    try:
        import torch
        import ultralytics

        info.update(
            {
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu_count": torch.cuda.device_count(),
                "gpus": [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ],
                "ultralytics": ultralytics.__version__,
            }
        )
    except Exception as exc:
        info["python_packages_error"] = repr(exc)
    return info


def save_environment(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(collect_environment(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class GpuTelemetry:
    def __init__(self, output_csv: str | Path, interval_seconds: float = 5.0) -> None:
        self.output_csv = Path(output_csv)
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not shutil.which("nvidia-smi"):
            return
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 2)

    def _loop(self) -> None:
        query = ",".join(GPU_FIELDS[1:])
        header_written = self.output_csv.exists() and self.output_csv.stat().st_size > 0
        while not self._stop.is_set():
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--query-gpu={query}",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                now = datetime.now(timezone.utc).isoformat()
                with self.output_csv.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    if not header_written:
                        writer.writerow(GPU_FIELDS)
                        header_written = True
                    for line in output.strip().splitlines():
                        writer.writerow([now, *[value.strip() for value in line.split(",")]])
            except Exception:
                pass
            self._stop.wait(self.interval_seconds)

