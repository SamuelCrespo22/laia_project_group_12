"""Benchmark incremental performance reports on Windows and Linux."""

import argparse
import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from src.monitoring.performance import build_report_incremental


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic-dir", required=True)
    parser.add_argument("--mode", default="live")
    args = parser.parse_args()

    process = psutil.Process(os.getpid())
    peak_memory = [process.memory_info().rss]
    peak_disk = [0]
    stop = threading.Event()

    def monitor_resources():
        temporary_root = Path(tempfile.gettempdir())

        while not stop.wait(0.05):
            peak_memory[0] = max(
                peak_memory[0],
                process.memory_info().rss,
            )

            current_disk = 0

            for directory in temporary_root.glob("flight-performance-*"):
                if not directory.is_dir():
                    continue

                for file in directory.glob("*"):
                    try:
                        if file.is_file():
                            current_disk += file.stat().st_size
                    except OSError:
                        continue

            peak_disk[0] = max(peak_disk[0], current_disk)

    monitor = threading.Thread(
        target=monitor_resources,
        daemon=True,
    )

    monitor.start()
    start = time.perf_counter()

    try:
        report = build_report_incremental(
            traffic_dir=args.traffic_dir,
            mode=args.mode,
            min_support=1,
            margin=0.1,
            window_days=30,
            now=datetime.now(timezone.utc),
        )
    finally:
        stop.set()
        monitor.join()
        peak_memory[0] = max(
            peak_memory[0],
            process.memory_info().rss,
        )

    elapsed = time.perf_counter() - start

    result = {
        "elapsed_seconds": round(elapsed, 2),
        "flights": (
            report["overall"]["support"] if report["overall"] is not None else 0
        ),
        "rounds": len(report["rounds"]),
        "days": len(report["days"]),
        "peak_memory_mib": round(peak_memory[0] / (1024**2), 2),
        "peak_sqlite_disk_mib": round(peak_disk[0] / (1024**2), 2),
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
