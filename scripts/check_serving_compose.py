"""Exercise the local Compose API before and after a service restart."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import requests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--day", default="2023-07-31")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--restored-from", type=Path)
    parser.add_argument("--expect-cold", action="store_true")
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    health = requests.get(base + "/health", timeout=10)
    health.raise_for_status()
    payload = {
        "start_date": args.day,
        "end_date": args.day,
        "origin": "JFK",
        "carrier": "AA",
    }

    def request():
        start = perf_counter()
        response = requests.post(base + "/predict-period", json=payload, timeout=180)
        if not response.ok:
            raise RuntimeError(f"{response.status_code}: {response.text[:500]}")
        report = response.json()
        if report["status"] != "complete" or not report["predictions"]:
            raise ValueError(f"Expected covered flights: {report['coverage']}")
        return perf_counter() - start, report

    if args.restored_from:
        old = json.loads(args.restored_from.read_bytes())
        observations = [request()]
        if observations[0][1]["coverage"][0]["cache"] != "disk":
            raise ValueError(
                "The first request after restart did not use persistent cache"
            )
        if observations[0][1]["predictions"] != old["predictions"]:
            raise ValueError("Predictions changed after restart")
    else:
        with ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(request) for _ in range(2)]
            observations = [job.result() for job in pending]
        observations.append(request())
        if args.expect_cold:
            statuses = sorted(
                report["coverage"][0]["cache"] for _, report in observations[:2]
            )
            if statuses != ["built", "memory"]:
                raise ValueError(
                    f"Expected one cold build under concurrency, got {statuses}"
                )
        if observations[-1][1]["coverage"][0]["cache"] != "memory":
            raise ValueError("Warm request did not reuse the memory cache")
    predictions = observations[0][1]["predictions"]
    if any(report["predictions"] != predictions for _, report in observations):
        raise ValueError("Repeated requests produced different predictions")
    legacy = requests.post(
        base + "/classify",
        json={
            "instances": [
                {
                    "FL_DATE": "2023-07-31",
                    "OP_UNIQUE_CARRIER": "AA",
                    "ORIGIN": "JFK",
                    "DEST": "LAX",
                    "CRS_DEP_TIME": 900,
                    "CRS_ARR_TIME": 1215,
                    "CRS_ELAPSED_TIME": 375,
                    "DISTANCE": 2475,
                }
            ]
        },
        timeout=30,
    )
    legacy.raise_for_status()
    summary = {
        "cache": [report["coverage"][0]["cache"] for _, report in observations],
        "seconds": [seconds for seconds, _ in observations],
        "rows": len(predictions),
        "legacy": legacy.json(),
    }
    if args.output:
        args.output.write_text(
            json.dumps({**summary, "predictions": predictions}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
