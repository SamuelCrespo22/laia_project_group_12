"""Compare direct cold replay with reuse of a frozen day matrix."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from scripts.evaluate_nodrift_months import (
    atomic_json,
    classifier,
    month_end,
    read_bundle,
    verified_sources,
)
from src.features.replay import FrozenTransform, Replay
from src.models.resources import measure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--day", type=pd.Timestamp, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    paths, _ = verified_sources(args.raw, args.day.to_period("M"))
    read_bundle(args.bundle)
    model = classifier(args.bundle)
    transform = FrozenTransform.from_package(args.bundle)
    replay = Replay.from_package(paths, args.bundle, future_block_end=month_end)
    with measure("cpu") as materialize:
        frame, positions = replay.day(args.day)
        daily = transform.matrix(frame)
    results = {
        "day": args.day.date().isoformat(),
        "daily_rows": len(daily),
        "daily_matrix_bytes": daily.nbytes,
        "materialize_day": materialize,
        "materialize_raw_rows": replay.source_rows,
        "materialize_raw_dataframe_bytes": replay.source_bytes,
        "requests": {},
    }
    for size in (1, 256):
        chosen = np.linspace(0, len(daily) - 1, num=size, dtype=int)
        direct = Replay.from_package(paths, args.bundle, future_block_end=month_end)
        with measure("cpu") as cold:
            request, _ = direct.day(args.day, select=lambda _: positions[chosen])
            matrix = transform.matrix(request)
            expected = model.predict_proba(matrix)
        observations = []
        for _ in range(5):
            with measure("cpu") as hot:
                cached = daily[chosen]
                actual = model.predict_proba(cached)
            np.testing.assert_array_equal(matrix, cached)
            np.testing.assert_array_equal(expected, actual)
            observations.append(hot)
        results["requests"][str(size)] = {
            "cold": cold,
            "cold_raw_rows": direct.source_rows,
            "cold_raw_dataframe_bytes": direct.source_bytes,
            "hot_median_seconds": median(row["seconds"] for row in observations),
            "hot_peak_rss_bytes": max(row["rss_peak_bytes"] for row in observations),
            "hot_raw_rows": 0,
        }
    atomic_json(args.output, results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
