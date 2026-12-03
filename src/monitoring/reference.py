"""Training reference for drift detection, with a calibration of its thresholds.

Reads the published temporal splits (``python -m src.data.make_dataset``)
through the training feature step and writes ``monitoring.drift.reference_path``:
decile edges and bin shares of each numeric feature, the share of every
category and of every class, all over the train split. As calibration, it adds
the PSI of every day of the validation and test splits against train: what a
day of flights after the training period looks like without any known change.

Usage: python -m src.monitoring.reference
"""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.preprocessor import DEFAULT_CONFIG_PATH, load_config
from src.data.temporal_split import load_published_splits
from src.models.dataset import prepared_batches
from src.monitoring.drift import buckets, psi, shares


def count(path, period, settings, by_day):
    """{window: {feature: Counter(value)}} with the classes under "classes"."""
    windows = defaultdict(lambda: defaultdict(Counter))
    for X, y, _, _ in prepared_batches(path, period, load_config()):
        keys = (
            X["FL_DATE"].astype(str).str[:10] if by_day else pd.Series("all", X.index)
        )
        for key, rows in X.groupby(keys).groups.items():
            window = windows[key]
            for name in settings["numeric_features"] + settings["categorical_features"]:
                window[name].update(X.loc[rows, name].dropna().value_counts().to_dict())
            window["classes"].update(y.loc[rows].astype(str).value_counts().to_dict())
    return windows


def decile_edges(counts, bins):
    """Values at the 1/bins, 2/bins, ... quantiles, without duplicates."""
    values = np.array(sorted(counts), dtype=float)
    cumulative = np.cumsum([counts[v] for v in sorted(counts)])
    targets = cumulative[-1] * np.arange(1, bins) / bins
    return sorted(set(values[np.searchsorted(cumulative, targets)].tolist()))


def build_reference(train, settings, source):
    reference = {"source": source, "numeric": {}, "categorical": {}}
    for name in settings["numeric_features"]:
        edges = decile_edges(train[name], settings["numeric_bins"])
        bins = Counter()
        for bucket, n in zip(
            np.searchsorted(edges, list(train[name])), train[name].values()
        ):
            bins[int(bucket)] += n
        total = sum(bins.values())
        reference["numeric"][name] = {
            "edges": edges,
            "shares": [bins[i] / total for i in range(len(edges) + 1)],
        }
    for name in settings["categorical_features"]:
        reference["categorical"][name] = shares(train[name])
    reference["classes"] = shares(train["classes"])
    return reference


def calibrate(days, reference, settings):
    """Median, 95th percentile and maximum of the daily PSI of each feature."""
    daily = defaultdict(list)
    for window in days.values():
        for name in settings["numeric_features"] + settings["categorical_features"]:
            expected, actual = buckets(
                name, window[name], reference, settings["min_category_share"]
            )
            daily[name].append(psi(expected, actual))
        daily["classes"].append(psi(reference["classes"], shares(window["classes"])))
    return {
        name: {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
        for name, values in daily.items()
    } | {"days": len(days)}


def main():
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["drift"]
    paths = load_published_splits(config["training"]["manifest_path"])
    periods = config["temporal_split"]

    train = count(paths["train"], periods["train"], settings, by_day=False)["all"]
    source = {
        "split": "train",
        "start": periods["train"]["start"],
        "end": periods["train"]["end"],
        "rows": sum(train["classes"].values()),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    reference = build_reference(train, settings, source)
    reference["calibration"] = {
        split: calibrate(
            count(paths[split], periods[split], settings, by_day=True),
            reference,
            settings,
        )
        for split in ("validation", "test")
    }
    output = Path(settings["reference_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reference, indent=1, sort_keys=True) + "\n")
    print(json.dumps(reference["calibration"], indent=1))


if __name__ == "__main__":
    main()
