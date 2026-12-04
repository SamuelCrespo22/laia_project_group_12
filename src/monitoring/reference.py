"""Training reference for drift detection, with a calibration of its limits.

Reads the published temporal splits (``python -m src.data.make_dataset``)
through the training feature step and writes ``monitoring.drift.reference_path``
over the train split: decile edges and bin shares of each numeric feature, the
share of every category and class, and the same shares within each month and
weekday (categories below ``min_category_share`` already pooled) and within
each departure-time block (``DEP_TIME_BLK``). Calendar features are only
compared with the whole split. For label shift, it also keeps the class
shares of every airline and airport (and of all flights) per month.

As calibration, every day of the validation and test splits (the six months
after training) is compared with it, whole and cut into rounds of
``round.calibration_size`` flights in departure order, as the leaderboard sends
them: the PSI a window shows without any known change. Their class shares are
compared the same way, per ``performance.window_days`` window.

Usage: python -m src.monitoring.reference
"""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH, load_config
from src.data.temporal_split import load_published_splits
from src.models.dataset import prepared_batches
from src.monitoring.drift import OTHER, calendar, observed, shares, window
from src.monitoring.performance import ALL, GROUPS, label_shift

# Training flights a group needs in a month to get class shares.
MIN_LABEL_FLIGHTS = 100


def features(settings):
    return settings["numeric_features"] + settings["categorical_features"]


def count_train(path, period, settings):
    """Value counts of the train split: overall, per month and weekday, and per
    departure-time block."""
    total = defaultdict(Counter)
    days = defaultdict(lambda: defaultdict(Counter))
    blocks = defaultdict(lambda: defaultdict(Counter))
    labels = Counter()  # (column, value, month, class): flights
    for X, y, _, _ in prepared_batches(path, period, load_config()):
        groups = pd.DataFrame({c: X[c].astype(str).values for c in GROUPS})
        groups[ALL], groups["month"] = ALL, X["MONTH"].astype(int).values
        groups["label"] = y.astype(str).values
        for column in (ALL, *GROUPS):
            for key, n in groups.groupby([column, "month", "label"]).size().items():
                labels[(column, *key)] += n
        for name in features(settings):
            total[name].update(X[name].dropna().value_counts().to_dict())
        total["classes"].update(y.astype(str).value_counts().to_dict())
        names = [
            n for n in features(settings) if n not in settings["calendar_features"]
        ]
        for groups, key in ((days, calendar(X)), (blocks, X["DEP_TIME_BLK"])):
            for value, rows in X.groupby(key).groups.items():
                for name in names:
                    counts = X.loc[rows, name].dropna().value_counts().to_dict()
                    groups[str(value)][name].update(counts)
    return total, days, blocks, labels


def decile_edges(counts, bins):
    """Values at the 1/bins, 2/bins, ... quantiles, without duplicates."""
    values = np.array(sorted(counts), dtype=float)
    cumulative = np.cumsum([counts[v] for v in sorted(counts)])
    targets = cumulative[-1] * np.arange(1, bins) / bins
    return sorted(set(values[np.searchsorted(cumulative, targets)].tolist()))


def pooled(values, min_share):
    """Shares at or above ``min_share``, the rest in OTHER."""
    kept = {value: share for value, share in values.items() if share >= min_share}
    return {**kept, OTHER: max(0.0, 1.0 - sum(kept.values()))}


def label_shares(labels):
    """{column: {value: {month: class shares in CLASSES order}}}."""
    by_group = defaultdict(Counter)
    for (column, value, month, name), n in labels.items():
        by_group[(column, value, str(month))][name] += n
    reference = defaultdict(dict)
    for (column, value, month), counts in sorted(by_group.items()):
        if sum(counts.values()) >= MIN_LABEL_FLIGHTS:
            values = shares(counts)
            reference[column].setdefault(value, {})[month] = [
                round(values.get(name, 0.0), 4) for name in CLASSES
            ]
    return dict(reference)


def build_reference(total, days, blocks, settings, source, labels=None):
    reference = {"source": source, "numeric": {}, "categorical": {}}
    for name in settings["numeric_features"]:
        reference["numeric"][name] = {
            "edges": decile_edges(total[name], settings["numeric_bins"])
        }
        binned = observed(name, total[name], reference)
        reference["numeric"][name]["shares"] = [
            binned.get(str(i), 0.0)
            for i in range(len(reference["numeric"][name]["edges"]) + 1)
        ]
    for name in settings["categorical_features"]:
        reference["categorical"][name] = shares(total[name])
    reference["classes"] = shares(total["classes"])
    reference["calendar"] = {
        key: {
            name: (
                observed(name, counts[name], reference)
                if name in reference["numeric"]
                else pooled(shares(counts[name]), settings["min_category_share"])
            )
            for name in counts
        }
        for key, counts in sorted(days.items())
    }
    reference["blocks"] = {
        block: {name: observed(name, counts[name], reference) for name in counts}
        for block, counts in sorted(blocks.items())
    }
    reference["labels"] = label_shares(labels or {})
    return reference


def load_split(path, period, settings):
    """The features and class of one split, as one frame (validation and test
    are small)."""
    columns = sorted(set(features(settings)) | {"FL_DATE"})
    return pd.concat(
        X[columns].assign(label=y.astype(str).values)
        for X, y, _, _ in prepared_batches(path, period, load_config())
    )


def summary(values):
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def calibrate(frame, reference, settings):
    """PSI of every whole day and of every round-sized slice of it, by feature."""
    size = settings["round"]["calibration_size"]
    days, rounds = defaultdict(list), defaultdict(list)
    for _, day in frame.groupby(frame["FL_DATE"].astype(str)):
        for name, value in window(day, reference, settings, "day")["psi"].items():
            days[name].append(value)
        day = day.sort_values("CRS_DEP_TIME", kind="stable")
        for start in range(0, len(day) - size + 1, size):
            chunk = day.iloc[start : start + size]
            for name, value in window(chunk, reference, settings, "round")[
                "psi"
            ].items():
                rounds[name].append(value)
    return {
        "days": {name: summary(v) for name, v in days.items()},
        "rounds": {name: summary(v) for name, v in rounds.items()},
        "n_days": len(next(iter(days.values()), [])),
        "n_rounds": len(next(iter(rounds.values()), [])),
    }


def calibrate_labels(frame, labels, settings, window_days):
    """Label PSI of every ``window_days`` window of flight days, per group
    column, and how many groups of a window reach the limit."""
    frame = frame.assign(month=frame["MONTH"].astype(int))
    for column in GROUPS:
        frame[column] = frame[column].astype(str)
    day = pd.to_datetime(frame["FL_DATE"])
    windows = (day - day.min()).dt.days // window_days
    values, flagged = defaultdict(list), []
    for _, group in frame.groupby(windows):
        shift = label_shift(group, labels, settings)
        for row in shift["groups"]:
            values[row["column"]].append(row["psi"])
        flagged.append(sum(row["shifted"] for row in shift["groups"]))
    return {
        "psi": {column: summary(v) for column, v in values.items()},
        "share_at_limit": {
            column: float(np.mean(np.array(v) >= settings["psi_limit"]))
            for column, v in values.items()
        },
        "groups_at_limit_per_window": summary(flagged),
        "n_windows": len(flagged),
    }


def main():
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["drift"]
    paths = load_published_splits(config["training"]["manifest_path"])
    periods = config["temporal_split"]

    total, days, blocks, labels = count_train(
        paths["train"], periods["train"], settings
    )
    source = {
        "split": "train",
        "start": periods["train"]["start"],
        "end": periods["train"]["end"],
        "rows": sum(total["classes"].values()),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    reference = build_reference(total, days, blocks, settings, source, labels)
    performance = config["monitoring"]["performance"]
    reference["calibration"], reference["label_calibration"] = {}, {}
    for split in ("validation", "test"):
        frame = load_split(paths[split], periods[split], settings)
        reference["calibration"][split] = calibrate(frame, reference, settings)
        reference["label_calibration"][split] = calibrate_labels(
            frame,
            reference["labels"],
            performance["label_shift"],
            performance["window_days"],
        )
    output = Path(settings["reference_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reference, indent=1, sort_keys=True) + "\n")
    print(json.dumps(reference["calibration"], indent=1))
    print(json.dumps(reference["label_calibration"], indent=1))


if __name__ == "__main__":
    main()
