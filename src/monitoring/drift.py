"""Input and prediction drift of live traffic against the training split.

Per round (one leaderboard request) and per day, live flights go through the
model's contract parsing and feature step and are compared with the train
split reference (``src.monitoring.reference``) by the Population Stability
Index: numeric features over the training decile bins, categorical features
over the training categories (rare ones pooled into ``<other>``, never seen
ones into ``<unseen>``). The share of each predicted class is reported too, but
without a verdict: the true class mix already moves from day to day with the
weather, and a class-weighted model does not predict the training shares.

A feature drifts when its PSI reaches ``psi_drift`` or more than
``max_unseen_share`` of its values are unseen; windows with fewer than
``min_flights`` flights get no verdict. Only live traffic keeps its inputs.

Usage: python -m src.monitoring.drift
"""

import argparse
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.api.inference import parse_instance
from src.data.contract import records_to_frame
from src.data.preprocessor import DEFAULT_CONFIG_PATH, build_features
from src.monitoring.performance import read

OTHER, UNSEEN = "<other>", "<unseen>"
EPSILON = 1e-4  # floor for empty buckets, so PSI stays finite


def psi(expected, actual):
    """Population Stability Index between two {bucket: share} distributions."""
    total = 0.0
    for bucket in expected.keys() | actual.keys():
        e = max(expected.get(bucket, 0.0), EPSILON)
        a = max(actual.get(bucket, 0.0), EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def shares(counts):
    total = sum(counts.values())
    return {str(key): n / total for key, n in counts.items()} if total else {}


def buckets(name, counts, reference, min_share):
    """(expected, actual) bucket shares of {value: count} for one feature."""
    if name in reference["numeric"]:
        ref = reference["numeric"][name]
        bins = np.searchsorted(ref["edges"], np.array(list(counts), dtype=float))
        binned = Counter()
        for bucket, n in zip(bins, counts.values()):
            binned[int(bucket)] += n
        return shares(dict(enumerate(ref["shares"]))), shares(binned)
    seen = reference["categorical"][name]
    kept = {value: share for value, share in seen.items() if share >= min_share}
    expected = {**kept, OTHER: 1.0 - sum(kept.values())}
    pooled = Counter()
    for value, n in counts.items():
        pooled[value if value in kept else OTHER if value in seen else UNSEEN] += n
    return expected, shares(pooled)


def live_flights(directory, skipped):
    """One row per parseable live flight: features, prediction, round, time."""
    frames = []
    for request_id, entry in read(directory, "predictions", skipped).items():
        instances, predicted = entry.get("instances"), entry.get("classifications")
        if not isinstance(instances, list) or len(instances) != len(predicted or []):
            skipped["rounds_without_inputs"] += 1
            continue
        parsed = [(parse_instance(i)[0], p) for i, p in zip(instances, predicted)]
        records = [(record, p) for record, p in parsed if record is not None]
        skipped["unusable_flights"] += len(parsed) - len(records)
        if records:
            frame = build_features(records_to_frame([r for r, _ in records]))
            frame["prediction"] = [p for _, p in records]
            frame["request_id"] = str(request_id)
            frame["received_at"] = str(entry.get("received_at", ""))
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def compare(frame, reference, settings):
    """PSI per feature and for the predictions, with the verdict of the window."""
    result = {"flights": len(frame), "psi": {}, "unseen_share": {}}
    for name in settings["numeric_features"] + settings["categorical_features"]:
        counts = Counter(frame[name].dropna().tolist())
        expected, actual = buckets(
            name, counts, reference, settings["min_category_share"]
        )
        result["psi"][name] = psi(expected, actual)
        if name in settings["categorical_features"]:
            result["unseen_share"][name] = actual.get(UNSEEN, 0.0)
    result["predicted_share"] = shares(Counter(frame["prediction"]))

    enough = len(frame) >= settings["min_flights"]
    psis, unseen = result["psi"], result["unseen_share"]
    drifted = {n for n, v in psis.items() if v >= settings["psi_drift"]}
    drifted |= {n for n, s in unseen.items() if s > settings["max_unseen_share"]}
    warned = {n for n, v in psis.items() if v >= settings["psi_warning"]}
    result["drifted"] = sorted(drifted) if enough else None
    result["warnings"] = sorted(warned - drifted) if enough else None
    return result


def build_report(traffic_dir, reference, settings, now=None):
    skipped = Counter()
    frame = live_flights(Path(traffic_dir) / "live", skipped)
    rounds, days = [], {}
    if frame is not None:
        for request_id, group in frame.groupby("request_id"):
            row = {
                "request_id": request_id,
                "received_at": group["received_at"].iloc[0],
            }
            rounds.append({**row, **compare(group, reference, settings)})
        for day, group in frame.groupby(frame["received_at"].str[:10]):
            days[day] = compare(group, reference, settings)
    now = now or datetime.now(timezone.utc)
    return {
        "mode": "live",
        "generated_at": now.isoformat(timespec="seconds"),
        "reference": reference["source"],
        "rounds": sorted(rounds, key=lambda row: row["received_at"]),
        "days": days,
        "skipped": {key: n for key, n in sorted(skipped.items()) if n},
    }


def render_markdown(report):
    lines = ["# Drift report (live)", ""]
    if not report["days"]:
        return "\n".join(lines + ["No live flights with inputs yet.", ""])
    day = max(report["days"])
    latest = report["days"][day]
    drifted = ", ".join(latest["drifted"] or []) or "none"
    lines += [f"{day}: {latest['flights']} flights, drifted: {drifted}.", ""]
    lines += ["| Feature | PSI | Unseen |", "| :--- | ---: | ---: |"]
    for name, value in latest["psi"].items():
        unseen = latest["unseen_share"].get(name)
        unseen = "" if unseen is None else f"{unseen:.3f}"
        lines.append(f"| {name} | {value:.3f} | {unseen} |")
    lines += ["", "Rounds:", ""]
    for row in report["rounds"]:
        verdict = "too few flights" if row["drifted"] is None else row["drifted"]
        lines.append(
            f"- {row['received_at'][:16]} {row['request_id']} "
            f"({row['flights']} flights): {verdict or 'no drift'}"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["drift"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    traffic = os.environ.get("TRAFFIC_DIR") or config["serving"]["traffic_dir"]
    parser.add_argument("--traffic-dir", type=Path, default=Path(traffic))
    parser.add_argument(
        "--reference", type=Path, default=Path(settings["reference_path"])
    )
    parser.add_argument("--output", type=Path, default=Path("reports/drift"))
    args = parser.parse_args(argv)

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    report = build_report(args.traffic_dir, reference, settings)
    folder = args.output / "live"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "drift.json").write_text(json.dumps(report, indent=2) + "\n")
    (folder / "drift.md").write_text(render_markdown(report))
    return report


if __name__ == "__main__":
    main()
