"""Labelled evaluation rounds: live /classify inputs joined with their /labels.

This is the continuous-training dataset (Issue 5.2). Each row is one flight of a
round that has received its labels. The flight is parsed and typed by the data
contract exactly like an API request, and carries the round's ``request_id``,
its position in the round, the model version that served it, and the logged
prediction and class probabilities. Rows are sorted by round time, request_id
and position, so the same logs always give the same table.

Flights whose instance does not parse, or whose label is not a known class, are
dropped and counted in the manifest; they cannot be trained on.

Usage: python -m src.data.rounds [--traffic-dir DIR]
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from src.api.inference import parse_instance
from src.data.contract import records_to_frame
from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH
from src.monitoring.performance import read
from src.monitoring.traffic import normalize_mode

ROUND_COLUMNS = ["request_id", "position", "predicted_at", "model_version"]
PROBABILITIES = [f"p_{name}" for name in CLASSES]


def _probabilities(prediction, size):
    order, values = prediction.get("class_order"), prediction.get("probabilities")
    if not (isinstance(order, list) and sorted(order) == sorted(CLASSES)):
        return [None] * size
    if not (isinstance(values, list) and len(values) == size):
        return [None] * size
    return [
        (
            [row[order.index(name)] for name in CLASSES]
            if isinstance(row, list) and len(row) == len(CLASSES)
            else None
        )
        for row in values
    ]


def labelled_rounds(directory, skipped):
    """One typed row per labelled, parseable flight of the rounds in ``directory``."""
    predictions = read(directory, "predictions", skipped)
    labels = read(directory, "labels", skipped)
    if waiting := len(predictions.keys() - labels.keys()):
        skipped["awaiting_labels"] += waiting
    meta, records, outcomes = [], [], []
    for request_id in sorted(labels):
        prediction = predictions.get(request_id)
        if prediction is None:
            skipped["labels_without_predictions"] += 1
            continue
        truth = labels[request_id].get("labels")
        instances = prediction.get("instances")
        guesses = prediction.get("classifications")
        if not (
            isinstance(truth, list)
            and isinstance(instances, list)
            and isinstance(guesses, list)
            and len(truth) == len(instances) == len(guesses)
        ):
            skipped["misaligned_rounds"] += 1
            continue
        common = {
            "request_id": request_id,
            "predicted_at": str(prediction.get("received_at", "")),
            "model_version": str((prediction.get("model") or {}).get("version")),
        }
        rows = zip(truth, instances, guesses, _probabilities(prediction, len(truth)))
        for position, (label, instance, guess, probabilities) in enumerate(rows):
            if label not in CLASSES:
                skipped["unknown_labels"] += 1
                continue
            record, _ = parse_instance(instance)
            if record is None:
                skipped["unparseable_instances"] += 1
                continue
            meta.append({**common, "position": position})
            records.append(record)
            outcomes.append(
                [
                    label,
                    guess if guess in CLASSES else None,
                    *(probabilities or [None] * 3),
                ]
            )

    frame = pd.concat(
        [
            pd.DataFrame(meta, columns=ROUND_COLUMNS),
            records_to_frame(records),
            pd.DataFrame(outcomes, columns=["label", "prediction", *PROBABILITIES]),
        ],
        axis=1,
    )
    frame["position"] = frame["position"].astype("int32")
    frame[PROBABILITIES] = frame[PROBABILITIES].astype("float64")
    for column in (
        "request_id",
        "predicted_at",
        "model_version",
        "label",
        "prediction",
    ):
        frame[column] = frame[column].astype("string")
    return frame.sort_values(
        ["predicted_at", "request_id", "position"], ignore_index=True
    )


def manifest(frame, skipped, mode, output):
    dates = frame["FL_DATE"]
    return {
        "mode": mode,
        "rounds": int(frame["request_id"].nunique()),
        "flights": len(frame),
        "flight_dates": {
            "first": dates.min().date().isoformat() if len(frame) else None,
            "last": dates.max().date().isoformat() if len(frame) else None,
            "days": int(dates.dt.normalize().nunique()),
        },
        "labels": {name: int((frame["label"] == name).sum()) for name in CLASSES},
        "model_versions": sorted(frame["model_version"].dropna().unique().tolist()),
        "skipped": {key: count for key, count in sorted(skipped.items()) if count},
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["continuous_training"]["rounds"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_traffic = os.environ.get("TRAFFIC_DIR") or config["serving"]["traffic_dir"]
    parser.add_argument("--traffic-dir", type=Path, default=Path(default_traffic))
    parser.add_argument("--output", type=Path, default=Path(settings["output_path"]))
    parser.add_argument(
        "--manifest", type=Path, default=Path(settings["manifest_path"])
    )
    args = parser.parse_args(argv)

    mode = normalize_mode(settings["mode"])
    skipped = Counter()
    frame = labelled_rounds(args.traffic_dir / mode, skipped)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False, compression="zstd")
    summary = manifest(frame, skipped, mode, args.output)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"{summary['rounds']} rounds, {summary['flights']} flights "
        f"({summary['flight_dates']['first']} to {summary['flight_dates']['last']}) "
        f"-> {args.output}"
    )
    return summary


if __name__ == "__main__":
    main()
