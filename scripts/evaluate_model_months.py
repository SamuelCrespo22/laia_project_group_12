"""Write frozen retrospective predictions to disk before running a separate label join."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data.preprocessor import (
    CLASSES,
    filter_valid_flights,
    label_delay_severity,
    load_config,
)
from src.features.replay import FrozenTransform, Replay
from src.features.temporal_audit import month_end
from src.models.evaluation import measure


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_sources(raw, month):
    manifest = json.loads((raw / "manifest.json").read_bytes())
    paths = []
    identities = {}
    # The following month is outside the chosen FL_DATE cutoff, even if its events exist.
    for period in (month - 1, month):
        record = manifest[str(period)]
        path = raw / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Raw partition digest does not match manifest: {path}")
        identities[str(period)] = record["sha256"]
        paths.append(str(path))
    return paths, identities


def read_bundle(bundle):
    manifest_file = bundle / "manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    for name, expected in manifest["files"].items():
        if digest(bundle / name) != expected:
            raise ValueError(f"Package artifact digest differs: {name}")
    return manifest, digest(manifest_file)


def classifier(bundle):
    model = joblib.load(bundle / "model.joblib")
    model.named_steps["model"].set_params(device="cpu", n_jobs=2)
    if model.classes_.tolist() != [0, 1, 2]:
        raise ValueError("Unexpected baseline class order")
    return model


def atomic_json(path, payload):
    staging = path.with_suffix(f".{uuid4().hex}.pending")
    try:
        staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def predict_month(raw, bundle, month, output):
    paths, identities = verified_sources(raw, month)
    manifest, package_digest = read_bundle(bundle)
    if manifest["refit"] != "tr_v_t":
        raise ValueError("Monthly evaluation requires the frozen Tr+V+T package")
    replay = Replay.from_package(paths, bundle, future_block_end=month_end)
    transform = FrozenTransform.from_package(bundle)
    model = classifier(bundle)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "bundle_sha256": package_digest,
        "partitions": identities,
        "policy": "last_service_day_of_target_month_v1",
        "month": str(month),
        "class_order": list(CLASSES),
    }
    stamp = output / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != provenance:
        raise ValueError("Existing predictions have different provenance")
    atomic_json(stamp, provenance)
    for day in pd.date_range(month.start_time, month.end_time.normalize()):
        file = output / f"{day.date()}.npz"
        if file.is_file():
            continue
        frame, positions = replay.day(day)
        probabilities = model.predict_proba(transform.matrix(frame))
        staging = file.with_suffix(".pending")
        with staging.open("wb") as stream:
            np.savez(stream, position=positions, probabilities=probabilities)
        staging.replace(file)
        print(f"{day.date()} scored {len(positions)} BTS rows", flush=True)


def evaluate_month(raw, bundle, month, output):
    _, identities = verified_sources(raw, month)
    _, package_digest = read_bundle(bundle)
    provenance = json.loads((output / "provenance.json").read_bytes())
    if (provenance["bundle_sha256"], provenance["partitions"], provenance["month"]) != (
        package_digest,
        identities,
        str(month),
    ):
        raise ValueError("Labels and predictions refer to different snapshots")
    preprocessing = load_config(bundle / "training_source/configs/config.yaml")
    record = json.loads((raw / "manifest.json").read_bytes())[str(month)]
    labels = pd.read_parquet(
        raw / record["file"], columns=["FL_DATE", "ARR_DELAY", "CANCELLED", "DIVERTED"]
    )
    confusion = np.zeros((3, 3), dtype=np.int64)
    predicted_rows = 0
    for day in pd.date_range(month.start_time, month.end_time.normalize()):
        # This reader joins labels only to an already persisted prediction artifact.
        with np.load(output / f"{day.date()}.npz", allow_pickle=False) as scores:
            rows = labels.loc[labels.FL_DATE.eq(day)].reset_index(drop=True)
            if not np.array_equal(scores["position"], np.arange(len(rows))):
                raise ValueError(
                    f"Prediction and label positions do not match for {day.date()}"
                )
            eligible = filter_valid_flights(rows)
            actual = pd.Categorical(
                label_delay_severity(eligible.ARR_DELAY, preprocessing),
                categories=CLASSES,
            )
            predicted = scores["probabilities"][eligible.index].argmax(axis=1)
            confusion += confusion_matrix(actual.codes, predicted, labels=[0, 1, 2])
            predicted_rows += len(rows)
    row, col = np.indices(confusion.shape)
    _, _, f1, support = precision_recall_fscore_support(
        row.ravel(),
        col.ravel(),
        sample_weight=confusion.ravel(),
        labels=[0, 1, 2],
        zero_division=0,
    )
    report = {
        **provenance,
        "predicted_rows": predicted_rows,
        "evaluated_rows": int(confusion.sum()),
        "macro_f1": float(f1.mean()),
        "f1": dict(zip(CLASSES, f1.tolist())),
        "actual_distribution": dict(zip(CLASSES, support.tolist())),
        "predicted_distribution_evaluated": dict(
            zip(CLASSES, confusion.sum(axis=0).tolist())
        ),
        "confusion_matrix": confusion.tolist(),
    }
    atomic_json(output / "evaluation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("months", nargs="+")
    args = parser.parse_args(argv)
    for value in args.months:
        month = pd.Period(value, "M")
        output = args.output / str(month)
        if not args.evaluate_only:
            with measure("cpu") as resources:
                predict_month(args.raw, args.bundle, month, output)
            atomic_json(output / "prediction_resources.json", resources)
        print(
            json.dumps(evaluate_month(args.raw, args.bundle, month, output)), flush=True
        )


if __name__ == "__main__":
    main()
