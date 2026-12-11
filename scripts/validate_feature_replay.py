"""Rebuild feature pipeline from raw BTS Parquet and validate the frozen refits."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import confusion_matrix, f1_score

from src.data.preprocessor import (
    CLASSES,
    filter_valid_flights,
    label_delay_severity,
    load_config,
)
from src.features.flightsense import RATE_KEYS
from src.features.replay import FrozenTransform, Replay
from src.models.evaluation import measure


def read(path):
    return json.loads(path.read_bytes())


def load_refit(root, name, features, cutoff):
    directory = root / name
    classifier = joblib.load(directory / "model.joblib")
    classifier.named_steps["model"].set_params(device="cpu", n_jobs=2)
    return FrozenTransform(directory, features, cutoff), classifier


def evaluation_selector(preprocessing, destination):
    def select(raw_day):
        flights = filter_valid_flights(raw_day)
        destination.append(
            pd.Categorical(
                label_delay_severity(flights.ARR_DELAY, preprocessing),
                categories=CLASSES,
            ).codes
        )
        return flights.index.to_numpy()

    return select


def predict(model, matrix):
    return model.predict_proba(matrix)


class FuturePerturbation(Replay):
    """Alter outcomes for one holdout service-day row, preserving scheduled inputs."""

    def read(self, start, end, columns=None):
        rows = super().read(start, end, columns)
        rows.loc[rows.FL_DATE.gt(self.probe_day), ["ARR_DELAY", "DEP_DELAY"]] += 120
        # Also alter a same-day flight scheduled later than the selected target.
        same_day = rows.FL_DATE.eq(self.probe_day) & rows.CRS_DEP_TIME.ge(2200)
        rows.loc[same_day, ["ARR_DELAY", "DEP_DELAY"]] += 120
        return rows


def verify_reference(
    replay,
    make_replay,
    reference_path,
    day,
    frame,
    positions,
    labels,
    refits,
    *,
    probe_perturbation=False,
):
    reference = pd.read_parquet(reference_path)
    # Validate raw selected features before the categorical and frozen-rate transform.
    names = [name for name in replay.features if name not in RATE_KEYS]
    pd.testing.assert_frame_equal(
        frame[names],
        reference[names],
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )
    pd.testing.assert_series_equal(frame.prediction_at, reference.prediction_at)
    np.testing.assert_array_equal(labels, reference["delay_severity"])
    timings = {}
    for (transform, model), name in zip(refits, ("tr_v", "tr_v_t")):
        actual = transform.matrix(frame)
        expected = transform.matrix(reference)
        np.testing.assert_array_equal(actual, expected)
        with measure("cpu") as scoring:
            probabilities = predict(model, actual)
        reference_probabilities = predict(model, expected)
        np.testing.assert_array_equal(probabilities, reference_probabilities)
        np.testing.assert_array_equal(
            probabilities.argmax(axis=1), reference_probabilities.argmax(axis=1)
        )
        timings[name] = scoring
    print(
        f"Reference {day.date()}: {len(frame)} BTS rows, 217 encoded features and both refits bitwise equal",
        flush=True,
    )
    if not probe_perturbation:
        return timings

    cutoff = frame.prediction_at
    eligible = np.flatnonzero(cutoff.notna() & cutoff.dt.hour.between(7, 11))
    probe = int(eligible[0])
    select = lambda rows: positions[[probe]]  # noqa: E731
    individual, _ = replay.day(day, select=select)
    perturbed = make_replay(FuturePerturbation)
    perturbed.probe_day = day
    changed, _ = perturbed.day(day, select=select)
    for transform, model in refits:
        batch = transform.matrix(frame.iloc[[probe]])
        before = transform.matrix(individual)
        after = transform.matrix(changed)
        np.testing.assert_array_equal(before, batch)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(predict(model, before), predict(model, after))
        np.testing.assert_array_equal(
            predict(model, before), predict(model, transform.matrix(frame))[[probe]]
        )
    print(
        "Selected flight: future perturbation and individual/batch parity passed for both refits",
        flush=True,
    )
    return timings


def read_bytes():
    return psutil.Process().io_counters().read_bytes


def macro_f1(confusion):
    actual, predicted = np.indices(confusion.shape)
    return f1_score(
        actual.ravel(),
        predicted.ravel(),
        sample_weight=confusion.ravel(),
        average="macro",
    )


def assert_full_t(confusion, test):
    np.testing.assert_array_equal(confusion, test["metrics"]["confusion_matrix"])
    np.testing.assert_allclose(
        macro_f1(confusion), test["metrics"]["macro_f1"], rtol=0, atol=1e-15
    )


def merge_shards(paths, test):
    shards = sorted((read(path) for path in paths), key=lambda row: row["first_day"])
    expected, last = map(pd.Timestamp, test["test_window"])
    confusion = np.zeros((3, 3), dtype=np.int64)
    aggregate = {"days": 0, "flights": 0, "full_t": True, "complete": True}
    for row in shards:
        start, end = pd.Timestamp(row["first_day"]), pd.Timestamp(row["last_day"])
        if (
            not row["complete"]
            or start != expected
            or end > last
            or row["days"] != (end - start).days + 1
        ):
            raise ValueError(
                f"Incomplete or overlapping T coverage at {expected.date()}"
            )
        expected = end + pd.Timedelta(days=1)
        confusion += np.asarray(row["confusion_matrix_tr_v"])
        for key in (
            "days",
            "flights",
            "feature_seconds",
            "matrix_seconds",
            "inference_seconds_tr_v",
            "source_rows_materialized",
            "source_dataframe_bytes",
            "process_read_bytes",
        ):
            aggregate[key] = aggregate.get(key, 0) + row[key]
        for key in ("feature_rss_peak_bytes", "inference_rss_peak_bytes"):
            aggregate[key] = max(aggregate.get(key, 0), row[key])
    if (
        expected != last + pd.Timedelta(days=1)
        or aggregate["flights"] != confusion.sum()
    ):
        raise ValueError("Shard reports do not cover T")
    aggregate["confusion_matrix_tr_v"] = confusion.tolist()
    aggregate["macro_f1_tr_v"] = macro_f1(confusion)
    return aggregate, confusion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument(
        "--airports",
        type=Path,
        default=Path("data/interim/feature-selection-airports.dat"),
    )
    parser.add_argument("--full-t", action="store_true")
    parser.add_argument(
        "--start", help="First day of an inclusive validation shard in T"
    )
    parser.add_argument("--end", help="Last day of an inclusive validation shard in T")
    parser.add_argument("--merge-shards", type=Path, nargs="+")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    root = args.source
    test = read(root / "tr_v/test.json")
    if args.merge_shards:
        result, confusion = merge_shards(args.merge_shards, test)
        if args.report:
            args.report.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(result), flush=True)
        assert_full_t(confusion, test)
        return
    if not args.raw:
        parser.error("--raw is required when reconstructing features")
    frozen, prepared, catalog = (
        read(root / name)
        for name in (
            "frozen.json",
            "prepared.json",
            "feature_catalog.json",
        )
    )
    for path, digest in (
        (args.raw, prepared["train"]),
        (args.airports, prepared["airports"]),
    ):
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"BTS reference digest differs: {path}")
    preprocessing = load_config()
    test_start, test_end = test["test_window"]
    refits = [
        load_refit(root, "tr_v", frozen["features"], test_start),
        load_refit(
            root,
            "tr_v_t",
            frozen["features"],
            read(root / "summary.json")["tr_v_t"]["cutoff_utc"],
        ),
    ]

    def make_replay(cls=Replay):
        return cls(
            args.raw,
            prepared,
            preprocessing,
            args.airports,
            frozen["features"],
            catalog,
        )

    replay = make_replay()
    if args.start or args.end:
        if args.full_t or not (
            args.start and args.end and test_start <= args.start <= args.end <= test_end
        ):
            parser.error("--start and --end must delimit a shard within T")
        days = pd.date_range(args.start, args.end)
    else:
        days = (
            pd.date_range(test_start, test_end)
            if args.full_t
            else [pd.Timestamp(test_end)]
        )
    confusion = np.zeros((3, 3), dtype=np.int64)
    feature_seconds = matrix_seconds = inference_seconds = 0.0
    feature_peak = inference_peak = 0
    initial_bytes = read_bytes()
    reference_timings = None
    done = 0
    for day in days:
        labels = []
        with measure("cpu") as creation:
            frame, positions = replay.day(
                day, select=evaluation_selector(preprocessing, labels)
            )
        feature_seconds += creation["seconds"]
        feature_peak = max(feature_peak, creation["rss_peak_bytes"])
        transform, model = refits[0]
        start = perf_counter()
        matrix = transform.matrix(frame)
        matrix_seconds += perf_counter() - start
        with measure("cpu") as scoring:
            probabilities = predict(model, matrix)
        inference_seconds += scoring["seconds"]
        inference_peak = max(inference_peak, scoring["rss_peak_bytes"])
        confusion += confusion_matrix(
            labels[0], probabilities.argmax(axis=1), labels=[0, 1, 2]
        )
        done += 1
        print(
            f"{day.date()}  {len(frame)} rows  features={creation['seconds']:.3f}s "
            f"inference={scoring['seconds']:.3f}s",
            flush=True,
        )
        stamp = day.date().isoformat()
        reference = root / (
            "reference.parquet" if stamp == test_end else f"references/{stamp}.parquet"
        )
        if reference.is_file():
            with measure("cpu") as reference_scoring:
                reference_timings = verify_reference(
                    replay,
                    make_replay,
                    reference,
                    day,
                    frame,
                    positions,
                    labels[0],
                    refits,
                    probe_perturbation=stamp == test_end,
                )
            print(
                f"Reference checks RSS peak: {reference_scoring['rss_peak_bytes']}",
                flush=True,
            )
        result = {
            "full_t": args.full_t,
            "complete": done == len(days),
            "days": done,
            "first_day": days[0].date().isoformat(),
            "last_day": day.date().isoformat(),
            "flights": int(confusion.sum()),
            "feature_seconds": feature_seconds,
            "matrix_seconds": matrix_seconds,
            "inference_seconds_tr_v": inference_seconds,
            "feature_rss_peak_bytes": feature_peak,
            "inference_rss_peak_bytes": inference_peak,
            "reference_inference": reference_timings,
            "source_rows_materialized": replay.source_rows,
            "source_dataframe_bytes": replay.source_bytes,
            "process_read_bytes": read_bytes() - initial_bytes,
            "confusion_matrix_tr_v": confusion.tolist(),
            "macro_f1_tr_v": float(macro_f1(confusion)),
        }
        if args.report:
            pending = args.report.with_suffix(".pending")
            pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            pending.replace(args.report)
    print(json.dumps(result), flush=True)
    if args.full_t:
        assert_full_t(confusion, test)


if __name__ == "__main__":
    main()
