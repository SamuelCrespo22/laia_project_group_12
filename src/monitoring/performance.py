"""Delayed-label evaluation: joins /classify batches with /labels deliveries.

A round is one leaderboard request, with the same ``request_id`` in both logs.
The report gives Macro F1, one-vs-rest AUC and the confusion matrix per round,
per day of prediction and overall. Airlines and airports whose Macro F1 over the
last ``window_days`` is more than ``degradation_margin`` below the overall score
of that window are flagged. Subgroups need the inputs, which only live traffic
keeps; AUC needs the class probabilities the API logs.

Usage: python -m src.monitoring.performance --mode live
"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH
from src.monitoring.traffic import normalize_mode

GROUPS = ("OP_UNIQUE_CARRIER", "ORIGIN", "DEST")
PROBABILITIES = [f"p_{name}" for name in CLASSES]
COLUMNS = ["request_id", "predicted_at", "model_version", "label", "prediction"]


def read(directory, kind, skipped):
    """The last entry per request_id in every <kind>-*.jsonl file."""
    entries = {}
    for path in sorted(directory.glob(f"{kind}-*.jsonl")):
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    entry = json.loads(line)
                    entries[str(entry["request_id"])] = entry
                except (ValueError, TypeError, KeyError):
                    skipped["unreadable_lines"] += 1
    return entries


def index_records(connection, directory, kind, skipped):
    """Index the latest JSONL record for each request_id in SQLite."""
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {kind} (
            request_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        )
        """)

    for path in sorted(directory.glob(f"{kind}-*.jsonl")):
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                    request_id = str(record["request_id"])
                except (ValueError, TypeError, KeyError):
                    skipped["unreadable_lines"] += 1
                    continue

                connection.execute(
                    f"""
                    INSERT INTO {kind} (request_id, payload)
                    VALUES (?, ?)
                    ON CONFLICT(request_id)
                    DO UPDATE SET payload = excluded.payload
                    """,
                    (request_id, json.dumps(record)),
                )

    connection.commit()


def index_record_offsets(connection, directory, kind, skipped):
    """Index the latest JSONL record positions without storing full payloads."""
    if kind not in ("predictions", "labels"):
        raise ValueError(f"Unsupported record kind: {kind}")

    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {kind}_offsets (
            request_id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            offset INTEGER NOT NULL
        )
        """)

    for path in sorted(directory.glob(f"{kind}-*.jsonl")):
        with path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()

                if not line:
                    break

                try:
                    record = json.loads(line)
                    request_id = str(record["request_id"])
                except (ValueError, TypeError, KeyError, UnicodeDecodeError):
                    skipped["unreadable_lines"] += 1
                    continue

                connection.execute(
                    f"""
                    INSERT INTO {kind}_offsets
                        (request_id, file_path, offset)
                    VALUES (?, ?, ?)
                    ON CONFLICT(request_id)
                    DO UPDATE SET
                        file_path = excluded.file_path,
                        offset = excluded.offset
                    """,
                    (request_id, str(path), offset),
                )

    connection.commit()


def iter_offset_rounds(connection):
    """Yield matched rounds by reading their indexed JSONL positions."""
    cursor = connection.execute("""
        SELECT
            p.request_id,
            p.file_path,
            p.offset,
            l.file_path,
            l.offset
        FROM predictions_offsets AS p
        INNER JOIN labels_offsets AS l
            ON p.request_id = l.request_id
        ORDER BY p.request_id
        """)

    for (
        request_id,
        prediction_path,
        prediction_offset,
        label_path,
        label_offset,
    ) in cursor:
        with Path(prediction_path).open("rb") as file:
            file.seek(prediction_offset)
            prediction = json.loads(file.readline())

        with Path(label_path).open("rb") as file:
            file.seek(label_offset)
            delivery = json.loads(file.readline())

        yield request_id, prediction, delivery


def score_indexed_round(request_id, prediction, delivery, skipped):
    """Score one indexed round without loading other rounds into memory."""
    frame = flights(
        {request_id: prediction},
        {request_id: delivery},
        skipped,
    )

    if frame.empty:
        return None

    return {
        "request_id": request_id,
        **frame.iloc[0][["predicted_at", "model_version"]].to_dict(),
        **score(frame),
    }


def iter_indexed_rounds(connection):
    """Yield matched prediction and label records one round at a time."""
    cursor = connection.execute("""
        SELECT p.request_id, p.payload, l.payload
        FROM predictions AS p
        INNER JOIN labels AS l
            ON p.request_id = l.request_id
        ORDER BY p.request_id
        """)

    for request_id, prediction_json, label_json in cursor:
        yield (
            request_id,
            json.loads(prediction_json),
            json.loads(label_json),
        )


def _aligned(values, size):
    return values if isinstance(values, list) and len(values) == size else [None] * size


def _group(value):
    text = "" if value is None else str(value).strip().upper()
    return text or "<missing>"


def flights(predictions, labels, skipped):
    """One row per labelled flight, with probabilities and groups when logged."""
    rows = []

    for request_id, delivery in labels.items():
        prediction = predictions.get(request_id)

        if prediction is None:
            skipped["labels_without_predictions"] += 1
            continue

        truth, guess = delivery.get("labels"), prediction.get("classifications")

        if (
            not isinstance(truth, list)
            or not isinstance(guess, list)
            or len(truth) != len(guess)
        ):
            skipped["misaligned_rounds"] += 1
            continue

        order = prediction.get("class_order")
        known = isinstance(order, list) and sorted(order) == sorted(CLASSES)

        probabilities = _aligned(
            prediction.get("probabilities") if known else None, len(truth)
        )
        instances = _aligned(prediction.get("instances"), len(truth))

        common = {
            "request_id": request_id,
            "predicted_at": str(prediction.get("received_at", "")),
            "model_version": (prediction.get("model") or {}).get("version"),
        }

        for label, predicted, row, instance in zip(
            truth, guess, probabilities, instances
        ):
            # Ignorar voos com classes inválidas antes de criar o DataFrame.
            if label not in CLASSES or predicted not in CLASSES:
                skipped["flights_with_unknown_classes"] += 1
                continue

            flight = {
                **common,
                "label": label,
                "prediction": predicted,
            }

            if isinstance(row, list) and len(row) == len(CLASSES):
                flight.update({f"p_{name}": row[order.index(name)] for name in CLASSES})

            if isinstance(instance, dict):
                flight.update(
                    {column: _group(instance.get(column)) for column in GROUPS}
                )

            rows.append(flight)

    skipped["awaiting_labels"] += len(predictions.keys() - labels.keys())

    return pd.DataFrame(
        rows,
        columns=COLUMNS + PROBABILITIES + list(GROUPS),
    )


def score_from_confusion(matrix):
    """Calculate classification metrics from accumulated confusion counts."""
    matrix = np.asarray(matrix, dtype=np.int64)
    support = int(matrix.sum())
    if not support:
        return {"support": 0, "macro_f1": None, "accuracy": None}

    tp = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    denominator = actual + predicted
    f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros(len(CLASSES), dtype=float),
        where=denominator != 0,
    )

    present = denominator > 0

    return {
        "support": support,
        "macro_f1": float(f1[present].mean()),
        "accuracy": float(tp.sum() / support),
    }


def accumulate_confusion(total, round_matrix):
    """Add a round confusion matrix to the accumulated counts."""
    total += np.asarray(round_matrix, dtype=np.int64)
    return total


def aggregate_indexed_confusion(connection, skipped):
    """Accumulate global confusion counts from indexed rounds."""
    total = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)

    for request_id, prediction, delivery in iter_offset_rounds(connection):
        result = score_indexed_round(
            request_id,
            prediction,
            delivery,
            skipped,
        )

        if result is not None:
            accumulate_confusion(total, result["confusion_matrix"])

    return total


def aggregate_indexed_auc(connection, skipped):
    """Calculate global macro AUC from indexed rounds."""
    create_auc_table(connection)

    auc_support = 0

    for request_id, prediction, delivery in iter_offset_rounds(connection):
        frame = flights(
            {request_id: prediction},
            {request_id: delivery},
            skipped,
        )

        if not frame.empty:
            auc_support += insert_auc_scores(connection, frame)

    connection.commit()

    return {
        "auc_ovr_macro": macro_auc_from_sqlite(connection),
        "auc_support": auc_support,
    }


def aggregate_indexed_global(connection, skipped):
    """Calculate global classification metrics in one pass over rounds."""
    total = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    create_auc_table(connection)
    auc_support = 0

    for request_id, prediction, delivery in iter_offset_rounds(connection):
        frame = flights(
            {request_id: prediction},
            {request_id: delivery},
            skipped,
        )

        if frame.empty:
            continue

        matrix = confusion_matrix(
            frame["label"],
            frame["prediction"],
            labels=list(CLASSES),
        )
        accumulate_confusion(total, matrix)
        auc_support += insert_auc_scores(connection, frame)

    connection.commit()

    result = score_from_confusion(total)

    if result["support"] == 0:
        return None

    result.update(
        {
            "auc_ovr_macro": macro_auc_from_sqlite(connection),
            "auc_support": auc_support,
            "confusion_matrix": total.tolist(),
        }
    )

    return result


def accumulate_daily_confusion(daily, day, round_matrix):
    """Accumulate confusion counts for a prediction day."""
    if day not in daily:
        daily[day] = np.zeros(
            (len(CLASSES), len(CLASSES)),
            dtype=np.int64,
        )

    accumulate_confusion(daily[day], round_matrix)


def binary_auc_from_sqlite(connection, table, positive_class):
    """Calculate exact binary AUC from SQLite scores, including ties."""
    cursor = connection.execute(
        f"""
        SELECT probability,
               SUM(CASE WHEN label = ? THEN 1 ELSE 0 END) AS positives,
               SUM(CASE WHEN label != ? THEN 1 ELSE 0 END) AS negatives
        FROM {table}
        WHERE probability IS NOT NULL
        GROUP BY probability
        ORDER BY probability ASC
        """,
        (positive_class, positive_class),
    )

    negative_below = 0
    favorable_pairs = 0
    total_positive = 0
    total_negative = 0

    for _, positives, negatives in cursor:
        favorable_pairs += positives * negative_below
        favorable_pairs += 0.5 * positives * negatives

        negative_below += negatives
        total_positive += positives
        total_negative += negatives

    if total_positive == 0 or total_negative == 0:
        return None

    return float(favorable_pairs / (total_positive * total_negative))


def create_auc_table(connection):
    """Create storage for per-flight class probabilities."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS auc_scores (
            label TEXT NOT NULL,
            p_on_time REAL NOT NULL,
            p_moderate_delay REAL NOT NULL,
            p_severe_delay REAL NOT NULL
        )
        """)


def create_daily_auc_table(connection):
    """Create storage for per-flight probabilities grouped by prediction day."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS daily_auc_scores (
            day TEXT NOT NULL,
            label TEXT NOT NULL,
            p_on_time REAL NOT NULL,
            p_moderate_delay REAL NOT NULL,
            p_severe_delay REAL NOT NULL
        )
        """)


def insert_daily_auc_scores(connection, frame):
    """Store complete probabilities with their prediction day."""
    scored = frame.dropna(subset=PROBABILITIES)

    rows = (
        (
            str(predicted_at)[:10],
            label,
            float(p_on_time),
            float(p_moderate_delay),
            float(p_severe_delay),
        )
        for predicted_at, label, p_on_time, p_moderate_delay, p_severe_delay in scored[
            ["predicted_at", "label", *PROBABILITIES]
        ].itertuples(index=False, name=None)
    )

    connection.executemany(
        """
        INSERT INTO daily_auc_scores (
            day,
            label,
            p_on_time,
            p_moderate_delay,
            p_severe_delay
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )

    return len(scored)


def aggregate_indexed_global_daily(
    connection, skipped, since=None, min_support=1, margin=0.1
):
    """Calculate global and daily metrics in one pass."""
    total = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    daily = {}
    create_daily_auc_table(connection)
    auc_support = 0
    rounds = []
    subgroup_state = {}

    for request_id, prediction, delivery in iter_offset_rounds(connection):
        frame = flights(
            {request_id: prediction},
            {request_id: delivery},
            skipped,
        )

        if frame.empty:
            continue

        rounds.append(
            {
                "request_id": request_id,
                **frame.iloc[0][["predicted_at", "model_version"]].to_dict(),
                **score(frame),
            }
        )

        if since is not None:
            accumulate_indexed_subgroups(
                subgroup_state,
                frame,
                since,
            )

        matrix = confusion_matrix(
            frame["label"],
            frame["prediction"],
            labels=list(CLASSES),
        )
        accumulate_confusion(total, matrix)

        for day, day_frame in frame.groupby(frame["predicted_at"].str[:10]):
            day_matrix = confusion_matrix(
                day_frame["label"],
                day_frame["prediction"],
                labels=list(CLASSES),
            )
            accumulate_daily_confusion(daily, day, day_matrix)

        auc_support += insert_daily_auc_scores(connection, frame)

    connection.commit()

    overall = score_from_confusion(total)

    if overall["support"] == 0:
        overall = None
    else:
        overall.update(
            {
                "confusion_matrix": total.tolist(),
                "auc_ovr_macro": global_auc_from_daily_table(connection),
                "auc_support": auc_support,
            }
        )

    days = {}

    for day, matrix in sorted(daily.items()):
        metrics = score_from_confusion(matrix)
        metrics.update(
            {
                "confusion_matrix": matrix.tolist(),
                "auc_ovr_macro": daily_auc_from_sqlite(connection, day),
                "auc_support": connection.execute(
                    "SELECT COUNT(*) FROM daily_auc_scores WHERE day = ?",
                    (day,),
                ).fetchone()[0],
            }
        )
        days[day] = metrics

    return {
        "overall": overall,
        "days": days,
        "rounds": sorted(
            rounds,
            key=lambda row: row["predicted_at"],
        ),
        "subgroups": summarize_indexed_subgroups(
            subgroup_state,
            min_support,
            margin,
        ),
    }


def count_unmatched_offset_rounds(connection, skipped):
    """Count predictions and labels without matching request IDs."""
    awaiting_labels = connection.execute("""
        SELECT COUNT(*)
        FROM predictions_offsets AS p
        LEFT JOIN labels_offsets AS l
            ON p.request_id = l.request_id
        WHERE l.request_id IS NULL
        """).fetchone()[0]

    labels_without_predictions = connection.execute("""
        SELECT COUNT(*)
        FROM labels_offsets AS l
        LEFT JOIN predictions_offsets AS p
            ON l.request_id = p.request_id
        WHERE p.request_id IS NULL
        """).fetchone()[0]

    skipped["awaiting_labels"] += awaiting_labels
    skipped["labels_without_predictions"] += labels_without_predictions


def daily_auc_from_sqlite(connection, day):
    """Calculate exact one-vs-rest macro AUC for one prediction day."""
    aucs = []

    for class_name in CLASSES:
        probability_column = f"p_{class_name}"

        cursor = connection.execute(
            f"""
            SELECT
                {probability_column},
                SUM(CASE WHEN label = ? THEN 1 ELSE 0 END),
                SUM(CASE WHEN label != ? THEN 1 ELSE 0 END)
            FROM daily_auc_scores
            WHERE day = ?
            GROUP BY {probability_column}
            ORDER BY {probability_column} ASC
            """,
            (class_name, class_name, day),
        )

        negative_below = 0
        favorable_pairs = 0
        total_positive = 0
        total_negative = 0

        for _, positives, negatives in cursor:
            favorable_pairs += positives * negative_below
            favorable_pairs += 0.5 * positives * negatives

            negative_below += negatives
            total_positive += positives
            total_negative += negatives

        if total_positive and total_negative:
            aucs.append(favorable_pairs / (total_positive * total_negative))

    return float(np.mean(aucs)) if aucs else None


def global_auc_from_daily_table(connection):
    """Calculate global macro AUC from the shared daily scores table."""
    aucs = []

    for class_name in CLASSES:
        probability_column = f"p_{class_name}"

        cursor = connection.execute(
            f"""
            SELECT
                {probability_column},
                SUM(CASE WHEN label = ? THEN 1 ELSE 0 END),
                SUM(CASE WHEN label != ? THEN 1 ELSE 0 END)
            FROM daily_auc_scores
            GROUP BY {probability_column}
            ORDER BY {probability_column} ASC
            """,
            (class_name, class_name),
        )

        negative_below = 0
        favorable_pairs = 0
        total_positive = 0
        total_negative = 0

        for _, positives, negatives in cursor:
            favorable_pairs += positives * negative_below
            favorable_pairs += 0.5 * positives * negatives

            negative_below += negatives
            total_positive += positives
            total_negative += negatives

        if total_positive and total_negative:
            aucs.append(favorable_pairs / (total_positive * total_negative))

    return float(np.mean(aucs)) if aucs else None


def insert_auc_scores(connection, frame):
    """Store complete per-flight probabilities for exact AUC calculation."""
    scored = frame.dropna(subset=PROBABILITIES)

    rows = (
        (
            row[0],
            float(row[1]),
            float(row[2]),
            float(row[3]),
        )
        for row in scored[["label", *PROBABILITIES]].itertuples(index=False, name=None)
    )

    connection.executemany(
        """
        INSERT INTO auc_scores (
            label,
            p_on_time,
            p_moderate_delay,
            p_severe_delay
        )
        VALUES (?, ?, ?, ?)
        """,
        rows,
    )

    return len(scored)


def macro_auc_from_sqlite(connection):
    """Calculate exact one-vs-rest macro AUC from stored class scores."""
    aucs = []

    for class_name in CLASSES:
        probability_column = f"p_{class_name}"

        connection.execute("DROP VIEW IF EXISTS auc_class_scores")
        connection.execute(f"""
            CREATE TEMP VIEW auc_class_scores AS
            SELECT label, {probability_column} AS probability
            FROM auc_scores
            """)

        auc = binary_auc_from_sqlite(
            connection,
            "auc_class_scores",
            class_name,
        )

        if auc is not None:
            aucs.append(auc)

    connection.execute("DROP VIEW IF EXISTS auc_class_scores")

    return float(np.mean(aucs)) if aucs else None


def score(frame):
    """Macro F1 over the classes present, as ``f1_score(average="macro")``, so a
    small round is not penalised for a class it does not contain. AUC is the
    mean one-vs-rest AUC of the classes with both positives and negatives."""
    scored = frame.dropna(subset=PROBABILITIES)
    aucs = [
        roc_auc_score(scored["label"] == name, scored[f"p_{name}"])
        for name in CLASSES
        if (scored["label"] == name).nunique() == 2
    ]
    return {
        "support": len(frame),
        "macro_f1": float(
            f1_score(
                frame["label"], frame["prediction"], average="macro", zero_division=0
            )
        ),
        "accuracy": float((frame["label"] == frame["prediction"]).mean()),
        "auc_ovr_macro": float(np.mean(aucs)) if aucs else None,
        "auc_support": len(scored),
        "confusion_matrix": confusion_matrix(
            frame["label"], frame["prediction"], labels=list(CLASSES)
        ).tolist(),
    }


def accumulate_indexed_subgroups(state, frame, since):
    """Accumulate subgroup confusion matrices from one batch."""
    recent = frame[frame["predicted_at"] >= since]
    recent = recent.dropna(subset=list(GROUPS))

    if recent.empty:
        return

    if "total" not in state:
        state["total"] = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        state["groups"] = {}

    total_matrix = confusion_matrix(
        recent["label"],
        recent["prediction"],
        labels=list(CLASSES),
    )
    accumulate_confusion(state["total"], total_matrix)

    for column in GROUPS:
        for value, group in recent.groupby(column):
            key = (column, value)

            if key not in state["groups"]:
                state["groups"][key] = np.zeros(
                    (len(CLASSES), len(CLASSES)), dtype=np.int64
                )

            matrix = confusion_matrix(
                group["label"],
                group["prediction"],
                labels=list(CLASSES),
            )
            accumulate_confusion(state["groups"][key], matrix)


def summarize_indexed_subgroups(state, min_support, margin):
    """Build subgroup results from accumulated confusion matrices."""
    if "total" not in state:
        return {"support": 0, "macro_f1": None, "groups": []}

    overall = score_from_confusion(state["total"])
    overall_f1 = overall["macro_f1"]
    groups = []

    for column in GROUPS:
        keys = sorted(
            (key for key in state["groups"] if key[0] == column),
            key=lambda key: key[1],
        )

        for key in keys:
            matrix = state["groups"][key]
            metrics = score_from_confusion(matrix)

            if metrics["support"] < min_support:
                continue

            f1 = metrics["macro_f1"]

            groups.append(
                {
                    "column": column,
                    "value": key[1],
                    "support": metrics["support"],
                    "macro_f1": f1,
                    "degraded": f1 < overall_f1 - margin,
                }
            )

    return {
        "support": overall["support"],
        "macro_f1": overall_f1,
        "groups": groups,
    }


def subgroups(frame, min_support, margin):
    """Macro F1 of each airline and airport with enough flights."""
    frame = frame.dropna(subset=list(GROUPS))
    overall = score(frame)["macro_f1"] if len(frame) else None
    groups = []
    for column in GROUPS:
        for value, group in frame.groupby(column):
            if len(group) >= min_support:
                f1 = score(group)["macro_f1"]
                groups.append(
                    {
                        "column": column,
                        "value": value,
                        "support": len(group),
                        "macro_f1": f1,
                        "degraded": f1 < overall - margin,
                    }
                )
    return {"support": len(frame), "macro_f1": overall, "groups": groups}


def build_report(traffic_dir, mode, min_support, margin, window_days, now=None):
    mode = normalize_mode(mode)
    now = now or datetime.now(timezone.utc)
    skipped = Counter()
    directory = Path(traffic_dir) / mode
    frame = flights(
        read(directory, "predictions", skipped),
        read(directory, "labels", skipped),
        skipped,
    )
    since = (now - timedelta(days=window_days)).isoformat()
    rounds = [
        {
            "request_id": request_id,
            **group.iloc[0][["predicted_at", "model_version"]].to_dict(),
            **score(group),
        }
        for request_id, group in frame.groupby("request_id")
    ]
    return {
        "mode": mode,
        "generated_at": now.isoformat(timespec="seconds"),
        "settings": {
            "min_subgroup_support": min_support,
            "degradation_margin": margin,
            "window_days": window_days,
        },
        "overall": score(frame) if len(frame) else None,
        "rounds": sorted(rounds, key=lambda row: row["predicted_at"]),
        "days": {
            day: score(group)
            for day, group in frame.groupby(frame["predicted_at"].str[:10])
        },
        "subgroups": subgroups(
            frame[frame["predicted_at"] >= since], min_support, margin
        ),
        "skipped": {key: count for key, count in sorted(skipped.items()) if count},
    }


def build_report_incremental(
    traffic_dir,
    mode,
    min_support,
    margin,
    window_days,
    now=None,
):
    """Build the complete report using disk-backed incremental processing."""
    import sqlite3
    import tempfile
    from contextlib import closing

    mode = normalize_mode(mode)
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=window_days)).isoformat()

    directory = Path(traffic_dir) / mode
    skipped = Counter()

    with tempfile.TemporaryDirectory(
        prefix="flight-performance-"
    ) as temporary_directory:
        database_path = Path(temporary_directory) / "performance.sqlite3"

        with closing(sqlite3.connect(database_path)) as connection:
            index_record_offsets(
                connection,
                directory,
                "predictions",
                skipped,
            )
            index_record_offsets(
                connection,
                directory,
                "labels",
                skipped,
            )

            count_unmatched_offset_rounds(
                connection,
                skipped,
            )

            aggregated = aggregate_indexed_global_daily(
                connection,
                skipped,
                since=since,
                min_support=min_support,
                margin=margin,
            )

    return {
        "mode": mode,
        "generated_at": now.isoformat(timespec="seconds"),
        "settings": {
            "min_subgroup_support": min_support,
            "degradation_margin": margin,
            "window_days": window_days,
        },
        "overall": aggregated["overall"],
        "rounds": aggregated["rounds"],
        "days": aggregated["days"],
        "subgroups": aggregated["subgroups"],
        "skipped": {key: count for key, count in sorted(skipped.items()) if count},
    }


def _number(value):
    return "n/a" if value is None else f"{value:.4f}"


def render_markdown(report):
    overall, settings, groups = (
        report["overall"],
        report["settings"],
        report["subgroups"],
    )
    lines = [
        f"# Delayed-label evaluation ({report['mode']}), {report['generated_at']}",
        "",
    ]
    if overall is None:
        return "\n".join(lines + ["No labelled rounds yet."]) + "\n"
    lines += [
        f"{overall['support']} flights in {len(report['rounds'])} rounds: Macro F1 {_number(overall['macro_f1'])}, "
        f"AUC {_number(overall['auc_ovr_macro'])} ({overall['auc_support']} flights with probabilities).",
        "",
        "| Actual \\ predicted | " + " | ".join(CLASSES) + " |",
        "| :--- |" + " ---: |" * len(CLASSES),
        *(
            f"| {name} | " + " | ".join(map(str, row)) + " |"
            for name, row in zip(CLASSES, overall["confusion_matrix"])
        ),
        "",
        "| Day | Flights | Macro F1 | AUC |",
        "| :--- | ---: | ---: | ---: |",
        *(
            f"| {day} | {row['support']} | {_number(row['macro_f1'])} | {_number(row['auc_ovr_macro'])} |"
            for day, row in report["days"].items()
        ),
        "",
    ]
    flagged = [group for group in groups["groups"] if group["degraded"]]
    if not groups["support"]:
        lines.append(
            "Subgroups: no flights with stored inputs (only live traffic keeps them)."
        )
    else:
        lines.append(
            f"Subgroups, last {settings['window_days']} days ({groups['support']} flights, Macro F1 "
            f"{_number(groups['macro_f1'])}): {len(flagged)} airlines or airports more than "
            f"{settings['degradation_margin']:.2f} below."
        )
        lines += [
            f"- {g['column']} {g['value']}: Macro F1 {_number(g['macro_f1'])}, {g['support']} flights"
            for g in flagged
        ]
    if report["skipped"]:
        lines += [
            "",
            "Skipped: "
            + ", ".join(f"{key} {count}" for key, count in report["skipped"].items()),
        ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["performance"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode", default="live", choices=["live", "sandbox", "unknown"]
    )
    default_traffic = os.environ.get("TRAFFIC_DIR") or config["serving"]["traffic_dir"]
    parser.add_argument("--traffic-dir", type=Path, default=Path(default_traffic))
    parser.add_argument("--output", type=Path, default=Path("reports/performance"))
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Use disk-backed incremental report generation",
    )
    args = parser.parse_args(argv)

    report_builder = build_report_incremental if args.incremental else build_report

    report = report_builder(
        args.traffic_dir,
        args.mode,
        settings["min_subgroup_support"],
        settings["degradation_margin"],
        settings["window_days"],
    )
    folder = args.output / report["mode"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "performance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(report)
    (folder / "performance.md").write_text(markdown, encoding="utf-8")
    print(markdown.splitlines()[2] if report["overall"] else "No labelled rounds yet.")
    return report


if __name__ == "__main__":
    main()
