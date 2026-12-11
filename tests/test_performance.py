import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score

from src.api.app import app
from src.data.preprocessor import CLASSES
from src.models.smoke import DISTANCE_BY_CLASS
from src.monitoring.performance import (
    accumulate_confusion,
    accumulate_daily_confusion,
    accumulate_indexed_subgroups,
    aggregate_indexed_auc,
    aggregate_indexed_confusion,
    aggregate_indexed_global,
    aggregate_indexed_global_daily,
    binary_auc_from_sqlite,
    build_report,
    build_report_incremental,
    count_unmatched_offset_rounds,
    create_auc_table,
    create_daily_auc_table,
    daily_auc_from_sqlite,
    flights,
    global_auc_from_daily_table,
    index_record_offsets,
    index_records,
    insert_auc_scores,
    insert_daily_auc_scores,
    iter_indexed_rounds,
    iter_offset_rounds,
    macro_auc_from_sqlite,
    main,
    render_markdown,
    score_from_confusion,
    score_indexed_round,
    summarize_indexed_subgroups,
)
from src.monitoring.traffic import TrafficLog

NOW = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
ON, MODERATE, SEVERE = "on_time", "moderate_delay", "severe_delay"


def report(traffic_dir, mode="live", min_support=100):
    return build_report(traffic_dir, mode, min_support, 0.10, 7, now=NOW)


def log(
    traffic_dir, request_id, predicted, labels, mode="live", day="2026-12-01", **extra
):
    traffic = TrafficLog(traffic_dir)
    common = {"request_id": request_id, "mode": mode}
    if predicted is not None:
        traffic.append(
            "predictions",
            {
                **common,
                "received_at": f"{day}T10:00:00.000+00:00",
                "model": {"version": "3"},
                "classifications": predicted,
                **extra,
            },
        )
    if labels is not None:
        traffic.append(
            "labels",
            {**common, "received_at": f"{day}T18:00:00.000+00:00", "labels": labels},
        )


def test_rounds_join_predictions_and_labels_by_request_id(traffic_dir):
    log(traffic_dir, "a", [ON, SEVERE, ON], [ON, MODERATE, ON])
    log(traffic_dir, "b", [MODERATE, ON], [MODERATE, SEVERE])
    log(traffic_dir, "manual", [ON], None)
    log(traffic_dir, "teste-1000", None, [ON])

    result = report(traffic_dir)

    assert [row["request_id"] for row in result["rounds"]] == ["a", "b"]
    assert result["rounds"][0]["model_version"] == "3"
    assert result["skipped"] == {"awaiting_labels": 1, "labels_without_predictions": 1}
    truth = [ON, MODERATE, ON, MODERATE, SEVERE]
    guess = [ON, SEVERE, ON, MODERATE, ON]
    assert result["overall"]["macro_f1"] == pytest.approx(
        f1_score(truth, guess, average="macro")
    )
    assert result["overall"]["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [1, 0, 0]]


def test_macro_f1_ignores_classes_a_round_does_not_contain(traffic_dir):
    log(traffic_dir, "a", [ON, MODERATE], [ON, MODERATE])

    assert report(traffic_dir)["rounds"][0]["macro_f1"] == 1.0


def test_auc_reads_probabilities_in_the_stored_class_order(traffic_dir):
    log(
        traffic_dir,
        "a",
        [ON, SEVERE, MODERATE, ON],
        [ON, SEVERE, MODERATE, ON],
        class_order=[SEVERE, ON, MODERATE],
        probabilities=[[0.1, 0.8, 0.1], [0.7, 0.1, 0.2], [0.1, 0.2, 0.7], None],
    )
    log(traffic_dir, "old", [ON, SEVERE], [ON, SEVERE])

    new, old = report(traffic_dir)["rounds"]

    assert (new["auc_ovr_macro"], new["auc_support"]) == (1.0, 3)
    assert (old["auc_ovr_macro"], old["auc_support"]) == (None, 0)


def test_bad_rounds_flights_and_lines_are_skipped(traffic_dir):
    log(traffic_dir, "short", [ON], [ON, ON])
    log(traffic_dir, "odd", [ON, ON], [ON, "cancelled"])
    with (traffic_dir / "live" / "labels-2026-12-01.jsonl").open("a") as file:
        file.write("{not json\n[1, 2]\n")

    result = report(traffic_dir)

    assert result["overall"]["support"] == 1
    assert result["skipped"] == {
        "flights_with_unknown_classes": 1,
        "misaligned_rounds": 1,
        "unreadable_lines": 2,
    }


def test_days_follow_the_prediction_date(traffic_dir):
    log(traffic_dir, "a", [ON], [ON], day="2026-12-01")
    log(traffic_dir, "b", [ON, ON], [ON, SEVERE], day="2026-12-02")

    days = report(traffic_dir)["days"]

    assert {day: row["support"] for day, row in days.items()} == {
        "2026-12-01": 1,
        "2026-12-02": 2,
    }


def carrier_round(traffic_dir, carrier, correct, size, day="2026-12-01"):
    truth = [ON, SEVERE] * (size // 2)
    guess = truth if correct else [SEVERE, ON] * (size // 2)
    instances = [{"OP_UNIQUE_CARRIER": carrier, "ORIGIN": "JFK"}] * size
    log(traffic_dir, carrier, guess, truth, day=day, instances=instances)


def test_an_airline_far_below_the_window_is_flagged(traffic_dir):
    carrier_round(traffic_dir, "aa", correct=True, size=300)
    carrier_round(traffic_dir, "UA", correct=False, size=120)
    carrier_round(traffic_dir, "DL", correct=False, size=20)

    groups = report(traffic_dir)["subgroups"]["groups"]

    carriers = {g["value"]: g for g in groups if g["column"] == "OP_UNIQUE_CARRIER"}
    assert set(carriers) == {"AA", "UA"}
    assert carriers["UA"]["degraded"] and not carriers["AA"]["degraded"]
    assert [(g["column"], g["value"], g["support"]) for g in groups[2:]] == [
        ("ORIGIN", "JFK", 440),
        ("DEST", "<missing>", 440),
    ]


def test_subgroups_only_use_the_recent_window(traffic_dir):
    carrier_round(traffic_dir, "AA", correct=True, size=200)
    carrier_round(traffic_dir, "UA", correct=False, size=200, day="2026-11-20")

    subgroups = report(traffic_dir)["subgroups"]

    assert subgroups["support"] == 200
    assert not any(group["degraded"] for group in subgroups["groups"])


def test_reports_without_inputs_or_labels(traffic_dir):
    assert "No labelled rounds yet." in render_markdown(report(traffic_dir))

    log(traffic_dir, "a", [ON], [ON], mode="sandbox")
    result = report(traffic_dir, mode="sandbox")

    assert result["subgroups"]["support"] == 0
    assert "only live traffic keeps them" in render_markdown(result)


def test_cli_writes_json_and_markdown(traffic_dir, tmp_path):
    log(traffic_dir, "a", [ON, SEVERE], [ON, ON], mode="sandbox")
    output = tmp_path / "reports"

    main(
        [
            "--mode",
            "sandbox",
            "--traffic-dir",
            str(traffic_dir),
            "--output",
            str(output),
        ]
    )

    folder = output / "sandbox"
    stored = json.loads((folder / "performance.json").read_text())
    assert stored["overall"]["confusion_matrix"] == [[1, 0, 1], [0, 0, 0], [0, 0, 0]]
    assert "| on_time | 1 | 0 | 1 |" in (folder / "performance.md").read_text()


def test_api_traffic_is_evaluated_with_auc(traffic_dir):
    client = TestClient(app)
    classes = [ON, MODERATE, SEVERE, ON]
    instances = [
        {
            "FL_DATE": "2025-05-15",
            "OP_UNIQUE_CARRIER": "AA",
            "ORIGIN": "JFK",
            "DEST": "LAX",
            "CRS_DEP_TIME": 900,
            "DISTANCE": DISTANCE_BY_CLASS[label],
        }
        for label in classes
    ]
    body = {"request_id": "r1", "mode": "live", "instances": instances}
    assert client.post("/classify", json=body).json() == {"classifications": classes}
    delivery = {"request_id": "r1", "mode": "live", "labels": classes}
    assert client.post("/labels", json=delivery).status_code == 200

    result = report(traffic_dir, min_support=1)

    assert result["overall"]["macro_f1"] == 1.0
    assert result["overall"]["auc_ovr_macro"] == 1.0
    assert result["subgroups"]["groups"][0]["value"] == "AA"


def test_latest_entry_per_request_id_is_used(traffic_dir):
    log(traffic_dir, "repeat", [ON], [ON])

    log(traffic_dir, "repeat", [SEVERE], [SEVERE])

    result = report(traffic_dir)

    assert result["overall"]["support"] == 1
    assert result["overall"]["macro_f1"] == 1.0
    assert result["rounds"][0]["support"] == 1
    assert result["rounds"][0]["confusion_matrix"] == [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
    ]


def test_sqlite_index_keeps_latest_record(traffic_dir):
    log(traffic_dir, "repeat", [ON], [ON])
    log(traffic_dir, "repeat", [SEVERE], [SEVERE])

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_records(
            connection,
            traffic_dir / "live",
            "predictions",
            skipped,
        )

        rows = connection.execute(
            "SELECT request_id, payload FROM predictions"
        ).fetchall()

    assert len(rows) == 1
    assert rows[0][0] == "repeat"

    stored = json.loads(rows[0][1])
    assert stored["classifications"] == [SEVERE]
    assert skipped["unreadable_lines"] == 0


def test_sqlite_index_joins_predictions_and_labels(traffic_dir):
    log(traffic_dir, "matched", [ON, SEVERE], [ON, SEVERE])
    log(traffic_dir, "pending", [ON], None)
    log(traffic_dir, "orphan", None, [MODERATE])

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_records(
            connection,
            traffic_dir / "live",
            "predictions",
            skipped,
        )
        index_records(
            connection,
            traffic_dir / "live",
            "labels",
            skipped,
        )

        rows = connection.execute("""
            SELECT p.request_id, p.payload, l.payload
            FROM predictions AS p
            INNER JOIN labels AS l
                ON p.request_id = l.request_id
            ORDER BY p.request_id
            """).fetchall()

        prediction_count = connection.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        label_count = connection.execute("SELECT COUNT(*) FROM labels").fetchone()[0]

    assert prediction_count == 2
    assert label_count == 2
    assert len(rows) == 1

    request_id, prediction_json, label_json = rows[0]

    assert request_id == "matched"
    assert json.loads(prediction_json)["classifications"] == [ON, SEVERE]
    assert json.loads(label_json)["labels"] == [ON, SEVERE]
    assert skipped["unreadable_lines"] == 0


def test_iter_indexed_rounds_returns_latest_matched_records(traffic_dir):
    log(traffic_dir, "repeat", [ON], [ON])
    log(traffic_dir, "repeat", [SEVERE], [SEVERE])

    log(traffic_dir, "pending", [ON], None)
    log(traffic_dir, "orphan", None, [MODERATE])

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_records(
            connection,
            traffic_dir / "live",
            "predictions",
            skipped,
        )
        index_records(
            connection,
            traffic_dir / "live",
            "labels",
            skipped,
        )

        rounds = list(iter_indexed_rounds(connection))

    assert len(rounds) == 1

    request_id, prediction, delivery = rounds[0]

    assert request_id == "repeat"
    assert prediction["classifications"] == [SEVERE]
    assert delivery["labels"] == [SEVERE]
    assert skipped["unreadable_lines"] == 0


def test_score_from_confusion_matches_sklearn():
    from sklearn.metrics import confusion_matrix

    truth = [ON, ON, MODERATE, MODERATE, SEVERE, SEVERE]
    predicted = [ON, SEVERE, MODERATE, ON, SEVERE, MODERATE]

    matrix = confusion_matrix(truth, predicted, labels=[ON, MODERATE, SEVERE])
    result = score_from_confusion(matrix)

    assert result["support"] == len(truth)
    assert result["macro_f1"] == pytest.approx(
        f1_score(truth, predicted, average="macro", zero_division=0)
    )
    assert result["accuracy"] == pytest.approx(
        sum(a == b for a, b in zip(truth, predicted)) / len(truth)
    )


def test_accumulated_confusion_matches_global_metrics():
    import numpy as np
    from sklearn.metrics import confusion_matrix

    truth_a = [ON, MODERATE, SEVERE, ON]
    predicted_a = [ON, MODERATE, ON, SEVERE]

    truth_b = [SEVERE, SEVERE, MODERATE, ON]
    predicted_b = [SEVERE, MODERATE, MODERATE, ON]

    classes = [ON, MODERATE, SEVERE]

    matrix_a = confusion_matrix(truth_a, predicted_a, labels=classes)
    matrix_b = confusion_matrix(truth_b, predicted_b, labels=classes)

    accumulated = matrix_a + matrix_b

    truth_all = truth_a + truth_b
    predicted_all = predicted_a + predicted_b

    expected = confusion_matrix(truth_all, predicted_all, labels=classes)

    assert np.array_equal(accumulated, expected)

    result = score_from_confusion(accumulated)

    assert result["macro_f1"] == pytest.approx(
        f1_score(truth_all, predicted_all, average="macro", zero_division=0)
    )
    assert result["accuracy"] == pytest.approx(
        sum(a == b for a, b in zip(truth_all, predicted_all)) / len(truth_all)
    )


@pytest.mark.parametrize(
    ("truth", "predicted"),
    [
        ([ON, ON], [ON, ON]),
        ([ON, ON], [ON, SEVERE]),
        ([MODERATE, MODERATE], [MODERATE, SEVERE]),
        ([SEVERE, ON], [ON, SEVERE]),
    ],
)
def test_score_from_confusion_handles_missing_classes(truth, predicted):
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        truth,
        predicted,
        labels=[ON, MODERATE, SEVERE],
    )

    result = score_from_confusion(matrix)

    expected = f1_score(
        truth,
        predicted,
        average="macro",
        zero_division=0,
    )

    assert result["macro_f1"] == pytest.approx(expected)


def test_auc_with_tied_probabilities():
    from sklearn.metrics import roc_auc_score

    labels = [1, 0, 1, 0]
    probabilities = [0.8, 0.8, 0.2, 0.2]

    result = roc_auc_score(labels, probabilities)

    assert result == pytest.approx(0.5)


def test_binary_auc_from_sqlite_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    labels = [1, 0, 1, 0, 1, 0]
    probabilities = [0.8, 0.8, 0.2, 0.2, 0.9, 0.1]

    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE auc_test (label INTEGER, probability REAL)")
        connection.executemany(
            "INSERT INTO auc_test (label, probability) VALUES (?, ?)",
            zip(labels, probabilities),
        )

        result = binary_auc_from_sqlite(connection, "auc_test", 1)

    expected = roc_auc_score(labels, probabilities)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("labels", "probabilities"),
    [
        ([1, 0, 1, 0], [0.8, 0.8, 0.2, 0.2]),
        ([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2]),
        ([1, 0, 1, 0], [0.1, 0.9, 0.2, 0.8]),
        ([1, 1, 1], [0.9, 0.5, 0.2]),
        ([0, 0, 0], [0.9, 0.5, 0.2]),
    ],
)
def test_binary_auc_from_sqlite_edge_cases(labels, probabilities):
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE auc_test (label INTEGER, probability REAL)")
        connection.executemany(
            "INSERT INTO auc_test (label, probability) VALUES (?, ?)",
            zip(labels, probabilities),
        )

        result = binary_auc_from_sqlite(connection, "auc_test", 1)

    if len(set(labels)) < 2:
        assert result is None
    else:
        from sklearn.metrics import roc_auc_score

        expected = roc_auc_score(labels, probabilities)
        assert result == pytest.approx(expected)


def test_sqlite_offsets_recover_latest_record(traffic_dir):
    log(traffic_dir, "repeat", [ON], [ON])
    log(traffic_dir, "repeat", [SEVERE], [SEVERE])

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(
            connection,
            traffic_dir / "live",
            "predictions",
            skipped,
        )

        rows = connection.execute("""
            SELECT request_id, file_path, offset
            FROM predictions_offsets
            """).fetchall()

    assert len(rows) == 1

    request_id, file_path, offset = rows[0]

    assert request_id == "repeat"
    assert offset >= 0

    with open(file_path, "rb") as file:
        file.seek(offset)
        record = json.loads(file.readline())

    assert record["request_id"] == "repeat"
    assert record["classifications"] == [SEVERE]
    assert skipped["unreadable_lines"] == 0


def test_iter_offset_rounds_joins_latest_records(traffic_dir):
    log(traffic_dir, "repeat", [ON], [ON])
    log(traffic_dir, "repeat", [SEVERE], [SEVERE])
    log(traffic_dir, "pending", [ON], None)
    log(traffic_dir, "orphan", None, [MODERATE])

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        rounds = list(iter_offset_rounds(connection))

    assert len(rounds) == 1

    request_id, prediction, delivery = rounds[0]

    assert request_id == "repeat"
    assert prediction["classifications"] == [SEVERE]
    assert delivery["labels"] == [SEVERE]
    assert skipped["unreadable_lines"] == 0


def test_score_indexed_round_matches_original_report(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, SEVERE, SEVERE],
    )

    expected = report(traffic_dir)["rounds"][0]
    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        request_id, prediction, delivery = next(iter_offset_rounds(connection))

        actual = score_indexed_round(request_id, prediction, delivery, skipped)

    assert actual == expected


def test_accumulate_confusion_matches_global_matrix():
    import numpy as np
    from sklearn.metrics import confusion_matrix

    truth_a = [ON, MODERATE, SEVERE]
    predicted_a = [ON, SEVERE, SEVERE]

    truth_b = [SEVERE, ON, MODERATE]
    predicted_b = [ON, ON, MODERATE]

    classes = [ON, MODERATE, SEVERE]

    matrix_a = confusion_matrix(truth_a, predicted_a, labels=classes)
    matrix_b = confusion_matrix(truth_b, predicted_b, labels=classes)

    total = np.zeros((len(classes), len(classes)), dtype=np.int64)

    accumulate_confusion(total, matrix_a)
    accumulate_confusion(total, matrix_b)

    expected = confusion_matrix(
        truth_a + truth_b,
        predicted_a + predicted_b,
        labels=classes,
    )

    assert np.array_equal(total, expected)


def test_accumulated_indexed_rounds_match_original_report(traffic_dir):
    import numpy as np

    log(traffic_dir, "round-a", [ON, MODERATE], [ON, SEVERE])
    log(traffic_dir, "round-b", [SEVERE, ON], [SEVERE, ON])

    expected = report(traffic_dir)["overall"]

    total = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        for request_id, prediction, delivery in iter_offset_rounds(connection):
            result = score_indexed_round(request_id, prediction, delivery, skipped)

            if result is not None:
                accumulate_confusion(total, result["confusion_matrix"])

    actual = score_from_confusion(total)

    assert actual["support"] == expected["support"]
    assert actual["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert actual["accuracy"] == pytest.approx(expected["accuracy"])
    assert total.tolist() == expected["confusion_matrix"]


def test_create_auc_table():
    with sqlite3.connect(":memory:") as connection:
        create_auc_table(connection)

        columns = connection.execute("PRAGMA table_info(auc_scores)").fetchall()

    names = [column[1] for column in columns]

    assert names == [
        "label",
        "p_on_time",
        "p_moderate_delay",
        "p_severe_delay",
    ]


def test_insert_auc_scores_skips_missing_probabilities():
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "label": ON,
                "p_on_time": 0.8,
                "p_moderate_delay": 0.1,
                "p_severe_delay": 0.1,
            },
            {
                "label": SEVERE,
                "p_on_time": None,
                "p_moderate_delay": None,
                "p_severe_delay": None,
            },
        ]
    )

    with sqlite3.connect(":memory:") as connection:
        create_auc_table(connection)
        inserted = insert_auc_scores(connection, frame)

        rows = connection.execute("""
            SELECT label, p_on_time, p_moderate_delay, p_severe_delay
            FROM auc_scores
            """).fetchall()

    assert inserted == 1
    assert rows == [(ON, 0.8, 0.1, 0.1)]


def test_macro_auc_from_sqlite_matches_original_score():
    import pandas as pd

    from src.monitoring.performance import score

    frame = pd.DataFrame(
        {
            "label": [ON, MODERATE, SEVERE, ON, MODERATE, SEVERE],
            "prediction": [ON, MODERATE, SEVERE, ON, SEVERE, MODERATE],
            "p_on_time": [0.8, 0.1, 0.1, 0.7, 0.2, 0.1],
            "p_moderate_delay": [0.1, 0.8, 0.1, 0.2, 0.6, 0.3],
            "p_severe_delay": [0.1, 0.1, 0.8, 0.1, 0.2, 0.6],
        }
    )

    expected = score(frame)["auc_ovr_macro"]

    with sqlite3.connect(":memory:") as connection:
        create_auc_table(connection)
        insert_auc_scores(connection, frame)
        actual = macro_auc_from_sqlite(connection)

    assert actual == pytest.approx(expected)


def test_macro_auc_from_sqlite_ignores_incomplete_probabilities():
    import pandas as pd

    from src.monitoring.performance import score

    frame = pd.DataFrame(
        {
            "label": [ON, MODERATE, SEVERE, ON, SEVERE],
            "prediction": [ON, MODERATE, SEVERE, ON, MODERATE],
            "p_on_time": [0.8, 0.1, 0.1, None, 0.2],
            "p_moderate_delay": [0.1, 0.8, 0.1, None, 0.2],
            "p_severe_delay": [0.1, 0.1, 0.8, None, 0.6],
        }
    )

    expected = score(frame)

    with sqlite3.connect(":memory:") as connection:
        create_auc_table(connection)
        inserted = insert_auc_scores(connection, frame)
        actual = macro_auc_from_sqlite(connection)

    assert inserted == expected["auc_support"]
    assert actual == pytest.approx(expected["auc_ovr_macro"])


def test_aggregate_indexed_confusion_matches_original(traffic_dir):
    import numpy as np

    log(traffic_dir, "a", [ON, MODERATE], [ON, SEVERE])
    log(traffic_dir, "b", [SEVERE, ON], [SEVERE, ON])

    expected = report(traffic_dir)["overall"]["confusion_matrix"]
    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)
        actual = aggregate_indexed_confusion(connection, skipped)

    assert np.array_equal(actual, np.asarray(expected))


def test_aggregate_indexed_auc_matches_original(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )

    log(
        traffic_dir,
        "round-b",
        [ON, MODERATE],
        [MODERATE, ON],
    )

    expected = report(traffic_dir)["overall"]

    skipped = Counter()

    with sqlite3.connect(":memory:") as connection:
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        actual = aggregate_indexed_auc(connection, skipped)

    assert actual["auc_support"] == expected["auc_support"]
    assert actual["auc_ovr_macro"] == pytest.approx(expected["auc_ovr_macro"])


def test_indexed_global_metrics_match_original_report(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )
    log(
        traffic_dir,
        "round-b",
        [ON, SEVERE],
        [SEVERE, ON],
    )

    expected = report(traffic_dir)["overall"]

    with sqlite3.connect(":memory:") as connection:
        skipped_confusion = Counter()
        index_record_offsets(
            connection, traffic_dir / "live", "predictions", skipped_confusion
        )
        index_record_offsets(
            connection, traffic_dir / "live", "labels", skipped_confusion
        )

        matrix = aggregate_indexed_confusion(connection, skipped_confusion)
        actual = score_from_confusion(matrix)

        skipped_auc = Counter()
        auc = aggregate_indexed_auc(connection, skipped_auc)

    assert actual["support"] == expected["support"]
    assert actual["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert actual["accuracy"] == pytest.approx(expected["accuracy"])
    assert matrix.tolist() == expected["confusion_matrix"]
    assert auc["auc_support"] == expected["auc_support"]
    assert auc["auc_ovr_macro"] == pytest.approx(expected["auc_ovr_macro"])


def test_aggregate_indexed_global_matches_original(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )
    log(traffic_dir, "round-b", [ON, SEVERE], [SEVERE, ON])

    expected = report(traffic_dir)["overall"]

    with sqlite3.connect(":memory:") as connection:
        skipped = Counter()
        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        actual = aggregate_indexed_global(connection, skipped)

    assert actual["support"] == expected["support"]
    assert actual["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert actual["accuracy"] == pytest.approx(expected["accuracy"])
    assert actual["confusion_matrix"] == expected["confusion_matrix"]
    assert actual["auc_support"] == expected["auc_support"]
    assert actual["auc_ovr_macro"] == pytest.approx(expected["auc_ovr_macro"])


def test_accumulate_daily_confusion_matches_original(traffic_dir):
    import numpy as np

    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE],
        [ON, SEVERE],
        day="2026-12-01",
    )

    log(
        traffic_dir,
        "round-b",
        [SEVERE, ON],
        [SEVERE, ON],
        day="2026-12-02",
    )

    expected = report(traffic_dir)["days"]
    daily = {}

    with sqlite3.connect(":memory:") as connection:
        skipped = Counter()

        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        for request_id, prediction, delivery in iter_offset_rounds(connection):
            result = score_indexed_round(request_id, prediction, delivery, skipped)

            if result is None:
                continue

            day = result["predicted_at"][:10]

            accumulate_daily_confusion(
                daily,
                day,
                result["confusion_matrix"],
            )

    assert set(daily) == set(expected)

    for day, matrix in daily.items():
        metrics = score_from_confusion(matrix)

        assert metrics["support"] == expected[day]["support"]
        assert metrics["macro_f1"] == pytest.approx(expected[day]["macro_f1"])
        assert np.array_equal(
            matrix,
            np.asarray(expected[day]["confusion_matrix"]),
        )


def test_create_daily_auc_table():
    with sqlite3.connect(":memory:") as connection:
        create_daily_auc_table(connection)

        columns = connection.execute("PRAGMA table_info(daily_auc_scores)").fetchall()

    names = [column[1] for column in columns]

    assert names == [
        "day",
        "label",
        "p_on_time",
        "p_moderate_delay",
        "p_severe_delay",
    ]


def test_insert_daily_auc_scores_keeps_prediction_day():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "predicted_at": [
                "2026-12-01T10:00:00+00:00",
                "2026-12-02T10:00:00+00:00",
            ],
            "label": [ON, SEVERE],
            "p_on_time": [0.8, None],
            "p_moderate_delay": [0.1, None],
            "p_severe_delay": [0.1, None],
        }
    )

    with sqlite3.connect(":memory:") as connection:
        create_daily_auc_table(connection)
        inserted = insert_daily_auc_scores(connection, frame)

        rows = connection.execute("""
            SELECT day, label, p_on_time
            FROM daily_auc_scores
            """).fetchall()

    assert inserted == 1
    assert rows == [("2026-12-01", ON, 0.8)]


def test_daily_auc_from_sqlite_matches_original(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        day="2026-12-01",
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )

    expected = report(traffic_dir)["days"]["2026-12-01"]["auc_ovr_macro"]

    with sqlite3.connect(":memory:") as connection:
        create_daily_auc_table(connection)
        skipped = Counter()

        frame = flights(
            {
                "round-a": {
                    "request_id": "round-a",
                    "received_at": "2026-12-01T10:00:00+00:00",
                    "classifications": [ON, MODERATE, SEVERE],
                    "class_order": [ON, MODERATE, SEVERE],
                    "probabilities": [
                        [0.8, 0.1, 0.1],
                        [0.1, 0.8, 0.1],
                        [0.1, 0.2, 0.7],
                    ],
                }
            },
            {
                "round-a": {
                    "request_id": "round-a",
                    "labels": [ON, MODERATE, SEVERE],
                }
            },
            skipped,
        )

        insert_daily_auc_scores(connection, frame)
        actual = daily_auc_from_sqlite(connection, "2026-12-01")

    assert actual == pytest.approx(expected)


def test_global_auc_from_daily_table_matches_original():
    import pandas as pd

    from src.monitoring.performance import score

    frame = pd.DataFrame(
        {
            "predicted_at": [
                "2026-12-01T10:00:00+00:00",
                "2026-12-01T11:00:00+00:00",
                "2026-12-02T10:00:00+00:00",
                "2026-12-02T11:00:00+00:00",
            ],
            "label": [ON, MODERATE, SEVERE, ON],
            "prediction": [ON, MODERATE, SEVERE, SEVERE],
            "p_on_time": [0.8, 0.1, 0.1, 0.7],
            "p_moderate_delay": [0.1, 0.8, 0.1, 0.2],
            "p_severe_delay": [0.1, 0.1, 0.8, 0.1],
        }
    )

    expected = score(frame)["auc_ovr_macro"]

    with sqlite3.connect(":memory:") as connection:
        create_daily_auc_table(connection)
        insert_daily_auc_scores(connection, frame)

        actual = global_auc_from_daily_table(connection)

    assert actual == pytest.approx(expected)


def test_aggregate_indexed_global_daily_matches_original(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        day="2026-12-01",
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )

    log(
        traffic_dir,
        "round-b",
        [ON, SEVERE],
        [SEVERE, ON],
        day="2026-12-02",
    )

    expected = report(traffic_dir)

    with sqlite3.connect(":memory:") as connection:
        skipped = Counter()

        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        actual = aggregate_indexed_global_daily(connection, skipped)

    for section in ["overall"]:
        expected_metrics = expected[section]
        actual_metrics = actual[section]

        assert actual_metrics["support"] == expected_metrics["support"]
        assert actual_metrics["macro_f1"] == pytest.approx(expected_metrics["macro_f1"])
        assert actual_metrics["accuracy"] == pytest.approx(expected_metrics["accuracy"])
        assert (
            actual_metrics["confusion_matrix"] == expected_metrics["confusion_matrix"]
        )
        assert actual_metrics["auc_support"] == expected_metrics["auc_support"]
        assert actual_metrics["auc_ovr_macro"] == pytest.approx(
            expected_metrics["auc_ovr_macro"]
        )

    assert set(actual["days"]) == set(expected["days"])

    for day in expected["days"]:
        actual_day = actual["days"][day]
        expected_day = expected["days"][day]

        assert actual_day["support"] == expected_day["support"]
        assert actual_day["macro_f1"] == pytest.approx(expected_day["macro_f1"])
        assert actual_day["accuracy"] == pytest.approx(expected_day["accuracy"])
        assert actual_day["confusion_matrix"] == expected_day["confusion_matrix"]
        assert actual_day["auc_support"] == expected_day["auc_support"]

        if expected_day["auc_ovr_macro"] is None:
            assert actual_day["auc_ovr_macro"] is None
        else:
            assert actual_day["auc_ovr_macro"] == pytest.approx(
                expected_day["auc_ovr_macro"]
            )


def test_indexed_subgroups_match_original():
    import pandas as pd

    from src.monitoring.performance import GROUPS, subgroups

    data = {
        "predicted_at": [
            "2026-12-01T10:00:00+00:00",
            "2026-12-02T10:00:00+00:00",
            "2026-12-03T10:00:00+00:00",
            "2026-11-01T10:00:00+00:00",
        ],
        "label": [ON, MODERATE, SEVERE, ON],
        "prediction": [ON, SEVERE, SEVERE, MODERATE],
        "p_on_time": [None] * 4,
        "p_moderate_delay": [None] * 4,
        "p_severe_delay": [None] * 4,
    }

    for column in GROUPS:
        data[column] = ["A", "A", "B", "A"]

    frame = pd.DataFrame(data)
    since = "2026-12-01T00:00:00+00:00"

    expected = subgroups(
        frame[frame["predicted_at"] >= since],
        min_support=1,
        margin=0.1,
    )

    state = {}

    accumulate_indexed_subgroups(state, frame.iloc[:2], since)
    accumulate_indexed_subgroups(state, frame.iloc[2:], since)

    actual = summarize_indexed_subgroups(state, min_support=1, margin=0.1)

    assert actual["support"] == expected["support"]
    assert actual["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert len(actual["groups"]) == len(expected["groups"])

    for actual_group, expected_group in zip(actual["groups"], expected["groups"]):
        assert actual_group["column"] == expected_group["column"]
        assert actual_group["value"] == expected_group["value"]
        assert actual_group["support"] == expected_group["support"]
        assert actual_group["macro_f1"] == pytest.approx(expected_group["macro_f1"])
        assert actual_group["degraded"] == expected_group["degraded"]


def test_incremental_aggregations_handle_empty_traffic(tmp_path):
    traffic_dir = tmp_path / "traffic"
    directory = traffic_dir / "live"
    directory.mkdir(parents=True)

    with sqlite3.connect(":memory:") as connection:
        skipped = Counter()

        index_record_offsets(connection, directory, "predictions", skipped)
        index_record_offsets(connection, directory, "labels", skipped)

        result = aggregate_indexed_global_daily(connection, skipped)

    assert result["overall"] is None
    assert result["days"] == {}

    subgroup_result = summarize_indexed_subgroups({}, min_support=1, margin=0.1)

    assert subgroup_result == {
        "support": 0,
        "macro_f1": None,
        "groups": [],
    }


def test_incremental_rounds_match_original_report(traffic_dir):
    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        day="2026-12-01",
    )

    log(
        traffic_dir,
        "round-b",
        [SEVERE, ON],
        [ON, ON],
        day="2026-12-02",
    )

    expected = report(traffic_dir)

    with sqlite3.connect(":memory:") as connection:
        skipped = Counter()

        index_record_offsets(connection, traffic_dir / "live", "predictions", skipped)
        index_record_offsets(connection, traffic_dir / "live", "labels", skipped)

        actual = aggregate_indexed_global_daily(
            connection,
            skipped,
            since="2026-12-01T00:00:00+00:00",
            min_support=1,
            margin=0.1,
        )

    assert actual["rounds"] == expected["rounds"]
    assert actual["subgroups"] == expected["subgroups"]


def test_count_unmatched_offset_rounds():
    with sqlite3.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE predictions_offsets (request_id TEXT PRIMARY KEY)"
        )
        connection.execute("CREATE TABLE labels_offsets (request_id TEXT PRIMARY KEY)")

        connection.executemany(
            "INSERT INTO predictions_offsets VALUES (?)",
            [("matched",), ("waiting-1",), ("waiting-2",)],
        )
        connection.executemany(
            "INSERT INTO labels_offsets VALUES (?)",
            [("matched",), ("orphan-label",)],
        )

        skipped = Counter()
        count_unmatched_offset_rounds(connection, skipped)

    assert skipped["awaiting_labels"] == 2
    assert skipped["labels_without_predictions"] == 1


def test_incremental_full_report_matches_original(traffic_dir):
    from datetime import datetime, timezone

    from src.monitoring.performance import build_report

    log(
        traffic_dir,
        "round-a",
        [ON, MODERATE, SEVERE],
        [ON, MODERATE, SEVERE],
        day="2026-12-01",
        class_order=[ON, MODERATE, SEVERE],
        probabilities=[
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ],
    )

    log(
        traffic_dir,
        "round-b",
        [SEVERE, ON],
        [ON, ON],
        day="2026-12-02",
    )

    now = datetime(2026, 12, 10, tzinfo=timezone.utc)

    arguments = {
        "traffic_dir": traffic_dir,
        "mode": "live",
        "min_support": 1,
        "margin": 0.1,
        "window_days": 30,
        "now": now,
    }

    original = build_report(**arguments)
    incremental = build_report_incremental(**arguments)

    assert incremental == original


def test_incremental_full_report_matches_original_when_empty(tmp_path):
    from datetime import datetime, timezone

    from src.monitoring.performance import build_report

    traffic_dir = tmp_path / "traffic"
    (traffic_dir / "live").mkdir(parents=True)

    arguments = {
        "traffic_dir": traffic_dir,
        "mode": "live",
        "min_support": 1,
        "margin": 0.1,
        "window_days": 7,
        "now": datetime(2026, 12, 10, tzinfo=timezone.utc),
    }

    original = build_report(**arguments)
    incremental = build_report_incremental(**arguments)

    assert incremental == original
    assert incremental["overall"] is None
    assert incremental["rounds"] == []
    assert incremental["days"] == {}


def test_incremental_report_matches_original_with_unmatched_records(
    traffic_dir,
):
    from datetime import datetime, timezone

    from src.monitoring.performance import build_report

    log(
        traffic_dir,
        "round-matched",
        [ON, MODERATE],
        [ON, MODERATE],
        day="2026-12-01",
    )

    directory = traffic_dir / "live"
    predictions_path = directory / "predictions-2026-12-01.jsonl"
    labels_path = directory / "labels-2026-12-01.jsonl"

    import json

    with predictions_path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "request_id": "waiting-for-labels",
                    "received_at": "2026-12-01T10:00:00+00:00",
                    "classifications": [ON],
                }
            )
            + "\n"
        )

    with labels_path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "request_id": "orphan-label",
                    "labels": [SEVERE],
                }
            )
            + "\n"
        )

    arguments = {
        "traffic_dir": traffic_dir,
        "mode": "live",
        "min_support": 1,
        "margin": 0.1,
        "window_days": 30,
        "now": datetime(2026, 12, 10, tzinfo=timezone.utc),
    }

    original = build_report(**arguments)
    incremental = build_report_incremental(**arguments)

    assert incremental == original
    assert incremental["skipped"]["awaiting_labels"] == 1
    assert incremental["skipped"]["labels_without_predictions"] == 1
