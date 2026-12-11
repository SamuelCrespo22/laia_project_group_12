import json
from collections import Counter

import pandas as pd
import pytest

from src.data.rounds import PROBABILITIES, labelled_rounds, main
from src.monitoring.traffic import TrafficLog

ON, MODERATE, SEVERE = "on_time", "moderate_delay", "severe_delay"
FLIGHT = {
    "FL_DATE": "2024-02-01",
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK",
    "DEST": "LAX",
    "CRS_DEP_TIME": 900,
    "CRS_ARR_TIME": 1200,
    "CRS_ELAPSED_TIME": 180,
    "DISTANCE": 2475,
}
# The API logs probabilities in class_order, which need not be CLASSES order.
ORDER = [SEVERE, ON, MODERATE]


def flight(day=1, **changes):
    return {**FLIGHT, "FL_DATE": f"2024-02-{day:02d}", **changes}


def log(
    root,
    request_id,
    instances,
    labels,
    *,
    mode="live",
    at="2026-12-01T10:00",
    guesses=None,
):
    traffic = TrafficLog(root)
    common = {"request_id": request_id, "mode": mode}
    if instances is not None:
        traffic.append(
            "predictions",
            {
                **common,
                "received_at": f"{at}:00.000+00:00",
                "model": {"name": "flight-delay-severity", "version": "4"},
                "classifications": guesses or [ON] * len(instances),
                "class_order": ORDER,
                "probabilities": [[0.1, 0.7, 0.2]] * len(instances),
                "instances": instances,
            },
        )
    if labels is not None:
        traffic.append(
            "labels",
            {
                **common,
                "received_at": f"{at[:10]}T18:00:00.000+00:00",
                "labels": labels,
            },
        )


def test_rounds_join_inputs_and_labels_in_a_stable_order(tmp_path):
    log(tmp_path, "b", [flight(2), flight(3)], [SEVERE, ON], at="2026-12-01T09:00")
    log(tmp_path, "a", [flight(1)], [MODERATE], at="2026-12-01T11:00", guesses=[SEVERE])
    log(tmp_path, "waiting", [flight(4)], None)
    log(tmp_path, "orphan", None, [ON])
    skipped = Counter()

    frame = labelled_rounds(tmp_path / "live", skipped)

    assert frame[["request_id", "position"]].values.tolist() == [
        ["b", 0],
        ["b", 1],
        ["a", 0],
    ]
    assert frame["label"].tolist() == [SEVERE, ON, MODERATE]
    assert frame["prediction"].tolist() == [ON, ON, SEVERE]
    assert frame["model_version"].unique().tolist() == ["4"]
    # Probabilities are reordered from class_order to the training class order.
    assert frame.loc[0, PROBABILITIES].tolist() == pytest.approx([0.7, 0.2, 0.1])
    # Inputs are typed by the data contract, like the raw Parquet data.
    assert pd.api.types.is_datetime64_any_dtype(frame["FL_DATE"])
    assert str(frame["CRS_DEP_TIME"].dtype) == "Int64"
    assert skipped == {"awaiting_labels": 1, "labels_without_predictions": 1}


def test_unusable_flights_and_rounds_are_dropped_and_counted(tmp_path):
    log(
        tmp_path, "a", [flight(), {"FL_DATE": "not a date"}, flight()], [ON, ON, "late"]
    )
    log(tmp_path, "short", [flight(), flight()], [ON])
    skipped = Counter()

    frame = labelled_rounds(tmp_path / "live", skipped)

    assert frame[["request_id", "position"]].values.tolist() == [["a", 0]]
    assert skipped == {
        "unparseable_instances": 1,
        "unknown_labels": 1,
        "misaligned_rounds": 1,
    }


def test_main_writes_a_reproducible_dataset_from_live_traffic_only(tmp_path):
    traffic = tmp_path / "traffic"
    log(traffic, "a", [flight(1), flight(5)], [ON, SEVERE])
    log(traffic, "test", [flight(1)], [ON], mode="sandbox")
    output, manifest = tmp_path / "rounds.parquet", tmp_path / "rounds.json"
    arguments = [
        "--traffic-dir",
        str(traffic),
        "--output",
        str(output),
        "--manifest",
        str(manifest),
    ]

    first = main(arguments)
    second = main(arguments)

    assert first == second == json.loads(manifest.read_text())
    assert first["rounds"] == 1 and first["flights"] == 2
    assert first["flight_dates"] == {
        "first": "2024-02-01",
        "last": "2024-02-05",
        "days": 2,
    }
    assert first["labels"] == {ON: 1, MODERATE: 0, SEVERE: 1}
    assert pd.read_parquet(output)["request_id"].unique().tolist() == ["a"]
