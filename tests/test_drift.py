"""Drift of live traffic against a synthetic training reference with known shares."""

import json
from collections import Counter

import pytest

from src.monitoring import drift
from src.monitoring.reference import build_reference, calibrate, decile_edges
from src.monitoring.traffic import TrafficLog
from tests.test_api import FLIGHT

SETTINGS = {
    "numeric_features": ["DISTANCE"],
    "categorical_features": ["ORIGIN"],
    "numeric_bins": 4,
    "min_category_share": 0.1,
    "psi_warning": 0.1,
    "psi_drift": 0.25,
    "max_unseen_share": 0.05,
    "min_flights": 50,
    "reference_path": "unused",
}
# Train: DISTANCE 100..1000 ten times each; ORIGIN JFK 50%, LAX 40%, BOS and
# SFO 5% each (pooled into <other>); classes 80/15/5.
TRAIN = {
    "DISTANCE": Counter({d: 10 for d in range(100, 1001, 100)}),
    "ORIGIN": Counter({"JFK": 50, "LAX": 40, "BOS": 5, "SFO": 5}),
    "classes": Counter({"on_time": 80, "moderate_delay": 15, "severe_delay": 5}),
}
SOURCE = {"split": "train", "start": "2022-01-01", "end": "2023-07-01", "rows": 100}
REFERENCE = build_reference(TRAIN, SETTINGS, SOURCE)
DAY = "2026-12-01"


def like_training():
    """100 flights with exactly the training shares."""
    distances = [d for d in range(100, 1001, 100) for _ in range(10)]
    origins = ["JFK"] * 50 + ["LAX"] * 40 + ["BOS"] * 5 + ["SFO"] * 5
    classes = ["on_time"] * 80 + ["moderate_delay"] * 15 + ["severe_delay"] * 5
    return distances, origins, classes


def log_round(traffic_dir, request_id, distances, origins, classes, day=DAY):
    instances = [
        {**FLIGHT, "DISTANCE": d, "ORIGIN": o} for d, o in zip(distances, origins)
    ]
    TrafficLog(traffic_dir).append(
        "predictions",
        {
            "request_id": request_id,
            "mode": "live",
            "received_at": f"{day}T10:00:00.000+00:00",
            "classifications": classes,
            "instances": instances,
        },
    )


def report(traffic_dir):
    return drift.build_report(traffic_dir, REFERENCE, SETTINGS)


def test_reference_uses_training_quantiles():
    assert decile_edges(TRAIN["DISTANCE"], 4) == [300, 500, 800]
    assert REFERENCE["numeric"]["DISTANCE"]["shares"] == [0.3, 0.2, 0.3, 0.2]
    assert REFERENCE["categorical"]["ORIGIN"]["BOS"] == 0.05


def test_psi_is_zero_without_change_and_large_with_one():
    assert drift.psi({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0
    assert drift.psi({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.1}) > 0.25


def test_rare_categories_are_pooled_and_unseen_ones_counted():
    counts = Counter({"JFK": 1, "BOS": 1, "XYZ": 2})
    expected, actual = drift.buckets("ORIGIN", counts, REFERENCE, 0.1)

    assert expected == pytest.approx({"JFK": 0.5, "LAX": 0.4, drift.OTHER: 0.1})
    assert actual == {"JFK": 0.25, drift.OTHER: 0.25, drift.UNSEEN: 0.5}


def test_a_shifted_round_drifts_and_a_faithful_one_does_not(traffic_dir):
    distances, origins, classes = like_training()
    log_round(traffic_dir, "same", distances, origins, classes)
    log_round(traffic_dir, "shifted", [3000] * 100, ["XYZ"] * 100, ["on_time"] * 100)

    rounds = {row["request_id"]: row for row in report(traffic_dir)["rounds"]}

    assert rounds["same"]["drifted"] == [] and rounds["same"]["warnings"] == []
    assert rounds["same"]["psi"]["DISTANCE"] == pytest.approx(0, abs=1e-9)
    assert rounds["shifted"]["drifted"] == ["DISTANCE", "ORIGIN"]
    assert rounds["shifted"]["predicted_share"] == {"on_time": 1.0}
    assert rounds["shifted"]["unseen_share"]["ORIGIN"] == 1.0


def test_days_pool_their_rounds_and_small_windows_get_no_verdict(traffic_dir):
    distances, origins, classes = like_training()
    log_round(traffic_dir, "a", distances, origins, classes)
    log_round(
        traffic_dir, "b", distances[:10], origins[:10], classes[:10], "2026-12-02"
    )

    built = report(traffic_dir)

    assert built["days"][DAY]["flights"] == 100
    assert built["days"]["2026-12-02"]["drifted"] is None
    assert "too few flights" in drift.render_markdown(built)


def test_rounds_without_usable_inputs_are_skipped(traffic_dir):
    traffic = TrafficLog(traffic_dir)
    common = {"mode": "live", "received_at": f"{DAY}T10:00:00.000+00:00"}
    traffic.append(
        "predictions", {**common, "request_id": "no-inputs", "classifications": ["x"]}
    )
    traffic.append(
        "predictions",
        {**common, "request_id": "bad", "classifications": ["x"], "instances": ["x"]},
    )
    log_round(traffic_dir, "ok", [100], ["JFK"], ["on_time"])

    built = report(traffic_dir)

    assert built["skipped"] == {"rounds_without_inputs": 1, "unusable_flights": 1}
    assert [row["request_id"] for row in built["rounds"]] == ["ok"]


def test_calibration_summarises_daily_psi():
    days = {"d1": TRAIN, "d2": {**TRAIN, "DISTANCE": Counter({1000: 100})}}

    summary = calibrate(days, REFERENCE, SETTINGS)

    assert summary["days"] == 2
    assert summary["DISTANCE"]["median"] > 0 and summary["ORIGIN"][
        "max"
    ] == pytest.approx(0)


def test_cli_writes_json_and_markdown(traffic_dir, tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {"serving": {"traffic_dir": "unused"}, "monitoring": {"drift": SETTINGS}}
        )
    )
    monkeypatch.setattr(drift, "DEFAULT_CONFIG_PATH", config)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(REFERENCE))
    distances, origins, classes = like_training()
    log_round(traffic_dir, "a", distances, origins, classes)

    drift.main(
        [
            "--traffic-dir",
            str(traffic_dir),
            "--reference",
            str(reference),
            "--output",
            str(tmp_path / "reports"),
        ]
    )

    folder = tmp_path / "reports" / "live"
    assert (
        json.loads((folder / "drift.json").read_text())["days"][DAY]["flights"] == 100
    )
    assert "| DISTANCE | 0.000 |" in (folder / "drift.md").read_text()
