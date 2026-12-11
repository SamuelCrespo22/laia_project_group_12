"""Drift of live traffic against a synthetic training reference with known shares."""

import json
from collections import Counter

import joblib
import pandas as pd
import pytest

from src.monitoring import drift
from src.monitoring.reference import build_reference, calibrate, decile_edges
from src.monitoring.traffic import TrafficLog
from tests.test_api import FLIGHT

SETTINGS = {
    "reference_path": "unused",
    "numeric_features": ["CRS_DEP_TIME", "DISTANCE"],
    "categorical_features": ["ORIGIN", "DAY_OF_WEEK"],
    "calendar_features": ["DAY_OF_WEEK"],
    "numeric_bins": 4,
    "min_category_share": 0.1,
    "psi_warning": 0.1,
    "psi_drift": 0.25,
    "max_unseen_share": 0.05,
    "min_flights": 50,
    "round": {
        "by_construction": ["CRS_DEP_TIME"],
        "min_category_share": 0.1,
        "min_flights": 40,
        "calibration_size": 50,
    },
}
MORNING, EVENING = "0900-0959", "1800-1859"


def flights(block):
    """The 50 training flights of one departure-time block."""
    if block == MORNING:
        return list(range(100, 501, 100)) * 10, ["JFK"] * 45 + ["LAX"] * 5, 900
    origins = ["JFK"] * 5 + ["LAX"] * 35 + ["BOS"] * 5 + ["SFO"] * 5
    return list(range(600, 1001, 100)) * 10, origins, 1800


BLOCKS = {
    block: {
        "CRS_DEP_TIME": Counter({flights(block)[2]: 50}),
        "DISTANCE": Counter(flights(block)[0]),
        "ORIGIN": Counter(flights(block)[1]),
    }
    for block in (MORNING, EVENING)
}
# Whole train: DISTANCE 100..1000 ten times each; ORIGIN JFK 50%, LAX 40%, BOS
# and SFO 5% each (pooled into <other>); every weekday; classes 80/15/5.
TOTAL = {
    name: BLOCKS[MORNING][name] + BLOCKS[EVENING][name] for name in BLOCKS[MORNING]
}
TOTAL["DAY_OF_WEEK"] = Counter(dict.fromkeys(range(1, 8), 14))
TOTAL["classes"] = Counter({"on_time": 80, "moderate_delay": 15, "severe_delay": 5})
# Thursdays in February (2024-02-01) fly like the whole train split; Fridays
# (2024-02-02) only the morning flights; other days are missing.
THURSDAY, FRIDAY = "2-4", "2-5"
DAYS = {
    THURSDAY: {name: TOTAL[name] for name in BLOCKS[MORNING]},
    FRIDAY: BLOCKS[MORNING],
}
SOURCE = {"split": "train", "start": "2022-01-01", "end": "2023-07-01", "rows": 100}
REFERENCE = build_reference(TOTAL, DAYS, BLOCKS, SETTINGS, SOURCE)


def log_round(traffic_dir, request_id, distances, origins, dep, day="2024-02-01"):
    instances = [
        {**FLIGHT, "FL_DATE": day, "CRS_DEP_TIME": dep, "DISTANCE": d, "ORIGIN": o}
        for d, o in zip(distances, origins)
    ]
    TrafficLog(traffic_dir).append(
        "predictions",
        {
            "request_id": request_id,
            "mode": "live",
            "received_at": f"2026-12-01T{dep // 100:02d}:00:00.000+00:00",
            "classifications": ["on_time"] * len(instances),
            "instances": instances,
        },
    )


def log_day(traffic_dir, day):
    for block in (MORNING, EVENING):
        distances, origins, dep = flights(block)
        log_round(traffic_dir, f"{day}-{block}", distances, origins, dep, day)


def report(traffic_dir, scored=None):
    return drift.build_report(traffic_dir, REFERENCE, SETTINGS, scored)


def test_reference_keeps_whole_train_and_block_shares():
    assert decile_edges(TOTAL["DISTANCE"], 4) == [300, 500, 800]
    assert REFERENCE["categorical"]["DAY_OF_WEEK"]["4"] == pytest.approx(1 / 7)
    assert REFERENCE["numeric"]["DISTANCE"]["shares"] == [0.3, 0.2, 0.3, 0.2]
    assert REFERENCE["categorical"]["ORIGIN"]["BOS"] == 0.05
    assert REFERENCE["blocks"][MORNING]["ORIGIN"] == {"JFK": 0.9, "LAX": 0.1}
    # Calendar shares are stored pooled: BOS and SFO fall below 0.1.
    assert REFERENCE["calendar"][THURSDAY]["ORIGIN"] == pytest.approx(
        {"JFK": 0.5, "LAX": 0.4, "<other>": 0.1}
    )


def test_psi_is_zero_without_change_and_large_with_one():
    assert drift.psi({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0
    assert drift.psi({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.1}) > 0.25


def test_rare_categories_are_pooled_and_unseen_ones_counted():
    counts = Counter({"JFK": 1, "BOS": 1, "XYZ": 2})
    expected = drift.whole_train("ORIGIN", None, REFERENCE)

    value, unseen = drift.feature_psi("ORIGIN", counts, expected, REFERENCE, 0.1)

    assert unseen == 0.5 and value > 0.25


def test_a_round_is_compared_with_the_same_departure_hours(traffic_dir):
    distances, origins, dep = flights(EVENING)
    log_round(traffic_dir, "evening", distances, origins, dep)
    log_round(traffic_dir, "shifted", distances, ["XYZ"] * 50, dep)

    rounds = {row["request_id"]: row for row in report(traffic_dir)["rounds"]}

    # Against the whole train split, evening LAX flights would look shifted.
    assert rounds["evening"]["psi"]["ORIGIN"] == pytest.approx(0, abs=1e-9)
    assert rounds["evening"]["drifted"] == [] and rounds["evening"]["warnings"] == []
    assert rounds["shifted"]["drifted"] == ["ORIGIN"]
    assert rounds["shifted"]["unseen_share"]["ORIGIN"] == 1.0
    # The weekday is reported against the whole split, never in a verdict.
    assert rounds["shifted"]["psi"]["DAY_OF_WEEK"] > SETTINGS["psi_drift"]


def test_only_complete_flight_days_get_a_day_verdict(traffic_dir):
    log_day(traffic_dir, "2024-02-01")
    distances, origins, dep = flights(MORNING)
    log_round(traffic_dir, "next", distances[:10], origins[:10], dep, "2024-02-02")

    built = report(traffic_dir)

    assert list(built["days"]) == ["2024-02-01"]
    day = built["days"]["2024-02-01"]
    assert day["flights"] == 100 and day["drifted"] == []
    assert day["psi"]["DAY_OF_WEEK"] > SETTINGS["psi_drift"]
    assert day["predicted_share"] == {"on_time": 1.0}
    assert built["in_progress"] == {"flight_day": "2024-02-02", "flights": 10}
    assert "too few flights" in drift.render_markdown(built)


def test_a_day_is_compared_with_the_same_month_and_weekday(traffic_dir):
    distances, origins, dep = flights(MORNING)
    log_round(traffic_dir, "friday", distances, origins, dep, "2024-02-02")
    log_round(traffic_dir, "saturday", distances, origins, dep, "2024-02-03")
    log_round(traffic_dir, "sunday", [100], ["JFK"], dep, "2024-02-04")

    days = report(traffic_dir)["days"]

    # Morning flights match February Fridays; Saturdays are missing from the
    # reference, so that day falls back to the whole train split.
    assert days["2024-02-02"]["psi"]["ORIGIN"] == pytest.approx(0, abs=1e-9)
    assert days["2024-02-03"]["psi"]["ORIGIN"] > SETTINGS["psi_warning"]


def test_only_model_inputs_count_for_the_verdict(traffic_dir, tmp_path, smoke_model):
    distances, _, dep = flights(EVENING)
    log_round(traffic_dir, "shifted", distances, ["XYZ"] * 50, dep)
    path = tmp_path / "model.joblib"
    joblib.dump(smoke_model, path)

    scored = drift.model_features(path)
    shifted = report(traffic_dir, scored)["rounds"][0]

    assert "DISTANCE" in scored and "ORIGIN" not in scored
    assert drift.model_features(tmp_path / "missing.joblib") is None
    assert shifted["psi"]["ORIGIN"] > SETTINGS["psi_drift"]
    assert shifted["drifted"] == [] and shifted["unseen_share"]["ORIGIN"] == 1.0


def test_the_served_bundle_decides_the_model_inputs(traffic_dir, tmp_path, monkeypatch):
    root = tmp_path / "bundles"
    (root / "v4").mkdir(parents=True)
    (root / "current.json").write_text(json.dumps({"directory": "v4"}))
    (root / "v4" / "manifest.json").write_text(
        json.dumps({"features": ["ORIGIN", "prev_arr_delay"]})
    )
    distances, _, dep = flights(EVENING)
    log_round(traffic_dir, "shifted", distances, ["XYZ"] * 50, dep)
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "serving": {"traffic_dir": "unused"},
                "monitoring": {"drift": SETTINGS},
                "compatibility": {
                    "environment": {
                        "PERIOD_CLASSIFY": "NODRIFT_CLASSIFY",
                        "PERIOD_MODEL_ROOT": "NODRIFT_MODEL_ROOT",
                    }
                },
            }
        )
    )
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(REFERENCE))
    monkeypatch.setattr(drift, "DEFAULT_CONFIG_PATH", config)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    for name in ("NODRIFT_CLASSIFY", "NODRIFT_MODEL_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PERIOD_MODEL_ROOT", str(root))
    monkeypatch.setenv("PERIOD_CLASSIFY", "1")
    args = ["--traffic-dir", str(traffic_dir), "--reference", str(reference)]

    report = drift.main(args + ["--output", str(tmp_path / "reports")])

    assert report["model_features"] == ["ORIGIN", "prev_arr_delay"]
    assert report["rounds"][0]["drifted"] == ["ORIGIN"]
    assert drift.bundle_features(tmp_path / "missing") is None

    monkeypatch.setenv("PERIOD_CLASSIFY", "0")
    legacy = drift.main(args + ["--output", str(tmp_path / "legacy")])
    assert legacy["model_features"] is None

    # A VM 2 .env from before the rename still selects the bundle.
    monkeypatch.delenv("PERIOD_CLASSIFY")
    monkeypatch.delenv("PERIOD_MODEL_ROOT")
    monkeypatch.setenv("NODRIFT_MODEL_ROOT", str(root))
    monkeypatch.setenv("NODRIFT_CLASSIFY", "1")
    renamed = drift.main(args + ["--output", str(tmp_path / "renamed")])
    assert renamed["model_features"] == ["ORIGIN", "prev_arr_delay"]


def test_rounds_without_usable_inputs_are_skipped(traffic_dir):
    traffic = TrafficLog(traffic_dir)
    common = {"mode": "live", "received_at": "2026-12-01T10:00:00.000+00:00"}
    traffic.append(
        "predictions", {**common, "request_id": "no-inputs", "classifications": ["x"]}
    )
    traffic.append(
        "predictions",
        {**common, "request_id": "bad", "classifications": ["x"], "instances": ["x"]},
    )
    log_round(traffic_dir, "ok", [100], ["JFK"], 900)

    built = report(traffic_dir)

    assert built["skipped"] == {"rounds_without_inputs": 1, "unusable_flights": 1}
    assert [row["request_id"] for row in built["rounds"]] == ["ok"]


def test_calibration_cuts_days_into_rounds_in_departure_order():
    rows = []
    for day in ("2024-02-01", "2024-02-08"):  # two February Thursdays
        for block in (EVENING, MORNING):
            distances, origins, dep = flights(block)
            rows += [
                {
                    "FL_DATE": day,
                    "MONTH": 2,
                    "DAY_OF_WEEK": 4,
                    "DEP_TIME_BLK": block,
                    "CRS_DEP_TIME": dep,
                    "DISTANCE": d,
                    "ORIGIN": o,
                }
                for d, o in zip(distances, origins)
            ]

    summary = calibrate(pd.DataFrame(rows), REFERENCE, SETTINGS)

    assert summary["n_days"] == 2 and summary["n_rounds"] == 4
    # Each 50-flight round is one block, matching its own training hours.
    assert summary["rounds"]["ORIGIN"]["max"] == pytest.approx(0, abs=1e-9)
    assert summary["days"]["DISTANCE"]["max"] == pytest.approx(0, abs=1e-9)


def test_cli_writes_json_and_markdown(traffic_dir, tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {"serving": {"traffic_dir": "unused"}, "monitoring": {"drift": SETTINGS}}
        )
    )
    monkeypatch.setattr(drift, "DEFAULT_CONFIG_PATH", config)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.delenv("PERIOD_CLASSIFY", raising=False)
    monkeypatch.delenv("NODRIFT_CLASSIFY", raising=False)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(REFERENCE))
    log_day(traffic_dir, "2024-02-01")
    log_round(traffic_dir, "next", [100], ["JFK"], 900, "2024-02-02")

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
    stored = json.loads((folder / "drift.json").read_text())
    assert stored["days"]["2024-02-01"]["flights"] == 100
    assert stored["model_features"] is None
    assert "| DISTANCE | 0.000 |  | yes |" in (folder / "drift.md").read_text()
