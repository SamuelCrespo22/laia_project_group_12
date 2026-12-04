"""Gauges that /metrics builds from the monitoring reports."""

import json

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.api.app import app, serving_settings
from src.monitoring import report_metrics
from tests.test_performance import MODERATE, ON, SEVERE, carrier_round, log, report

client = TestClient(app)


@pytest.fixture
def reports_dir(tmp_path):
    root = tmp_path / "reports"
    report_metrics.watch(root)
    yield root
    report_metrics.watch(tmp_path / "none")


def write(reports_dir, built, mode="live"):
    folder = reports_dir / "performance" / mode
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "performance.json").write_text(json.dumps(built))


def gauge(name, **labels):
    return REGISTRY.get_sample_value(name, labels)


def test_performance_report_becomes_gauges(traffic_dir, reports_dir):
    log(traffic_dir, "r1", [ON, SEVERE], [ON, SEVERE], day="2026-11-30")
    log(traffic_dir, "r2", [ON, ON], [ON, MODERATE], day="2026-12-01")
    built = report(traffic_dir)
    write(reports_dir, built)

    assert gauge("flight_delay_macro_f1", mode="live", window="overall") == (
        pytest.approx(built["overall"]["macro_f1"])
    )
    assert gauge("flight_delay_macro_f1", mode="live", window="last_round") == (
        pytest.approx(built["rounds"][-1]["macro_f1"])
    )
    assert gauge("flight_delay_labelled_flights", mode="live", window="last_day") == 2
    assert (
        gauge(
            "flight_delay_report_timestamp_seconds", report="performance", mode="live"
        )
        > 0
    )
    assert gauge("flight_delay_accuracy", mode="live", window="overall") == 0.75
    recall = {
        name: gauge(
            "flight_delay_class_recall",
            mode="live",
            window="overall",
            **{"class": name},
        )
        for name in (ON, MODERATE, SEVERE)
    }
    assert recall == {ON: 1.0, MODERATE: 0.0, SEVERE: 1.0}
    # The traffic logged here has no probabilities, so there is no AUC series.
    assert gauge("flight_delay_auc_ovr", mode="live", window="overall") is None


def test_degraded_subgroups_are_counted_per_column(traffic_dir, reports_dir):
    carrier_round(traffic_dir, "AA", correct=True, size=300)
    carrier_round(traffic_dir, "UA", correct=False, size=120)
    write(reports_dir, report(traffic_dir))

    assert (
        gauge(
            "flight_delay_degraded_subgroups", mode="live", column="OP_UNIQUE_CARRIER"
        )
        == 1
    )
    assert gauge("flight_delay_degraded_subgroups", mode="live", column="ORIGIN") == 0
    worst = gauge(
        "flight_delay_worst_subgroup_macro_f1", mode="live", column="OP_UNIQUE_CARRIER"
    )
    assert worst == 0.0


def test_a_report_without_labels_has_no_scores(traffic_dir, reports_dir):
    log(traffic_dir, "waiting", [ON], None, mode="sandbox")
    write(reports_dir, report(traffic_dir, mode="sandbox"), mode="sandbox")

    skipped = {"report": "performance", "mode": "sandbox"}
    assert (
        gauge("flight_delay_report_skipped", **skipped, reason="awaiting_labels") == 1
    )
    assert (
        gauge("flight_delay_report_skipped", **skipped, reason="unreadable_lines") == 0
    )

    assert gauge(
        "flight_delay_report_timestamp_seconds", report="performance", mode="sandbox"
    )
    assert gauge("flight_delay_macro_f1", mode="sandbox", window="overall") is None


def test_bad_or_missing_reports_never_break_metrics(reports_dir):
    assert client.get("/metrics").status_code == 200

    # A score without macro_f1: the whole report is skipped, timestamp included.
    write(
        reports_dir,
        {"generated_at": "2026-12-01T00:00:00+00:00", "overall": {"support": 3}},
    )
    (reports_dir / "performance" / "sandbox").mkdir(parents=True)
    (reports_dir / "performance" / "sandbox" / "performance.json").write_text(
        "{not json"
    )

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "flight_delay_report_timestamp_seconds{" not in response.text


def test_reports_dir_comes_from_the_environment(monkeypatch):
    assert serving_settings()["reports_dir"].as_posix() == "reports"
    monkeypatch.setenv("REPORTS_DIR", "/reports")
    assert serving_settings()["reports_dir"].as_posix() == "/reports"


def test_drift_report_becomes_gauges(traffic_dir, reports_dir):
    from tests.test_drift import EVENING, flights, log_day, log_round
    from tests.test_drift import report as drift_report

    log_day(traffic_dir, "2024-02-01")
    distances, _, dep = flights(EVENING)
    log_round(traffic_dir, "shifted", distances, ["XYZ"] * 50, dep, "2024-02-02")
    folder = reports_dir / "drift" / "live"
    folder.mkdir(parents=True)
    (folder / "drift.json").write_text(json.dumps(drift_report(traffic_dir)))

    last_round = {"mode": "live", "window": "last_round"}
    assert gauge("flight_delay_drifted_features", **last_round) == 1
    assert gauge("flight_delay_unseen_share", **last_round, feature="ORIGIN") == 1.0
    last_day = {"mode": "live", "window": "last_day"}
    assert gauge("flight_delay_drifted_features", **last_day) == 0
    assert gauge("flight_delay_drift_psi", **last_day, feature="DISTANCE") == (
        pytest.approx(0, abs=1e-9)
    )
    assert gauge("flight_delay_predicted_share", **last_day, **{"class": ON}) == 1.0
    assert gauge("flight_delay_drift_flights", **last_day) == 100
    assert gauge("flight_delay_report_timestamp_seconds", report="drift", mode="live")


def test_label_shift_becomes_gauges(traffic_dir, reports_dir):
    from src.monitoring.performance import build_report
    from tests.test_performance import LABEL_REFERENCE, LABEL_SETTINGS, NOW, label_round

    label_round(traffic_dir, "AA")
    label_round(traffic_dir, "UA")
    write(
        reports_dir,
        build_report(
            traffic_dir, "live", 100, 0.10, 7, NOW, LABEL_REFERENCE, LABEL_SETTINGS
        ),
    )

    carriers = {"mode": "live", "column": "OP_UNIQUE_CARRIER"}
    assert gauge("flight_delay_label_shifted_groups", **carriers) == 1
    assert gauge("flight_delay_label_psi", **carriers) > LABEL_SETTINGS["psi_limit"]
    assert gauge("flight_delay_label_psi", mode="live", column="all") >= 0
    # Airports have no training shares in this reference: no row, no maximum.
    assert gauge("flight_delay_label_shifted_groups", mode="live", column="ORIGIN") == 0
    assert gauge("flight_delay_label_psi", mode="live", column="ORIGIN") is None
