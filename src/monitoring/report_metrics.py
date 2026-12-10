"""Gauges built from the monitoring reports, read on every Prometheus scrape.

The reports are written by periodic jobs (``src.monitoring.performance`` and
``src.monitoring.drift``) in
another process, so the API reads the latest JSON when ``/metrics`` is called
instead of keeping state. A missing or unreadable report yields no series and
never breaks ``/metrics``; ``absent()`` on the timestamp gauge catches a job
that stopped.

Labels have fixed values: ``mode`` is normalized, ``window`` is ``overall``,
``last_day`` or ``last_round``, ``class`` is one of the three classes,
``column`` is one of the subgroup columns (or ``all`` for label shift), ``feature`` one of the drift
features and ``reason`` one of SKIP_REASONS.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from prometheus_client.core import REGISTRY, GaugeMetricFamily
from prometheus_client.registry import Collector

from src.data.preprocessor import CLASSES
from src.monitoring.performance import ALL, GROUPS
from src.monitoring.traffic import MODES, UNKNOWN_MODE

logger = logging.getLogger("flight-delay-api")

# Every reason each report counts; absent ones are reported as 0.
SKIP_REASONS = {
    "performance": (
        "unreadable_lines",
        "labels_without_predictions",
        "misaligned_rounds",
        "awaiting_labels",
        "flights_with_unknown_classes",
    ),
    "drift": ("unreadable_lines", "rounds_without_inputs", "unusable_flights"),
}


def _windows(report):
    """The overall score, the latest day and the latest round, when present."""
    windows = {"overall": report.get("overall")}
    if report.get("days"):
        windows["last_day"] = report["days"][max(report["days"])]
    if report.get("rounds"):
        windows["last_round"] = report["rounds"][-1]
    return {name: score for name, score in windows.items() if score}


# name: (help, labels); every name is prefixed with flight_delay_.
GAUGES = {
    "report_timestamp_seconds": (
        "When a monitoring report was generated (Unix time)",
        ["report", "mode"],
    ),
    "report_skipped": (
        "Entries the report could not use, by reason",
        ["report", "mode", "reason"],
    ),
    "macro_f1": ("Macro F1 against the delayed labels", ["mode", "window"]),
    "accuracy": (
        "Accuracy against the delayed labels; context only, about 0.79 for always "
        "on_time",
        ["mode", "window"],
    ),
    "class_recall": (
        "Share of the flights of a true class that were predicted as that class",
        ["mode", "window", "class"],
    ),
    "auc_ovr": (
        "Mean one-vs-rest AUC against the delayed labels",
        ["mode", "window"],
    ),
    "labelled_flights": (
        "Labelled flights behind the scores of that window",
        ["mode", "window"],
    ),
    "degraded_subgroups": (
        "Airlines or airports flagged as degraded in the recent window",
        ["mode", "column"],
    ),
    "worst_subgroup_macro_f1": (
        "Lowest Macro F1 among the airlines or airports with enough flights",
        ["mode", "column"],
    ),
    "label_psi": (
        "PSI of the true class shares against training in the same months, over "
        "the subgroup window: all flights (column all) or the most shifted "
        "airline or airport",
        ["mode", "column"],
    ),
    "label_shifted_groups": (
        "Airlines or airports whose true class shares reached the label-shift limit",
        ["mode", "column"],
    ),
    "drift_psi": (
        "Population Stability Index against the train split",
        ["mode", "window", "feature"],
    ),
    "unseen_share": (
        "Share of categorical values never seen in training",
        ["mode", "window", "feature"],
    ),
    "predicted_share": (
        "Share of each predicted class",
        ["mode", "window", "class"],
    ),
    "drifted_features": (
        "Model input features past the drift limits, in windows with enough " "flights",
        ["mode", "window"],
    ),
    "drift_flights": ("Live flights behind the drift window", ["mode", "window"]),
}


def timestamp_and_skipped(name, mode, report):
    generated = datetime.fromisoformat(report["generated_at"])
    yield "report_timestamp_seconds", [name, mode], generated.timestamp()
    skipped = report.get("skipped") or {}
    for reason in SKIP_REASONS[name]:
        yield "report_skipped", [name, mode, reason], skipped.get(reason, 0)


def performance_samples(mode, report):
    """(gauge, labels, value) for one performance report."""
    yield from timestamp_and_skipped("performance", mode, report)
    for window, score in _windows(report).items():
        labels = [mode, window]
        yield "macro_f1", labels, score["macro_f1"]
        yield "accuracy", labels, score["accuracy"]
        yield "labelled_flights", labels, score["support"]
        if score.get("auc_ovr_macro") is not None:
            yield "auc_ovr", labels, score["auc_ovr_macro"]
        # Rows of the confusion matrix are the true classes, in CLASSES order.
        for name, row in zip(CLASSES, score["confusion_matrix"]):
            if sum(row):
                yield "class_recall", [*labels, name], row[CLASSES.index(name)] / sum(
                    row
                )
    groups = (report.get("subgroups") or {}).get("groups", [])
    for column in GROUPS:
        scored = [g for g in groups if g["column"] == column]
        yield "degraded_subgroups", [mode, column], sum(g["degraded"] for g in scored)
        if scored:
            worst = min(g["macro_f1"] for g in scored)
            yield "worst_subgroup_macro_f1", [mode, column], worst
    shift = (report.get("label_shift") or {}).get("groups", [])
    for column in (ALL, *GROUPS):
        scored = [g for g in shift if g["column"] == column]
        if scored:
            yield "label_psi", [mode, column], max(g["psi"] for g in scored)
        if column != ALL:
            yield "label_shifted_groups", [mode, column], sum(
                g["shifted"] for g in scored
            )


def drift_samples(mode, report):
    """(gauge, labels, value) for one drift report."""
    yield from timestamp_and_skipped("drift", mode, report)
    for window, result in _windows(report).items():
        labels = [mode, window]
        yield "drift_flights", labels, result["flights"]
        for feature, value in result["psi"].items():
            yield "drift_psi", [*labels, feature], value
        for feature, value in result["unseen_share"].items():
            yield "unseen_share", [*labels, feature], value
        # Flight days report the predicted class shares; rounds do not.
        predicted = result.get("predicted_share")
        for name in CLASSES if predicted is not None else ():
            yield "predicted_share", [*labels, name], predicted.get(name, 0.0)
        if result["drifted"] is not None:
            yield "drifted_features", labels, len(result["drifted"])


SAMPLES = {"performance": performance_samples, "drift": drift_samples}


class ReportCollector(Collector):
    def __init__(self) -> None:
        self.root: Path | None = None

    def reports(self, name):
        """(mode, report) for every readable ``<root>/<name>/<mode>/<name>.json``."""
        for mode in (*MODES, UNKNOWN_MODE):
            path = self.root / name / mode / f"{name}.json" if self.root else None
            if path is None or not path.is_file():
                continue
            try:
                yield mode, json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                logger.warning("Skipping unreadable report %s: %s", path, error)

    def collect(self):
        families = {
            name: GaugeMetricFamily(f"flight_delay_{name}", help_text, labels=labels)
            for name, (help_text, labels) in GAUGES.items()
        }
        for report_name, samples_of in SAMPLES.items():
            for mode, report in self.reports(report_name):
                # Build every sample first, so a malformed report adds none.
                try:
                    samples = list(samples_of(mode, report))
                except (KeyError, TypeError, ValueError, IndexError) as error:
                    logger.warning(
                        "Skipping malformed %s %s report: %s", mode, report_name, error
                    )
                    continue
                for name, labels, value in samples:
                    families[name].add_metric(labels, float(value))
        yield from families.values()


COLLECTOR = ReportCollector()
REGISTRY.register(COLLECTOR)


def watch(root: Path | str) -> None:
    """Serve gauges from the reports under ``root``."""
    COLLECTOR.root = Path(root)
