"""Counting the train split into the drift reference, on a synthetic split."""

import pandas as pd
import pytest

from src.monitoring import reference
from tests.test_drift import SETTINGS


def batches(path, period, config):
    """Two batches of 60 February Thursday flights, as prepared_batches yields."""
    for origin in ("JFK", "LAX"):
        X = pd.DataFrame(
            {
                "FL_DATE": ["2022-02-03"] * 60,
                "MONTH": [2] * 60,
                "DAY_OF_WEEK": [4] * 60,
                "OP_UNIQUE_CARRIER": ["AA"] * 60,
                "ORIGIN": [origin] * 60,
                "DEST": ["BOS"] * 60,
                "CRS_DEP_TIME": [900] * 30 + [1800] * 30,
                "DISTANCE": [300.0, 500.0, None] * 20,
                "DEP_TIME_BLK": ["0900-0959"] * 30 + ["1800-1859"] * 30,
            }
        )
        y = pd.Series(["on_time"] * 45 + ["severe_delay"] * 15)
        yield X, y, None, None


def test_train_counts_build_a_reference_with_label_shares(monkeypatch):
    monkeypatch.setattr(reference, "prepared_batches", batches)
    total, days, blocks, labels = reference.count_train("train", {}, SETTINGS)
    assert total["ORIGIN"] == {"JFK": 60, "LAX": 60}
    assert total["DISTANCE"] == {300.0: 40, 500.0: 40}
    assert total["classes"] == {"on_time": 90, "severe_delay": 30}
    # Calendar features are only counted over the whole split.
    assert "DAY_OF_WEEK" not in days["2-4"]
    assert blocks["0900-0959"]["CRS_DEP_TIME"] == {900: 60}
    assert labels[("all", "all", 2, "on_time")] == 90

    source = {"split": "train", "rows": 120}
    built = reference.build_reference(total, days, blocks, SETTINGS, source, labels)
    # Only groups with at least MIN_LABEL_FLIGHTS flights in a month get shares.
    assert built["labels"]["all"]["all"]["2"][:1] == [0.75]
    assert built["labels"]["OP_UNIQUE_CARRIER"]["AA"]["2"][0] == 0.75
    assert "ORIGIN" not in built["labels"]
    assert built["classes"]["on_time"] == pytest.approx(0.75)


def test_load_split_keeps_features_date_and_label(monkeypatch):
    monkeypatch.setattr(reference, "prepared_batches", batches)
    frame = reference.load_split("validation", {}, SETTINGS)
    assert len(frame) == 120 and frame["label"].value_counts()["on_time"] == 90
    assert set(reference.features(SETTINGS)) | {"FL_DATE", "label"} == set(frame)
