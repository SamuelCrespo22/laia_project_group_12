import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from scripts import ingest_bts
from src.api.app import app
from src.api.day_cache import DailyCache, DayFeatures
from src.api.period import CoverageError, PeriodPredictor
from src.features.temporal_audit import visible_operation_interval


def test_visible_interval_ignores_later_release_and_accepts_equal_release():
    rows = pd.DataFrame(
        {
            "ORIGIN": ["A"] * 4,
            "event": pd.to_datetime(
                [
                    "2023-02-01T09:00Z",
                    "2023-02-01T11:00Z",
                    "2023-02-01T10:30Z",
                    "2023-02-01T11:10Z",
                ]
            ),
            "known": pd.to_datetime(
                [
                    "2023-02-01T10:00Z",
                    "2023-02-01T11:30Z",
                    "2023-02-01T14:00Z",
                    "2023-02-01T11:30Z",
                ]
            ),
        }
    )
    result = visible_operation_interval(
        rows, entity="O", event_column="event", available_column="known"
    )
    np.testing.assert_array_equal(result, [np.nan, 120, 90, 10])


def test_daily_cache_atomic_persistence_eviction_and_recovery(tmp_path):
    value = DayFeatures(np.array([[1.0, np.nan]], dtype=np.float32), np.array([3]))
    calls = []

    def build():
        calls.append(True)
        return value

    cache = DailyCache(tmp_path, value.nbytes)
    with ThreadPoolExecutor(2) as pool:
        statuses = list(
            pool.map(lambda _: cache.get("2023-07-01", "v1", build)[1], range(2))
        )
    assert statuses.count("built") == 1
    assert len(calls) == 1
    cache.get("2023-07-02", "v1", build)
    assert cache.get("2023-07-01", "v1", build)[1] == "disk"
    assert DailyCache(tmp_path, 0).get("2023-07-01", "v1", build)[1] == "disk"
    assert cache.get("2023-07-01", "v2", build)[1] == "built"
    (tmp_path / "2023-07-01.npz").write_bytes(b"partial cache")
    assert DailyCache(tmp_path, 0).get("2023-07-01", "v2", build)[1] == "built"


def test_classify_requires_an_unambiguous_flight_and_keeps_batch_order(monkeypatch):
    predictor = PeriodPredictor.__new__(PeriodPredictor)
    predictor.start = date(2023, 7, 1)
    records = np.rec.fromrecords(
        [("AA", "JFK", "LAX", 900, "1", 1), ("AA", "JFK", "LAX", 900, "2", 1)],
        names="carrier,origin,destination,scheduled_departure,flight_number,prediction_at",
    )
    calls = []

    def daily(day):
        calls.append(day.date())
        if day.day == 2:
            raise CoverageError("2023-07", "upstream_unavailable")
        return DayFeatures(np.array([[0, 1, 0], [0, 0, 1]]), records), "memory", {}

    class Model:
        def predict_proba(self, matrix):
            assert len(matrix) == 1
            return matrix

    monkeypatch.setattr(predictor, "daily", daily)
    predictor.model = Model()
    flight = {
        "FL_DATE": "2023-07-01",
        "OP_UNIQUE_CARRIER": "AA",
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "CRS_DEP_TIME": 900,
    }
    chosen = {**flight, "OP_CARRIER_FL_NUM": 2, "ARR_DELAY": 0}
    result = predictor.classify(
        [flight, chosen, {**chosen, "FL_DATE": "2023-07-02"}, chosen], "on_time"
    )
    assert result.classifications == [
        "on_time",
        "severe_delay",
        "on_time",
        "severe_delay",
    ]
    assert result.fallback == 2
    assert calls == [date(2023, 7, 1), date(2023, 7, 2)]


def test_classify_falls_back_when_a_day_fails_unexpectedly(monkeypatch):
    predictor = PeriodPredictor.__new__(PeriodPredictor)
    predictor.start = date(2023, 7, 1)
    records = np.rec.fromrecords(
        [("AA", "JFK", "LAX", 900, "1", 1)],
        names="carrier,origin,destination,scheduled_departure,flight_number,prediction_at",
    )

    def daily(day):
        if day.day == 2:
            raise KeyError("column missing from the replayed day")
        return DayFeatures(np.array([[0, 0, 1]]), records), "memory", {}

    class Model:
        def predict_proba(self, matrix):
            return matrix

    monkeypatch.setattr(predictor, "daily", daily)
    predictor.model = Model()
    flight = {
        "FL_DATE": "2023-07-01",
        "OP_UNIQUE_CARRIER": "AA",
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "CRS_DEP_TIME": 900,
    }
    result = predictor.classify(
        [flight, {**flight, "FL_DATE": "2023-07-02"}], "on_time"
    )

    assert result.classifications == ["severe_delay", "on_time"]
    assert result.fallback == 1


def write_bts_zip(path, year, month, target_arrival_delay=70):
    values = {
        source: (
            [1, 1, 1]
            if name in ingest_bts.INTEGER_COLUMNS | ingest_bts.FLOAT_COLUMNS
            else ["AA"] * 3
        )
        for source, name in ingest_bts.COLUMN_MAP.items()
    }
    values.update(
        Year=[year] * 3,
        Month=[month] * 3,
        DayofMonth=[1, 2, pd.Period(f"{year}-{month}", "M").days_in_month],
        Origin=["JFK"] * 3,
        Dest=["LAX"] * 3,
        CRSDepTime=[900] * 3,
        CRSArrTime=[1200] * 3,
        CRSElapsedTime=[360] * 3,
        Distance=[2475] * 3,
        DepDelay=[0] * 3,
        ArrDelay=[10, 20, target_arrival_delay],
        Cancelled=[0] * 3,
        Diverted=[0] * 3,
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("flights.csv", pd.DataFrame(values).to_csv(index=False))


@pytest.mark.skipif(
    not os.environ.get("TEST_MODEL_ROOT"),
    reason="requires installed baseline and legacy artifact",
)
def test_period_endpoint_full_flow(tmp_path, monkeypatch):
    root = Path(os.environ["TEST_MODEL_ROOT"])
    monkeypatch.setenv("MODEL_PATH", str(root / "model.joblib"))
    monkeypatch.setenv("PERIOD_MODEL_ROOT", str(root / "bundles"))
    monkeypatch.setenv("BTS_ARCHIVE_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("FEATURE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRAFFIC_DIR", str(tmp_path / "traffic"))
    calls = []
    august = "missing"
    target_arrival_delay = 70

    def download(session, year, month, path, *_):
        calls.append((year, month))
        if month == 8 and august == "missing":
            raise FileNotFoundError("unpublished archive")
        if month == 8 and august == "transient":
            raise requests.ConnectionError("transient fixture failure")
        write_bts_zip(path, year, month, target_arrival_delay)

    monkeypatch.setattr(ingest_bts, "download_zip", download)
    one = {"start_date": "2023-07-31", "end_date": "2023-07-31"}
    spanning = {**one, "end_date": "2023-08-01"}
    earlier = {"start_date": "2023-07-01", "end_date": "2023-07-01"}
    with TestClient(app) as client:
        with ThreadPoolExecutor(2) as pool:
            responses = list(
                pool.map(lambda _: client.post("/predict-period", json=one), range(2))
            )
        assert [response.status_code for response in responses] == [200, 200]
        first, second = [response.json() for response in responses]
        assert {first["coverage"][0]["cache"], second["coverage"][0]["cache"]} == {
            "built",
            "memory",
        }
        assert first["predictions"] == second["predictions"]
        assert calls == [(2023, 6), (2023, 7)]
        earlier_predictions = client.post("/predict-period", json=earlier).json()[
            "predictions"
        ]
        assert np.isclose(sum(first["predictions"][0]["probabilities"].values()), 1)
        partial = client.post(
            "/predict-period", json={**spanning, "allow_partial": True}
        )
        assert partial.status_code == 200 and partial.json()["status"] == "partial"
        assert partial.json()["predictions"] == first["predictions"]
        assert client.post("/predict-period", json=spanning).status_code == 424
        august = "transient"
        assert client.post("/predict-period", json=spanning).status_code == 503
        august = "ready"
        recovered = client.post("/predict-period", json=spanning).json()
        assert recovered["status"] == "complete"
        assert recovered["predictions"][:1] == first["predictions"]
        assert client.post("/classify", json={"instances": [{}]}).status_code == 200
    with TestClient(app) as client:
        restored = client.post("/predict-period", json=one).json()
        assert restored["coverage"][0]["cache"] == "disk"
        assert restored["predictions"] == first["predictions"]
    monkeypatch.setenv("PERIOD_CLASSIFY", "1")
    flight = {
        "FL_DATE": "2023-07-31",
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "OP_UNIQUE_CARRIER": "AA",
        "OP_CARRIER_FL_NUM": 1,
        "CRS_DEP_TIME": 900,
    }
    with TestClient(app) as client:
        response = client.post("/classify", json={"instances": [flight, {}, flight]})
        expected = first["predictions"][0]["prediction"]
        assert response.json() == {"classifications": [expected, "on_time", expected]}
        direct = app.state.period.classify(
            [flight, {**flight, "OP_CARRIER_FL_NUM": 555}], "on_time"
        )
        assert direct.fallback == 1
        assert (
            dict(zip(direct.class_order, direct.probabilities[0]))
            == first["predictions"][0]["probabilities"]
        )
        assert direct.probabilities[1] is None
        assert client.get("/health").json()["model"]["name"] == "laia-delay-severity"
    target_arrival_delay = 250
    (tmp_path / "cache/2023-07-31.npz").write_bytes(b"interrupted")
    (tmp_path / "raw/flights_2023_07.parquet").write_bytes(b"corrupt")
    with TestClient(app) as client:
        restored = client.post("/predict-period", json=one).json()
        assert calls.count((2023, 7)) == 2
        assert restored["coverage"][0]["cache"] == "built"
        assert restored["predictions"] == first["predictions"]
        assert (
            client.post("/predict-period", json=earlier).json()["predictions"]
            == earlier_predictions
        )
