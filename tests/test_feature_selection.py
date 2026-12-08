from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.data.preprocessor import TARGET_COLUMN
from src.features.flightsense import (
    ASSIGNMENT_KEYS,
    FoldDelayRates,
    rotation_features,
    schedule_features,
    timed_flights,
)
from src.features.global_history import GLOBAL_HISTORY, global_arrival_history
from src.features.history import SIGNALS
from src.features.selection_dataset import history_pairs, stage_train
from src.models import coreset
from src.models.coreset import FoldData
from src.models.experimental import selection as feature_selection
from src.models.experimental.rankings import train_rankings
from src.models.experimental.selection import fit_and_evaluate


def test_tail_assignment_and_delays_require_point_in_time_evidence():
    raw = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-01-01"] * 3),
            "ORIGIN": ["JFK", "BOS", "JFK"],
            "DEST": ["BOS", "JFK", "BOS"],
            "OP_UNIQUE_CARRIER": ["AA"] * 3,
            "OP_CARRIER_FL_NUM": [1, 2, 3],
            "CRS_DEP_TIME": [800, 1000, 1200],
            "CRS_ARR_TIME": [900, 1100, 1300],
            "CRS_ELAPSED_TIME": [60] * 3,
            "TAIL_NUM": ["N1"] * 3,
            "CANCELLED": 0,
            "DIVERTED": 0,
            "ARR_DELAY": [80, 12, 0],
            "DEP_DELAY": [1, 0, 0],
        }
    )
    assignments = raw[ASSIGNMENT_KEYS].assign(
        known_tail="N1",
        tail_known_at=pd.to_datetime(["2023-01-01T12:00Z"] * 2 + ["2023-01-01T17:01Z"]),
    )
    zones = dict.fromkeys(["JFK", "BOS"], "America/New_York")
    features = rotation_features(timed_flights(raw, zones, assignments=assignments))
    assert features.loc[0, "is_first_flight"] == 1
    assert features.loc[1, "turnaround"] == 60
    assert np.isnan(features.loc[1, "prev_arr_delay"])
    assert features.loc[1, "tail_daily_delay"] == 0
    assert features.loc[2].isna().all()
    available = raw.assign(ARR_DELAY=[20, 12, 0])
    features = rotation_features(
        timed_flights(available, zones, assignments=assignments)
    )
    assert features.loc[1, "prev_arr_delay"] == 20
    assert features.loc[1, "prev_was_delayed"] == 1
    assert features.loc[1, "tail_daily_delay"] == 20
    assert rotation_features(timed_flights(raw, zones)).isna().all().all()
    replay = rotation_features(timed_flights(raw, zones, bts_tail_at_cutoff=True))
    assert np.isnan(replay.loc[1, "prev_arr_delay"])
    assert replay.loc[1, "tail_daily_delay"] == 0
    replay = rotation_features(timed_flights(available, zones, bts_tail_at_cutoff=True))
    assert replay.loc[1, "prev_arr_delay"] == 20
    assert replay.loc[1, "tail_daily_delay"] == 20


def test_historical_rates_exclude_same_day_and_freeze():
    def rows(days):
        return pd.DataFrame(
            {
                "ORIGIN": "JFK",
                "DEST": "BOS",
                "OP_UNIQUE_CARRIER": "AA",
                "prediction_at": pd.to_datetime(days, utc=True),
            }
        )

    train = rows(["2023-01-01", "2023-01-02", "2023-01-03"])
    train["outcome_available"] = train.prediction_at + pd.Timedelta(hours=2)
    train["delayed"] = [True, False, False]
    rates = FoldDelayRates()
    rates.update(train)
    rates.finish()
    values = dict(rates.transform(train))["route_delay_rate"]
    assert np.isnan(values[0])
    assert list(values[1:]) == [1, 0.5]
    evaluation = rows(["2023-01-04", "2023-01-05"])
    frozen = rates.transform(evaluation, pd.Timestamp("2023-01-03", tz="UTC"))
    assert dict(frozen)["airline_delay_rate"].tolist() == [0.5, 0.5]


def test_flightsense_uses_clock_windows_from_the_paper():
    schedules = pd.DataFrame(
        {
            "FL_DATE": pd.Timestamp("2023-05-01"),
            "CRS_DEP_TIME": [559, 600, 659, 700, 959, 1000, 1559, 1600, 1959, 2000],
        }
    )
    features = schedule_features(schedules)
    assert features.is_peak_hour.tolist() == [0, 1, 1, 1, 1, 0, 0, 1, 1, 0]
    assert features.is_early_morning.tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_parquet_fold_trains_on_all_rows_and_evaluates_validation(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        coreset.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024**3),
    )
    days = ["2023-01-01", "2023-01-02", "2023-01-03"]
    paths = []
    for day in days:
        labels = np.repeat(np.arange(3, dtype=np.int8), 12)
        frame = pd.DataFrame(
            {
                "ORIGIN": "JFK",
                "DEST": "BOS",
                "OP_UNIQUE_CARRIER": "AA",
                "prediction_at": pd.Timestamp(day, tz="UTC"),
                "outcome_available": pd.Timestamp(day, tz="UTC")
                + pd.Timedelta(hours=2),
                TARGET_COLUMN: labels,
                "DISTANCE": labels.astype(float) * 200,
                "CRS_DEP_TIME": 800.0,
            }
        )
        paths.append(tmp_path / f"{day}.parquet")
        frame.to_parquet(paths[-1], index=False)
    columns = ["DISTANCE", "CRS_DEP_TIME", "OP_UNIQUE_CARRIER", "route_delay_rate"]
    fold = FoldData(paths[:2], paths[2:], columns[:-1], tmp_path, batch_size=16)
    rankings = train_rankings(
        fold.stream(columns, training=True),
        columns,
        fold.categorical,
        3,
        {"references_per_class": 4, "candidates_per_class": 10, "neighbors": 3},
        42,
    )
    assert rankings["fisher"][0]["feature"] == "DISTANCE"
    assert rankings["relieff"][0]["feature"] == "DISTANCE"
    before = list(fold.stream(columns, training=True))
    resident = fold.load_into_ram(columns, training_only=True)
    assert resident["train_rows"] == 72
    assert resident["validation_rows_in_ram"] == 0
    stream_parquet = fold._stream_parquet

    def validation_only(names, training):
        assert not training
        return stream_parquet(names, training)

    monkeypatch.setattr(fold, "_stream_parquet", validation_only)
    after = list(fold.stream(columns, training=True))
    for part in (0, 1):
        np.testing.assert_array_equal(
            np.concatenate([batch[part] for batch in before]),
            np.concatenate([batch[part] for batch in after]),
        )
    result = fit_and_evaluate(
        fold, columns, {"num_boost_round": 3, "max_depth": 2}, "cpu", 42, 1
    )
    assert result["train_rows"] == 72
    assert result["metrics"]["support"] == 36
    assert result["metrics"]["macro_roc_auc_ovr"] == 1.0
    assert result["metrics"]["macro_average_precision"] == 1.0


def test_stage_uses_only_months_in_existing_train_period(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = pd.DataFrame({"FL_DATE": pd.to_datetime(["2023-01-01", "2023-01-31"])})
    rows.to_parquet(raw / "flights_2023_01.parquet", index=False)
    (raw / "flights_2023_02.parquet").write_text("holdout must not open")
    train = stage_train(
        raw,
        {"start": "2023-01-01", "end": "2023-02-01"},
        tmp_path / "processed/train.parquet",
    )
    assert pq.ParquetFile(train).metadata.num_rows == 2


def test_explicit_catalog_covers_signals_without_cartesian_expansion():
    config_path = Path(__file__).resolve().parents[1] / "configs/feature_selection.yaml"
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))["features"]
    pairs = history_pairs(settings)
    assert {signal for _, signal in pairs} == set(SIGNALS)
    assert ("CO", "destination_entropy") in pairs
    assert ("AV", "aircraft_consecutive_delays") in pairs
    assert ("R_reverse", "arrival_delay") in pairs
    assert ("S", "aircraft_consecutive_delays") not in pairs


def test_pilot_runs_only_two_baselines_and_resumes(tmp_path, monkeypatch):
    calls = []
    catalog = {"original": ["DISTANCE"], "engineered": {}}

    def fit(fold, columns, settings, device, seed, threads):
        calls.append(columns)
        assert settings["num_boost_round"] == 300
        return {"metrics": {"macro_f1": 0.5}}

    monkeypatch.setattr(feature_selection, "fit_and_evaluate", fit)
    settings = {"xgboost": {"num_boost_round": 300}}
    args = (None, catalog, tmp_path, settings, "cpu", 42, 1)
    result = feature_selection.compare_fold(*args, pilot=True)
    assert list(result) == ["original", "original_flightsense_v2"]
    assert len(calls[1]) - len(calls[0]) == 11
    assert feature_selection.compare_fold(*args, pilot=True) == result
    assert len(calls) == 2


def test_global_windows_include_only_arrivals_available_before_prediction():
    arrivals = pd.DataFrame(
        {
            "outcome_available": pd.to_datetime(
                [
                    "2022-01-01 23:55",
                    "2022-01-02 04:30",
                    "2022-01-02 08:00",
                    "2022-01-02 09:05",
                    "2022-01-02 09:15",
                    "2022-01-02 10:30",
                    "2022-01-02 10:31",
                ],
                utc=True,
            ),
            "ARR_DELAY": [25, 10, 20, 0, 30, 900, 700],
        }
    )
    cutoffs = pd.Series(
        pd.to_datetime(["2022-01-02 10:30", "2022-01-02 10:30", None], utc=True)
    )
    start = pd.Timestamp("2022-01-01", tz="UTC")
    actual = global_arrival_history(cutoffs, arrivals, start)
    assert tuple(actual.columns) == GLOBAL_HISTORY
    assert actual.loc[0, "global_arr_delay_mean_previous_hour"] == 15
    assert actual.loc[0, "global_arr_delay_median_last_6h"] == 15
    assert actual.loc[0, "global_arr_delay_delayed_rate_last_6h"] == 0.5
    assert actual.loc[0, "global_arr_delay_std_last_6h"] == np.float32(
        np.std([10, 20, 0, 30], ddof=1)
    )
    assert actual.loc[0, "global_arr_delay_mean_previous_day"] == 25
    assert actual.loc[0, "global_arr_delay_count_day_to_date"] == 4
    assert actual.iloc[0].equals(actual.iloc[1])
    assert actual.iloc[2].isna().all()
    pd.testing.assert_frame_equal(
        actual, global_arrival_history(cutoffs, arrivals.iloc[:-2], start)
    )


def test_global_pilot_uses_original_plus_all_article_and_network_features(
    tmp_path, monkeypatch
):
    from src.features.flightsense import V2

    def fit(fold, columns, settings, device, seed, threads):
        assert columns == ["DISTANCE", *V2, *GLOBAL_HISTORY]
        return {"features": columns, "metrics": {"macro_f1": 0.5}}

    monkeypatch.setattr(feature_selection, "fit_and_evaluate", fit)
    catalog = {
        "original": ["DISTANCE"],
        "engineered": {},
        "global_history": list(GLOBAL_HISTORY),
    }
    result = feature_selection.compare_fold(
        None, catalog, tmp_path, {"xgboost": {}}, "cpu", 42, 1, pilot=True
    )
    assert list(result) == ["original_flightsense_v2_global"]


def test_adaptive_steps_stop_and_reuse_identical_subsets(tmp_path, monkeypatch):
    from types import SimpleNamespace

    candidates = [f"candidate_{i}" for i in range(501)]
    catalog = {"original": ["DISTANCE"], "engineered": dict.fromkeys(candidates)}
    ranking = [{"feature": name, "score": 0} for name in candidates]
    feature_selection.artifacts.write_json(
        tmp_path / "fisher_screen.json",
        {"fisher": ranking},
    )
    feature_selection.artifacts.write_json(
        tmp_path / "rankings.json",
        {method: ranking[:500] for method in ("fisher", "relieff", "total_gain")},
    )
    sizes = []

    def fit(fold, columns, settings, device, seed, threads):
        sizes.append(len(columns))
        return {
            "features": columns,
            "metrics": {"macro_f1": 0.7 if len(columns) == 50 else 0.6},
        }

    monkeypatch.setattr(feature_selection, "fit_and_evaluate", fit)

    def load(names, *, training_only):
        assert training_only and names == candidates[:500]
        return {"matrix_bytes": 0}

    fold = SimpleNamespace(load_into_ram=load)
    args = (fold, catalog, tmp_path, {"xgboost": {}}, "cpu", 42, 1)
    result = feature_selection.compare_fold(*args, pilot=True, adaptive=True)
    assert sizes == [500, 50, 100, 150]
    assert "fisher_top_200" not in result
    assert result["relieff_top_50"]["reused_from"] == "fisher_top_50"
    assert feature_selection.compare_fold(*args, pilot=True, adaptive=True) == result
    assert len(sizes) == 4


def test_prepared_bundle_runs_without_raw_data(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[1] / "configs"
    train, airports = tmp_path / "train.parquet", tmp_path / "airports.dat"
    train.write_bytes(b"train")
    airports.write_bytes(b"airports")
    days = pd.date_range("2022-01-01", periods=2)
    monkeypatch.setattr(feature_selection, "eligible_training_days", lambda *a: days)
    monkeypatch.setattr(
        feature_selection,
        "temporal_blocks",
        lambda *a, **kw: [((days[0], days[0]), (days[1], days[1]))],
    )

    def prepare(
        train_path, selected, period, preprocessing, settings, output, *args, **kwargs
    ):
        output.mkdir()
        paths = {day: output / f"{day.date()}.parquet" for day in selected}
        for path in paths.values():
            path.write_bytes(b"encoded")
        catalog = {"original": ["DISTANCE"]}
        feature_selection.artifacts.write_json(output / "catalog.json", catalog)
        return paths, catalog

    monkeypatch.setattr(feature_selection, "prepare_days", prepare)
    common = (config / "config.yaml", config / "feature_selection.yaml")
    bundle = tmp_path / "bundle"
    assert feature_selection.run(
        *common, bundle, airports, "cpu", train, adaptive=True, prepare_only=True
    )["complete"]
    train.unlink()
    airports.unlink()

    def no_preparation(*args, **kwargs):
        raise AssertionError(
            "Prepared mode must not read or regenerate the raw features"
        )

    monkeypatch.setattr(feature_selection, "prepare_days", no_preparation)
    monkeypatch.setattr(feature_selection, "eligible_training_days", no_preparation)
    from types import SimpleNamespace

    monkeypatch.setattr(
        feature_selection, "FoldData", lambda *a: SimpleNamespace(weights=np.ones(3))
    )
    metrics = {"features": ["DISTANCE"], "metrics": {"macro_f1": 0.5}}
    monkeypatch.setattr(
        feature_selection,
        "compare_fold",
        lambda *a, **kw: {
            f"{method}_top_1": metrics for method in ("fisher", "relieff", "total_gain")
        },
    )
    result = feature_selection.run(
        *common, tmp_path / "results", None, "cpu", None, adaptive=True, prepared=bundle
    )
    assert result["selected_features"] == ["DISTANCE"]
