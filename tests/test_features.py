import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.evaluate_model_months import month_end
from src.data.preprocessor import TARGET_COLUMN
from src.features.flightsense import (
    ASSIGNMENT_KEYS,
    FoldDelayRates,
    rotation_features,
    schedule_features,
    timed_flights,
)
from src.features.generate import (
    RELATIONS,
    build_feature_dataset,
    generate_features,
    relational_features,
    write_feature_dataset,
)
from src.features.history import (
    SIGNALS,
    _mean_windows,
    enrich_history,
    scheduled_departure_wall_time,
)
from src.features.operations import aircraft_history, operation_interval
from src.features.replay import Replay, encode_matrix, feature_closure
from src.features.selection_dataset import (
    GLOBAL_HISTORY,
    global_arrival_history,
    history_pairs,
    network_for_targets,
)
from src.features.temporal_audit import _known_predecessors
from src.models import coreset
from src.models.coreset import FoldData
from src.models.evaluation import evaluate_precomputed
from src.models.experimental.rankings import train_rankings
from src.models.factory import fit_precomputed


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
    monkeypatch.setattr(coreset, "CGROUP_ROOT", tmp_path / "no-cgroup")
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
    model, _ = fit_precomputed(
        fold,
        columns,
        {"xgb": {"n_estimators": 3, "max_depth": 2}},
        {"seed": 42, "device": "cpu"},
        1,
    )
    metrics, _ = evaluate_precomputed(model, fold, columns, "cpu")
    assert fold.train_rows == 72
    assert metrics["support"] == 36
    assert metrics["macro_roc_auc_ovr"] == 1.0


def test_available_memory_is_capped_by_the_container_limit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    mib = 1024**2
    monkeypatch.setattr(
        coreset.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=2000 * mib),
    )
    monkeypatch.setattr(coreset, "CGROUP_ROOT", tmp_path)

    # No cgroup files, as on Windows or a host outside a container.
    assert coreset.available_memory() == 2000 * mib

    (tmp_path / "memory.max").write_text("max\n")
    assert coreset.available_memory() == 2000 * mib

    # 1536 MiB limit, 1200 MiB charged of which 100 MiB is reclaimable cache.
    (tmp_path / "memory.max").write_text(f"{1536 * mib}\n")
    (tmp_path / "memory.current").write_text(f"{1200 * mib}\n")
    (tmp_path / "memory.stat").write_text(
        f"anon {1100 * mib}\ninactive_file {100 * mib}\n"
    )
    assert coreset.available_memory() == 436 * mib

    (tmp_path / "memory.current").write_text(f"{1800 * mib}\n")
    assert coreset.available_memory() == 0


def test_explicit_catalog_covers_signals_without_cartesian_expansion():
    config_path = Path(__file__).resolve().parents[1] / "configs/feature_selection.yaml"
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))["features"]
    pairs = history_pairs(settings)
    assert {signal for _, signal in pairs} == set(SIGNALS)
    assert ("CO", "destination_entropy") in pairs
    assert ("AV", "aircraft_consecutive_delays") in pairs
    assert ("R_reverse", "arrival_delay") in pairs
    assert ("S", "aircraft_consecutive_delays") not in pairs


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


def test_hourly_history_reuses_signals_without_future_or_same_bucket_events():
    origins = {"ORIGIN": ["JFK", "JFK"], "DEST": ["LAX", "BOS"]}
    flights = pd.DataFrame(
        {
            **origins,
            "OP_UNIQUE_CARRIER": ["AA", "AA"],
            "cutoff": pd.to_datetime(["2023-01-01 03:30Z"] * 2),
            "delay_severity": ["on_time", "severe_delay"],
        },
        index=[4, 2],
    )
    observations = pd.DataFrame(
        {
            "ORIGIN": ["JFK"] * 4,
            "DEST": ["LAX", "BOS", "LAX", "LAX"],
            "OP_UNIQUE_CARRIER": ["AA"] * 4,
            "available": pd.to_datetime(
                [f"2023-01-01 {hour}Z" for hour in ["02:40", "02:50", "03:00", "04:00"]]
            ),
            "DEP_DELAY": [40, 20, 900, 900],
            "ARR_DELAY": [20, 10, 0, 0],
        }
    )
    settings = dict(
        cutoff_column="cutoff",
        available_column="available",
        coverage_start="2023-01-01 00:00Z",
        coverage_end="2023-01-01 05:00Z",
        entities=("O", "CO", "CR"),
        signals=("flight_count", "delay_recovery"),
        windows=("2h",),
        calculators={"mean": None},
    )
    result = enrich_history(flights, observations, **settings)
    pd.testing.assert_frame_equal(result[flights.columns], flights)
    pd.testing.assert_frame_equal(
        result, enrich_history(flights, observations.iloc[:2], **settings)
    )
    suffix = "__P0DT2H0M0S_P0DT1H0M0S__mean"
    assert result["O__flight_count" + suffix].tolist() == [1, 1]
    assert result["CO__delay_recovery" + suffix].tolist() == [15, 15]
    assert result["CR__delay_recovery" + suffix].tolist() == [20, 10]


def test_local_schedule_rolls_midnight_and_distinguishes_zero_from_no_coverage():
    flights = pd.DataFrame(
        {
            "ORIGIN": ["JFK"] * 3,
            "FL_DATE": ["2023-01-01", "2023-01-02", "2023-01-02"],
            "CRS_DEP_TIME": [2400, 100, 300],
        }
    )
    flights["scheduled"] = scheduled_departure_wall_time(flights)
    assert flights["scheduled"].iloc[0] == pd.Timestamp("2023-01-02")
    result = enrich_history(
        flights,
        flights.iloc[:0],
        cutoff_column="scheduled",
        available_column="scheduled",
        coverage_start="2023-01-02 00:00",
        coverage_end="2023-01-02 02:00",
        entities=("O",),
        windows=("1h",),
        local_schedule=True,
    )
    values = result.iloc[:, -1]
    assert values.isna().tolist() == [True, False, True]
    assert values.iloc[1] == 0


def test_distributions_and_reverse_route_reuse_completed_buckets():
    available = pd.to_datetime(["2023-01-01 00:10Z"] * 4)
    observations = pd.DataFrame(
        {
            "ORIGIN": ["JFK", "JFK", "JFK", "LAX"],
            "DEST": ["LAX", "LAX", "LAX", "JFK"],
            "OP_UNIQUE_CARRIER": ["AA", "AA", "UA", "UA"],
            "available": available,
        },
        index=[2, 2, 4, 7],
    )
    flights = observations.iloc[[0]].assign(cutoff=pd.Timestamp("2023-01-01 01:05Z"))
    result = enrich_history(
        flights,
        observations,
        cutoff_column="cutoff",
        available_column="available",
        coverage_start="2023-01-01 00:00Z",
        coverage_end="2023-01-01 01:00Z",
        entities=("R", "R_reverse", "C"),
        signals=("flight_count", "carrier_diversity", "carrier_entropy", "carrier_hhi"),
        windows=("1h",),
    )
    suffix = "__P0DT1H0M0S_P0DT1H0M0S__mean"
    assert result["R__carrier_diversity" + suffix].iloc[0] == 2
    assert result["R__carrier_entropy" + suffix].iloc[0] == pytest.approx(
        -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    )
    assert result["R__carrier_hhi" + suffix].iloc[0] == pytest.approx(5 / 9)
    assert not any(name.startswith("C__carrier_") for name in result)
    name = "route_reverse_traffic_ratio"
    result = relational_features(result, {name: RELATIONS[name]})
    assert result[name + suffix].iloc[0] == 3


def test_sequence_handles_midnight_and_masks_unavailable_previous_outcomes():
    utc = pd.to_datetime
    flights = pd.DataFrame(
        {
            "TAIL_NUM": ["N1", "N1"],
            "ORIGIN": ["JFK", "LAX"],
            "DEST": ["LAX", "SFO"],
            "dep": utc(["2023-01-01 19:00Z", "2023-01-02 01:00Z"]),
            "arr": utc(["2023-01-02 00:30Z", "2023-01-02 02:00Z"]),
            "available": utc(["2023-01-02 00:40Z", "2023-01-02 02:00Z"]),
            "DEP_DELAY": [12, 21],
            "ARR_DELAY": [16, 20],
            "DISTANCE": [2400, 300],
            "TAXI_IN": [10, 8],
            "TAXI_OUT": [20, 12],
        }
    )
    args = dict(
        actual_departure="dep",
        actual_arrival="arr",
        scheduled_departure="dep",
        scheduled_arrival="arr",
        arrival_available="available",
    )
    sequence = aircraft_history(flights, **args)
    assert sequence["actual_duration"].tolist() == [330, 60]
    assert sequence["actual_turnaround"].iloc[1] == 30
    assert sequence["previous_arrival_delay"].iloc[1] == 16
    assert sequence["aircraft_cumulative_distance"].iloc[1] == 2700
    assert sequence["aircraft_consecutive_delays"].iloc[1] == 2
    assert operation_interval(flights, entity="AV", event_column="dep").iloc[1] == 360
    flights.loc[0, "available"] = pd.Timestamp("2023-01-02 01:10Z")
    assert pd.isna(aircraft_history(flights, **args)["previous_arrival_delay"].iloc[1])


def test_dataset_export_preserves_flights_with_duplicate_indexes(tmp_path):
    flights = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-01-07", "2023-01-08"]),
            "CRS_DEP_TIME": [100, 200],
            "CRS_ARR_TIME": [300, 400],
            "CRS_ELAPSED_TIME": [120, 120],
            "DISTANCE": [100, 200],
            "delay_severity": ["on_time", "severe_delay"],
            "split": ["train", "validation"],
        },
        index=[4, 4],
    )
    result, manifest = build_feature_dataset(flights, [])
    pd.testing.assert_frame_equal(result[flights.columns], flights)
    assert result["weekend"].tolist() == [1, 1]
    assert manifest["features"]["day_of_year"]["availability"] == "scheduled inputs"
    output = tmp_path / "enriched.parquet"
    write_feature_dataset(result, manifest, output)
    pd.testing.assert_frame_equal(
        pd.read_parquet(output), result.reset_index(drop=True)
    )
    assert output.with_suffix(".manifest.json").exists()


def test_timed_generator_runs_the_catalogue_from_shared_event_streams():
    events = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-01-01"] * 2),
            "CRS_DEP_TIME": [5, 105],
            "CRS_ARR_TIME": [35, 135],
            "CRS_ELAPSED_TIME": [30, 30],
            "DISTANCE": [120, 120],
            "OP_UNIQUE_CARRIER": ["AA", "AA"],
            "OP_CARRIER_FL_NUM": [1, 2],
            "TAIL_NUM": ["N1", "N1"],
            "ORIGIN": ["JFK", "BOS"],
            "DEST": ["BOS", "JFK"],
            "ORIGIN_STATE_ABR": ["NY", "MA"],
            "DEST_STATE_ABR": ["MA", "NY"],
            "DEP_DELAY": [0, 0],
            "ARR_DELAY": [0, 0],
            "TAXI_IN": [4, 4],
            "TAXI_OUT": [4, 4],
            "TOTAL_ADD_GTIME": [0, 0],
            "CANCELLED": [0, 0],
            "DIVERTED": [0, 0],
            "scheduled_departure": pd.to_datetime(
                ["2023-01-01 00:05Z", "2023-01-01 01:05Z"]
            ),
            "scheduled_arrival": pd.to_datetime(
                ["2023-01-01 00:35Z", "2023-01-01 01:35Z"]
            ),
        }
    )
    for name in ("actual_departure", "departure_available"):
        events[name] = events["scheduled_departure"]
    for name in ("actual_arrival", "arrival_available", "outcome_available"):
        events[name] = events["scheduled_arrival"]
    flights = events.iloc[[0]].assign(
        prediction_at=pd.Timestamp("2023-01-01 02:10Z"), known_tail="N1"
    )
    settings = [
        {
            "coverage_start": "2023-01-01 00:00Z",
            "coverage_end": "2023-01-01 03:00Z",
            "windows": ["1h"],
        }
    ]
    result, manifest = generate_features(flights, events, settings, mode="timed")
    pd.testing.assert_frame_equal(result[flights.columns], flights)
    assert len(
        [
            value
            for value in manifest["features"].values()
            if value["family"] == "relation"
        ]
    ) == len(RELATIONS)
    assert manifest["not_generated"]["relations"] == []
    assert manifest["not_generated"]["history_signals"] == []
    assert any(name.startswith("AV__aircraft_cumulative_airtime__") for name in result)


def test_relation_dependencies_and_frozen_matrix_order():
    catalog = {
        "engineered": {
            "difference": {"family": "relation", "inputs": ["left", "right"]}
        }
    }
    assert feature_closure(["difference", "left", "origin"], catalog) == {
        "difference",
        "left",
        "right",
        "origin",
    }
    frame = pd.DataFrame({"origin": ["A", "B"], "difference": [2, np.inf]})
    matrix = encode_matrix(frame, ["difference", "origin"], {"origin": {"A": 0}})
    assert matrix.dtype == np.float32
    assert matrix.flags.c_contiguous
    np.testing.assert_array_equal(matrix, [[2, 0], [np.nan, np.nan]])


def test_new_global_limits_require_an_explicit_policy_and_change_eligible_events():
    replay = Replay.__new__(Replay)
    replay.ends = [pd.Timestamp("2023-06-30")]
    replay.future_block_end = None
    july = pd.Timestamp("2023-07-31")
    with pytest.raises(ValueError, match="global history boundary"):
        replay.block_end(july)
    replay.future_block_end = lambda day: day + pd.offsets.MonthEnd(0)
    assert replay.block_end(pd.Timestamp("2023-06-29")) == pd.Timestamp("2023-06-30")
    assert replay.block_end(july) == july
    replay.future_block_end = lambda day: day - pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="on or after"):
        replay.block_end(july)

    targets = pd.DataFrame(
        {"prediction_at": pd.to_datetime(["2023-08-01T04:00Z"], utc=True)}
    )
    events = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-07-31", "2023-08-01", "2023-07-31"]),
            "outcome_available": pd.to_datetime(
                ["2023-08-01T01:00Z", "2023-08-01T02:00Z", "2023-08-01T04:00Z"],
                utc=True,
            ),
            "ARR_DELAY": [10, 30, 60],
        }
    )
    column = "global_arr_delay_count_day_to_date"
    july_only = network_for_targets(targets, events, "2022-01-01", july)
    through_august = network_for_targets(
        targets, events, "2022-01-01", pd.Timestamp("2023-08-01")
    )
    assert july_only.loc[0, column] == 1
    assert through_august.loc[0, column] == 2


def test_original_aircraft_predecessor_can_depend_on_an_unavailable_record():
    """Document a replay divergence before changing the original semantics."""
    events = pd.DataFrame(
        {
            "TAIL_NUM": ["N1", "N1", "N1"],
            "ORIGIN": ["A", "B", "A"],
            "DEST": ["B", "C", "B"],
            "DISTANCE": [100, 100, 100],
            "ARR_DELAY": [15, 20, 40],
            "DEP_DELAY": [0, 0, 0],
            "TAXI_IN": [5, 5, 5],
            "TAXI_OUT": [5, 5, 5],
        }
    )
    for column, hours in {
        "dep": ["09:00", "11:00", "13:00"],
        "arr": ["10:00", "11:30", "14:00"],
        "scheduled_dep": ["09:00", "11:00", "13:00"],
        "scheduled_arr": ["10:00", "11:30", "14:00"],
        "available": ["10:00", "11:30", "14:00"],
    }.items():
        events[column] = pd.to_datetime(
            [f"2023-06-30T{hour}Z" for hour in hours], utc=True
        )
    options = dict(
        actual_departure="dep",
        actual_arrival="arr",
        scheduled_departure="scheduled_dep",
        scheduled_arrival="scheduled_arr",
        arrival_available="available",
    )
    before = aircraft_history(events, **options)
    events.loc[2, "dep"] = pd.Timestamp("2023-06-30T10:30Z")
    events.loc[2, "DEP_DELAY"] = -150
    after = aircraft_history(events, **options)
    assert events.loc[2, "available"] > pd.Timestamp("2023-06-30T12:00Z")
    assert before.loc[1, "previous_arrival_delay"] == 15
    assert pd.isna(after.loc[1, "previous_arrival_delay"])
    assert before.loc[1, "previous_departure_delay"] == 0
    assert pd.isna(after.loc[1, "previous_departure_delay"])
    query = pd.DataFrame(
        {
            "known_tail": ["N1"],
            "prediction_at": pd.to_datetime(["2023-06-30T12:00Z"], utc=True),
        }
    )
    history = dict(
        cutoff_column="prediction_at",
        available_column="available",
        coverage_start="2023-06-30T00:00Z",
        coverage_end="2023-07-01T00:00Z",
        entities=("AV",),
        signals=("previous_departure_delay",),
        windows=("6h",),
        prediction_aircraft_column="known_tail",
    )
    feature = "AV__previous_departure_delay__P0DT6H0M0S_P0DT1H0M0S__mean"
    assert enrich_history(query, before, **history).loc[0, feature] == 0
    assert pd.isna(enrich_history(query, after, **history).loc[0, feature])


def test_indexed_windows_preserve_missing_buckets_and_count_zero():
    time = pd.Timestamp("2023-06-30T12:00Z")
    step = pd.Timedelta(hours=1)
    queries = pd.DataFrame(
        {"ORIGIN": ["A", "B", "A"], "cutoff": [time, time, time + step]}
    )
    aggregates = pd.DataFrame(
        {
            "ORIGIN": ["A", "A", "A"],
            "bucket": [time - 3 * step, time - step, time],
            "arrival_delay": [9.0, 3.0, np.nan],
            "flight_count": [1.0, 1.0, 2.0],
        }
    )
    args = (
        queries,
        aggregates,
        ["ORIGIN"],
        ["arrival_delay", "flight_count"],
        3,
        step,
        time - 3 * step,
    )
    expected = _mean_windows(*args)
    pd.testing.assert_frame_equal(
        _mean_windows(*args, indexed=True), expected, check_exact=True
    )


def test_future_outcome_cannot_replace_visible_aircraft_predecessor():
    # Flight 2 moves to an earlier actual departure but its outcome is still in the future.
    departure = np.array([9, 11, 13])
    released = np.array([10, 12, 14])
    before = _known_predecessors(departure, released)
    departure[2] = 10
    after = _known_predecessors(departure, released)
    assert before[1] == after[1] == 0


def test_only_outcomes_strictly_before_departure_and_unambiguous_predecessors():
    depart = np.array([8, 8, 9, 10, 12])
    visible = np.array([9, 11, 10, 11, 13])
    assert _known_predecessors(depart, visible).tolist() == [-1, -1, -1, 0, 3]
    depart = np.array([8, 8, 12])
    assert _known_predecessors(depart, np.array([9, 11, 13])).tolist() == [-1, -1, -1]


def test_month_policy_independent_of_requested_interval_and_handles_year_and_utc():
    first, last = map(pd.Timestamp, ["2023-12-01", "2023-12-31"])
    assert month_end(first) == month_end(last) == last
    assert month_end(pd.Timestamp("2024-01-01")) == pd.Timestamp("2024-01-31")
    assert month_end(pd.Timestamp("2024-02-01")) == pd.Timestamp("2024-02-29")
    targets = pd.DataFrame(
        {"prediction_at": pd.to_datetime(["2024-01-01T04:00Z"], utc=True)}
    )
    source = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-12-31", "2024-01-01"]),
            "outcome_available": pd.to_datetime(
                ["2024-01-01T02:00Z", "2024-01-01T03:00Z"], utc=True
            ),
            "ARR_DELAY": [5, 15],
        }
    )
    name = "global_arr_delay_count_day_to_date"
    assert (
        network_for_targets(targets, source, first, month_end(last)).loc[0, name] == 1
    )
    assert (
        network_for_targets(
            targets, source, first, month_end(pd.Timestamp("2024-01-01"))
        ).loc[0, name]
        == 2
    )


def test_original_interval_can_also_be_masked_by_an_unavailable_neighbor():
    rows = pd.DataFrame(
        {
            "ORIGIN": ["A", "A", "A"],
            "event": pd.to_datetime(
                ["2023-02-01T09:00Z", "2023-02-01T11:00Z", "2023-02-01T13:00Z"]
            ),
            "known": pd.to_datetime(
                ["2023-02-01T10:00Z", "2023-02-01T11:30Z", "2023-02-01T14:00Z"]
            ),
        }
    )
    options = dict(entity="O", event_column="event", available_column="known")
    assert operation_interval(rows, **options).iloc[1] == 120
    rows.loc[2, "event"] = pd.Timestamp("2023-02-01T10:30Z")
    assert pd.isna(operation_interval(rows, **options).iloc[1])
