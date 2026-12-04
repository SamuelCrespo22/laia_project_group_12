import math

import pandas as pd
import pytest

from src.features.dataset import build_feature_dataset, write_feature_dataset
from src.features.generate import generate_features
from src.features.history import enrich_history, scheduled_departure_wall_time
from src.features.operations import aircraft_history, operation_interval
from src.features.relations import RELATIONS, relational_features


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
