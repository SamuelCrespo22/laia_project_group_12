import numpy as np
import pandas as pd
import pytest

from src.features.history import _mean_windows, enrich_history
from src.features.operations import aircraft_history
from src.features.replay import Replay, encode_matrix, feature_closure
from src.features.selection_dataset import network_for_targets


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
