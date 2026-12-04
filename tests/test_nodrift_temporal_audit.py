import numpy as np
import pandas as pd

from scripts.evaluate_nodrift_months import month_end
from src.features.operations import operation_interval
from src.features.selection_dataset import network_for_targets
from src.features.temporal_audit import _known_predecessors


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
