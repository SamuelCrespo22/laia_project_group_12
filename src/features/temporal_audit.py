"""Experimental visibility rules, deliberately separate from the reference replay."""

import numpy as np
import pandas as pd

from src.features.history import _keys, _time
from src.features.operations import aircraft_history

PREDECESSOR_SIGNALS = frozenset(
    {
        "previous_departure_delay",
        "previous_arrival_delay",
        "scheduled_turnaround",
        "actual_turnaround",
        "available_turnaround",
        "turnaround_deviation",
    }
)
INTERVAL_SIGNALS = frozenset(
    {"interdeparture_time", "interarrival_time", "time_since_last_operation"}
)
FEATURE_SEMANTICS = "nodrift-visible-v1"


def month_end(day):
    """Last service date of the target month."""
    return day + pd.offsets.MonthEnd(0)


def _known_predecessors(departures, available):
    """Local positions of the latest departures whose outcomes were already released."""
    release_order = np.argsort(available, kind="stable")
    released_departures = departures[release_order]
    latest = np.maximum.accumulate(released_departures)
    starts = np.r_[True, latest[1:] != latest[:-1]]
    indices = np.arange(len(latest))
    best = np.maximum.accumulate(np.where(starts, indices, 0))
    ties = np.cumsum(released_departures == latest)
    ambiguous = (ties - ties[best]) > 0
    before = np.searchsorted(available[release_order], departures, side="left") - 1
    safe = np.maximum(before, 0)
    return np.where((before >= 0) & ~ambiguous[safe], release_order[best[safe]], -1)


def visible_aircraft_history(
    observations,
    *,
    actual_departure,
    actual_arrival,
    scheduled_departure,
    scheduled_arrival,
    arrival_available,
):
    """Recompute only six lag signals using the information visible at each historical departure."""
    frame = aircraft_history(
        observations,
        actual_departure=actual_departure,
        actual_arrival=actual_arrival,
        scheduled_departure=scheduled_departure,
        scheduled_arrival=scheduled_arrival,
        arrival_available=arrival_available,
    )
    departures = pd.DatetimeIndex(frame[actual_departure]).as_unit("ns").asi8
    available = pd.DatetimeIndex(frame[arrival_available]).as_unit("ns").asi8
    arrivals = pd.DatetimeIndex(frame[actual_arrival]).as_unit("ns").asi8
    eligible = (
        frame.TAIL_NUM.notna()
        & frame.actual_duration.notna()
        & frame[arrival_available].notna()
        & frame[arrival_available].ge(frame[actual_arrival])
    )
    positions = np.flatnonzero(eligible.to_numpy())
    predecessor = np.full(len(frame), -1, dtype=np.int64)
    for group in (
        frame.iloc[positions].groupby("TAIL_NUM", observed=True).indices.values()
    ):
        rows = positions[group]
        previous = _known_predecessors(departures[rows], available[rows])
        known = previous >= 0
        predecessor[rows[known]] = rows[previous[known]]

    safe = np.maximum(predecessor, 0)
    continuity = frame.ORIGIN.reset_index(drop=True).eq(
        frame.DEST.iloc[safe].reset_index(drop=True)
    )
    linked = (
        (predecessor >= 0)
        & (arrivals[safe] < departures)
        & continuity.fillna(False).to_numpy(dtype=bool)
    )
    previous = frame.iloc[safe].reset_index(drop=True)
    current = frame.reset_index(drop=True)
    frame["previous_departure_delay"] = previous.DEP_DELAY.where(linked).array
    frame["previous_arrival_delay"] = previous.ARR_DELAY.where(linked).array
    for name, end, begin in (
        ("scheduled_turnaround", scheduled_departure, scheduled_arrival),
        ("actual_turnaround", actual_departure, actual_arrival),
        ("available_turnaround", scheduled_departure, actual_arrival),
    ):
        frame[name] = (
            ((current[end] - previous[begin]).dt.total_seconds() / 60)
            .where(linked)
            .array
        )
    frame["turnaround_deviation"] = (
        frame["actual_turnaround"] - frame["scheduled_turnaround"]
    )
    return frame


def visible_operation_interval(
    observations,
    *,
    entity,
    event_column,
    airport_column="ORIGIN",
    available_column=None,
):
    """Select the previous distinct event visible at the current event's release."""
    rows = observations.reset_index(drop=True)
    keys = _keys(rows, entity, airport_column)
    group = list(keys.columns)
    event = _time(rows[event_column], False)
    known = _time(rows[available_column], False) if available_column else event
    valid = known.ge(event) & keys.notna().all(axis=1)
    stream = keys.assign(event=event, known=known, position=np.arange(len(rows))).loc[
        valid
    ]
    stream = stream.sort_values([*group, "event", "known"], kind="stable").reset_index(
        drop=True
    )
    earliest = stream.drop_duplicates([*group, "event"])
    group_key = group[0] if len(group) == 1 else group
    starts = earliest.groupby(group_key, observed=True).indices
    result = np.full(len(rows), np.nan)
    for key, records in stream.groupby(group_key, observed=True):
        events = earliest.iloc[starts[key]]
        times = pd.DatetimeIndex(events.event).as_unit("ns").asi8
        releases = pd.DatetimeIndex(events.known).as_unit("ns").asi8
        queries = pd.DatetimeIndex(records.event).as_unit("ns").asi8
        cutoff = pd.DatetimeIndex(records.known).as_unit("ns").asi8
        previous = np.searchsorted(times, queries, side="left") - 1
        pending = (previous >= 0) & (releases[np.maximum(previous, 0)] > cutoff)
        while pending.any():
            previous[pending] -= 1
            pending = (previous >= 0) & (releases[np.maximum(previous, 0)] > cutoff)
        found = previous >= 0
        result[records.position.to_numpy()[found]] = (
            queries[found] - times[previous[found]]
        ) / 60e9
    return pd.Series(result, index=observations.index)
