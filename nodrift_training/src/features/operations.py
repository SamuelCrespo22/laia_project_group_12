"""Individual scheduled features and event-time features for historical flights."""

import pandas as pd

from src.features.history import SEQUENCE_SIGNALS, _keys, _time


def individual_features(flights):
    """Derive scheduled features without reading actual outcomes."""
    from src.models.transformers import OperationalFeatures

    frame = flights.copy()
    dates = pd.to_datetime(frame["FL_DATE"])
    for column, values in (
        ("MONTH", dates.dt.month),
        ("DAY_OF_WEEK", dates.dt.dayofweek + 1),
    ):
        if column not in frame:
            frame[column] = values
    result = OperationalFeatures(cyclic=True, interactions=True).transform(frame)
    result["day_of_year"] = dates.dt.dayofyear
    result["weekend"] = dates.dt.dayofweek.ge(5).where(dates.notna()).astype("Int8")
    for name, origin, destination, same in (
        ("cross_state", "ORIGIN_STATE_ABR", "DEST_STATE_ABR", False),
        ("same_market", "ORIGIN_CITY_MARKET_ID", "DEST_CITY_MARKET_ID", True),
    ):
        if origin in frame and destination in frame:
            left, right = frame[origin], frame[destination]
            value = left.eq(right) if same else left.ne(right)
            result[name] = value.where(left.notna() & right.notna()).astype("Int8")
    return result


def actual_duration(departure, arrival):
    """Gate-to-gate minutes from timezone-aware event timestamps."""
    minutes = (_time(arrival, False) - _time(departure, False)).dt.total_seconds() / 60
    return minutes.where(minutes.gt(0))


def airport_events(observations, *, departures, arrivals):
    """Represent each airport operation once, keeping departure and arrival roles."""
    streams = []
    for role, airport, stamp in (
        ("departure", "ORIGIN", departures),
        ("arrival", "DEST", arrivals),
    ):
        events = observations.assign(
            airport=observations[airport],
            operation=role,
            operation_time=_time(observations[stamp], False),
        )
        streams.append(events.dropna(subset=["airport", "operation_time"]))
    return pd.concat(streams, ignore_index=True)


def aircraft_history(
    observations,
    *,
    actual_departure,
    actual_arrival,
    scheduled_departure,
    scheduled_arrival,
    arrival_available,
):
    """Describe completed aircraft operations for subsequent historical aggregation.

    Columns are UTC-aware event times; arrival_available covers delay, distance
    and taxi values. Cumulative features reset by UTC day of availability.
    Sequence and turnaround use adjacent recorded departures with airport
    continuity and a previous outcome known before the current departure.
    """
    frame = observations.reset_index(drop=True).copy()
    dep = _time(frame[actual_departure], False)
    arr = _time(frame[actual_arrival], False)
    known = _time(frame[arrival_available], False)
    frame["actual_duration"] = actual_duration(dep, arr)
    valid = frame["TAIL_NUM"].notna() & frame["actual_duration"].notna() & known.ge(arr)
    ordered = (
        frame.loc[valid]
        .assign(
            _dep=dep,
            _arr=arr,
            _known=known,
            _scheduled_dep=_time(frame[scheduled_departure], False),
            _scheduled_arr=_time(frame[scheduled_arrival], False),
        )
        .sort_values(["TAIL_NUM", "_dep"], kind="stable")
    )
    by_aircraft = ordered.groupby("TAIL_NUM", observed=True)
    previous = by_aircraft[
        ["_arr", "_known", "_scheduled_arr", "DEST", "DEP_DELAY", "ARR_DELAY"]
    ].shift()
    linked = (
        ordered["ORIGIN"].eq(previous["DEST"])
        & previous["_arr"].lt(ordered["_dep"])
        & previous["_known"].lt(ordered["_dep"])
        & ~ordered.duplicated(["TAIL_NUM", "_dep"], keep=False)
    )
    for kind in ("departure", "arrival"):
        ordered[f"previous_{kind}_delay"] = previous[f"{kind[:3].upper()}_DELAY"].where(
            linked
        )
    for name, end, start in (
        ("scheduled_turnaround", ordered["_scheduled_dep"], previous["_scheduled_arr"]),
        ("actual_turnaround", ordered["_dep"], previous["_arr"]),
        ("available_turnaround", ordered["_scheduled_dep"], previous["_arr"]),
    ):
        ordered[name] = ((end - start).dt.total_seconds() / 60).where(linked)
    ordered["turnaround_deviation"] = (
        ordered["actual_turnaround"] - ordered["scheduled_turnaround"]
    )
    ordered = ordered.sort_values(["TAIL_NUM", "_known"], kind="stable")
    day = ordered["_known"].dt.normalize()
    keys = [ordered["TAIL_NUM"], day]
    ordered["aircraft_flight_sequence"] = ordered.groupby(keys).cumcount() + 1
    ordered["aircraft_cumulative_distance"] = ordered["DISTANCE"].groupby(keys).cumsum()
    airtime = ordered["actual_duration"] - ordered["TAXI_IN"] - ordered["TAXI_OUT"]
    ordered["aircraft_cumulative_airtime"] = (
        airtime.where(airtime.ge(0)).groupby(keys).cumsum()
    )
    delayed = ordered["ARR_DELAY"].ge(15).fillna(False)
    streak = (~delayed).groupby(keys).cumsum()
    ordered["aircraft_consecutive_delays"] = delayed.groupby([*keys, streak]).cumsum()
    fields = [name for name in SEQUENCE_SIGNALS if name in ordered]
    frame[fields] = ordered[fields].reindex(frame.index)
    frame.index = observations.index
    return frame


def operation_interval(
    observations,
    *,
    entity,
    event_column,
    airport_column="ORIGIN",
    available_column=None,
):
    """Minutes since a distinct preceding event for a departure/arrival stream."""
    frame = observations.reset_index(drop=True)
    keys = _keys(frame, entity, airport_column).assign(
        event=_time(frame[event_column], False)
    )
    available = (
        _time(frame[available_column], False) if available_column else keys["event"]
    )
    columns = [name for name in keys if name != "event"]
    events = keys.assign(known=available.where(available.ge(keys["event"])))
    events = events.dropna().sort_values(["event", "known"])
    events = events.drop_duplicates([*columns, "event"])
    grouped = events.groupby(columns, observed=True)
    events["interval"] = grouped["event"].diff().dt.total_seconds() / 60
    events["previous_known"] = grouped["known"].shift()
    result = keys.merge(
        events, on=[*columns, "event"], how="left", validate="many_to_one"
    )
    valid = available.ge(result["previous_known"]) & available.ge(keys["event"])
    return result["interval"].where(valid).set_axis(observations.index)
