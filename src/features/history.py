"""Opt-in historical feature extraction. See enrich_history for the time contract."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES = {
    "carrier": (("OP_UNIQUE_CARRIER",), "C AV S CO CD CR"),
    "aircraft": (("TAIL_NUM",), "AV"),
    "route": (("ORIGIN", "DEST"), "R RN CR"),
    "airport": (("ORIGIN", "DEST"), "R RN CR"),
    "origin": (("ORIGIN",), "O R RN CO CR"),
    "destination": (("DEST",), "D R RN CD CR"),
    "service": (("OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM"), "S"),
    "state": (("ORIGIN_STATE_ABR", "DEST_STATE_ABR"), "R RN CR"),
}

METRICS = {
    f"{category}_{metric}": (category, metric)
    for category in CATEGORIES
    for metric in ("diversity", "entropy", "hhi")
    if metric == "diversity" or category not in {"airport", "state"}
}


def excluded_entities(category, metric):
    excluded = set(CATEGORIES[category][1].split())
    if (category, metric) in {("destination", "entropy"), ("route", "hhi")}:
        excluded.add("CR")
    return frozenset(excluded)


def category_codes(frame, category):
    """Encode a categorical key once, keeping unknown values out of distributions."""
    columns = CATEGORIES[category][0]
    if category in {"airport", "state"}:
        return frame[list(columns)]
    valid = frame[list(columns)].notna().all(axis=1)
    key = pd.MultiIndex.from_frame(frame[list(columns)])
    return pd.Series(pd.factorize(key)[0], index=frame.index).where(valid).to_frame()


def distribution(source, groups, codes, metrics):
    """Calculate diversity, Shannon entropy (nats), and HHI from one histogram."""
    codes = codes.set_axis(range(len(codes))).set_axis(range(codes.shape[1]), axis=1)
    rows = source.join(codes)
    counts = (
        rows.melt(id_vars=groups, value_name="category")
        .groupby([*groups, "category"], observed=True)
        .size()
    )
    levels = list(range(len(groups)))
    totals = counts.groupby(level=levels).transform("sum")
    proportions = counts / totals
    values = {
        "diversity": pd.Series(1, index=counts.index),
        "entropy": -proportions * np.log(proportions),
        "hhi": proportions**2,
    }
    return pd.DataFrame(
        {
            name: values[metric].groupby(level=levels).sum()
            for name, metric in metrics.items()
        }
    ).reset_index()


ENTITIES = {
    "O": ("ORIGIN",),
    "D": ("DEST",),
    "A": ("airport",),
    "C": ("OP_UNIQUE_CARRIER",),
    "AV": ("TAIL_NUM",),
    "R": ("ORIGIN", "DEST"),
    "R_reverse": ("ORIGIN", "DEST"),
    "RN": ("route_start", "route_end"),
    "S": ("OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM"),
    "CO": ("OP_UNIQUE_CARRIER", "ORIGIN"),
    "CD": ("OP_UNIQUE_CARRIER", "DEST"),
    "CR": ("OP_UNIQUE_CARRIER", "ORIGIN", "DEST"),
    "AVR": ("TAIL_NUM", "ORIGIN", "DEST"),
    "AVO": ("TAIL_NUM", "ORIGIN"),
    "G": ("global",),
}


@dataclass(frozen=True)
class Signal:
    columns: tuple[str, ...] = ()
    excluded: frozenset[str] = frozenset()
    count: bool = False


SEQUENCE_SIGNALS = (
    "previous_departure_delay",
    "previous_arrival_delay",
    "scheduled_turnaround",
    "actual_turnaround",
    "turnaround_deviation",
    "available_turnaround",
    "aircraft_flight_sequence",
    "aircraft_cumulative_distance",
    "aircraft_cumulative_airtime",
    "aircraft_consecutive_delays",
    "interdeparture_time",
    "interarrival_time",
    "time_since_last_operation",
)


SIGNALS = {
    "flight_count": Signal(count=True),
    "departure_count": Signal(excluded=frozenset({"D", "CD"}), count=True),
    "arrival_count": Signal(excluded=frozenset({"O", "CO"}), count=True),
    "departure_delay": Signal(("DEP_DELAY",)),
    "arrival_delay": Signal(("ARR_DELAY",)),
    "departure_delay_severity": Signal(("DEP_DELAY",)),
    "arrival_delay_severity": Signal(("ARR_DELAY",)),
    "departure_delayed": Signal(("DEP_DELAY",)),
    "arrival_delayed": Signal(("ARR_DELAY",)),
    "delay_recovery": Signal(("DEP_DELAY", "ARR_DELAY")),
    "delay_recovery_ratio": Signal(("DEP_DELAY", "ARR_DELAY")),
    "scheduled_duration": Signal(("CRS_ELAPSED_TIME",)),
    "actual_duration": Signal(("actual_duration",)),
    "duration_deviation": Signal(("actual_duration", "CRS_ELAPSED_TIME")),
    "distance": Signal(("DISTANCE",), frozenset({"R", "RN", "CR"})),
    "scheduled_speed": Signal(("DISTANCE", "CRS_ELAPSED_TIME")),
    "actual_speed": Signal(("DISTANCE", "actual_duration")),
    "taxi_in": Signal(("TAXI_IN",)),
    "taxi_out": Signal(("TAXI_OUT",)),
    "total_taxi": Signal(("TAXI_IN", "TAXI_OUT")),
    "estimated_airtime": Signal(("actual_duration", "TAXI_IN", "TAXI_OUT")),
    "additional_ground_time": Signal(("TOTAL_ADD_GTIME",)),
    "cancelled": Signal(("CANCELLED",), frozenset({"AV"})),
    "diverted": Signal(("DIVERTED",)),
    **{name: Signal((name,)) for name in SEQUENCE_SIGNALS},
    **{
        name: Signal(excluded=excluded_entities(category, metric))
        for name, (category, metric) in METRICS.items()
    },
}

LOCAL_SCHEDULE_SIGNALS = frozenset(
    {
        "flight_count",
        "departure_count",
        "scheduled_duration",
        "distance",
        "scheduled_speed",
    }
    | {name for name, (category, _) in METRICS.items() if category != "aircraft"}
)


def scheduled_departure_wall_time(flights):
    """Return the BTS origin-local departure clock, including HHMM 2400."""
    hhmm = pd.to_numeric(flights["CRS_DEP_TIME"], errors="coerce")
    valid = hhmm.between(0, 2359) & hhmm.mod(100).lt(60) & hhmm.mod(1).eq(0)
    minutes = (hhmm // 100 * 60 + hhmm % 100).where(valid | hhmm.eq(2400))
    return pd.to_datetime(flights["FL_DATE"]).dt.normalize() + pd.to_timedelta(
        minutes, unit="min"
    )


def _keys(frame, entity, airport_column):
    if entity == "G":
        return pd.DataFrame({"global": "all"}, index=frame.index)
    if entity == "A":
        return frame[[airport_column]].rename(columns={airport_column: "airport"})
    if entity == "RN":
        origin, destination = frame["ORIGIN"], frame["DEST"]
        direct = origin.le(destination).fillna(False)
        return pd.DataFrame(
            {
                "route_start": origin.where(direct, destination),
                "route_end": destination.where(direct, origin),
            }
        )
    return frame[list(ENTITIES[entity])].copy()


def _signal_values(observations, names):
    if "actual_duration" not in observations and any(
        "actual_duration" in SIGNALS[name].columns for name in names
    ):
        fields = ["CRS_ELAPSED_TIME", "ARR_DELAY", "DEP_DELAY"]
        scheduled, arrival, departure = (
            pd.to_numeric(observations[column], errors="coerce") for column in fields
        )
        elapsed = scheduled + arrival - departure
        observations = observations.assign(actual_duration=elapsed.where(elapsed.gt(0)))
    values = {}
    for name in names:
        columns = SIGNALS[name].columns
        if SIGNALS[name].count:
            values[name] = np.ones(len(observations))
            continue
        first, *others = [
            pd.to_numeric(observations[column], errors="coerce") for column in columns
        ]
        if name.endswith("_severity"):
            severity = first.ge(15).fillna(False).astype(int) + first.ge(60).fillna(
                False
            ).astype(int)
            first = severity.where(first.notna())
        elif name.endswith("_delayed"):
            first = first.ge(15).fillna(False).astype(float).where(first.notna())
        elif name == "delay_recovery_ratio":
            first = (first - others[0]) / first.where(first > 0)
        elif name in {"delay_recovery", "duration_deviation"}:
            first = first - others[0]
        elif name == "total_taxi":
            first = first + others[0]
        elif name in {"scheduled_speed", "actual_speed"}:
            first = 60 * first / others[0].where(others[0] > 0)
        elif name == "estimated_airtime":
            first = first - others[0] - others[1]
            first = first.where(first.ge(0))
        values[name] = first.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(values, index=observations.index)


def _aggregate(source, values, codes, selected, keys):
    groups = [*keys, "bucket"]
    numeric = [name for name in selected if name not in METRICS]
    aggregation = {name: "sum" if SIGNALS[name].count else "mean" for name in numeric}
    grouped = pd.concat([source, values[numeric]], axis=1).groupby(
        groups, observed=True, as_index=False
    )
    result = (
        grouped.agg(aggregation) if numeric else grouped.size().drop(columns="size")
    )
    for category in codes:
        metrics = {
            name: METRICS[name][1]
            for name in selected
            if name in METRICS and METRICS[name][0] == category
        }
        if metrics:
            result = result.merge(
                distribution(source, groups, codes[category], metrics),
                on=groups,
                how="left",
                validate="one_to_one",
            )
    return result


def _time(series, local):
    if not pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError("History timestamps must be datetime columns")
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC")
    if not local:
        raise ValueError("Use timezone-aware timestamps for elapsed-time windows")
    return series


def _window_rows(requests, series_by_key, count, bins, step, coverage_start):
    for row in requests.itertuples(index=True, name=None):
        request_id, *key, cutoff = row
        start = cutoff - bins * step
        if start < coverage_start:
            continue
        key = key[0] if len(key) == 1 else tuple(key)
        series = series_by_key.get(key)
        grid = pd.date_range(start, periods=bins, freq=step)
        points = (
            series.reindex(grid)
            if series is not None
            else pd.Series(np.nan, index=grid)
        )
        if count:
            points = points.fillna(0)
        # A missing bucket splits the series. Use its contiguous observed suffix.
        missing = np.flatnonzero(points.isna().to_numpy())
        if len(missing):
            points = points.iloc[missing[-1] + 1 :]
        if len(points):
            yield pd.DataFrame(
                {"id": request_id, "time": points.index, "value": points}
            )


def _bucket_lookup(requests, aggregates, keys, step):
    """Encode bucket coordinates once for all lags in one window."""
    groups = pd.MultiIndex.from_frame(aggregates[keys])
    unique = groups.unique()
    request_codes = unique.get_indexer(pd.MultiIndex.from_frame(requests[keys]))
    source_codes = unique.get_indexer(groups)
    buckets = pd.DatetimeIndex(aggregates.bucket).as_unit("ns").asi8
    queries = pd.DatetimeIndex(requests.cutoff).as_unit("ns").asi8
    origin = int(buckets.min())
    span = int(buckets.max()) - origin
    stride = span // step.value + 1
    if stride > np.iinfo(np.int64).max // max(len(unique), 1):
        return None
    bucket_codes, remainder = divmod(buckets - origin, step.value)
    query_buckets, query_remainder = divmod(queries - origin, step.value)
    if remainder.any() or query_remainder.any():
        return None
    coordinates = source_codes * stride + bucket_codes
    order = np.argsort(coordinates)
    sorted_coordinates = coordinates[order]

    def indices(lag):
        query = query_buckets - lag
        valid = (request_codes >= 0) & (query >= 0) & (query < stride)
        sought = request_codes[valid] * stride + query[valid]
        found = np.searchsorted(sorted_coordinates, sought)
        found = np.minimum(found, len(order) - 1)
        matches = sorted_coordinates[found] == sought
        return np.flatnonzero(valid)[matches], order[found[matches]]

    return indices


def _mean_windows(
    requests, aggregates, keys, names, bins, step, start, *, indexed=False
):
    """Vectorized tsfresh mean on the same contiguous suffix as _window_rows."""
    sums = np.zeros((len(requests), len(names)), dtype=np.float64)
    lengths = np.zeros_like(sums, dtype=np.int32)
    counts = np.array([SIGNALS[name].count for name in names])
    contiguous = np.ones_like(lengths, dtype=bool)
    indices = (
        _bucket_lookup(requests, aggregates, keys, step)
        if indexed and not aggregates.empty
        else None
    )
    source = (
        aggregates[names].to_numpy(dtype=float)
        if indices
        else aggregates.set_index([*keys, "bucket"])[names]
    )
    for lag in range(1, bins + 1):
        if indices:
            query_rows, source_rows = indices(lag)
            values = np.full(sums.shape, np.nan, dtype=float)
            values[query_rows] = source[source_rows]
        else:
            lookup = requests[keys].assign(bucket=requests.cutoff - lag * step)
            values = source.reindex(pd.MultiIndex.from_frame(lookup)).to_numpy(
                dtype=float, copy=True
            )
        values[:, counts] = np.nan_to_num(values[:, counts], nan=0)
        contiguous &= ~np.isnan(values)
        sums += np.where(contiguous, values, 0)
        lengths += contiguous
    mean = np.divide(sums, lengths, out=np.full_like(sums, np.nan), where=lengths != 0)
    mean[requests.cutoff.sub(bins * step).lt(start)] = np.nan
    return pd.DataFrame(mean, index=requests.index, columns=names)


def history_entity_name(entity, airport_column="ORIGIN", query_airport_column="ORIGIN"):
    if entity != "A":
        return entity
    name = f"A_{query_airport_column.lower()}"
    if query_airport_column != airport_column:
        name += f"_from_{airport_column.lower()}"
    return name


def enrich_history(
    flights,
    observations,
    *,
    cutoff_column,
    available_column,
    coverage_start,
    coverage_end,
    entities=("O", "CO", "CR"),
    signals=("flight_count",),
    resolution="1h",
    windows=("6h", "24h"),
    window_signals=None,
    calculators=None,
    airport_column="ORIGIN",
    query_airport_column=None,
    prediction_aircraft_column=None,
    local_schedule=False,
):
    """Append tsfresh features computed on completed availability buckets.

    Observations must contain the time at which all selected signals became
    available; use separate calls for signals with different availability.
    Supply the complete event coverage interval as [coverage_start, coverage_end).
    For airport A, airport_column selects the historical role or an explicit
    airport event stream. query_airport_column selects the airport on the flight.
    Aircraft groups require an explicit prediction_aircraft_column containing
    assignments known at the cutoff. Missing assignments yield missing features.
    Local schedule mode uses BTS wall-clock buckets for origin-based schedule
    signals. It does not measure elapsed time across DST transitions.
    """
    query_airport_column = query_airport_column or airport_column
    if set(entities) & {"AV", "AVO", "AVR"} and not prediction_aircraft_column:
        raise ValueError("Specify the aircraft assignment known at prediction time")
    if "A" in entities and (
        airport_column not in {"ORIGIN", "DEST", "airport"}
        or query_airport_column not in {"ORIGIN", "DEST"}
    ):
        raise ValueError("Airport history and query roles must be specified")
    if local_schedule and (
        set(entities) - {"O", "CO"} or set(signals) - LOCAL_SCHEDULE_SIGNALS
    ):
        raise ValueError("Local mode requires origin-based scheduled signals")
    if {"departure_count", "arrival_count"}.issubset(signals):
        raise ValueError("Use separate departure and arrival observation streams")
    if "A" in entities and (
        ("departure_count" in signals and airport_column != "ORIGIN")
        or ("arrival_count" in signals and airport_column != "DEST")
    ):
        raise ValueError("Airport traffic requires the appropriate event role")
    step = pd.Timedelta(resolution)
    if step <= pd.Timedelta(0):
        raise ValueError("Resolution must be positive")
    settings = calculators if calculators is not None else {"mean": None}
    if not settings:
        raise ValueError("Select at least one tsfresh calculator")
    if settings != {"mean": None}:
        from tsfresh import extract_features

        if window_signals is not None:
            raise ValueError("Window-specific signals require the mean calculator")
    parts = [flights]
    column_names = set(flights.columns)
    times = _time(flights[cutoff_column], local_schedule)
    available = _time(observations[available_column], local_schedule)
    start = pd.Timestamp(coverage_start)
    end = pd.Timestamp(coverage_end)
    if times.dt.tz != available.dt.tz or any(
        (bound.tz is None) != (times.dt.tz is None) for bound in (start, end)
    ):
        raise ValueError("Cutoffs, availability and coverage must use the same clock")
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError("Coverage must have an increasing start and end")
    cutoffs = times.dt.floor(step).where(lambda time: time.le(end))
    buckets = available.where(available.ge(start) & available.lt(end)).dt.floor(step)
    observations = observations.reset_index(drop=True)
    values = _signal_values(
        observations, [name for name in signals if name not in METRICS]
    )
    categories = {METRICS[name][0] for name in signals if name in METRICS}
    codes = {name: category_codes(observations, name) for name in categories}

    for entity in entities:
        keys = ENTITIES[entity]
        compatible_entity = "R" if entity == "R_reverse" else entity
        selected = [
            name for name in signals if compatible_entity not in SIGNALS[name].excluded
        ]
        if not selected:
            continue
        prediction_rows = flights
        if "TAIL_NUM" in keys:
            prediction_rows = flights.assign(
                TAIL_NUM=flights[prediction_aircraft_column]
            )
        query = _keys(prediction_rows, entity, query_airport_column)
        if entity == "R_reverse":
            query = query.rename(columns={"ORIGIN": "DEST", "DEST": "ORIGIN"})[
                list(keys)
            ]
        query = query.assign(cutoff=cutoffs)
        requests = query.dropna().drop_duplicates().reset_index(drop=True)
        # Assign positionally while preserving the original timezone dtype.
        source = _keys(observations, entity, airport_column).assign(
            bucket=buckets.array
        )
        aggregates = _aggregate(source, values, codes, selected, keys)
        if settings != {"mean": None}:
            grouping = keys[0] if len(keys) == 1 else list(keys)
            buckets_by_key = {
                key: group.set_index("bucket")
                for key, group in aggregates.groupby(grouping, observed=True)
            }
        prefix_entity = history_entity_name(
            entity, airport_column, query_airport_column
        )
        for window in windows:
            duration = pd.Timedelta(window)
            bins, remainder = divmod(duration, step)
            if bins < 1 or remainder:
                raise ValueError("Windows must be positive multiples of resolution")
            if settings == {"mean": None}:
                period = f"{duration.isoformat()}_{step.isoformat()}"
                names = (
                    selected
                    if window_signals is None
                    else [name for name in selected if name in window_signals[window]]
                )
                if not names:
                    continue
                extracted = _mean_windows(
                    requests,
                    aggregates,
                    list(keys),
                    names,
                    bins,
                    step,
                    start,
                    indexed=window_signals is not None,
                )
                extracted.columns = [
                    f"{prefix_entity}__{name}__{period}__mean" for name in names
                ]
                linked = query.merge(
                    pd.concat([requests, extracted], axis=1),
                    on=[*keys, "cutoff"],
                    how="left",
                    validate="many_to_one",
                )
                if column_names.intersection(extracted.columns):
                    raise ValueError("Historical feature names already exist")
                column_names.update(extracted.columns)
                parts.append(linked[extracted.columns].set_axis(flights.index))
                continue
            for name in selected:
                period = f"{duration.isoformat()}_{step.isoformat()}"
                prefix = f"{prefix_entity}__{name}__{period}"
                series = {key: group[name] for key, group in buckets_by_key.items()}
                chunks = []
                batch_size = max(1, 100_000 // bins)
                for offset in range(0, len(requests), batch_size):
                    batch = requests.iloc[offset : offset + batch_size]
                    records = list(
                        _window_rows(
                            batch, series, SIGNALS[name].count, bins, step, start
                        )
                    )
                    if records:
                        chunks.append(_extract(extract_features, records, settings))
                if not chunks:
                    chunks.append(
                        _extract(extract_features, [_empty_window()], settings)
                    )
                extracted = pd.concat(chunks).reindex(requests.index)
                extracted = extracted.rename(
                    columns=lambda col: f"{prefix}__{col.removeprefix('value__')}"
                )
                linked = query.merge(
                    pd.concat([requests, extracted], axis=1),
                    on=[*keys, "cutoff"],
                    how="left",
                    validate="many_to_one",
                )
                if column_names.intersection(extracted.columns):
                    raise ValueError("Historical feature names already exist")
                column_names.update(extracted.columns)
                parts.append(linked[extracted.columns].set_axis(flights.index))
    return pd.concat(parts, axis=1)


def _empty_window():
    # Extract the configured column names even when every window is unavailable.
    return pd.DataFrame({"id": [-1], "time": [0], "value": [0.0]})


def _extract(extract_features, records, settings):
    return extract_features(
        pd.concat(records, ignore_index=True),
        column_id="id",
        column_sort="time",
        column_value="value",
        default_fc_parameters=settings,
        n_jobs=0,
        disable_progressbar=True,
    )
