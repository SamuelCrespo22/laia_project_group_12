"""Parquet checkpoints for point-in-time feature engineering on published train."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as pads
from joblib import cpu_count

from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    build_features,
    filter_valid_flights,
    label_delay_severity,
)
from src.features.flightsense import (
    ROTATION,
    airport_zones,
    rotation_features,
    schedule_features,
    timed_flights,
)
from src.features.generate import RELATIONS, generate_features
from src.features.history import LOCAL_SCHEDULE_SIGNALS, SIGNALS
from src.models import artifacts
from src.models.evaluation import measure
from src.models.transformers import validate_scheduled_features

METADATA = ("prediction_at", "outcome_available", TARGET_COLUMN)
RATES_INPUT = ("ORIGIN", "DEST", "OP_UNIQUE_CARRIER", *METADATA)
NETWORK_COLUMNS = (
    "FL_DATE",
    "ORIGIN",
    "CRS_DEP_TIME",
    "CRS_ELAPSED_TIME",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
    "DEP_DELAY",
)


def history_pairs(settings):
    """Retain pilot pairs, declared operational pairs and relation inputs."""
    pairs = {
        (entity, signal)
        for entity in ("O", "CO")
        for signal in LOCAL_SCHEDULE_SIGNALS
        if entity not in SIGNALS[signal].excluded
    }
    pairs.update(
        (entity, signal)
        for entity, signals in settings["history_entities"].items()
        for signal in signals
    )
    for relation in RELATIONS.values():
        pairs.add((relation.left, relation.signal))
        pairs.add((relation.right, relation.right_signal or relation.signal))
    if set(SIGNALS) != {signal for _, signal in pairs}:
        missing = sorted(set(SIGNALS) - {signal for _, signal in pairs})
        raise ValueError(
            f"Historical signals missing from selection catalogue: {missing}"
        )
    return pairs


def _period_rows(dataset, start, end, columns=None):
    if isinstance(dataset, pd.DataFrame):
        return dataset.loc[
            dataset.FL_DATE.ge(start) & dataset.FL_DATE.lt(end),
            columns or dataset.columns,
        ]
    dates = pads.field("FL_DATE")
    return dataset.to_table(
        columns=columns,
        filter=(dates >= start.to_pydatetime()) & (dates < end.to_pydatetime()),
    ).to_pandas()


def prepare_months(days, function, workers):
    """Run independent monthly batches with a bounded number of resident blocks."""
    groups = {}
    for day in days:
        groups.setdefault(day.to_period("M"), []).append(day)
    if not groups:
        return []
    available = psutil.virtual_memory().available
    limit = min(
        workers,
        cpu_count(),
        len(groups),
        max(1, (available - 2 * 1024**3) // (3 * 1024**3)),
    )
    cache = available >= 5 * 1024**3
    print(
        f"Preparação · {limit} workers · cache BTS em RAM {'ativa' if cache else 'inativa'}",
        flush=True,
    )
    work = partial(function, cache_month=cache)
    if limit == 1:
        return [work(group) for group in groups.values()]
    with ThreadPoolExecutor(max_workers=limit) as pool:
        return list(pool.map(work, groups.values()))


def history_day_start(period_start, day):
    return max(pd.Timestamp(period_start), day - pd.Timedelta(days=3))


def history_month_bounds(month):
    return month.start_time - pd.Timedelta(days=3), (
        month + 1
    ).start_time + pd.Timedelta(days=1)


def month_source(source, month):
    """Cache the month and all service days needed by its rolling windows."""
    return _period_rows(source, *history_month_bounds(month))


def timed_observations(source, zones, settings, assignments=None):
    return timed_flights(
        validate_scheduled_features(source),
        zones,
        settings["release_lag_minutes"],
        assignments,
        bts_tail_at_cutoff=settings["bts_tail_at_cutoff"],
    )


def build_day_features(
    target_rows,
    observation,
    day,
    start,
    preprocessing,
    settings,
    *,
    include_history=True,
    base_only=False,
    selection=None,
    aircraft_builder=None,
    interval_builder=None,
):
    """Generate features for explicitly selected targets over the intact observation set."""
    base = build_features(target_rows, preprocessing).reset_index(drop=True)
    original = [name for name in preprocessing.feature_allowlist if name != "FL_DATE"]
    engineered = {}
    blocks = [base[original]]
    if include_history:
        history_settings = [
            dict(
                options,
                coverage_start=start.tz_localize("UTC") + pd.Timedelta(hours=12),
                coverage_end=(day + pd.Timedelta(days=2)).tz_localize("UTC"),
            )
            for options in settings["history"]
        ]
        enriched, manifest = generate_features(
            target_rows,
            observation,
            history_settings,
            mode="timed",
            history_pairs=(
                history_pairs(settings)
                if selection is None
                else {
                    tuple(name.split("__", 2)[:2])
                    for name in selection
                    if name.count("__") == 3
                }
            ),
            selection=selection,
            aircraft_builder=aircraft_builder,
            interval_builder=interval_builder,
        )
        engineered = manifest["features"]
        if selection is not None:
            engineered = {
                name: info for name, info in engineered.items() if name in selection
            }
        # Cancellations and diversions in BTS lack publication timestamps.
        for name, info in engineered.items():
            if info.get("signal") in {"cancelled", "diverted"} or name.startswith(
                "relative_cancellation_rate__"
            ):
                enriched[name] = np.nan
    v2 = (
        pd.DataFrame(index=range(len(target_rows)))
        if base_only
        else pd.concat(
            [
                rotation_features(observation).loc[target_rows.index],
                schedule_features(target_rows),
            ],
            axis=1,
        ).reset_index(drop=True)
    )
    blocks.append(v2)
    if include_history:
        blocks.append(
            enriched[list(engineered)].reset_index(drop=True).astype("float32")
        )
    features = pd.concat(blocks, axis=1)
    if not features.columns.is_unique or len(features) != len(target_rows):
        raise ValueError("Feature registration or row alignment error")
    catalog = {
        "original": original,
        "rotation": list(ROTATION),
        "point_in_time": list(v2),
        "engineered": engineered,
    }
    return (
        pd.concat(
            [target_rows[["prediction_at"]].reset_index(drop=True), features], axis=1
        ),
        catalog,
    )


def _features_for_day(
    source,
    day,
    start,
    zones,
    preprocessing,
    settings,
    assignments,
    *,
    include_history=True,
    base_only=False,
    target_positions=None,
):
    observation = timed_observations(source, zones, settings, assignments)
    target_rows = filter_valid_flights(observation.loc[observation.FL_DATE.eq(day)])
    if target_positions is not None:
        target_rows = target_rows.iloc[target_positions]
    if target_rows.empty:
        raise ValueError(f"Expected an eligible training day: {day.date()}")
    frame, catalog = build_day_features(
        target_rows,
        observation,
        day,
        start,
        preprocessing,
        settings,
        include_history=include_history,
        base_only=base_only,
    )
    target = label_delay_severity(target_rows["ARR_DELAY"], preprocessing)
    frame.insert(1, "outcome_available", target_rows.outcome_available.array)
    frame.insert(2, TARGET_COLUMN, pd.Categorical(target, categories=CLASSES).codes)
    return frame, catalog


def network_for_month(source, month, zones, settings):
    rows = _period_rows(
        source, *history_month_bounds(month), columns=list(NETWORK_COLUMNS)
    )
    return timed_flights(rows, zones, settings["release_lag_minutes"])[
        ["FL_DATE", "outcome_available", "ARR_DELAY"]
    ]


def network_for_targets(targets, network_events, period_start, last_source_day):
    cutoff = targets.prediction_at
    lower = (
        cutoff.min().floor("D") - pd.Timedelta(days=1)
        if cutoff.notna().any()
        else pd.NaT
    )
    available = network_events.outcome_available
    observed = network_events.loc[
        network_events.FL_DATE.le(last_source_day)
        & available.ge(lower)
        & available.lt(cutoff.max())
    ]
    coverage = pd.Timestamp(period_start, tz="UTC") + pd.Timedelta(hours=12)
    return global_arrival_history(cutoff, observed, coverage)


def prepare_days(
    train_path,
    days,
    period,
    preprocessing,
    settings,
    output,
    airports,
    assignments=None,
    *,
    include_history=True,
    global_history_ends=(),
    compact=False,
    base_only=False,
    target_positions=None,
    cache_month=False,
):
    """Process each eligible day once, using source days no later than that day."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    zones = airport_zones(airports)
    source = pads.dataset(train_path, format="parquet")
    if cache_month and any(
        not (output / f"{day.date()}.{ext}").is_file()
        for day in days
        for ext in ("json", "parquet")
    ):
        source = month_source(source, days[0].to_period("M"))
    assignments_dataset = (
        pads.dataset(assignments, format="parquet") if assignments else None
    )
    catalog_path = output / "catalog.json"
    current_catalog = (
        json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog_path.exists()
        else None
    )
    paths = {}
    month = None
    for day in days:
        stamp = day.date().isoformat()
        parquet = output / f"{stamp}.parquet"
        checkpoint = parquet.with_suffix(".json")
        if not (
            parquet.is_file() and checkpoint.is_file() and current_catalog is not None
        ):
            if compact and shutil.disk_usage(output).free < 512 * 1024**2:
                raise OSError(
                    "Less than 512 MiB free. Free space before resuming preparation."
                )
            start = history_day_start(period["start"], day) if include_history else day
            end = day + pd.Timedelta(days=1)
            with measure("cpu") as resources:
                current_month = day.to_period("M")
                if global_history_ends and current_month != month:
                    network_events = network_for_month(
                        source, current_month, zones, settings
                    )
                if include_history:
                    raw = _period_rows(source, start, end)
                else:
                    # V2 rotations use the service day. Read each month once.
                    if current_month != month:
                        month_rows = _period_rows(
                            source,
                            current_month.start_time,
                            (current_month + 1).start_time,
                        )
                        by_day = month_rows.groupby("FL_DATE").indices
                    raw = month_rows.iloc[by_day[day]]
                month = current_month
                frame, catalog = _features_for_day(
                    raw,
                    day,
                    start,
                    zones,
                    preprocessing,
                    settings,
                    (
                        _period_rows(assignments_dataset, start, end)
                        if assignments_dataset
                        else None
                    ),
                    include_history=include_history,
                    base_only=base_only,
                    target_positions=(
                        None if target_positions is None else target_positions[stamp]
                    ),
                )
                if global_history_ends:
                    last_source_day = next(
                        boundary for boundary in global_history_ends if day <= boundary
                    )
                    history = network_for_targets(
                        frame, network_events, period["start"], last_source_day
                    )
                    catalog["global_history"] = list(history.columns)
                    frame = pd.concat([frame, history], axis=1)
                if current_catalog is None:
                    artifacts.write_json(catalog_path, catalog)
                    current_catalog = catalog
                elif json.dumps(current_catalog, sort_keys=True) != json.dumps(
                    catalog, sort_keys=True
                ):
                    raise ValueError(f"Feature definitions changed on {stamp}")
                artifacts._atomic(
                    parquet,
                    lambda path: frame.to_parquet(
                        path, index=False, compression="zstd" if compact else "snappy"
                    ),
                )
            info = {
                "rows": len(frame),
                "resources": resources,
                "clock_rows": int(frame.prediction_at.notna().sum()),
                "known_rotation_rows": (
                    0 if base_only else int(frame.is_first_flight.notna().sum())
                ),
            }
            artifacts.write_json(checkpoint, info)
            print(f"{stamp} · {len(frame):,} flights", flush=True)
        paths[day] = parquet
    return paths, current_catalog


WINDOWS = ("previous_hour", "last_6h", "previous_day", "day_to_date")
STATISTICS = ("mean", "median", "std", "delayed_rate", "count")
GLOBAL_HISTORY = tuple(
    f"global_arr_delay_{stat}_{window}" for window in WINDOWS for stat in STATISTICS
)


def global_arrival_history(cutoffs, observations, coverage_start):
    """Use arrival availability times and half-open windows [start, end)."""
    events = observations[["outcome_available", "ARR_DELAY"]].dropna()
    events = events.loc[np.isfinite(events.ARR_DELAY)].rename(
        columns={"outcome_available": "time", "ARR_DELAY": "delay"}
    )
    events = events.astype({"time": "datetime64[ns, UTC]", "delay": "float64"})
    events["delayed"] = events.delay.ge(15).astype(float)
    cutoffs = cutoffs.astype("datetime64[ns, UTC]")
    query = pd.DatetimeIndex(cutoffs.dropna().unique()).sort_values()
    results = pd.DataFrame(index=query)

    for frequency, suffix in (("h", "previous_hour"), ("D", "previous_day")):
        group = events.groupby(events.time.dt.floor(frequency))
        stats = group.delay.agg(["mean", "median", "std", "count"])
        stats["delayed_rate"] = group.delayed.mean()
        starts = query.floor(frequency) - pd.Timedelta(1, unit=frequency)
        values = stats.reindex(starts).set_axis(query)
        values["count"] = values["count"].fillna(0)
        for stat in STATISTICS:
            results[f"global_arr_delay_{stat}_{suffix}"] = values[stat].where(
                starts >= coverage_start
            )

    # Insert the query before all events at the same timestamp. This also
    # gives expanding statistics a strict cutoff without copying each window.
    timeline = pd.concat(
        [pd.DataFrame({"time": query, "query": True}), events.assign(query=False)],
        ignore_index=True,
    )
    timeline = timeline.sort_values(
        ["time", "query"], ascending=[True, False]
    ).reset_index(drop=True)
    rolling = timeline.rolling("6h", on="time", closed="left", min_periods=0)
    days = timeline.time.dt.floor("D")
    expanding = timeline.groupby(days)[["delay", "delayed"]].expanding(min_periods=0)
    for suffix, operation, starts in (
        ("last_6h", rolling, query - pd.Timedelta(hours=6)),
        ("day_to_date", expanding, query.floor("D")),
    ):
        stats = {
            "mean": operation["delay"].mean(),
            "median": operation["delay"].median(),
            "std": operation["delay"].std(),
            "delayed_rate": operation["delayed"].mean(),
            "count": operation["delay"].count(),
        }
        for stat, values in stats.items():
            if suffix == "day_to_date":
                values = values.droplevel(0)
            values = values.loc[timeline["query"]].set_axis(query)
            results[f"global_arr_delay_{stat}_{suffix}"] = values.where(
                starts >= coverage_start
            )
    return (
        results.reindex(cutoffs)
        .set_axis(cutoffs.index)
        .loc[:, GLOBAL_HISTORY]
        .astype("float32")
    )
