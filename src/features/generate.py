"""Run the feature catalogue using one shared extraction path for all signals.

Pass a JSON list to --settings. Each item has coverage_start, coverage_end,
resolution, windows and optional tsfresh calculators. Coverage bounds are
origin-local in bts mode and timezone-aware in timed mode. Timed observations
provide scheduled_departure/arrival, actual_departure/arrival, and
departure_available, arrival_available and outcome_available. Prediction rows
provide prediction_at and, optionally, the known_tail assignment.
"""

import argparse
import json
from itertools import chain
from pathlib import Path

import pandas as pd

from src.features.composition import CATEGORIES, METRICS
from src.features.dataset import build_feature_dataset, write_feature_dataset
from src.features.history import (
    ENTITIES,
    LOCAL_SCHEDULE_SIGNALS,
    SIGNALS,
    _time,
    history_entity_name,
    scheduled_departure_wall_time,
)
from src.features.operations import aircraft_history, airport_events, operation_interval
from src.features.relations import RELATIONS

AIRCRAFT = {"AV", "AVO", "AVR"}
DEPARTURE_SIGNALS = ("departure_delay", "departure_delay_severity", "departure_delayed")
INTERVALS = ("interdeparture_time", "interarrival_time", "time_since_last_operation")


def _local_histories(flights, events, settings):
    flights = flights.assign(scheduled=scheduled_departure_wall_time(flights))
    events = events.assign(scheduled=scheduled_departure_wall_time(events))
    signals = tuple(
        name
        for name in SIGNALS
        if name in LOCAL_SCHEDULE_SIGNALS
        and set(
            CATEGORIES[METRICS[name][0]][0]
            if name in METRICS
            else SIGNALS[name].columns
        ).issubset(events.columns)
    )
    return (
        flights,
        [
            (
                events,
                dict(
                    options,
                    entities=("O", "CO"),
                    cutoff_column="scheduled",
                    available_column="scheduled",
                    local_schedule=True,
                    signals=signals,
                ),
            )
            for options in settings
        ],
        {},
    )


def _timed_histories(
    flights,
    events,
    settings,
    pairs=None,
    selection=None,
    aircraft_builder=aircraft_history,
    interval_builder=operation_interval,
):
    for event, available in (
        ("actual_departure", "departure_available"),
        ("actual_arrival", "arrival_available"),
        ("actual_departure", "outcome_available"),
        ("actual_arrival", "outcome_available"),
    ):
        if _time(events[available], False).lt(_time(events[event], False)).any():
            raise ValueError(f"{available} cannot precede {event}")
    aircraft_key = "known_tail" if "known_tail" in flights else None
    entities = tuple(
        entity for entity in ENTITIES if aircraft_key or entity not in AIRCRAFT
    )
    ordinary = tuple(entity for entity in entities if entity not in {"A", "AVO", "AVR"})
    completed = aircraft_builder(
        events,
        actual_departure="actual_departure",
        actual_arrival="actual_arrival",
        scheduled_departure="scheduled_departure",
        scheduled_arrival="scheduled_arrival",
        arrival_available="outcome_available",
    )
    completed_signals = tuple(
        name
        for name in SIGNALS
        if name
        not in (*DEPARTURE_SIGNALS, *INTERVALS, "departure_count", "arrival_count")
    )
    # Counts of completed outcomes are comparable across entities, including
    # cancellations. Departure/arrival counts use their own occurrence streams.
    departures = events.dropna(subset=["actual_departure", "departure_available"])
    arrivals = events.dropna(subset=["actual_arrival", "arrival_available"])
    airport_outcomes = airport_events(
        completed, departures="actual_departure", arrivals="actual_arrival"
    )
    airport_outcomes["outcome_available"] = airport_outcomes["outcome_available"].where(
        airport_outcomes["outcome_available"].ge(airport_outcomes["operation_time"])
    )
    # Cancellations have no actual airport operation, but belong in the outcome
    # history of the airports the service was supposed to visit.
    cancellations = completed.loc[completed["CANCELLED"].eq(1)]
    airport_cancellations = airport_events(
        cancellations, departures="outcome_available", arrivals="outcome_available"
    )
    airport_outcomes = pd.concat(
        [airport_outcomes, airport_cancellations], ignore_index=True
    )
    airport_departures = departures.assign(
        airport=departures["ORIGIN"],
        operation_time=departures["actual_departure"],
        operation_available=departures["departure_available"],
    )
    airport_arrivals = arrivals.assign(
        airport=arrivals["DEST"],
        operation_time=arrivals["actual_arrival"],
        operation_available=arrivals["arrival_available"],
    )
    operations = pd.concat([airport_departures, airport_arrivals], ignore_index=True)

    streams = [
        (completed, "outcome_available", ordinary, completed_signals, {}),
        (
            departures,
            "departure_available",
            ordinary,
            (*DEPARTURE_SIGNALS, "departure_count"),
            {},
        ),
        (arrivals, "arrival_available", ordinary, ("arrival_count",), {}),
        (
            airport_outcomes,
            "outcome_available",
            ("A",),
            completed_signals,
            {"airport_column": "airport", "query_airport_column": "ORIGIN"},
        ),
        (
            departures,
            "departure_available",
            ("A",),
            (*DEPARTURE_SIGNALS, "departure_count"),
            {},
        ),
        (
            arrivals,
            "arrival_available",
            ("A",),
            ("arrival_count",),
            {"airport_column": "DEST", "query_airport_column": "ORIGIN"},
        ),
    ]
    if aircraft_key:
        streams.append(
            (completed, "outcome_available", ("AVO", "AVR"), ("flight_count",), {})
        )
    interval_streams = _interval_streams(
        (*ordinary, "A"), departures, arrivals, operations, pairs, interval_builder
    )

    relations = {
        name: rule
        for name, rule in RELATIONS.items()
        if aircraft_key or {rule.left, rule.right}.isdisjoint(AIRCRAFT)
    }
    if selection is not None:
        relations = {
            name: rule
            for name, rule in relations.items()
            if any(column.startswith(name + "__") for column in selection)
        }

    def selected_streams():
        for frame, available, groups, signals, role in chain(streams, interval_streams):
            if pairs is None:
                yield frame, available, groups, signals, role
                continue
            for entity in groups:
                name = history_entity_name(entity, **role)
                selected = tuple(
                    signal for signal in signals if (name, signal) in pairs
                )
                if selected:
                    yield frame, available, (entity,), selected, role

    def histories():
        for frame, available, groups, signals, role in selected_streams():
            for options in settings:
                selected_options = options
                if selection is not None:
                    (entity,) = groups
                    prefix = history_entity_name(entity, **role)
                    step = pd.Timedelta(options["resolution"]).isoformat()
                    by_window = {}
                    for window in options["windows"]:
                        suffix = f"{pd.Timedelta(window).isoformat()}_{step}__mean"
                        names = tuple(
                            signal
                            for signal in signals
                            if f"{prefix}__{signal}__{suffix}" in selection
                        )
                        if names:
                            by_window[window] = names
                    if not by_window:
                        continue
                    selected_options = dict(
                        options,
                        windows=tuple(by_window),
                        window_signals=by_window,
                    )
                    chosen = tuple(
                        dict.fromkeys(
                            signal for names in by_window.values() for signal in names
                        )
                    )
                else:
                    chosen = signals
                yield frame, dict(
                    selected_options,
                    **role,
                    cutoff_column="prediction_at",
                    available_column=available,
                    entities=groups,
                    signals=chosen,
                    prediction_aircraft_column=aircraft_key,
                )

    return flights, histories(), relations


def _interval_streams(
    entities, departures, arrivals, operations, pairs=None, builder=operation_interval
):
    event_sources = (
        (
            departures,
            "actual_departure",
            "departure_available",
            "interdeparture_time",
            "ORIGIN",
        ),
        (arrivals, "actual_arrival", "arrival_available", "interarrival_time", "DEST"),
        (
            operations,
            "operation_time",
            "operation_available",
            "time_since_last_operation",
            "airport",
        ),
    )
    for entity in entities:
        for frame, event, available, signal, role in event_sources:
            if (
                pairs is not None
                and (history_entity_name(entity, role), signal) not in pairs
            ):
                continue
            interval = builder(
                frame,
                entity=entity,
                event_column=event,
                airport_column=role,
                available_column=available,
            )
            yield (
                frame.assign(**{signal: interval}),
                available,
                (entity,),
                (signal,),
                {"airport_column": role, "query_airport_column": "ORIGIN"},
            )


def generate_features(
    flights,
    observations,
    settings,
    *,
    mode,
    history_pairs=None,
    selection=None,
    aircraft_builder=None,
    interval_builder=None,
):
    """Generate features for pre-labelled/split rows using a declared clock mode."""
    builders = {"bts": _local_histories, "timed": _timed_histories}
    if not settings:
        raise ValueError("Provide at least one history configuration")
    if selection is not None and (
        mode != "timed"
        or history_pairs is None
        or any(config.get("calculators") != {"mean": None} for config in settings)
    ):
        raise ValueError(
            "Selected histories require timed mean configurations and declared pairs"
        )
    options = (
        {"pairs": history_pairs, "selection": selection} if mode == "timed" else {}
    )
    if aircraft_builder is not None or interval_builder is not None:
        if mode != "timed":
            raise ValueError("History overrides require timed mode")
        if aircraft_builder is not None:
            options["aircraft_builder"] = aircraft_builder
        if interval_builder is not None:
            options["interval_builder"] = interval_builder
    flights, histories, relations = builders[mode](
        flights, observations, settings, **options
    )
    frame, manifest = build_feature_dataset(flights, histories, relations=relations)
    manifest["mode"] = mode
    generated_signals = {
        feature["signal"]
        for feature in manifest["features"].values()
        if feature["family"] == "history"
    }
    manifest["not_generated"] = {
        "history_signals": sorted(set(SIGNALS) - generated_signals),
        "relations": sorted(set(RELATIONS) - set(relations)),
    }
    if mode == "bts":
        manifest["not_generated"][
            "reason"
        ] = "BTS wall-clock schedule alone does not establish event availability"
    elif "known_tail" not in flights:
        manifest["not_generated"]["aircraft_prediction_keys"] = True
    return frame, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("bts", "timed"), required=True)
    args = parser.parse_args()
    frame, manifest = generate_features(
        pd.read_parquet(args.flights),
        pd.read_parquet(args.observations),
        json.loads(args.settings.read_text(encoding="utf-8")),
        mode=args.mode,
    )
    write_feature_dataset(frame, manifest, args.output)
    print(f"{len(frame)} rows, {len(manifest['features'])} generated features")


if __name__ == "__main__":
    main()
