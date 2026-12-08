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
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import pandas as pd

from src.features.history import (
    CATEGORIES,
    ENTITIES,
    LOCAL_SCHEDULE_SIGNALS,
    METRICS,
    SIGNALS,
    _time,
    enrich_history,
    history_entity_name,
    scheduled_departure_wall_time,
)
from src.features.operations import (
    aircraft_history,
    airport_events,
    individual_features,
    operation_interval,
)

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


@dataclass(frozen=True)
class Relation:
    left: str
    right: str
    signal: str = "arrival_delay"
    operator: str = "difference"
    right_signal: str | None = None


RELATIONS = {
    **{
        f"{name}_delay_difference": Relation(left, right)
        for name, left, right in (
            ("origin_destination", "O", "D"),
            ("carrier_origin", "CO", "O"),
            ("carrier_destination", "CD", "D"),
            ("carrier_route", "CR", "R"),
            ("aircraft_carrier", "AV", "C"),
            ("route_origin", "R", "O"),
            ("route_destination", "R", "D"),
            ("route_global", "R", "G"),
            ("carrier_global", "C", "G"),
            ("airport_global", "A_origin_from_airport", "G"),
            ("route_reverse", "R", "R_reverse"),
        )
    },
    **{
        name: Relation(left, right, "flight_count", "ratio")
        for name, left, right in (
            ("origin_destination_traffic_ratio", "O", "D"),
            ("route_reverse_traffic_ratio", "R", "R_reverse"),
            ("carrier_origin_market_share", "CO", "O"),
            ("carrier_destination_market_share", "CD", "D"),
            ("carrier_route_market_share", "CR", "R"),
            ("carrier_origin_dependency", "CO", "C"),
            ("carrier_destination_dependency", "CD", "C"),
            ("carrier_route_dependency", "CR", "C"),
            ("route_origin_traffic_share", "R", "O"),
            ("route_destination_traffic_share", "R", "D"),
            ("aircraft_route_familiarity", "AVR", "AV"),
            ("aircraft_airport_familiarity", "AVO", "AV"),
        )
    },
    "origin_destination_traffic_difference": Relation("O", "D", "flight_count"),
    "relative_delay_recovery": Relation("CR", "R", "delay_recovery"),
    "relative_cancellation_rate": Relation("CR", "R", "cancelled"),
    "relative_duration_deviation": Relation("CR", "R", "duration_deviation"),
    "departure_arrival_imbalance": Relation(
        "A_origin",
        "A_origin_from_dest",
        "departure_count",
        right_signal="arrival_count",
    ),
}


def relational_features(frame, relations):
    """Apply named differences or ratios to matching window/calculator columns.

    Pass an aligned frame with the same clock, event definition and units on
    both sides. Use a custom Relation for other signals or entity pairs.
    """
    columns = {}
    for name, relation in relations.items():
        if relation.operator not in {"difference", "ratio"}:
            raise ValueError(f"Unknown relational operator: {relation.operator}")
        left_prefix = f"{relation.left}__{relation.signal}__"
        right_signal = relation.right_signal or relation.signal
        right_prefix = f"{relation.right}__{right_signal}__"
        matches = 0
        for column in frame:
            if not column.startswith(left_prefix):
                continue
            suffix = column[len(left_prefix) :]
            right_column = right_prefix + suffix
            if right_column in frame:
                left, right = frame[column], frame[right_column]
                value = (
                    left - right
                    if relation.operator == "difference"
                    else left / right.where(right.ne(0))
                )
                columns[f"{name}__{suffix}"] = value
                matches += 1
        if not matches:
            raise ValueError(f"No matching windows and calculators for {name}")
    return pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)


def build_feature_dataset(flights, histories, *, individual=True, relations=None):
    """Apply independent streams of (observations, history settings).

    Pass already split and labelled flights to preserve the original target and
    split membership. Histories may span splits and are joined as of each row's
    cutoff. Returns the enriched frame and a provenance manifest.
    """
    enriched = flights.copy()
    if individual:
        derived = individual_features(flights)
        for name in derived.columns.difference(flights.columns):
            enriched[name] = derived[name].array
    features = {
        name: {"family": "individual", "availability": "scheduled inputs"}
        for name in enriched.columns.difference(flights.columns)
    }
    blocks = [enriched]
    for observations, settings in histories:
        history = enrich_history(flights, observations, **settings)
        added = history.columns.difference(flights.columns)
        if any(name in features for name in added):
            raise ValueError("History configurations produce duplicate feature names")
        blocks.append(history[added])
        for name in added:
            entity, signal, window, calculator = name.split("__", 3)
            definition = SIGNALS[signal]
            inputs = definition.columns
            if signal in METRICS:
                inputs = CATEGORIES[METRICS[signal][0]][0]
            if "actual_duration" in inputs and "actual_duration" not in observations:
                inputs = tuple(col for col in inputs if col != "actual_duration") + (
                    "CRS_ELAPSED_TIME",
                    "ARR_DELAY",
                    "DEP_DELAY",
                )
            features[name] = {
                "family": "history",
                "entity": entity,
                "keys": ENTITIES["A" if entity.startswith("A_") else entity],
                "signal": signal,
                "inputs": list(dict.fromkeys(inputs)),
                "window_and_resolution": window,
                "calculator": calculator,
                "availability": settings["available_column"],
                "cutoff": settings["cutoff_column"],
                "clock": (
                    "origin wall time" if settings.get("local_schedule") else "UTC"
                ),
            }
    enriched = pd.concat(blocks, axis=1)
    if relations:
        previous = enriched.columns
        enriched = relational_features(enriched, relations)
        for name in enriched.columns.difference(previous):
            relation, suffix = name.split("__", 1)
            rules = relations[relation]
            features[name] = {
                "family": "relation",
                "operator": rules.operator,
                "inputs": [
                    f"{rules.left}__{rules.signal}__{suffix}",
                    f"{rules.right}__{rules.right_signal or rules.signal}__{suffix}",
                ],
            }
    return enriched, {"rows": len(enriched), "features": features}


def write_feature_dataset(frame, manifest, output):
    """Write the enriched Parquet and its JSON feature manifest to new paths."""
    output = Path(output)
    if output.suffix != ".parquet":
        raise ValueError("Feature dataset output must end in .parquet")
    metadata = output.with_suffix(".manifest.json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Choose a new feature dataset output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
