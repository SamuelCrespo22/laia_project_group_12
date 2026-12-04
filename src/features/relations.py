"""Relational features over aligned, already extracted historical signals."""

from dataclasses import dataclass

import pandas as pd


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
