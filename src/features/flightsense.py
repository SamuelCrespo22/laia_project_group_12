"""FlightSense V2 rotation and schedule features for the LAIA prediction clock."""

from collections import Counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from src.features.history import scheduled_departure_wall_time

RATE_KEYS = {
    "route_delay_rate": ["ORIGIN", "DEST"],
    "airline_delay_rate": ["OP_UNIQUE_CARRIER"],
}
ROTATION = (
    "prev_arr_delay",
    "prev_was_delayed",
    "turnaround",
    "tight_turnaround",
    "is_first_flight",
    "tail_daily_delay",
)
V2 = (*ROTATION, "dep_hour", "is_peak_hour", "is_early_morning", *RATE_KEYS)
ASSIGNMENT_KEYS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
]


def airport_zones(airports):
    """Read the IATA and IANA fields from the OpenFlights airport table."""
    rows = pd.read_csv(airports, header=None, usecols=[4, 11], na_values=r"\N")
    zones = {}
    for airport, group in rows.dropna().groupby(4):
        values = group[11].unique()
        if len(values) != 1:
            continue
        try:
            ZoneInfo(values[0])
        except ZoneInfoNotFoundError:
            continue
        zones[airport] = values[0]
    return zones


def timed_flights(
    raw, zones, assumptions_minutes=0, assignments=None, *, bts_tail_at_cutoff=False
):
    """Convert BTS local schedules to UTC and reconstruct historical gate times.

    Missing or ambiguous local timestamps yield missing historical values.
    Completed outcomes are released at reconstructed gate arrival plus the
    configured latency. Unrecorded cancellation/diversion release times stay null.
    """
    rows = raw.reset_index(drop=True).copy()
    wall = scheduled_departure_wall_time(rows)
    departure = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]")
    for zone, group in rows.groupby(rows.ORIGIN.map(zones)):
        departure.loc[group.index] = (
            wall.loc[group.index]
            .dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
            .dt.tz_convert("UTC")
        )

    def delta(column):
        values = pd.to_numeric(rows[column], errors="coerce").astype(float)
        return pd.to_timedelta(values.where(np.isfinite(values)), unit="min")

    scheduled_arrival = departure + delta("CRS_ELAPSED_TIME").where(
        rows.CRS_ELAPSED_TIME.gt(0)
    )
    flying = rows.CANCELLED.eq(0) & rows.DIVERTED.eq(0)
    actual_departure = (departure + delta("DEP_DELAY")).where(flying)
    actual_arrival = (scheduled_arrival + delta("ARR_DELAY")).where(flying)
    actual_arrival = actual_arrival.where(actual_departure.lt(actual_arrival))
    latency = pd.Timedelta(minutes=assumptions_minutes)
    if latency < pd.Timedelta(0):
        raise ValueError("Observation latency must be nonnegative")

    def release(event):
        return (
            event.where(event.ge(departure), departure).where(event.notna()) + latency
        )

    rows = rows.assign(
        prediction_at=departure,
        scheduled_departure=departure,
        scheduled_arrival=scheduled_arrival,
        actual_departure=actual_departure,
        actual_arrival=actual_arrival,
        departure_available=release(actual_departure),
        arrival_available=release(actual_arrival),
        outcome_available=release(actual_arrival),
    )
    if assignments is None and bts_tail_at_cutoff:
        tail = rows.TAIL_NUM.astype("string").str.strip()
        rows["known_tail"] = tail.where(tail.ne("") & rows.prediction_at.notna())
    elif assignments is None:
        rows["known_tail"] = pd.Series(pd.NA, index=rows.index, dtype="string")
    else:
        assignment_columns = [*ASSIGNMENT_KEYS, "known_tail", "tail_known_at"]
        assignments = assignments[assignment_columns].dropna(subset=ASSIGNMENT_KEYS)
        known_at = pd.to_datetime(assignments.tail_known_at, utc=True, errors="raise")
        rows = rows.merge(
            assignments.assign(tail_known_at=known_at),
            how="left",
            on=ASSIGNMENT_KEYS,
            validate="many_to_one",
        )
        rows["known_tail"] = rows.known_tail.where(
            rows.tail_known_at.lt(rows.prediction_at) & rows.known_tail.ne("")
        ).astype("string")
    return rows


def rotation_features(rows):
    """Use the scheduled daily predecessor and completed, observable arrivals."""
    result = pd.DataFrame(np.nan, index=rows.index, columns=ROTATION, dtype="float32")
    valid = rows.known_tail.notna() & rows.prediction_at.notna()
    chain = rows.loc[valid].sort_values("prediction_at", kind="stable").copy()
    if chain.empty:
        return result
    keys = ["known_tail", "FL_DATE"]
    grouped = chain.groupby(keys, observed=True)
    previous = grouped[
        [
            "prediction_at",
            "CRS_ARR_TIME",
            "outcome_available",
            "ARR_DELAY",
            "DEST",
            "TAIL_NUM",
        ]
    ].shift()
    first = grouped.cumcount().eq(0)
    tied = chain.duplicated([*keys, "prediction_at"], keep=False)
    continuous = previous.DEST.eq(chain.ORIGIN) & previous.prediction_at.lt(
        chain.prediction_at
    )
    observed = continuous & previous.outcome_available.lt(chain.prediction_at)
    observed &= previous.TAIL_NUM.eq(chain.known_tail)
    delay = previous.ARR_DELAY.where(observed).where(~first, 0)
    dep = chain.CRS_DEP_TIME // 100 * 60 + chain.CRS_DEP_TIME % 100
    arr = previous.CRS_ARR_TIME // 100 * 60 + previous.CRS_ARR_TIME % 100
    turnaround = (dep - arr).where(continuous)
    turnaround += 1440 * turnaround.lt(-60)
    # Actual tail is used only for events already released before the cutoff.
    completed = rows.loc[
        rows.TAIL_NUM.notna() & rows.outcome_available.notna(),
        ["TAIL_NUM", "FL_DATE", "outcome_available", "ARR_DELAY"],
    ]
    completed = (
        completed.rename(columns={"TAIL_NUM": "known_tail"})
        .astype({"known_tail": chain.known_tail.dtype})
        .groupby([*keys, "outcome_available"], as_index=False, observed=True)
        .ARR_DELAY.sum()
        .sort_values("outcome_available")
    )
    completed["total"] = completed.groupby(keys, observed=True).ARR_DELAY.cumsum()
    daily = (
        pd.merge_asof(
            chain[keys + ["prediction_at"]],
            completed.drop(columns="ARR_DELAY"),
            by=keys,
            left_on="prediction_at",
            right_on="outcome_available",
            allow_exact_matches=False,
        )
        .total.fillna(0)
        .set_axis(chain.index)
    )
    result.loc[chain.index] = (
        pd.DataFrame(
            {
                "prev_arr_delay": delay,
                "prev_was_delayed": delay.gt(15).where(delay.notna()),
                "turnaround": turnaround.where(~first, 0),
                "tight_turnaround": turnaround.lt(45)
                .where(turnaround.notna())
                .where(~first, False),
                "is_first_flight": first,
                "tail_daily_delay": daily,
            },
            index=chain.index,
        )
        .where(~tied, np.nan)
        .astype("float32")
    )
    return result


def schedule_features(rows):
    clock = rows.CRS_DEP_TIME % 2400
    hour = clock // 100
    dates = rows.FL_DATE.dt
    month, day, weekday = dates.month, dates.day, dates.dayofweek
    # Match the V2 travel periods by calendar rule across LAIA years.
    fixed = (
        (month.eq(1) & day.isin([1, 2]))
        | (month.eq(7) & day.isin([3, 4, 5]))
        | (month.eq(12) & day.isin([24, 25, 26, 31]))
    )
    movable = weekday.eq(0) & (
        (month.isin([1, 2]) & day.between(15, 21))
        | (month.eq(5) & day.ge(25))
        | (month.eq(9) & day.le(7))
    )
    thanksgiving = rows.FL_DATE - pd.to_timedelta((weekday - 3) % 7, unit="D")
    offset = (rows.FL_DATE - thanksgiving).dt.days
    november = month.eq(11) & (
        (day + (3 - weekday)).between(22, 28) & weekday.le(3) & weekday.ge(2)
        | thanksgiving.dt.day.between(22, 28) & offset.isin([1, 3, 4])
    )
    return pd.DataFrame(
        {
            "dep_hour": hour,
            "is_peak_hour": clock.between(600, 1000, inclusive="left")
            | clock.between(1600, 2000, inclusive="left"),
            "is_early_morning": clock.lt(700),
            "flightsense_holiday": fixed | movable | november,
        },
        index=rows.index,
    ).astype("float32")


class FoldDelayRates:
    """Expanding historical rates keyed by completed UTC days in fold train."""

    def __init__(self):
        self.delays = {name: Counter() for name in RATE_KEYS}
        self.counts = {name: Counter() for name in RATE_KEYS}
        self.tables = {}

    def update(self, train):
        source = train.assign(release_day=train.outcome_available.dt.floor("D"))
        for name, keys in RATE_KEYS.items():
            totals = source.groupby([*keys, "release_day"], observed=True).delayed.agg(
                ["sum", "size"]
            )
            self.delays[name].update(totals["sum"].to_dict())
            self.counts[name].update(totals["size"].to_dict())

    def finish(self):
        for name, keys in RATE_KEYS.items():
            records = [
                (*key, self.delays[name][key], n)
                for key, n in self.counts[name].items()
            ]
            table = pd.DataFrame(records, columns=[*keys, "release_day", "hits", "n"])
            table["release_day"] = pd.to_datetime(table.release_day, utc=True)
            table = table.sort_values("release_day")
            cumulative = table.groupby(keys, observed=True)[["hits", "n"]].cumsum()
            self.tables[name] = table.assign(rate=cumulative.hits / cumulative.n)
        self.counts.clear()
        self.delays.clear()

    def transform(self, rows, freeze_at=None):
        cutoff = rows.prediction_at.astype("datetime64[ns, UTC]").dt.floor("D")
        if freeze_at is not None:
            cutoff = cutoff.clip(upper=freeze_at)
        for name, keys in RATE_KEYS.items():
            query = (
                rows[keys].assign(cutoff=cutoff, position=np.arange(len(rows))).dropna()
            )
            table = self.tables[name]
            if table.empty or query.empty:
                yield name, np.full(len(rows), np.nan, dtype=np.float32)
                continue
            query = query.astype({key: "string" for key in keys})
            table = table.astype(
                {**dict.fromkeys(keys, "string"), "release_day": "datetime64[ns, UTC]"}
            )
            found = pd.merge_asof(
                query.sort_values("cutoff"),
                table,
                left_on="cutoff",
                right_on="release_day",
                by=keys,
                allow_exact_matches=False,
            )
            values = np.full(len(rows), np.nan, dtype=np.float32)
            values[found.position] = found.rate
            yield name, values
