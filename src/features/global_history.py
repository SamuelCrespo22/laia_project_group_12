"""Statistics over arrived flights across the network, at each UTC cutoff."""

import numpy as np
import pandas as pd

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
