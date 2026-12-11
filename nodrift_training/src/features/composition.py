"""Compatibility and reusable aggregation for categorical distributions."""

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
