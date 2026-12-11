"""Reconstruct the frozen feature pipeline matrix from BTS records without labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    assert_no_leakage_columns,
    label_delay_severity,
    load_config,
)
from src.features.flightsense import RATE_KEYS, FoldDelayRates, airport_zones
from src.features.selection_dataset import (
    NETWORK_COLUMNS,
    _period_rows,
    build_day_features,
    history_day_start,
    history_month_bounds,
    network_for_month,
    network_for_targets,
    timed_observations,
)

# Source columns of the selected signals and their clock, rotation and composition inputs.
REPLAY_COLUMNS = (
    *NETWORK_COLUMNS,
    "DEST",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "TAIL_NUM",
    "ORIGIN_STATE_ABR",
    "DEST_STATE_ABR",
    "CRS_ARR_TIME",
    "DISTANCE",
    "TAXI_IN",
    "TAXI_OUT",
    "TOTAL_ADD_GTIME",
)


class NoServiceRows(ValueError):
    """The input snapshot contains no rows on the requested service date."""


def feature_closure(features, catalog):
    engineered = catalog["engineered"]
    needed = set(features)
    pending = list(features)
    while pending:
        definition = engineered.get(pending.pop(), {})
        if definition.get("family") == "relation":
            for name in definition["inputs"]:
                if name not in needed:
                    needed.add(name)
                    pending.append(name)
    return needed


def category_mappings(vocabularies):
    return {
        name: {value: i for i, value in enumerate(values)}
        for name, values in vocabularies.items()
    }


def encode_matrix(frame, names, categories):
    selected = frame.loc[:, names].copy()
    for name in selected.columns.intersection(categories):
        selected[name] = selected[name].map(categories[name])
    values = selected.to_numpy(dtype=np.float32, na_value=np.nan)
    return np.ascontiguousarray(np.where(np.isfinite(values), values, np.nan))


class FrozenTransform:
    """Apply one refit's existing state without fitting or mutating it."""

    def __init__(self, directory, features, freeze_at):
        directory = Path(directory)
        self.features = list(features)
        assert_no_leakage_columns(self.features)
        state = json.loads((directory / "transform.json").read_bytes())
        self.categories = category_mappings(state["vocabularies"])
        self.rates = FoldDelayRates()
        self.rates.tables = {
            name: pd.read_parquet(directory / f"{name}.parquet") for name in RATE_KEYS
        }
        self.freeze_at = pd.Timestamp(freeze_at, tz="UTC")

    @classmethod
    def from_package(cls, bundle):
        bundle = Path(bundle)
        manifest = json.loads((bundle / "manifest.json").read_bytes())
        return cls(bundle, manifest["features"], manifest["rate_freeze_at"])

    def matrix(self, frame):
        rates = pd.DataFrame(
            dict(self.rates.transform(frame, freeze_at=self.freeze_at)),
            index=frame.index,
        )
        return encode_matrix(
            pd.concat([frame, rates], axis=1), self.features, self.categories
        )


class Replay:
    """Day-scoped, bounded replay over an explicit BTS snapshot."""

    def __init__(
        self,
        source,
        plan,
        preprocessing,
        airports,
        features,
        catalog,
        *,
        future_block_end=None,
    ):
        self.source = pads.dataset(source, format="parquet")
        self.start = pd.Timestamp(plan["period"]["start"])
        self.settings = plan["feature_options"]
        self.preprocessing = preprocessing
        self.zones = airport_zones(airports)
        self.ends = sorted(
            {
                pd.Timestamp(block[1])
                for fold in plan["folds"]
                for block in fold.values()
            }
        )
        self.future_block_end = future_block_end
        self.features = list(features)
        # Original columns are already produced by build_features. Requesting
        # calendar originals again from the generator duplicates MONTH/DAY_OF_WEEK.
        self.selection = feature_closure(features, catalog) - set(
            catalog.get("original", ())
        )
        self.month = None
        self.network = None
        self.source_rows = 0
        self.source_bytes = 0

    @classmethod
    def from_package(cls, source, bundle, *, future_block_end=None):
        bundle = Path(bundle)
        training_source = bundle / "training_source"
        manifest, plan, catalog = (
            json.loads((bundle / name).read_bytes())
            for name in ("manifest.json", "prepared.json", "feature_catalog.json")
        )
        return cls(
            source,
            plan,
            load_config(training_source / "configs/config.yaml"),
            training_source / "data/interim/feature-selection-airports.dat",
            manifest["features"],
            catalog,
            future_block_end=future_block_end,
        )

    def block_end(self, day):
        for boundary in self.ends:
            if day <= boundary:
                return boundary
        if self.future_block_end is None:
            raise ValueError(
                "A global history boundary is required after the training periods"
            )
        boundary = pd.Timestamp(self.future_block_end(day))
        if (
            boundary != boundary.normalize()
            or boundary.tz is not None
            or boundary < day
        ):
            raise ValueError(
                "Global history boundary must be a service day on or after the target"
            )
        return boundary

    def read(self, start, end, columns=None):
        rows = _period_rows(self.source, start, end, columns)
        self.source_rows += len(rows)
        self.source_bytes += int(rows.memory_usage(index=False, deep=True).sum())
        return rows

    def service_rows(self, day):
        """The history rows read for ``day`` and its own rows, whose order defines
        the positional indices that ``day`` selects and returns."""
        day = pd.Timestamp(day)
        if day != day.normalize() or day.tz is not None or day < self.start:
            raise ValueError("Expected a covered local service day")
        start = history_day_start(self.start, day)
        raw = self.read(start, day + pd.Timedelta(days=1), list(REPLAY_COLUMNS))
        raw_day = raw.loc[raw.FL_DATE.eq(day)].reset_index(drop=True)
        if raw_day.empty:
            raise NoServiceRows(str(day.date()))
        return raw, raw_day

    def day(
        self,
        day,
        *,
        select=None,
        aircraft_builder=None,
        interval_builder=None,
        training_metadata=False,
    ):
        """Return unencoded selected features and positional indices in the raw service day.

        A selector receives the raw service-day rows before any feature calculation.
        The evaluation harness can supply eligibility from labels separately.
        """
        day = pd.Timestamp(day)
        raw, raw_day = self.service_rows(day)
        boundary = self.block_end(day)
        start = history_day_start(self.start, day)
        positions = (
            np.arange(len(raw_day)) if select is None else np.asarray(select(raw_day))
        )
        if (
            positions.ndim != 1
            or positions.dtype.kind not in "iu"
            or len(positions) == 0
        ):
            raise ValueError("Expected a nonempty array of target positions")
        if (
            (positions < 0).any()
            or (positions >= len(raw_day)).any()
            or len(set(positions)) != len(positions)
        ):
            raise ValueError("Invalid or duplicate target positions")
        observations = timed_observations(raw, self.zones, self.settings)
        targets = observations.loc[observations.FL_DATE.eq(day)].iloc[positions]
        frame, _ = build_day_features(
            targets,
            observations,
            day,
            start,
            self.preprocessing,
            self.settings,
            selection=self.selection,
            aircraft_builder=aircraft_builder,
            interval_builder=interval_builder,
        )
        if any(name.startswith("global_arr_delay_") for name in self.features):
            month = day.to_period("M")
            if self.month != month:
                source = self.read(
                    *history_month_bounds(month), columns=list(NETWORK_COLUMNS)
                )
                self.network = network_for_month(
                    source, month, self.zones, self.settings
                )
                self.month = month
            network = network_for_targets(frame, self.network, self.start, boundary)
            frame = pd.concat([frame, network], axis=1)
        output = list(
            dict.fromkeys(
                [
                    "prediction_at",
                    "ORIGIN",
                    "DEST",
                    "OP_UNIQUE_CARRIER",
                    *(name for name in self.features if name not in RATE_KEYS),
                ]
            )
        )
        result = frame.loc[:, output].copy()
        result["OP_CARRIER_FL_NUM"] = targets.OP_CARRIER_FL_NUM.array
        result["CRS_DEP_TIME"] = targets.CRS_DEP_TIME.array
        if training_metadata:
            result["outcome_available"] = targets.outcome_available.array
            result[TARGET_COLUMN] = pd.Categorical(
                label_delay_severity(targets.ARR_DELAY, self.preprocessing),
                categories=CLASSES,
            ).codes
        return result, positions


def labelled_day(replay, day, *, positions=None):
    from src.data.preprocessor import filter_valid_flights
    from src.features.temporal_audit import (
        visible_aircraft_history,
        visible_operation_interval,
    )

    def select(raw):
        if positions is not None:
            return positions
        return filter_valid_flights(raw).index.to_numpy()

    frame, selected = replay.day(
        day,
        select=select,
        aircraft_builder=visible_aircraft_history,
        interval_builder=visible_operation_interval,
        training_metadata=True,
    )
    frame["raw_position"] = selected
    return frame
