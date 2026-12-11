"""Deterministic temporal train, validation and test splitting."""

import json
import os
import shutil
import tempfile
import uuid
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

SPLIT_NAMES = ("train", "validation", "test")


def load_split_config(config_path="configs/config.yaml"):
    """Load temporal split settings from the project configuration."""
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict) or "temporal_split" not in config:
        raise ValueError("Missing temporal_split configuration")

    split_config = config["temporal_split"]
    date_column = split_config.get("date_column")

    if date_column != "FL_DATE":
        raise ValueError("Temporal splitting must use BTS column FL_DATE")

    boundaries = {}

    for name in SPLIT_NAMES:
        if name not in split_config:
            raise ValueError(f"Missing split configuration: {name}")

        settings = split_config[name]

        try:
            start = date.fromisoformat(settings["start"])
            end = date.fromisoformat(settings["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid dates for split: {name}") from exc

        if start >= end:
            raise ValueError(f"Invalid interval for split: {name}")

        boundaries[name] = (pd.Timestamp(start), pd.Timestamp(end))

    for previous, current in zip(SPLIT_NAMES, SPLIT_NAMES[1:]):
        previous_end = boundaries[previous][1]
        current_start = boundaries[current][0]

        if previous_end != current_start:
            raise ValueError(
                f"Splits {previous} and {current} must be contiguous "
                "and non-overlapping"
            )

    return split_config


def temporal_split(df, split_config):
    """Assign flights to chronological, non-overlapping periods."""
    date_column = split_config["date_column"]

    if date_column not in df.columns:
        raise ValueError(f"Missing required column: {date_column}")

    dates = pd.to_datetime(df[date_column], errors="raise")

    if dates.isna().any():
        raise ValueError("FL_DATE contains missing values")

    splits = {}

    for name in SPLIT_NAMES:
        start = pd.Timestamp(split_config[name]["start"])
        end = pd.Timestamp(split_config[name]["end"])

        mask = (dates >= start) & (dates < end)
        splits[name] = df.loc[mask].copy()

    assigned_count = sum(len(part) for part in splits.values())

    if assigned_count != len(df):
        raise ValueError(
            f"{len(df) - assigned_count} flights fall outside "
            "the configured temporal boundaries"
        )

    return splits


def load_published_splits(
    manifest_path="data/processed/temporal_split_manifest.json",
    *,
    names=SPLIT_NAMES,
):
    """Resolve and validate the published temporal dataset paths."""
    manifest_file = Path(os.path.abspath(manifest_path))

    if not manifest_file.is_file():
        raise FileNotFoundError(f"Temporal split manifest not found: {manifest_file}")

    with manifest_file.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    paths = {}

    for name in names:
        try:
            stored_path = Path(manifest["splits"][name]["path"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing dataset path for split: {name}") from exc

        if stored_path.is_absolute():
            resolved_path = stored_path
        else:
            # Paths generated from the repository root start with
            # data/processed/. Resolve them relative to that root.
            repository_root = manifest_file.parent.parent.parent
            resolved_path = repository_root / stored_path

        resolved_path = resolved_path.resolve()

        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Published {name} dataset not found: {resolved_path}"
            )

        paths[name] = resolved_path

    return paths


CLASS_NAMES = ("on_time", "moderate_delay", "severe_delay")


def assign_batch(batch, config, names=SPLIT_NAMES):
    """Assign a record batch to non-overlapping temporal periods."""
    table = pa.Table.from_batches([batch])
    dates = table.column(config["date_column"])

    if pc.any(pc.is_null(dates)).as_py():
        raise ValueError("FL_DATE contains missing values")

    result = {}

    for name in names:
        start = pa.scalar(
            config[name]["start"],
            type=pa.string(),
        )
        end = pa.scalar(
            config[name]["end"],
            type=pa.string(),
        )

        start = pc.cast(start, pa.timestamp("ns"))
        end = pc.cast(end, pa.timestamp("ns"))

        mask = pc.and_(
            pc.greater_equal(dates, start),
            pc.less(dates, end),
        )

        result[name] = table.filter(mask)

    if sum(part.num_rows for part in result.values()) != table.num_rows:
        raise ValueError("Flights outside configured temporal boundaries")

    return result


def count_classes(table):
    """Count delay classes among eligible, completed flights."""
    if table.num_rows == 0:
        return Counter(), 0

    cancelled = table.column("CANCELLED")
    diverted = table.column("DIVERTED")
    delays = table.column("ARR_DELAY")

    valid = pc.and_(
        pc.and_(
            pc.equal(cancelled, 0),
            pc.equal(diverted, 0),
        ),
        pc.is_valid(delays),
    )

    valid_delays = pc.filter(delays, valid)
    total = len(valid_delays)

    counts = Counter(
        {
            "on_time": pc.sum(pc.less(valid_delays, 15)).as_py() or 0,
            "moderate_delay": pc.sum(
                pc.and_(
                    pc.greater_equal(valid_delays, 15),
                    pc.less(valid_delays, 60),
                )
            ).as_py()
            or 0,
            "severe_delay": pc.sum(pc.greater_equal(valid_delays, 60)).as_py() or 0,
        }
    )

    return counts, total


def build_splits(config_path="configs/config.yaml", *, run_id=None, manifest_path=None):
    """Stream raw Parquet files into three temporal datasets.

    By default every call publishes a new run directory. A fixed ``run_id``
    replaces that run in place, so a DVC stage always writes the same path;
    ``manifest_path`` then publishes its manifest apart from the official one.
    """
    config = load_split_config(config_path)

    with Path(config_path).open(encoding="utf-8") as file:
        import yaml

        full_config = yaml.safe_load(file)

    raw_dir = Path(full_config["data"]["raw_dir"])
    output_dir = Path(config["output_dir"])
    batch_size = int(config["batch_size"])
    compression = config["compression"]

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    files = sorted(raw_dir.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(f"No Parquet files in {raw_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    replace = run_id is not None
    run_id = run_id or uuid.uuid4().hex
    final_run_dir = runs_dir / run_id

    temp_dir = Path(tempfile.mkdtemp(prefix=".temporal_splits_", dir=runs_dir))

    writers = {}
    counts = {name: 0 for name in SPLIT_NAMES}
    class_counts = {name: Counter() for name in SPLIT_NAMES}
    eligible_counts = {name: 0 for name in SPLIT_NAMES}

    try:
        expected_schema = pq.ParquetFile(files[0]).schema_arrow

        for name in SPLIT_NAMES:
            writers[name] = pq.ParquetWriter(
                temp_dir / f"{name}.parquet",
                expected_schema,
                compression=compression,
            )

        for file in files:
            parquet_file = pq.ParquetFile(file)

            if not parquet_file.schema_arrow.equals(
                expected_schema, check_metadata=False
            ):
                raise ValueError(f"Schema mismatch: {file}")

            for batch in parquet_file.iter_batches(batch_size=batch_size):
                parts = assign_batch(batch, config)

                for name, table in parts.items():
                    if table.num_rows == 0:
                        continue

                    writers[name].write_table(table)
                    counts[name] += table.num_rows

                    if config.get("report_class_distribution", True):
                        current, eligible = count_classes(table)
                        class_counts[name].update(current)
                        eligible_counts[name] += eligible

            print(f"Processed: {file.name}")

        for writer in writers.values():
            writer.close()
        writers.clear()

        report = {}

        for name in SPLIT_NAMES:
            eligible = eligible_counts[name]

            report[name] = {
                "start": config[name]["start"],
                "end_exclusive": config[name]["end"],
                "total_rows": counts[name],
                "eligible_rows": eligible,
                "classes": {
                    cls: {
                        "count": class_counts[name][cls],
                        "percentage": (
                            round(100 * class_counts[name][cls] / eligible, 2)
                            if eligible
                            else 0.0
                        ),
                    }
                    for cls in CLASS_NAMES
                },
            }

        with (temp_dir / "class_distribution.json").open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        # Verify outputs before publication.
        total_written = sum(counts.values())

        if total_written == 0:
            raise ValueError("No flights were written")

        if sum(eligible_counts.values()) > total_written:
            raise ValueError("Eligible flight count exceeds total rows")

        for name in SPLIT_NAMES:
            output_file = temp_dir / f"{name}.parquet"

            if not output_file.exists():
                raise FileNotFoundError(output_file)

            metadata = pq.read_metadata(output_file)

            if metadata.num_rows != counts[name]:
                raise ValueError(
                    f"Row count mismatch for {name}: "
                    f"{metadata.num_rows} != {counts[name]}"
                )

        # Publish the complete run as an immutable directory.
        if replace and final_run_dir.exists():
            shutil.rmtree(final_run_dir)
        temp_dir.rename(final_run_dir)

        manifest = {
            "run_id": run_id,
            "run_dir": final_run_dir.as_posix(),
            "total_rows": total_written,
            "splits": {
                name: {
                    "path": (final_run_dir / f"{name}.parquet").as_posix(),
                    "rows": counts[name],
                }
                for name in SPLIT_NAMES
            },
            "class_distribution": str(
                (final_run_dir / "class_distribution.json").as_posix()
            ),
        }

        manifest_path = Path(
            manifest_path or output_dir / "temporal_split_manifest.json"
        )
        temporary_manifest = manifest_path.parent / (
            f".temporal_split_manifest_{run_id}.tmp"
        )

        with temporary_manifest.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)

        # Atomically replace the active manifest.
        os.replace(temporary_manifest, manifest_path)

        print(f"\nPublished run: {run_id}")
        print(f"Manifest: {manifest_path}")

        print("\n=== TEMPORAL SPLIT SUMMARY ===")

        for name in SPLIT_NAMES:
            print(
                f"{name.upper()}: "
                f"{counts[name]:,} total flights, "
                f"{eligible_counts[name]:,} eligible flights"
            )

        print(f"\nSaved to: {final_run_dir}")
        return report

    finally:
        for writer in writers.values():
            writer.close()

        shutil.rmtree(temp_dir, ignore_errors=True)
