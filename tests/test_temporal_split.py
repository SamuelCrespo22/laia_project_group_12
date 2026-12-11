"""Unit tests for deterministic temporal data splitting."""

import json

import pandas as pd
import pytest
import yaml

from scripts.create_temporal_splits import build_splits
from src.data.temporal_split import (
    load_published_splits,
    load_split_config,
    temporal_split,
)


@pytest.fixture
def split_config():
    """Create an independent configuration for synthetic tests."""
    return {
        "date_column": "FL_DATE",
        "train": {
            "start": "2022-01-01",
            "end": "2023-07-01",
        },
        "validation": {
            "start": "2023-07-01",
            "end": "2023-10-01",
        },
        "test": {
            "start": "2023-10-01",
            "end": "2024-01-01",
        },
    }


@pytest.fixture
def sample_flights():
    """Small synthetic dataset with dates at split boundaries."""
    return pd.DataFrame(
        {
            "FL_DATE": [
                "2022-01-01",
                "2023-06-30",
                "2023-07-01",
                "2023-09-30",
                "2023-10-01",
                "2023-12-31",
            ],
            "ARR_DELAY": [0, 10, 20, 30, 60, 90],
        }
    )


def test_temporal_split_sizes(sample_flights, split_config):
    """Each split receives the expected number of flights."""
    result = temporal_split(sample_flights, split_config)

    assert len(result["train"]) == 2
    assert len(result["validation"]) == 2
    assert len(result["test"]) == 2


def test_temporal_split_boundaries(sample_flights, split_config):
    """Boundary dates belong to the correct temporal periods."""
    result = temporal_split(sample_flights, split_config)

    assert result["train"]["FL_DATE"].tolist() == [
        "2022-01-01",
        "2023-06-30",
    ]

    assert result["validation"]["FL_DATE"].tolist() == [
        "2023-07-01",
        "2023-09-30",
    ]

    assert result["test"]["FL_DATE"].tolist() == [
        "2023-10-01",
        "2023-12-31",
    ]


def test_temporal_split_no_overlap(sample_flights, split_config):
    """A flight cannot appear in more than one split."""
    result = temporal_split(sample_flights, split_config)

    train_indices = set(result["train"].index)
    validation_indices = set(result["validation"].index)
    test_indices = set(result["test"].index)

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices.isdisjoint(test_indices)
    assert validation_indices.isdisjoint(test_indices)


def test_temporal_split_deterministic(sample_flights, split_config):
    """Repeated execution produces identical results."""
    first = temporal_split(sample_flights, split_config)
    second = temporal_split(sample_flights, split_config)

    for name in ("train", "validation", "test"):
        pd.testing.assert_frame_equal(first[name], second[name])


def test_temporal_split_missing_date_column(split_config):
    """Reject data without the required BTS date column."""
    df = pd.DataFrame({"ARR_DELAY": [0, 30, 90]})

    with pytest.raises(ValueError, match="FL_DATE"):
        temporal_split(df, split_config)


def test_temporal_split_missing_date(split_config):
    """Reject records with missing flight dates."""
    df = pd.DataFrame(
        {
            "FL_DATE": ["2023-01-01", None],
            "ARR_DELAY": [0, 30],
        }
    )

    with pytest.raises(ValueError, match="missing values"):
        temporal_split(df, split_config)


def test_temporal_split_outside_boundaries(split_config):
    """Reject records outside the configured date range."""
    df = pd.DataFrame(
        {
            "FL_DATE": ["2021-12-31", "2023-01-01"],
            "ARR_DELAY": [0, 30],
        }
    )

    with pytest.raises(ValueError, match="outside"):
        temporal_split(df, split_config)


def test_load_split_config_valid(tmp_path):
    """Read a valid configuration from YAML."""
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        """
temporal_split:
  date_column: FL_DATE
  train:
    start: "2022-01-01"
    end: "2023-07-01"
  validation:
    start: "2023-07-01"
    end: "2023-10-01"
  test:
    start: "2023-10-01"
    end: "2024-01-01"
""",
        encoding="utf-8",
    )

    result = load_split_config(config_file)

    assert result["date_column"] == "FL_DATE"
    assert result["train"]["start"] == "2022-01-01"


def test_load_split_config_rejects_overlap(tmp_path):
    """Reject overlapping temporal boundaries."""
    config_file = tmp_path / "config.yaml"

    config_file.write_text(
        """
temporal_split:
  date_column: FL_DATE
  train:
    start: "2022-01-01"
    end: "2023-08-01"
  validation:
    start: "2023-07-01"
    end: "2023-10-01"
  test:
    start: "2023-10-01"
    end: "2024-01-01"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-overlapping"):
        load_split_config(config_file)


def test_load_published_splits_valid(tmp_path):
    """Resolve all three published dataset paths."""

    processed_dir = tmp_path / "data" / "processed"
    run_dir = processed_dir / "runs" / "test_run"

    run_dir.mkdir(parents=True)

    for name in ("train", "validation", "test"):
        (run_dir / f"{name}.parquet").touch()

    manifest = {
        "splits": {
            name: {
                "path": str(run_dir / f"{name}.parquet"),
                "rows": 2,
            }
            for name in ("train", "validation", "test")
        }
    }

    manifest_path = processed_dir / "temporal_split_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    paths = load_published_splits(manifest_path)

    assert set(paths) == {"train", "validation", "test"}

    for name, path in paths.items():
        assert path.is_absolute()
        assert path.is_file()
        assert path.name == f"{name}.parquet"


def test_load_published_splits_through_dvc_symlinks(tmp_path):
    """Resolve relative paths from the repository, not the DVC symlink cache."""

    cache = tmp_path / "dvc" / "cache" / "files" / "md5"
    run_dir = tmp_path / "repo" / "data" / "processed" / "runs" / "continuous"
    cache.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    splits = {}
    for name in ("train", "validation", "test"):
        (cache / name).touch()
        (run_dir / f"{name}.parquet").symlink_to(cache / name)
        splits[name] = {"path": f"data/processed/runs/continuous/{name}.parquet"}
    (cache / "manifest").write_text(json.dumps({"splits": splits}), encoding="utf-8")
    manifest_path = run_dir.parent.parent / "continuous_split_manifest.json"
    manifest_path.symlink_to(cache / "manifest")

    paths = load_published_splits(manifest_path)

    assert paths == {name: cache / name for name in ("train", "validation", "test")}


def test_load_published_splits_missing_manifest(tmp_path):
    """Reject a missing manifest file."""

    manifest_path = tmp_path / "missing_manifest.json"

    with pytest.raises(FileNotFoundError, match="manifest"):
        load_published_splits(manifest_path)


def test_load_published_splits_missing_dataset(tmp_path):
    """Reject a manifest referencing a nonexistent dataset."""

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    manifest = {
        "splits": {
            name: {
                "path": str(processed_dir / f"{name}.parquet"),
                "rows": 2,
            }
            for name in ("train", "validation", "test")
        }
    }

    manifest_path = processed_dir / "temporal_split_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="dataset"):
        load_published_splits(manifest_path)


@pytest.fixture
def synthetic_environment(tmp_path):
    """Create isolated raw data, output directory and YAML config."""

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    raw_dir.mkdir()
    processed_dir.mkdir()

    flights = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(
                [
                    "2022-01-01",
                    "2023-06-30",
                    "2023-07-01",
                    "2023-09-30",
                    "2023-10-01",
                    "2023-12-31",
                ]
            ),
            "ARR_DELAY": [0.0, 20.0, 70.0, 10.0, 45.0, 100.0],
            "CANCELLED": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "DIVERTED": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "OP_UNIQUE_CARRIER": ["AA", "AA", "DL", "DL", "UA", "UA"],
            "ORIGIN": ["JFK", "JFK", "ATL", "ATL", "ORD", "ORD"],
        }
    )

    # Two files with identical schemas.
    flights.iloc[:3].to_parquet(
        raw_dir / "flights_part1.parquet",
        index=False,
    )

    flights.iloc[3:].to_parquet(
        raw_dir / "flights_part2.parquet",
        index=False,
    )

    config = {
        "data": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
        },
        "temporal_split": {
            "date_column": "FL_DATE",
            "train": {
                "start": "2022-01-01",
                "end": "2023-07-01",
            },
            "validation": {
                "start": "2023-07-01",
                "end": "2023-10-01",
            },
            "test": {
                "start": "2023-10-01",
                "end": "2024-01-01",
            },
            "output_dir": str(processed_dir),
            "report_class_distribution": True,
            "batch_size": 2,
            "compression": "zstd",
        },
    }

    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    return config_path, processed_dir


def test_create_temporal_splits(synthetic_environment):
    """Verify persisted splits and eligible-flight class counts."""

    config_path, processed_dir = synthetic_environment

    report = build_splits(config_path)

    manifest_path = processed_dir / "temporal_split_manifest.json"

    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train = pd.read_parquet(manifest["splits"]["train"]["path"])
    validation = pd.read_parquet(manifest["splits"]["validation"]["path"])
    test = pd.read_parquet(manifest["splits"]["test"]["path"])

    assert len(train) == 2
    assert len(validation) == 2
    assert len(test) == 2

    assert len(train) + len(validation) + len(test) == 6

    # Original columns and cancelled flights are preserved.
    assert "OP_UNIQUE_CARRIER" in train.columns
    assert "ORIGIN" in validation.columns
    assert test["CANCELLED"].sum() == 1.0

    # Class distributions exclude cancelled flights.
    assert report["train"]["eligible_rows"] == 2
    assert report["validation"]["eligible_rows"] == 2
    assert report["test"]["eligible_rows"] == 1

    assert report["train"]["classes"]["on_time"]["count"] == 1
    assert report["train"]["classes"]["moderate_delay"]["count"] == 1

    assert report["validation"]["classes"]["on_time"]["count"] == 1
    assert report["validation"]["classes"]["severe_delay"]["count"] == 1

    assert report["test"]["classes"]["severe_delay"]["count"] == 1

    report_path = pd.io.common.stringify_path(manifest["class_distribution"])
    from pathlib import Path

    report_path = Path(report_path)

    assert report_path.exists()

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved_report == report


def test_failed_run_preserves_previous_manifest(synthetic_environment):
    """A failed run must not replace the previously published version."""

    config_path, processed_dir = synthetic_environment

    # First execution succeeds.
    build_splits(config_path)

    manifest_path = processed_dir / "temporal_split_manifest.json"

    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    original_run_id = original_manifest["run_id"]

    # Corrupt one input Parquet file before the second execution.
    with config_path.open(encoding="utf-8") as file:
        yaml.safe_load(file)

    raw_dir = config_path.parent / "raw"
    corrupted_file = raw_dir / "flights_part2.parquet"

    corrupted_file.write_bytes(b"invalid parquet data")

    # The second execution must fail.
    with pytest.raises(Exception):
        build_splits(config_path)

    # The active manifest must remain unchanged.
    current_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert current_manifest["run_id"] == original_run_id
    assert current_manifest == original_manifest

    # Previously published datasets must still be readable.
    for name in ("train", "validation", "test"):
        path = original_manifest["splits"][name]["path"]

        dataset = pd.read_parquet(path)

        assert len(dataset) == 2
