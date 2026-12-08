"""Create reproducible temporal Parquet splits from BTS flight data."""

import argparse

# Re-exported: published bundles import these names from this module.
from src.data.temporal_split import (  # noqa: F401
    CLASS_NAMES,
    SPLIT_NAMES,
    assign_batch,
    build_splits,
    count_classes,
    load_split_config,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration",
    )
    args = parser.parse_args()
    build_splits(args.config)


if __name__ == "__main__":
    main()
