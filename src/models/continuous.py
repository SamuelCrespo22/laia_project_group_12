"""Continuous training on labelled rounds (Issue 5.2): the DVC stages and registration.

``dvc.yaml`` runs one subcommand of this module per stage:

    python -m src.models.continuous <stage> [--config configs/config.yaml]

The stages retrain the frozen configuration of the fixed retraining (Issue #43)
on its 2022-2023 coreset plus the labelled live rounds, with the same code:
``coreset.prepare_sample`` / ``supplement`` / ``enrich_sample`` sample and
engineer, ``train.fit_bundle`` fits and freezes the serving bundle and
``evaluation.evaluate_bundle`` scores the held-out rounds. Only the round
handling below is new: matching round flights to their BTS rows, the held-out
split and the label override.

``register`` runs after ``dvc repro`` and outside DVC, because it writes to
MLflow and must compare against whichever champion is current:

    python -m src.models.continuous register --promotion dry-run

Every setting lives in ``continuous_training`` of ``configs/config.yaml``.
"""

import argparse
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import yaml

from scripts.ingest_bts import archive_lock, ensure_month
from scripts.ingest_bts import load_config as load_ingestion
from scripts.ingest_bts import sha256
from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    filter_valid_flights,
    label_delay_severity,
    load_config,
)
from src.data.temporal_split import build_splits, load_published_splits
from src.features.replay import NoServiceRows, Replay, labelled_day
from src.features.temporal_audit import FEATURE_SEMANTICS, month_end
from src.models import artifacts
from src.models.coreset import (
    enrich_sample,
    feature_plan,
    limit_days,
    prepare_sample,
    supplement,
)
from src.models.dataset import eligible_training_days
from src.models.evaluation import evaluate_bundle, measure

# A round flight is matched to its BTS row as /classify matches it: one row
# of the service day with the same carrier, route, departure and number.
MATCH_KEY = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "OP_CARRIER_FL_NUM",
]
# Request fields of the deployment smoke instance, when present.
SMOKE_FIELDS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]
STRATEGIES = {"incremental", "append"}


class Pipeline:
    """Configuration and paths shared by the stages."""

    def __init__(self, config_path="configs/config.yaml"):
        self.config_path = str(config_path)
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.settings = self.config["continuous_training"]
        self.fixed = {
            **self.config["training"]["fixed"],
            "seed": self.config["training"]["seed"],
        }
        self.frozen = yaml.safe_load(
            Path(self.fixed["winner_config"]).read_text(encoding="utf-8")
        )["fixed_model"]
        self.preprocessing = load_config(config_path)
        self.airports = Path(self.fixed["airports_path"])
        if artifacts.file_identity(self.airports)["sha256"] != self.frozen.get(
            "airports_sha256"
        ):
            raise ValueError("Airport snapshot differs from the frozen configuration")
        self.workspace = Path(self.settings["workspace"])
        self.model_dir = Path(self.settings["model_dir"])
        self.train_period = self.config["temporal_split"]["train"]
        self.smoke_days = self.settings.get("smoke_days")
        if self.smoke_days is not None and int(self.smoke_days) < 1:
            raise ValueError("continuous_training.smoke_days must be null or positive")

    def path(self, *parts):
        return self.workspace.joinpath(*parts)

    @property
    def rounds_input(self):
        return Path(self.settings["rounds"]["output_path"])

    @property
    def splits_manifest(self):
        return Path(self.settings["splits"]["manifest_path"])

    def plan(self, end=None):
        """The fixed replay plan; ``end`` moves the rate freeze to the held-out start."""
        period = dict(self.train_period)
        if end is not None:
            period["end"] = end
        return feature_plan(period, self.frozen)

    def context_files(self):
        return [str(path) for path in sorted(self.path("context").glob("*.parquet"))]

    def replay(self, names):
        return Replay(
            self.context_files(),
            self.plan(),
            self.preprocessing,
            self.airports,
            names,
            self.frozen["catalog"],
            future_block_end=month_end,
        )

    def sampling_names(self):
        return list(
            dict.fromkeys(
                [*self.frozen["sampling_features"], *self.frozen["catalog"]["original"]]
            )
        )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fresh(path):
    """Stage outputs are rebuilt from scratch, as DVC removes them before a run."""
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    path.mkdir(parents=True)
    return path


def _discard_intermediate(samples):
    """Keep the sampled rows, positions and reports; drop the per-day sampling
    features and eligible copies, which only feed the Leverage races."""
    for path in [*samples.glob("block-*"), *samples.glob("days")]:
        shutil.rmtree(path)
    for name in ("eligible", "sampling_transform"):
        for path in samples.rglob(name):
            if path.is_dir():
                shutil.rmtree(path)


def _codes(labels):
    order = {name: code for code, name in enumerate(CLASSES)}
    return labels.astype(str).map(order).to_numpy(dtype="int8")


def _keys(frame):
    return pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": frame["OP_UNIQUE_CARRIER"].astype("string").array,
            "ORIGIN": frame["ORIGIN"].astype("string").array,
            "DEST": frame["DEST"].astype("string").array,
            "CRS_DEP_TIME": pd.to_numeric(frame["CRS_DEP_TIME"]).astype("Int64").array,
            "OP_CARRIER_FL_NUM": pd.to_numeric(frame["OP_CARRIER_FL_NUM"])
            .astype("Int64")
            .array,
        }
    )


def match_positions(raw_day, flights):
    """Position of each round flight in the replay's service-day rows, or -1
    when the flight has no single BTS row with its key."""
    raw = _keys(raw_day).assign(raw_position=np.arange(len(raw_day)))
    unique = raw.dropna().drop_duplicates(MATCH_KEY, keep=False)
    keys = _keys(flights)
    complete = keys.notna().all(axis=1).to_numpy()
    merged = keys.merge(unique, on=MATCH_KEY, how="left")
    positions = merged["raw_position"].fillna(-1).to_numpy(dtype="int64")
    positions[~complete] = -1
    return positions


def holdout_targets(flights):
    """{service day: (sorted raw positions, class codes)} of the held-out flights."""
    targets = {}
    for day, group in flights.groupby("FL_DATE"):
        group = group.sort_values("raw_position")
        targets[pd.Timestamp(day)] = (
            group["raw_position"].to_numpy(dtype="int64"),
            _codes(group["label"]),
        )
    return targets


def holdout_period(summary):
    return {"start": summary["cutoff"], "end": summary["end"]}


def smoke_request(flights):
    """One held-out flight, as a /classify request the candidate serves without
    fallback: deploy_model.sh uses it as the bundle's post-deployment smoke test."""
    row = flights.sort_values(["FL_DATE", "raw_position"]).iloc[0]
    instance = {}
    for name in SMOKE_FIELDS:
        if name in row.index and pd.notna(row[name]):
            value = row[name]
            if name == "FL_DATE":
                value = pd.Timestamp(value).date().isoformat()
            elif isinstance(value, (np.integer, np.floating)):
                value = value.item()
            instance[name] = value
    return {"instances": [instance]}


# ------------------------------------------------------------------ stages


def splits(pipeline):
    """Publish the official temporal splits to a fixed, DVC-tracked run."""
    settings = pipeline.settings["splits"]
    build_splits(
        pipeline.config_path,
        run_id=settings["run_id"],
        manifest_path=settings["manifest_path"],
    )


def months(pipeline):
    """BTS months that the round days need: their own and the previous one,
    exactly the months /classify reads for a day."""
    dates = pd.read_parquet(pipeline.rounds_input, columns=["FL_DATE"])["FL_DATE"]
    if dates.empty:
        raise ValueError("The labelled rounds contain no flights")
    served = sorted(set(pd.to_datetime(dates).dt.to_period("M")))
    needed = sorted({month for period in served for month in (period - 1, period)})
    path = pipeline.path("months.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.write_json(path, {"months": [str(month) for month in needed]})


def context(pipeline):
    """BTS partitions of those months: copied from data/raw when it holds a
    verified copy, otherwise fetched with the ingestion code used by serving."""
    needed = read_json(pipeline.path("months.json"))["months"]
    output = _fresh(pipeline.path("context"))
    settings, _ = load_ingestion(Path(pipeline.config_path))
    raw_dir = Path(pipeline.config["data"]["raw_dir"])
    raw_manifest = (
        read_json(raw_dir / "manifest.json")
        if (raw_dir / "manifest.json").is_file()
        else {}
    )
    manifest = {}
    with archive_lock(output), requests.Session() as session:
        for key in needed:
            year, month = map(int, key.split("-"))
            name = f"flights_{year}_{month:02d}.parquet"
            local = raw_dir / name
            entry = raw_manifest.get(key, {})
            if local.is_file() and entry.get("sha256") == sha256(local):
                shutil.copyfile(local, output / name)
                manifest[key] = {**entry, "source": "data/raw"}
            else:
                ensure_month(session, output, settings, year, month)
                manifest[key] = {
                    **read_json(output / "manifest.json")[key],
                    "source": "bts",
                }
    (output / ".archive.lock").unlink(missing_ok=True)
    artifacts.write_json(output / "manifest.json", manifest)


def rounds(pipeline):
    """Match the round flights to their BTS rows and hold out the latest days.

    The held-out days are the last ``holdout.days`` flight dates of the rounds;
    no stage trains on them, and the rates freeze at their start. A flight
    served in several rounds counts once. Flights without a single BTS row, or
    not completed in BTS, cannot be replayed and are counted, not kept.
    """
    flights = pd.read_parquet(pipeline.rounds_input)
    flights["FL_DATE"] = pd.to_datetime(flights["FL_DATE"]).dt.normalize()
    received = len(flights)
    flights = flights.drop_duplicates(["FL_DATE", *MATCH_KEY], keep="first")
    days = pd.DatetimeIndex(sorted(flights["FL_DATE"].unique()))
    count = int(pipeline.settings["holdout"]["days"])
    if not 0 < count < len(days):
        raise ValueError(
            f"{len(days)} round days cannot hold out {count} days and train on the rest"
        )
    cutoff = days[-count]
    if cutoff < pd.Timestamp(pipeline.train_period["end"]):
        raise ValueError("Held-out rounds overlap the official training period")
    split = {
        "train": days[days < cutoff],
        "holdout": days[days >= cutoff],
    }
    if pipeline.smoke_days is not None:
        split = {
            name: value[: int(pipeline.smoke_days)] for name, value in split.items()
        }
    replay = pipeline.replay(pipeline.sampling_names())
    skipped, disagreements, kept = Counter(), 0, []
    with measure("cpu") as resources:
        for name, selected in split.items():
            for day in selected:
                group = flights[flights["FL_DATE"].eq(day)]
                try:
                    _, raw_day = replay.service_rows(day)
                except NoServiceRows:
                    skipped["no_bts_rows"] += len(group)
                    continue
                positions = match_positions(raw_day, group)
                completed = np.isin(
                    positions, filter_valid_flights(raw_day).index.to_numpy()
                )
                skipped["unmatched"] += int((positions < 0).sum())
                skipped["not_completed_in_bts"] += int(
                    ((positions >= 0) & ~completed).sum()
                )
                group = group[completed].assign(
                    raw_position=positions[completed], split=name
                )
                bts = label_delay_severity(
                    raw_day["ARR_DELAY"].iloc[group["raw_position"]],
                    pipeline.preprocessing,
                )
                disagreements += int(
                    (bts.to_numpy() != group["label"].to_numpy()).sum()
                )
                kept.append(group)
    table = pd.concat(kept, ignore_index=True).sort_values(
        ["FL_DATE", "raw_position"], ignore_index=True
    )
    if not {"train", "holdout"} <= set(table["split"]):
        raise ValueError(
            "Both the training and the held-out rounds need matched flights"
        )
    output = pipeline.path("rounds.parquet")
    table.to_parquet(output, index=False)

    def describe(name):
        part = table[table["split"].eq(name)]
        return {
            "days": int(part["FL_DATE"].nunique()),
            "first": part["FL_DATE"].min().date().isoformat(),
            "last": part["FL_DATE"].max().date().isoformat(),
            "flights": len(part),
            "labels": {c: int(part["label"].eq(c).sum()) for c in CLASSES},
        }

    artifacts.write_json(
        pipeline.path("rounds.json"),
        {
            "cutoff": cutoff.date().isoformat(),
            "end": (split["holdout"][-1] + pd.Timedelta(days=1)).date().isoformat(),
            "train": describe("train"),
            "holdout": describe("holdout"),
            "received_flights": received,
            "duplicate_flights": received - len(flights),
            "skipped": dict(sorted(skipped.items())),
            "label_disagreements_with_bts": disagreements,
            "sha256": artifacts.file_identity(output)["sha256"],
            "resources": resources,
        },
    )


def base_sample(pipeline):
    """The fixed retraining's incremental Leverage coreset of 2022-2023."""
    from src.models.train import validate_fixed

    validate_fixed(pipeline.config, pipeline.frozen)
    train = load_published_splits(pipeline.splits_manifest, names=("train",))["train"]
    days = eligible_training_days(train, pipeline.fixed["batch_size"])
    if pipeline.smoke_days is not None:
        boundaries = list(map(pd.Timestamp, pipeline.fixed["sampling_boundaries"]))
        days = limit_days(days, boundaries, int(pipeline.smoke_days))
    output = _fresh(pipeline.path("base_samples"))
    with measure("cpu") as resources:
        sampled, eligible = prepare_sample(
            str(train),
            days,
            pipeline.frozen,
            pipeline.plan(),
            pipeline.preprocessing,
            pipeline.airports,
            output,
            pipeline.fixed,
        )
    rows = sum(
        pq.ParquetFile(path).metadata.num_rows
        for path in output.glob("block-*/*.parquet")
    )
    _discard_intermediate(output)
    artifacts.write_json(
        output / "sample.json",
        {
            "files": [Path(path).relative_to(output).as_posix() for path in sampled],
            "days": len(days),
            "eligible": eligible,
            "labelled_rows": rows,
            "sampled_rows": _rows(sampled),
            "resources": resources,
        },
    )


def base_features(pipeline):
    """Engineer the 217 frozen features of the 2022-2023 coreset."""
    summary = read_json(pipeline.path("base_samples", "sample.json"))
    train = load_published_splits(pipeline.splits_manifest, names=("train",))["train"]
    output = pipeline.path("base_features")
    if output.exists():
        shutil.rmtree(output)
    with measure("cpu") as resources:
        enrich_sample(
            str(train),
            [pipeline.path("base_samples", name) for name in summary["files"]],
            pipeline.frozen,
            pipeline.plan(),
            pipeline.preprocessing,
            pipeline.airports,
            output,
        )
    artifacts.write_json(output / "resources.json", resources)


def rounds_sample(pipeline):
    """Add the training rounds to the coreset with the configured strategy.

    ``incremental`` keeps the 2022-2023 coreset and adds a class-stratified
    Leverage sample of ``coreset.fraction`` of the mature training-round
    flights, like each block of the fixed retraining; ``append`` adds them all.
    """
    settings = pipeline.settings["coreset"]
    strategy = settings["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(f"coreset.strategy must be one of {sorted(STRATEGIES)}")
    fraction = float(settings["fraction"]) if strategy == "incremental" else 1.0
    summary = read_json(pipeline.path("rounds.json"))
    flights = pd.read_parquet(pipeline.path("rounds.parquet"))
    flights = flights[flights["split"].eq("train")]
    base = read_json(pipeline.path("base_samples", "sample.json"))
    base_files = [pipeline.path("base_samples", name) for name in base["files"]]
    output = _fresh(pipeline.path("round_samples"))
    replay = pipeline.replay(pipeline.sampling_names())
    days = output / "days"
    days.mkdir()
    with measure("cpu") as resources:
        paths = []
        for day, group in flights.groupby("FL_DATE"):
            group = group.sort_values("raw_position")
            frame = labelled_day(
                replay, pd.Timestamp(day), positions=group["raw_position"].to_numpy()
            )
            frame[TARGET_COLUMN] = _codes(group["label"])
            path = days / f"{pd.Timestamp(day).date()}.parquet"
            frame.to_parquet(path, index=False)
            paths.append(path)
        # Training rounds mature at the held-out start, like V and T in the fixed run.
        sampled, eligible = supplement(
            paths,
            base_files,
            pipeline.frozen["catalog"]["original"],
            pd.Timestamp(summary["cutoff"]).tz_localize("UTC"),
            base["labelled_rows"],
            output / "coreset",
            pipeline.fixed,
            sampling_features=pipeline.frozen["sampling_features"],
            fraction=fraction,
        )
    added = sampled[len(base_files) :]
    _discard_intermediate(output)
    artifacts.write_json(
        output / "sample.json",
        {
            "files": [Path(path).relative_to(output).as_posix() for path in added],
            "strategy": strategy,
            "fraction": fraction,
            "eligible": eligible,
            "sampled_rows": _rows(added),
            "resources": resources,
        },
    )


def rounds_features(pipeline):
    """Engineer the 217 features of the sampled rounds, with the rounds' labels."""
    summary = read_json(pipeline.path("round_samples", "sample.json"))
    flights = pd.read_parquet(pipeline.path("rounds.parquet"))
    output = pipeline.path("round_features")
    if output.exists():
        shutil.rmtree(output)
    with measure("cpu") as resources:
        enrich_sample(
            pipeline.context_files(),
            [pipeline.path("round_samples", name) for name in summary["files"]],
            pipeline.frozen,
            pipeline.plan(),
            pipeline.preprocessing,
            pipeline.airports,
            output,
        )
        for path in sorted(output.glob("*.parquet")):
            frame = pd.read_parquet(path)
            day = flights[flights["FL_DATE"].eq(pd.Timestamp(path.stem))]
            labels = frame["raw_position"].map(day.set_index("raw_position")["label"])
            if labels.isna().any():
                raise ValueError(f"Sampled flights without a round label: {path.name}")
            frame[TARGET_COLUMN] = _codes(labels)
            frame.to_parquet(path, index=False)
    artifacts.write_json(output / "resources.json", resources)


def train(pipeline):
    """One fit on the base and round features; rates freeze at the held-out start."""
    from importlib.metadata import version

    from src.models.train import fit_bundle, validate_fixed

    validate_fixed(pipeline.config, pipeline.frozen)
    if version("scikit-learn") != pipeline.fixed["serving_sklearn_version"]:
        raise ValueError(
            "Training scikit-learn must match serving. Install "
            "docker/requirements-training.txt in the training environment."
        )
    summary = read_json(pipeline.path("rounds.json"))
    features = [
        *sorted(pipeline.path("base_features").glob("*.parquet")),
        *sorted(pipeline.path("round_features").glob("*.parquet")),
    ]
    output = _fresh(pipeline.model_dir / "candidate")
    stages = {}
    bundle, digest, rows, cost = fit_bundle(
        features,
        pipeline.frozen,
        pipeline.plan(end=summary["cutoff"]),
        pipeline.fixed,
        pipeline.config_path,
        pipeline.airports,
        output,
        stages,
    )
    artifacts.write_json(
        output / "train.json",
        {
            "bundle_sha256": digest,
            "train_rows": rows,
            "feature_files": len(features),
            "fit": cost,
            "stages": stages,
        },
    )


def evaluate(pipeline):
    """Score the candidate on the held-out rounds, as DVC metrics."""
    summary = read_json(pipeline.path("rounds.json"))
    flights = pd.read_parquet(pipeline.path("rounds.parquet"))
    holdout = flights[flights["split"].eq("holdout")]
    candidate = pipeline.model_dir / "candidate"
    with measure("cpu") as resources:
        result = evaluate_holdout(pipeline, candidate / "bundle", holdout, summary)
    artifacts.write_json(
        pipeline.model_dir / "holdout.json",
        {
            **result,
            "bundle_sha256": read_json(candidate / "train.json")["bundle_sha256"],
            "period": holdout_period(summary),
            "rounds_sha256": summary["sha256"],
            "smoke_request": smoke_request(holdout),
            "resources": resources,
        },
    )


def evaluate_holdout(pipeline, bundle, holdout, summary):
    """The same held-out flights and labels for the candidate and the champion."""
    return evaluate_bundle(
        Path(bundle),
        pipeline.context_files(),
        None,
        holdout_period(summary),
        batch_size=pipeline.fixed["batch_size"],
        threads=pipeline.fixed["threads"],
        targets=holdout_targets(holdout),
    )


def _rows(paths):
    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


STAGES = {
    "splits": splits,
    "months": months,
    "context": context,
    "rounds": rounds,
    "base_sample": base_sample,
    "base_features": base_features,
    "rounds_sample": rounds_sample,
    "rounds_features": rounds_features,
    "train": train,
    "evaluate": evaluate,
}


# ------------------------------------------------------------ registration


def dvc_versions(lock_path):
    """sha256 of dvc.lock and the DVC md5 of every stage dependency and output."""
    lock = yaml.safe_load(Path(lock_path).read_text(encoding="utf-8"))
    hashes = {}
    for stage in lock.get("stages", {}).values():
        for entry in [*stage.get("deps", []), *stage.get("outs", [])]:
            if "md5" in entry:
                hashes[entry["path"]] = entry["md5"]
    return {
        "dvc_lock_sha256": artifacts.file_identity(lock_path)["sha256"],
        "md5": dict(sorted(hashes.items())),
    }


def _tag(key):
    """An MLflow tag key: alphanumerics, ``_ - . /`` and spaces, at most 250 chars."""
    return re.sub(r"[^A-Za-z0-9_\-. /]", "_", key)[:250]


def evaluate_control(pipeline, version, holdout, summary):
    """Score a registered version on the held-out rounds, outside the promotion
    rule. With the fixed retraining of the same base coreset as control, the
    candidate differs from it only by the training rounds."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    name = pipeline.config["mlflow"]["registered_model_name"]
    model = client.get_model_version(name, str(version))
    digest = model.tags.get("bundle_sha256")
    if not digest:
        raise ValueError(f"Control version {version} has no feature bundle")
    bundle = Path(client.download_artifacts(model.run_id, "model/artifacts/bundle"))
    artifacts.verify_bundle(bundle, digest)
    result = evaluate_holdout(pipeline, bundle, holdout, summary)
    return {
        "version": str(model.version),
        "run_id": model.run_id,
        "bundle_sha256": digest,
        "coreset_sha256": model.tags.get("coreset_sha256"),
        "macro_f1": result["macro_f1"],
        "support": result["support"],
        "population_sha256": result["population_sha256"],
    }


def register(pipeline, *, promotion="dry-run", profile="full", output=None):
    """Register the candidate in MLflow and apply the promotion rule on the
    held-out rounds: the champion is replayed over the same flights and labels."""
    import mlflow

    from src.models.tracking import (
        check_server,
        coreset_sha256,
        register_fixed_candidate,
    )
    from src.models.train import verification_rows

    if profile not in ("full", "smoke"):
        raise ValueError("Profile must be full or smoke")
    if profile == "smoke" and promotion == "apply":
        raise ValueError("A smoke run cannot apply the promotion rule")
    if (pipeline.smoke_days is not None) != (profile == "smoke"):
        raise ValueError(
            "continuous_training.smoke_days must be set exactly for a smoke profile"
        )
    lock = Path(pipeline.settings["dvc_lock"])
    if not lock.is_file():
        raise FileNotFoundError(f"{lock} is missing: run dvc repro first")
    versions = dvc_versions(lock)
    rounds_md5 = versions["md5"].get(pipeline.rounds_input.as_posix())
    if rounds_md5 is None:
        raise ValueError(f"{lock} does not record {pipeline.rounds_input}")
    summary = read_json(pipeline.path("rounds.json"))
    holdout_result = read_json(pipeline.model_dir / "holdout.json")
    candidate = pipeline.model_dir / "candidate"
    trained = read_json(candidate / "train.json")
    bundle, digest = candidate / "bundle", trained["bundle_sha256"]
    artifacts.verify_bundle(bundle, digest)
    if holdout_result["bundle_sha256"] != digest:
        raise ValueError("The held-out metrics belong to another candidate")
    flights = pd.read_parquet(pipeline.path("rounds.parquet"))
    if (
        artifacts.file_identity(pipeline.path("rounds.parquet"))["sha256"]
        != summary["sha256"]
    ):
        raise ValueError("rounds.parquet differs from the evaluated rounds")
    holdout = flights[flights["split"].eq("holdout")]
    base = read_json(pipeline.path("base_samples", "sample.json"))
    added = read_json(pipeline.path("round_samples", "sample.json"))
    stages = {
        "rounds": summary["resources"],
        "base_sampling": base["resources"],
        "base_engineering": read_json(pipeline.path("base_features", "resources.json")),
        "rounds_sampling": added["resources"],
        "rounds_engineering": read_json(
            pipeline.path("round_features", "resources.json")
        ),
        **trained["stages"],
        "evaluation": holdout_result["resources"],
    }
    output = Path(
        output
        or Path(pipeline.settings["registry_dir"])
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    validation = {
        key: value
        for key, value in holdout_result.items()
        if key not in ("smoke_request", "resources", "period", "bundle_sha256")
    }
    report = {
        "output": str(output),
        "pipeline": "continuous",
        "profile": profile,
        "promotion_mode": promotion,
        "fit": trained["fit"],
        "train_rows": trained["train_rows"],
        "eligible": base["eligible"] + added["eligible"],
        "validation": validation,
        "holdout": {**holdout_period(summary), **summary["holdout"]},
        "rounds": summary,
        "coreset": {k: added[k] for k in ("strategy", "fraction", "sampled_rows")},
        "validation_sha256": summary["sha256"],
        "train_sha256": artifacts.file_identity(
            load_published_splits(pipeline.splits_manifest, names=("train",))["train"]
        )["sha256"],
        "split_manifest_sha256": artifacts.file_identity(pipeline.splits_manifest)[
            "sha256"
        ],
        "frozen_sha256": artifacts.file_identity(pipeline.fixed["winner_config"])[
            "sha256"
        ],
        "data_version": rounds_md5,
        "dvc": versions,
        "provenance": artifacts.provenance(pipeline.config_path),
        "feature_semantics": FEATURE_SEMANTICS,
        "bundle_sha256": digest,
        "stages": stages,
    }
    artifacts.write_json(output / "report.json", report)
    artifacts.write_json(output / "dvc-versions.json", versions)
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI")
        or pipeline.config["mlflow"]["tracking_uri"]
    )
    check_server(mlflow.get_tracking_uri())
    base_coreset = coreset_sha256(pipeline.path("base_samples"))
    control_tags = {"base_coreset_sha256": base_coreset}
    if pipeline.settings.get("control_version") is not None:
        control = evaluate_control(
            pipeline, pipeline.settings["control_version"], holdout, summary
        )
        if control["population_sha256"] != validation["population_sha256"]:
            raise ValueError("Candidate and control evaluation populations differ")
        control["same_base_coreset"] = control["coreset_sha256"] == base_coreset
        report["control"] = control
        artifacts.write_json(output / "control.json", control)
        control_tags.update(
            {
                "control.version": control["version"],
                "control.same_base_coreset": str(control["same_base_coreset"]),
            }
        )
    rounds_dvc = Path(str(pipeline.rounds_input.parent) + ".dvc")
    extra = [
        (lock, "dvc"),
        (Path("dvc.yaml"), "dvc"),
        (output / "dvc-versions.json", "dvc"),
        *([(rounds_dvc, "dvc")] if rounds_dvc.is_file() else []),
        (pipeline.path("rounds.json"), "data"),
        (pipeline.model_dir / "holdout.json", "evaluation"),
        *([(output / "control.json", "evaluation")] if "control" in report else []),
    ]
    features = sorted(pipeline.path("base_features").glob("*.parquet"))
    report["registry"] = register_fixed_candidate(
        pipeline.config,
        output,
        bundle,
        digest,
        report,
        lambda incumbent: evaluate_holdout(pipeline, incumbent, holdout, summary),
        promotion=promotion,
        alias="staging" if profile == "full" else "smoke-test",
        profile=profile,
        verification_rows=verification_rows(features, bundle),
        strategy="continuous",
        experiment=pipeline.settings["experiment_name"],
        samples=[pipeline.path("base_samples"), pipeline.path("round_samples")],
        tags={
            "data.version": rounds_md5,
            "data.rounds_md5": rounds_md5,
            "data.rounds_sha256": summary["sha256"],
            "data.holdout_start": summary["cutoff"],
            "data.holdout_end": summary["end"],
            "dvc.lock_sha256": versions["dvc_lock_sha256"],
            **{_tag(f"dvc.md5.{path}"): md5 for path, md5 in versions["md5"].items()},
            **control_tags,
        },
        params={
            "pipeline": "continuous",
            "sampling_method": f"incremental-leverage+rounds-{added['strategy']}",
            "rounds_fraction": added["fraction"],
            "rounds_train_flights": summary["train"]["flights"],
            "rounds_sampled_flights": added["sampled_rows"],
            "holdout_days": summary["holdout"]["days"],
            "holdout_flights": summary["holdout"]["flights"],
        },
        extra_artifacts=extra,
        version_tags={
            "data_version": rounds_md5,
            "dvc_lock_sha256": versions["dvc_lock_sha256"],
            "smoke_request": json.dumps(
                holdout_result["smoke_request"], separators=(",", ":")
            ),
        },
    )
    if "control" in report:
        mlflow.MlflowClient().log_metric(
            report["registry"]["run_id"],
            "control_macro_f1",
            report["control"]["macro_f1"],
        )
    artifacts.write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=[*STAGES, "register"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--promotion", choices=["disabled", "dry-run", "apply"], default="dry-run"
    )
    parser.add_argument("--profile", choices=["full", "smoke"], default="full")
    parser.add_argument("--output-dir", help="register: new report directory")
    args = parser.parse_args(argv)
    pipeline = Pipeline(args.config)
    if args.stage != "register":
        STAGES[args.stage](pipeline)
        return None
    report = register(
        pipeline, promotion=args.promotion, profile=args.profile, output=args.output_dir
    )
    print(json.dumps({"output": report["output"], "registry": report["registry"]}))
    return report


if __name__ == "__main__":
    main()
