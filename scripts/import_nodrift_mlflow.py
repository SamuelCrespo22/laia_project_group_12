"""Import the existing No-Drift study and refits without running training."""

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

CLASSES = ("on_time", "moderate_delay", "severe_delay")
SHARED = (
    "frozen.json",
    "summary.json",
    "prepared.json",
    "feature_catalog.json",
    "study-inputs.json",
)
REFIT = (
    "model.joblib",
    "fit.json",
    "transform.json",
    "route_delay_rate.parquet",
    "airline_delay_rate.parquet",
)
STUDY_FILES = (
    "study.sqlite3",
    "study-inputs.json",
    "fold-1-total-gain.json",
    "fold-2-total-gain.json",
    "fold-2-recovered.json",
)
MODEL_NAME = "laia-delay-severity"
BASELINE = "baseline-no-drift"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_study(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Invalid Optuna snapshot")
        study = dict(db.execute("SELECT * FROM studies").fetchone())
        study["version"] = dict(db.execute("SELECT * FROM version_info").fetchone())
        study["directions"] = [
            dict(row) for row in db.execute("SELECT * FROM study_directions")
        ]
        trials = []
        for row in db.execute("SELECT * FROM trials ORDER BY number"):
            trial = dict(row)
            identity = (row["trial_id"],)
            for name in ("user", "system"):
                query = f"SELECT key, value_json FROM trial_{name}_attributes WHERE trial_id = ?"
                trial[name] = {
                    key: json.loads(value) for key, value in db.execute(query, identity)
                }
            trial["parameters"] = [
                dict(item)
                for item in db.execute(
                    "SELECT param_name, param_value, distribution_json FROM trial_params WHERE trial_id = ?",
                    identity,
                )
            ]
            for item in trial["parameters"]:
                item["distribution"] = json.loads(item.pop("distribution_json"))
            for name in ("values", "intermediate_values"):
                query = f"SELECT * FROM trial_{name} WHERE trial_id = ?"
                trial[name] = [dict(item) for item in db.execute(query, identity)]
            trials.append(trial)
    return study, trials


def scalars(mapping, prefix=""):
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from scalars(value, name)
        elif isinstance(value, (str, bool, int, float)):
            yield name, value


def time_ms(value, timezone):
    if not value or timezone is None:
        return None
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone)
    return round(stamp.timestamp() * 1000)


def experiment(client, name):
    existing = client.get_experiment_by_name(name)
    return existing.experiment_id if existing else client.create_experiment(name)


def run_for(client, experiment_id, key, name, tags=None, start=None):
    matches = client.search_runs(
        [experiment_id], f"tags.nodrift_import_key = '{key}'", max_results=2
    )
    if len(matches) > 1:
        raise ValueError(f"Duplicate runs for {key}")
    if matches:
        return matches[0]
    return client.create_run(
        experiment_id,
        run_name=name,
        start_time=start,
        tags={"nodrift_import_key": key, **(tags or {})},
    )


def log_values(client, run, params, metrics, timestamp):
    params = {name: str(value) for name, value in params.items()}
    for name in set(params) & set(run.data.params):
        if params[name] != run.data.params[name]:
            raise ValueError(f"Recorded parameter differs: {run.info.run_id}/{name}")
    for name in set(metrics) & set(run.data.metrics):
        if metrics[name] != run.data.metrics[name]:
            raise ValueError(f"Recorded metric differs: {run.info.run_id}/{name}")
    client.log_batch(
        run.info.run_id,
        params=[
            Param(name, value)
            for name, value in params.items()
            if name not in run.data.params
        ],
        metrics=[
            Metric(name, value, timestamp, 0)
            for name, value in metrics.items()
            if name not in run.data.metrics and math.isfinite(value)
        ],
    )


def complete(client, run, end=None):
    client.set_terminated(run.info.run_id, end_time=end)
    client.set_tag(run.info.run_id, "nodrift_import_complete", "true")


def import_study(client, root, study, trials, timezone):
    experiment_id = experiment(client, "laia/nodrift/optuna-joint")
    key = hashlib.sha256(study["study_name"].encode()).hexdigest()
    parent = run_for(client, experiment_id, key, study["study_name"])
    parent_id = parent.info.run_id
    inputs = read_json(root / "study-inputs.json")
    client.log_dict(parent_id, study, "study/study.json")
    for name in STUDY_FILES:
        client.log_artifact(parent_id, str(root / name), "study")
    trial_ids = {}
    for trial in trials:
        number = trial["number"]
        attrs = trial["user"]
        start = time_ms(trial["datetime_start"], timezone)
        end = time_ms(trial["datetime_complete"], timezone)
        run = run_for(
            client,
            experiment_id,
            f"{key}-{number}",
            f"trial-{number:03d}",
            {
                "mlflow.parentRunId": parent_id,
                "optuna.study": study["study_name"],
                "optuna.trial_number": str(number),
                "optuna.state": trial["state"],
                "optuna.reference": str(attrs.get("reference", False)).lower(),
            },
            start,
        )
        run_id = run.info.run_id
        trial_ids[number] = run_id
        if run.data.tags.get("nodrift_import_complete") == "true" and (
            run.data.tags.get("optuna.state") == trial["state"]
        ):
            continue
        client.set_tag(run_id, "optuna.state", trial["state"])
        config = dict(scalars(attrs.get("configuration", {})))
        config.update(
            seed=inputs["seed"],
            feature_selection=inputs["ranking"],
            coreset_fraction=0.05,
        )
        metrics = {}
        if trial["datetime_complete"] and trial["datetime_start"]:
            metrics["duration_seconds"] = (
                datetime.fromisoformat(trial["datetime_complete"])
                - datetime.fromisoformat(trial["datetime_start"])
            ).total_seconds()
        if trial["values"] and trial["values"][0]["value"] is not None:
            metrics["validation_macro_f1_mean"] = trial["values"][0]["value"]
        for fold in attrs.get("fold_results", []):
            prefix = f"fold.{fold['fold']}"
            metrics.update(scalars(fold["metrics"], prefix))
            metrics.update(scalars(fold["fit"], f"{prefix}.fit"))
            metrics.update(scalars(fold["evaluation"], f"{prefix}.evaluation"))
            metrics[f"{prefix}.train_rows"] = fold["train_rows"]
            client.log_dict(run_id, fold, f"folds/fold-{fold['fold']}.json")
        log_values(client, run, config, metrics, end or start or run.info.start_time)
        client.log_dict(run_id, trial, "trial.json")
        complete(client, run, end)
    complete(client, parent)
    return trial_ids


def make_package(root, base, overlay, refit, destination, freeze_at, requirements):
    destination.mkdir()
    for name in SHARED:
        shutil.copyfile(root / name, destination / name)
    for name in (*REFIT, *(("test.json",) if refit == "tr_v" else ())):
        shutil.copyfile(root / refit / name, destination / name)
    for name in ("sampling.json", "indices.npy"):
        source = root / refit / name
        if source.is_file():
            shutil.copyfile(source, destination / name)
    shutil.copyfile(requirements, destination / "model-requirements.txt")
    for archive in (base, overlay):
        with ZipFile(archive) as source:
            for name in source.namelist():
                entry = Path(name)
                if entry.is_absolute() or ".." in entry.parts:
                    raise ValueError(f"Unsafe bundle entry: {name}")
                if (
                    entry.suffix == ".py"
                    or name.startswith("configs/")
                    or name
                    in (
                        "data/interim/feature-selection-airports.dat",
                        "data/processed/temporal_split_manifest.json",
                    )
                ):
                    target = destination / "training_source" / entry
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(name))
    frozen = read_json(destination / "frozen.json")
    if len(frozen["features"]) != 217 or len(set(frozen["features"])) != 217:
        raise ValueError("Invalid 217-feature manifest")
    airports = (
        destination / "training_source/data/interim/feature-selection-airports.dat"
    )
    if sha256(airports) != read_json(destination / "prepared.json")["airports"]:
        raise ValueError("Airport snapshot does not match the experiment")
    manifest = {
        "format": 1,
        "refit": refit,
        "selection_trial": frozen["trial"],
        "features": frozen["features"],
        "class_order": list(CLASSES),
        "class_thresholds_minutes": [15, 60],
        "rate_freeze_at": freeze_at,
        "input_dtype": "float32",
        "output": "class and raw predict_proba by class",
        "training_bundles": {
            archive.name: sha256(archive) for archive in (base, overlay)
        },
        "training_versions_confirmed": {"scikit-learn": "1.6.1", "xgboost": "3.2.0"},
        "files": {
            p.relative_to(destination).as_posix(): sha256(p)
            for p in sorted(destination.rglob("*"))
            if p.is_file()
        },
    }
    write_json(destination / "manifest.json", manifest)
    return manifest


class FrozenNodrift(mlflow.pyfunc.PythonModel):
    """Score only the model's already-computed, named feature matrix."""

    def load_context(self, context):
        bundle = Path(context.artifacts["bundle"])
        self.manifest = json.loads(
            (bundle / "manifest.json").read_text(encoding="utf-8")
        )
        with (bundle / "model.joblib").open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != self.manifest["files"]["model.joblib"]:
            raise ValueError("Frozen model digest does not match manifest")
        self.estimator = joblib.load(bundle / "model.joblib")
        self.estimator.named_steps["model"].set_params(device="cpu")

    def predict(self, context, model_input, params=None):
        features = self.manifest["features"]
        matrix = np.ascontiguousarray(
            model_input.loc[:, features].to_numpy(dtype=np.float32)
        )
        probabilities = self.estimator.predict_proba(matrix)
        classes = np.asarray(self.manifest["class_order"])
        output = pd.DataFrame(probabilities, columns=[f"p_{name}" for name in classes])
        output.insert(0, "prediction", classes[probabilities.argmax(axis=1)])
        return output


def signature(features):
    return ModelSignature(
        Schema([ColSpec("float", name) for name in features]),
        Schema(
            [
                ColSpec("string", "prediction"),
                *[ColSpec("float", f"p_{name}") for name in CLASSES],
            ]
        ),
    )


def register_baseline(client, run_id, digest):
    try:
        registered = client.get_registered_model(MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        registered = client.create_registered_model(MODEL_NAME)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    matches = [
        v
        for v in versions
        if v.run_id == run_id and v.tags.get("bundle_sha256") == digest
    ]
    if len(matches) > 1:
        raise ValueError("Duplicate registered baseline versions")
    current = registered.aliases.get(BASELINE)
    if current and (not matches or str(current) != str(matches[0].version)):
        raise ValueError(f"{BASELINE} already points to version {current}")
    version = (
        matches[0]
        if matches
        else client.create_model_version(
            MODEL_NAME,
            client.get_run(run_id).info.artifact_uri.rstrip("/") + "/model",
            run_id,
            tags={"bundle_sha256": digest, "training_strategy": "no_drift"},
        )
    )
    if current is None:
        client.set_registered_model_alias(MODEL_NAME, BASELINE, version.version)
    return version.version


def import_refits(client, root, base, overlay, trial_id, requirements):
    summary = read_json(root / "summary.json")
    experiment_id = experiment(client, "laia/nodrift/final-refit")
    refit_key = sha256(root / "summary.json")
    tags = {"selection_run_id": trial_id, "selection_trial": str(summary["trial"])}
    parent = run_for(client, experiment_id, refit_key, "final-refit", tags)
    children = {
        name: run_for(
            client,
            experiment_id,
            f"{refit_key}-{name}",
            name,
            {
                **tags,
                "mlflow.parentRunId": parent.info.run_id,
            },
        )
        for name in ("tr_v", "tr_v_t")
    }
    for name, run in children.items():
        run_id = run.info.run_id
        report = summary[name]
        cutoff = (
            report["test"]["test_window"][0] + "T00:00:00+00:00"
            if name == "tr_v"
            else report["cutoff_utc"]
        )
        with tempfile.TemporaryDirectory() as working:
            scratch = Path(working)
            bundle = scratch / "bundle"
            manifest = make_package(
                root, base, overlay, name, bundle, cutoff, requirements
            )
            digest = sha256(bundle / "manifest.json")
            if run.data.tags.get("nodrift_import_complete") == "true":
                if run.data.tags.get("bundle_sha256") != digest:
                    raise ValueError(f"Previously imported bundle differs: {name}")
            else:
                metrics = dict(scalars(report["fit"], "fit"))
                if name == "tr_v":
                    metrics.update(scalars(report["test"]["metrics"], "test"))
                    metrics.update(
                        scalars(report["test"]["evaluation"], "test.evaluation")
                    )
                params = {
                    "rows": report["rows"],
                    "eligible": report["eligible"],
                    "rate_freeze_at": cutoff,
                }
                log_values(client, run, params, metrics, run.info.start_time)
                model = scratch / "model"
                mlflow.pyfunc.save_model(
                    str(model),
                    python_model=FrozenNodrift(),
                    artifacts={"bundle": str(bundle)},
                    signature=signature(manifest["features"]),
                    pip_requirements=str(requirements),
                )
                client.log_artifacts(run_id, str(model), "model")
                client.set_tag(run_id, "bundle_sha256", digest)
                complete(client, run)
        if name == "tr_v_t":
            client.set_tag(run_id, "evaluation_run_id", children["tr_v"].info.run_id)
            version = register_baseline(client, run_id, digest)
    complete(client, parent)
    return version


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("data/interim/laia-nodrift-incremental-colab.zip"),
    )
    parser.add_argument(
        "--overlay", type=Path, default=Path("data/interim/laia-final-refit.zip")
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path("configs/nodrift-mlflow-requirements.txt"),
    )
    parser.add_argument("--tracking-uri", default=mlflow.get_tracking_uri())
    parser.add_argument(
        "--source-timezone", help="IANA timezone for offset-naive source timestamps"
    )
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    study, trials = read_study(args.source / "study.sqlite3")
    frozen = read_json(args.source / "frozen.json")
    completed = [trial for trial in trials if trial["state"] == "COMPLETE"]
    winner = max(completed[:70], key=lambda trial: trial["values"][0]["value"])
    fold = next(
        result
        for result in winner["user"]["fold_results"]
        if result["fold"] == frozen["fold"]
    )
    if (
        winner["number"] != frozen["trial"]
        or fold["features"] != frozen["features"]
        or winner["user"]["configuration"] != frozen["parameters"]
        or winner["values"][0]["value"] != frozen["validation_macro_f1"]
    ):
        raise ValueError("Frozen refit does not match its selection trial")
    print(
        json.dumps(
            {
                "study": study["study_name"],
                "trials": len(trials),
                "complete": len(completed),
                "folds": sum(len(t["user"].get("fold_results", [])) for t in trials),
                "winner": winner["number"],
                "snapshot_sha256": sha256(args.source / "study.sqlite3"),
            }
        )
    )
    if args.inventory_only:
        return
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    timezone = ZoneInfo(args.source_timezone) if args.source_timezone else None
    trials = import_study(client, args.source, study, trials, timezone)
    version = import_refits(
        client,
        args.source,
        args.base,
        args.overlay,
        trials[winner["number"]],
        args.requirements,
    )
    print(f"Registered {MODEL_NAME}/{version} as {BASELINE}")


if __name__ == "__main__":
    sys.exit(main())
