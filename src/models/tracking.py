"""MLflow experiment tracking and model registry for training runs (Issue #6).

Each execution is a parent run with one nested run per candidate, in an experiment
named after the training mode. The selected candidate becomes a new registered
version with the ``staging`` alias, and takes the ``champion`` alias when it beats
the Dummy reference and the current champion on validation Macro F1.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Optional

import joblib
import mlflow
import numpy as np
import pandas as pd
import requests
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.pyfunc.model import PythonModel
from mlflow.tracking import MlflowClient
from mlflow.types.schema import ColSpec, Schema

from src.data.contract import SPECS
from src.data.preprocessor import CLASSES
from src.models import artifacts

MODE_EXPERIMENTS = {
    "baseline": "baseline",
    "ablations": "ablations",
    "sequential": "search",
}
STAGING_ALIAS = "staging"
CHAMPION_ALIAS = "champion"
# Small airports give unstable scores, so they do not define the worst subgroup.
MIN_SUBGROUP_SUPPORT = 100
PINNED_PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib")
SUBGROUPS = {"OP_UNIQUE_CARRIER": "carrier", "ORIGIN": "origin"}
SOURCE_DIRECTORY = Path(__file__).resolve().parents[1]
CANDIDATE_FILES = ("config.json", "metrics.json", "cv.json", "manifest.json")
# Integers are declared as doubles because optional columns can hold NaN.
SIGNATURE_TYPES = {
    "int": "double",
    "float": "double",
    "code": "string",
    "text": "string",
    "date": "datetime",
}


@dataclass(frozen=True)
class TrackingConfig:
    tracking_uri: str
    experiment_base: str
    registered_model: str


def load_tracking_config(config: dict) -> Optional[TrackingConfig]:
    """Tracking settings, or None when disabled. The environment overrides the URI."""
    if not config["training"].get("tracking", {}).get("enabled", False):
        return None
    settings = config["mlflow"]
    return TrackingConfig(
        os.environ.get("MLFLOW_TRACKING_URI") or settings["tracking_uri"],
        settings["experiment_name"],
        settings["registered_model_name"],
    )


def check_server(tracking_uri: str) -> None:
    """Fail before training starts when the MLflow server cannot be reached."""
    if not tracking_uri.startswith("http"):
        return
    try:
        requests.get(
            f"{tracking_uri.rstrip('/')}/health", timeout=10
        ).raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"MLflow server unreachable at {tracking_uri}: {error}"
        ) from error


def experiment_name(base: str, mode: str) -> str:
    if mode not in MODE_EXPERIMENTS:
        raise ValueError(f"Unknown experiment mode: {mode}")
    return f"{base}/{MODE_EXPERIMENTS[mode]}"


def decide_promotion(candidate_f1, dummy_f1, current, validation_sha256):
    """Apply the promotion rule. ``current`` is None or the champion's f1 and hash."""
    if dummy_f1 is not None and candidate_f1 <= dummy_f1:
        return False, f"Macro F1 {candidate_f1:.6f} does not beat Dummy {dummy_f1:.6f}"
    if current is None:
        return True, "First champion"
    if current["validation_sha256"] != validation_sha256:
        return False, "Champion was evaluated on different validation data"
    if candidate_f1 <= current["macro_f1"]:
        return False, (
            f"Macro F1 {candidate_f1:.6f} does not beat champion "
            f"{current['macro_f1']:.6f}"
        )
    return True, f"Macro F1 {candidate_f1:.6f} beats {current['macro_f1']:.6f}"


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: str(value)}


def _metrics(result):
    validation = result["validation"]
    metrics = {
        "cv_macro_f1": result["cv_macro_f1"],
        "cv_log_loss": result["cv_log_loss"],
        "fit_seconds": validation["fit_seconds"],
        "inference_seconds": validation["inference_seconds"],
        "model_bytes": validation["model_bytes"],
    }
    for name in ("macro_f1", "log_loss", "accuracy", "balanced_accuracy"):
        metrics[f"val_{name}"] = validation[name]
    for class_name, row in validation["per_class"].items():
        for name in ("f1", "precision", "recall"):
            metrics[f"val_{name}_{class_name}"] = row[name]
    for column, label in SUBGROUPS.items():
        scores = [
            group["macro_f1"]
            for group in validation["subgroups"][column].values()
            if group["support"] >= MIN_SUBGROUP_SUPPORT
        ]
        if scores:
            metrics[f"val_worst_macro_f1_{label}"] = min(scores)
            metrics[f"val_median_macro_f1_{label}"] = median(scores)
    return metrics


def _classification_report(validation):
    lines = [f"{'class':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"]
    for name, row in validation["per_class"].items():
        lines.append(
            f"{name:<16}{row['precision']:>10.4f}{row['recall']:>10.4f}"
            f"{row['f1']:>10.4f}{row['support']:>10d}"
        )
    lines += [
        "",
        f"macro_f1: {validation['macro_f1']:.6f}",
        f"accuracy: {validation['accuracy']:.6f}",
        f"balanced_accuracy: {validation['balanced_accuracy']:.6f}",
        f"log_loss: {validation['log_loss']:.6f}",
    ]
    return "\n".join(lines) + "\n"


def _confusion_matrix(validation):
    classes = validation["class_order"]
    rows = [",".join(["actual \\ predicted", *classes])]
    for name, counts in zip(classes, validation["confusion_matrix"]):
        rows.append(",".join([name, *map(str, counts)]))
    return "\n".join(rows) + "\n"


def _tags(snapshot, mode):
    provenance = snapshot["provenance"]
    commit = provenance["git_commit"] or "unknown"
    return {
        "mode": mode,
        "git_commit": commit,
        "git_dirty": str(provenance["git_dirty"]),
        "mlflow.source.git.commit": commit,
        "data.train_sha256": snapshot["splits"]["train"]["sha256"],
        "data.validation_sha256": snapshot["splits"]["validation"]["sha256"],
        "data.split_manifest_sha256": snapshot["split_manifest"]["sha256"],
    }


def model_signature(columns) -> ModelSignature:
    """Input schema from the data contract, which knows the optional columns."""
    return ModelSignature(
        inputs=Schema(
            [
                ColSpec(
                    type=SIGNATURE_TYPES[SPECS[column].kind],
                    name=column,
                    required=SPECS[column].request == "required",
                )
                for column in columns
                if column in SPECS
            ]
        ),
        outputs=Schema([ColSpec(type="string")]),
    )


def _log_candidate(result, directory, filename, serialization, snapshot, columns, tags):
    """Log one candidate; returns its model type, used by the promotion rule."""
    effective = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    experiment = effective["training"]["experiments"][0]
    folds = json.loads((directory / "cv.json").read_text(encoding="utf-8"))
    validation = result["validation"]

    mlflow.set_tags(tags)
    mlflow.log_params(_flatten({k: v for k, v in experiment.items() if k != "name"}))
    mlflow.log_metrics(_metrics(result))
    for fold in folds:
        mlflow.log_metric("cv_fold_macro_f1", fold["metrics"]["macro_f1"], fold["fold"])
    for name in CANDIDATE_FILES:
        mlflow.log_artifact(str(directory / name))
    mlflow.log_artifact(str(directory / filename))
    mlflow.log_text(_classification_report(validation), "classification_report.txt")
    mlflow.log_text(_confusion_matrix(validation), "confusion_matrix.csv")

    model = artifacts.load_model(directory / filename, serialization)
    versions = snapshot["provenance"]["versions"]
    mlflow.sklearn.log_model(
        model,
        name="model",
        # MLflow 3 defaults to skops, which rejects our own transformer classes
        # unless every type is listed. cloudpickle is the MLflow 2 behaviour;
        # serving loads pipeline.joblib, which is pickle-based as well.
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        signature=model_signature(columns),
        pip_requirements=[
            f"{package}=={versions[package]}"
            for package in PINNED_PACKAGES
            if versions.get(package)
        ],
        code_paths=[str(SOURCE_DIRECTORY)],
    )
    return experiment["model"]


def _current_champion(client, name):
    version = client.get_registered_model(name).aliases.get(CHAMPION_ALIAS)
    if version is None:
        return None
    run = client.get_run(client.get_model_version(name, version).run_id)
    return {
        "version": version,
        "macro_f1": run.data.metrics["val_macro_f1"],
        "validation_sha256": run.data.tags["data.validation_sha256"],
    }


def register_and_promote(tracking, run_id, candidate_f1, dummy_f1, validation_sha256):
    """Register a selected run as ``staging`` and apply the promotion rule."""
    name = tracking.registered_model
    client = MlflowClient(tracking.tracking_uri)
    # MLflow 3 stores the model as a LoggedModel of the run, not as a run artifact.
    model_id = client.get_run(run_id).outputs.model_outputs[0].model_id
    version = mlflow.register_model(f"models:/{model_id}", name).version
    client.set_registered_model_alias(name, STAGING_ALIAS, version)
    promoted, reason = decide_promotion(
        candidate_f1,
        dummy_f1,
        _current_champion(client, name),
        validation_sha256,
    )
    if promoted:
        client.set_registered_model_alias(name, CHAMPION_ALIAS, version)
    client.set_model_version_tag(name, version, "promotion", reason)
    return {
        "registered_model": name,
        "version": str(version),
        "promoted_to_champion": promoted,
        "promotion_reason": reason,
    }


def log_training(tracking, config, output, report, snapshot, columns):
    """Log a completed training run and register its selected candidate."""
    settings = config["training"]
    mode = settings.get("mode", "baseline")
    serialization = settings.get("serialization", "joblib")
    filename = artifacts.model_filename(serialization)
    tags = _tags(snapshot, mode)
    mlflow.set_tracking_uri(tracking.tracking_uri)
    name = experiment_name(tracking.experiment_base, mode)
    mlflow.set_experiment(name)

    run_ids, dummy_scores = {}, []
    with mlflow.start_run(run_name=Path(output).name) as parent:
        mlflow.set_tags({**tags, "selected_candidate": report["selected"]})
        mlflow.log_params(
            {
                "mode": mode,
                "seed": settings["seed"],
                "sample_size": settings.get("sample_size"),
                "cv_splits": settings["cv_splits"],
                "threads": settings["threads"],
            }
        )
        mlflow.log_dict(report, "summary.json")
        for result in report["results"]:
            with mlflow.start_run(run_name=result["name"], nested=True) as child:
                run_ids[result["name"]] = child.info.run_id
                model_type = _log_candidate(
                    result,
                    Path(output) / result["name"],
                    filename,
                    serialization,
                    snapshot,
                    columns,
                    tags,
                )
            if model_type == "dummy":
                dummy_scores.append(result["validation"]["macro_f1"])
        selected = next(r for r in report["results"] if r["name"] == report["selected"])
        mlflow.log_metrics(
            {
                "selected_cv_macro_f1": selected["cv_macro_f1"],
                "selected_val_macro_f1": selected["validation"]["macro_f1"],
            }
        )
        if "test" in report:
            mlflow.log_metrics(
                {
                    "test_macro_f1": report["test"]["macro_f1"],
                    "test_log_loss": report["test"]["log_loss"],
                }
            )
        registry = register_and_promote(
            tracking,
            run_ids[report["selected"]],
            selected["validation"]["macro_f1"],
            max(dummy_scores) if dummy_scores else None,
            tags["data.validation_sha256"],
        )
        mlflow.set_tags(
            {
                "registered_version": registry["version"],
                "promotion": registry["promotion_reason"],
            }
        )
    return {"experiment": name, "run_id": parent.info.run_id, **registry}


class FrozenFeatureModel(PythonModel):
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


def feature_signature(features):
    return ModelSignature(
        Schema([ColSpec("float", name) for name in features]),
        Schema(
            [
                ColSpec("string", "prediction"),
                *[ColSpec("float", f"p_{name}") for name in CLASSES],
            ]
        ),
    )


PROMOTION_MODES = ("disabled", "dry-run", "apply")


def _validation_metrics(validation):
    metrics = {
        f"val_{name}": validation[name]
        for name in ("macro_f1", "accuracy", "balanced_accuracy", "log_loss")
    }
    metrics["val_support"] = validation["support"]
    metrics["dummy_macro_f1"] = validation["dummy_macro_f1"]
    for class_name, row in validation["per_class"].items():
        for name in ("f1", "precision", "recall", "support"):
            metrics[f"val_{name}_{class_name}"] = row[name]
    return metrics


def _stage_metrics(report):
    """Elapsed seconds and peak RSS of every measured stage of the fixed run."""
    metrics = {}
    for stage in report.get("stages", {}):
        for key, value in report["stages"][stage].items():
            if value is not None:
                metrics[f"stage.{stage}.{key}"] = value
    for key, value in report["fit"].items():
        if isinstance(value, (int, float)) and value is not None:
            metrics[f"fit.{key}"] = value
    return metrics


def coreset_sha256(samples):
    """One identifier over every persisted coreset position file, in path order.

    ``samples`` is one directory, or a list of them hashed in the given order."""
    digest = hashlib.sha256()
    for index, root in enumerate(
        [samples] if isinstance(samples, (str, Path)) else samples
    ):
        root = Path(root)
        for path in sorted(root.rglob("*.npy")):
            name = path.relative_to(root).as_posix()
            digest.update((name if index == 0 else f"{index}/{name}").encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_registered_model(name, alias, bundle, rows, log_path=None):
    """Load the version behind ``alias`` from the Registry and predict ``rows``.

    The predictions must equal those of the local bundle estimator, so the
    Registry copy is the model that was trained and evaluated. ``log_path``
    stores the predicted classes and probabilities in the active run, so runs
    from different environments can be compared row by row.
    """
    loaded = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    remote = loaded.predict(rows)
    local = FrozenFeatureModel()
    local.load_context(type("Context", (), {"artifacts": {"bundle": str(bundle)}})())
    expected = local.predict(None, rows)
    if not remote["prediction"].equals(expected["prediction"]) or not np.allclose(
        remote.drop(columns="prediction").to_numpy(),
        expected.drop(columns="prediction").to_numpy(),
    ):
        raise RuntimeError("Registry model predictions differ from the local bundle")
    if log_path is not None:
        mlflow.log_text(remote.to_csv(index=False, float_format="%.9g"), log_path)
    return {
        "uri": f"models:/{name}@{alias}",
        "rows": len(rows),
        "prediction_counts": remote["prediction"].value_counts().to_dict(),
    }


def environment_tags(provenance):
    """Run and version tags naming the training image and its locked environment."""
    environment = provenance.get("environment") or {}
    names = {
        "platform": "training.platform",
        "python": "env.python",
        "branch": "git.branch",
        "image": "docker.image",
        "image_digest": "docker.image_digest",
        "image_id": "docker.image_id",
        "base_image": "docker.base_image",
        "lock_sha256": "env.lock_sha256",
    }
    return {tag: environment[key] for key, tag in names.items() if environment.get(key)}


def register_fixed_candidate(
    config,
    output,
    bundle,
    digest,
    report,
    evaluate,
    *,
    promotion="dry-run",
    alias=STAGING_ALIAS,
    profile="full",
    verification_rows=None,
    strategy="fixed",
    experiment=None,
    samples=None,
    tags=None,
    params=None,
    extra_artifacts=(),
    version_tags=None,
    parent_run_id=None,
):
    """Stage the candidate, then compare the resolved incumbent on the same rows.

    ``promotion`` is ``disabled`` (no comparison), ``dry-run`` (evaluate the
    champion on the candidate's population and report the decision without
    touching the ``champion`` alias) or ``apply`` (move ``champion`` on success).

    The fixed retraining uses the defaults. Continuous training passes its
    ``strategy`` and ``experiment``, the coreset ``samples`` directories, extra
    run ``tags`` and ``params`` (overriding the fixed ones), ``extra_artifacts``
    as (path, artifact directory) pairs and ``version_tags`` for the version.
    ``parent_run_id`` nests the candidate's run, e.g. under its Optuna study.
    """
    if promotion not in PROMOTION_MODES:
        raise ValueError(f"Promotion mode must be one of {PROMOTION_MODES}")
    if promotion == "apply" and (alias != STAGING_ALIAS or profile != "full"):
        raise ValueError("Only a full run registered as staging may be promoted")
    tracking = config["mlflow"]
    name = tracking["registered_model_name"]
    client = MlflowClient()
    experiment = experiment or config["training"]["fixed"]["experiment_name"]
    if profile != "full":
        experiment += f"/{profile}"
    mlflow.set_experiment(experiment)
    try:
        registered = client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        registered = client.create_registered_model(name)
    incumbent = registered.aliases.get("champion")
    frozen = json.loads((bundle / "frozen.json").read_text())
    samples = [Path(path) for path in (samples or [output / "samples"])]
    coreset = coreset_sha256(samples)
    lineage = environment_tags(report["provenance"])
    nesting = {} if parent_run_id is None else {"mlflow.parentRunId": parent_run_id}
    with mlflow.start_run(
        run_name=f"{strategy}-retraining-{profile}", tags=nesting
    ) as run:
        mlflow.set_tags(
            {
                "training_strategy": strategy,
                "run_profile": profile,
                "promotion_mode": promotion,
                "bundle_sha256": digest,
                "coreset_sha256": coreset,
                "data.train_sha256": report["train_sha256"],
                "data.validation_sha256": report["validation_sha256"],
                "data.population_sha256": report["validation"]["population_sha256"],
                "data.split_manifest_sha256": report.get("split_manifest_sha256", ""),
                "config.frozen_sha256": report["frozen_sha256"],
                "git.commit": report["provenance"]["git_commit"] or "unknown",
                "mlflow.source.git.commit": report["provenance"]["git_commit"]
                or "unknown",
                "feature_semantics": report["feature_semantics"],
                "champion_at_start": str(incumbent),
                **lineage,
                **(tags or {}),
            }
        )
        mlflow.log_params(
            {
                **frozen["parameters"]["xgb"],
                "seed": config["training"]["seed"],
                "features": len(frozen["features"]),
                "sampling_features": len(frozen["sampling_features"]),
                "sampling_fraction": 0.05,
                "sampling_method": "incremental-leverage",
                "sampling_boundaries": ",".join(
                    config["training"]["fixed"]["sampling_boundaries"]
                ),
                "selection_trial": frozen["trial"],
                "class_weight": frozen["parameters"]["class_weight"],
                "device": "cpu",
                "threads": config["training"]["fixed"]["threads"],
                "train_rows": report["train_rows"],
                "eligible_rows": report["eligible"],
                "profile": profile,
                **(params or {}),
            }
        )
        mlflow.log_metrics(
            {**_validation_metrics(report["validation"]), **_stage_metrics(report)}
        )
        mlflow.log_text(
            _classification_report(report["validation"]),
            "evaluation/classification_report.txt",
        )
        mlflow.log_text(
            _confusion_matrix(report["validation"]), "evaluation/confusion_matrix.csv"
        )
        mlflow.log_dict(
            {"features": frozen["features"]}, "features/selected_features.json"
        )
        mlflow.log_dict(
            {"features": frozen["sampling_features"]},
            "features/sampling_features.json",
        )
        mlflow.log_artifact(
            str(bundle / "training_source/configs/config.yaml"), "config"
        )
        mlflow.log_artifact(config["training"]["fixed"]["winner_config"], "config")
        mlflow.log_artifact(str(output / "report.json"))
        for path, directory in extra_artifacts:
            mlflow.log_artifact(str(path), directory)
        for root in samples:
            # One folder per sample directory, so their sample.json files coexist.
            prefix = "sampling" if len(samples) == 1 else f"sampling/{root.name}"
            for path in sorted(root.rglob("*")):
                if path.suffix in {".json", ".npy"}:
                    mlflow.log_artifact(
                        str(path),
                        (
                            prefix + "/" + path.parent.relative_to(root).as_posix()
                        ).rstrip("/."),
                    )
        with TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model"
            # MLflow refuses links that leave the bundle, such as DVC's symlink
            # cache; copytree stores the files they point to.
            copy = shutil.copytree(bundle, Path(temporary) / "bundle")
            mlflow.pyfunc.save_model(
                str(model_path),
                python_model=FrozenFeatureModel(),
                artifacts={"bundle": str(copy)},
                signature=feature_signature(frozen["features"]),
                pip_requirements=str(copy / "model-requirements.txt"),
                code_paths=["src"],
            )
            client.log_artifacts(run.info.run_id, str(model_path), "model")
        candidate = client.create_model_version(
            name,
            run.info.artifact_uri.rstrip("/") + "/model",
            run.info.run_id,
            tags={
                "bundle_sha256": digest,
                "training_strategy": strategy,
                "run_profile": profile,
                "coreset_sha256": coreset,
                "git.commit": report["provenance"]["git_commit"] or "unknown",
                **lineage,
                **(version_tags or {}),
            },
        )
        if candidate.status != "READY":
            raise RuntimeError("Candidate is not ready")
        client.set_registered_model_alias(name, alias, candidate.version)
        if str(client.get_model_version_by_alias(name, alias).version) != str(
            candidate.version
        ):
            raise RuntimeError(f"{alias} alias readback differs")
        result = {
            "registered_model": name,
            "experiment": experiment,
            "version": str(candidate.version),
            "alias": alias,
            "promoted": False,
            "promotion_mode": promotion,
            "run_id": run.info.run_id,
            "reason": "Promotion disabled",
            "champion_at_start": None if incumbent is None else str(incumbent),
        }
        if verification_rows is not None:
            result["verification"] = verify_registered_model(
                name,
                alias,
                bundle,
                verification_rows,
                log_path="registry/verification_predictions.csv",
            )
            mlflow.log_dict(result["verification"], "registry/verification.json")
        if promotion == "disabled":
            return result
        current = None
        if incumbent is not None:
            active = client.get_model_version(name, incumbent)
            if not active.tags.get("bundle_sha256"):
                result["reason"] = "Incumbent requires a compatible feature bundle"
                return result
            path = client.download_artifacts(active.run_id, "model/artifacts/bundle")
            artifacts.verify_bundle(Path(path), active.tags["bundle_sha256"])
            comparison = evaluate(Path(path))
            artifacts.write_json(output / "champion-evaluation.json", comparison)
            mlflow.log_artifact(str(output / "champion-evaluation.json"))
            if (
                comparison["population_sha256"]
                != report["validation"]["population_sha256"]
            ):
                raise ValueError(
                    "Candidate and incumbent evaluation populations differ"
                )
            current = {
                "macro_f1": comparison["macro_f1"],
                "validation_sha256": report["validation_sha256"],
            }
        passed, reason = decide_promotion(
            report["validation"]["macro_f1"],
            report["validation"]["dummy_macro_f1"],
            current,
            report["validation_sha256"],
        )
        result["reason"] = reason
        result["comparison"] = {
            "population_sha256": report["validation"]["population_sha256"],
            "support": report["validation"]["support"],
            "candidate_macro_f1": report["validation"]["macro_f1"],
            "dummy_macro_f1": report["validation"]["dummy_macro_f1"],
            "champion_version": None if incumbent is None else str(incumbent),
            "champion_macro_f1": current and current["macro_f1"],
            "would_promote": passed,
            "reason": reason,
        }
        mlflow.log_dict(result["comparison"], "promotion/comparison.json")
        if current is not None:
            mlflow.log_metric("champion_macro_f1", current["macro_f1"])
        mlflow.set_tag("promotion_would_pass", str(passed))
        if promotion == "dry-run":
            result["reason"] = f"Dry-run: {reason}"
            client.set_model_version_tag(
                name, candidate.version, "promotion_dry_run", reason
            )
            if client.get_registered_model(name).aliases.get("champion") != incumbent:
                raise RuntimeError("Champion changed during a dry-run comparison")
            return result
        if client.get_registered_model(name).aliases.get("champion") != incumbent:
            raise RuntimeError("Champion changed during comparison; promotion aborted")
        if passed:
            client.set_registered_model_alias(name, "champion", candidate.version)
            if str(client.get_model_version_by_alias(name, "champion").version) != str(
                candidate.version
            ):
                raise RuntimeError("Champion readback differs")
            result["promoted"] = True
        client.set_model_version_tag(name, candidate.version, "promotion", reason)
        return result
