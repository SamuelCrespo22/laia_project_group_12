"""Optuna search over the frozen configuration's hyperparameters (Issue #84).

It runs inside the training pipeline, after the coreset is sampled and
engineered and before the final fit, identically in Docker and in Colab:

* **Data.** The engineered coreset is split in time at
  ``training.tuning.validation_start``, one of the inner sampling boundaries.
  Trials fit on the sampled flights before it and are scored on the sampled
  flights from it on, with rates and vocabularies frozen at the boundary. The
  default, 2023-02-15, is the start of T: the training rows matured before it,
  as in the historical ``tr_v`` refit. The official validation split is never
  used to choose; it only scores the final candidate and the champion.
* **Search.** ``experiments.optimize`` with a seeded TPE sampler, over the
  ``training.tuning.search_space`` declarations (the format of
  ``configs/experimental_optimization.yaml``). Trial 0 is the frozen winner,
  so the chosen parameters never score below it on the tuning split.
* **Tracking.** The study is one MLflow run; each trial is a nested run with
  its parameters, metrics, timing and state.
* **Persistence.** The study lives in SQLite. After every trial the database
  is uploaded to the study run, so ``--resume-study <run id>`` continues it
  from MLflow, in Docker or Colab, once the data, coreset, features and search
  space are confirmed to be the same.

The final model is then fitted on the whole coreset with the best trial's
parameters by the pipeline's ordinary fit, and registered as a nested run of
the study.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.models import artifacts
from src.models.coreset import FoldData
from src.models.evaluation import evaluate_precomputed, measure
from src.models.factory import fit_precomputed

STUDY_FILE = "study.db"
ARTIFACT_DIR = "tuning"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_space(space, base):
    """Only XGBoost parameters and the class weighting are searched, and the
    space names every frozen XGBoost parameter: ``suggest`` rebuilds the
    family from the space, so a missing one would silently become XGBoost's
    default. Fix a value with ``{type: categorical, choices: [value]}``."""
    allowed = {f"xgb.{name}" for name in base["xgb"]} | {"class_weight"}
    unknown = set(space) - allowed
    missing = {f"xgb.{name}" for name in base["xgb"]} - set(space)
    if unknown or missing:
        raise ValueError(
            "The tuning space must cover exactly the frozen XGBoost parameters "
            f"(unknown: {sorted(unknown)}, missing: {sorted(missing)})"
        )


def split_features(features, start):
    """Engineered day files before ``start`` (fit) and from it on (scoring)."""
    start = pd.Timestamp(start)
    train = [path for path in features if pd.Timestamp(path.stem) < start]
    validation = [path for path in features if pd.Timestamp(path.stem) >= start]
    if not train or not validation:
        raise ValueError(f"The tuning split at {start.date()} leaves a side empty")
    return train, validation


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: value}


def trial_metrics(validation, fit, scoring):
    metrics = {
        f"tuning_{name}": validation[name]
        for name in ("macro_f1", "log_loss", "accuracy", "balanced_accuracy")
    }
    if validation.get("macro_roc_auc_ovr") is not None:
        metrics["tuning_macro_roc_auc_ovr"] = validation["macro_roc_auc_ovr"]
    for name, row in validation["per_class"].items():
        metrics[f"tuning_f1_{name}"] = row["f1"]
    metrics["tuning_support"] = validation["support"]
    metrics["fit_seconds"] = fit["seconds"]
    metrics["fit_rss_peak_bytes"] = fit["rss_peak_bytes"]
    metrics["scoring_seconds"] = scoring["seconds"]
    return metrics


class StudyRun:
    """The study's MLflow run, its nested trial runs and the study database."""

    def __init__(self, client, run_id):
        self.client = client
        self.run_id = run_id
        self.experiment_id = client.get_run(run_id).info.experiment_id

    @classmethod
    def create(cls, experiment, name, tags, params):
        from mlflow.entities import Param
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        found = client.get_experiment_by_name(experiment)
        experiment_id = (
            found.experiment_id if found else client.create_experiment(experiment)
        )
        run = client.create_run(
            experiment_id,
            run_name=f"optuna-{name}",
            tags={"optuna.role": "study", "optuna.study_name": name, **tags},
        )
        client.log_batch(
            run.info.run_id,
            params=[Param(key, str(value)) for key, value in params.items()],
        )
        return cls(client, run.info.run_id)

    @classmethod
    def download(cls, run_id, directory):
        """The study run and its database; the run is not modified."""
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        run = client.get_run(run_id)
        if run.data.tags.get("optuna.role") != "study":
            raise ValueError(f"MLflow run {run_id} is not an Optuna study run")
        path = client.download_artifacts(
            run_id, f"{ARTIFACT_DIR}/{STUDY_FILE}", str(directory)
        )
        return cls(client, run_id), Path(path)

    def activate(self, resumed_by):
        """Mark the study run active again, for the trials of this session."""
        self.client.update_run(self.run_id, status="RUNNING")
        self.client.set_tag(self.run_id, "optuna.last_session", resumed_by)
        # Trials of an interrupted session never reached their end state.
        for child in self.client.search_runs(
            [self.experiment_id],
            f"tags.mlflow.parentRunId = '{self.run_id}' "
            "and attributes.status = 'RUNNING'",
        ):
            self.client.set_terminated(child.info.run_id, "FAILED")

    def start_trial(self, trial, candidate, study_name, threads):
        from mlflow.entities import Param

        reference = bool(trial.user_attrs.get("reference"))
        run = self.client.create_run(
            self.experiment_id,
            run_name=f"trial-{trial.number:03d}",
            tags={
                "mlflow.parentRunId": self.run_id,
                "optuna.role": "trial",
                "optuna.study_name": study_name,
                "optuna.trial_number": str(trial.number),
                "optuna.reference": str(reference),
                "resources.threads": str(threads),
            },
        )
        self.client.log_batch(
            run.info.run_id,
            params=[
                Param(key, str(value)) for key, value in _flatten(candidate).items()
            ],
        )
        return run.info.run_id

    def end_trial(self, run_id, metrics=None):
        from mlflow.entities import Metric

        if metrics is None:
            self.client.set_terminated(run_id, "FAILED")
            return
        now = int(time.time() * 1000)
        self.client.log_batch(
            run_id,
            metrics=[
                Metric(key, float(value), now, 0) for key, value in metrics.items()
            ],
        )
        self.client.set_terminated(run_id, "FINISHED")

    def snapshot(self, database, study):
        """Upload a consistent copy of the database and the trial table."""
        import optuna

        complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        with TemporaryDirectory() as temporary:
            copy = Path(temporary) / STUDY_FILE
            source, target = sqlite3.connect(database), sqlite3.connect(copy)
            try:
                source.backup(target)
            finally:
                source.close()
                target.close()
            self.client.log_artifact(self.run_id, str(copy), ARTIFACT_DIR)
            table = Path(temporary) / "trials.csv"
            study.trials_dataframe().to_csv(table, index=False)
            self.client.log_artifact(self.run_id, str(table), ARTIFACT_DIR)
        if complete:
            self.client.log_metric(
                self.run_id,
                "best_tuning_macro_f1",
                study.best_value,
                step=len(complete),
            )
            self.client.log_metric(
                self.run_id, "complete_trials", len(complete), step=len(complete)
            )

    def finish(self, status="FINISHED", tags=None):
        for key, value in (tags or {}).items():
            self.client.set_tag(self.run_id, key, str(value))
        self.client.set_terminated(self.run_id, status)


def tune(
    features,
    frozen,
    settings,
    options,
    directory,
    *,
    identity,
    trials,
    study_name=None,
    experiment=None,
    resume_run=None,
    run_tags=None,
):
    """Run (or resume) the study and return its summary with the best parameters.

    ``identity`` names the data the study is valid for (split, coreset and
    configuration hashes, profile); a resumed study must have the same one.
    ``experiment`` is the MLflow experiment, or None without tracking.
    ``resume_run`` is the MLflow run id of the study to continue. The study run
    stays active for the final candidate; the caller finishes it.
    """
    import optuna

    from src.models.experiments import optimize

    space = options["search_space"]
    base = frozen["parameters"]
    validate_space(space, base)
    identity = {
        **identity,
        "objective": "tuning_macro_f1",
        "validation_start": str(options["validation_start"]),
        "seed": settings["seed"],
        "search_space_sha256": digest(space),
        "base_parameters_sha256": digest(base),
    }
    directory.mkdir(parents=True, exist_ok=False)
    tracker = None
    if resume_run is not None:
        if experiment is None:
            raise ValueError("A study resumes from MLflow, so it needs tracking")
        tracker, downloaded = StudyRun.download(resume_run, directory / "download")
        shutil.copyfile(downloaded, directory / STUDY_FILE)
    database = directory / STUDY_FILE
    storage = f"sqlite:///{database.resolve().as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=settings["seed"])
    if resume_run is not None:
        names = optuna.study.get_all_study_names(storage)
        if len(names) != 1:
            raise ValueError(f"Expected one study in the database, found {names}")
        study = optuna.load_study(study_name=names[0], storage=storage, sampler=sampler)
        stored = study.user_attrs.get("identity", {})
        changed = sorted(
            key
            for key in set(stored) | set(identity)
            if stored.get(key) != identity.get(key)
        )
        if changed:
            raise ValueError(
                "The study was run on other data or settings; it cannot resume "
                f"(differs: {', '.join(changed)})"
            )
        tracker.activate(
            (run_tags or {}).get("training.platform", "unknown")
            + time.strftime(" %Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
    else:
        name = study_name or time.strftime("fixed-%Y%m%dT%H%M%SZ", time.gmtime())
        study = optuna.create_study(
            study_name=name, storage=storage, sampler=sampler, direction="maximize"
        )
        study.set_user_attr("identity", identity)
        if experiment is not None:
            tracker = StudyRun.create(
                experiment,
                name,
                {
                    **(run_tags or {}),
                    **{f"study.{key}": str(value) for key, value in identity.items()},
                },
                {
                    "sampler": "TPESampler",
                    "seed": settings["seed"],
                    "objective": "tuning_macro_f1 (maximize)",
                    "validation_start": options["validation_start"],
                    "base_trial": frozen["trial"],
                },
            )
            tracker.client.log_text(
                tracker.run_id,
                json.dumps(space, indent=2, sort_keys=True),
                f"{ARTIFACT_DIR}/search_space.json",
            )
    name = study.study_name

    train, validation = split_features(features, options["validation_start"])
    (directory / "fold").mkdir()
    fold = FoldData(
        train,
        validation,
        frozen["catalog"]["original"],
        directory / "fold",
        settings["batch_size"],
        freeze_at=str(options["validation_start"]),
    )
    loaded = fold.load_into_ram(
        frozen["features"], reserve_bytes=settings["memory_reserve_mb"] * 1024**2
    )

    def evaluate(asked, candidates):
        values = []
        for trial, candidate in zip(asked, candidates):
            run = tracker and tracker.start_trial(
                trial, candidate, name, settings["threads"]
            )
            try:
                model, fit = fit_precomputed(
                    fold,
                    frozen["features"],
                    candidate,
                    {"seed": settings["seed"], "device": "cpu"},
                    settings["threads"],
                )
                with measure("cpu") as scoring:
                    result, _ = evaluate_precomputed(
                        model, fold, frozen["features"], "cpu"
                    )
                del model
            except BaseException:
                if tracker:
                    tracker.end_trial(run, None)
                raise
            metrics = trial_metrics(result, fit, scoring)
            trial.set_user_attr("metrics", metrics)
            if tracker:
                trial.set_user_attr("mlflow_run_id", run)
                tracker.end_trial(run, metrics)
            values.append(result["macro_f1"])
        return values

    def after_batch(current):
        if tracker:
            tracker.snapshot(database, current)

    try:
        optimize(
            study,
            space,
            base,
            evaluate,
            trials,
            enqueue_base=True,
            after_batch=after_batch,
        )
    except BaseException:
        if tracker:
            tracker.snapshot(database, study)
            tracker.finish("FAILED")
        raise
    finally:
        fold.resident = None
    states = optuna.trial.TrialState
    best = study.best_trial
    reference = next(
        (
            trial
            for trial in study.get_trials(states=(states.COMPLETE,))
            if trial.user_attrs.get("reference")
        ),
        None,
    )
    summary = {
        "study_name": name,
        "study_run_id": tracker and tracker.run_id,
        "resumed_from": resume_run,
        "database": database.as_posix(),
        "trials_requested": trials,
        "trials_complete": len(study.get_trials(states=(states.COMPLETE,))),
        "trials_failed": len(study.get_trials(states=(states.FAIL,))),
        "best_trial": best.number,
        "best_tuning_macro_f1": best.value,
        "reference_tuning_macro_f1": reference and reference.value,
        "parameters": best.user_attrs["configuration"],
        "identity": identity,
        "tuning_rows": {
            "train": loaded["train_rows"],
            "validation": loaded["validation_rows_in_ram"],
        },
    }
    artifacts.write_json(directory / "summary.json", summary)
    return summary, tracker


def tuned_configuration(frozen, summary):
    """The frozen configuration with the study's best parameters."""
    return {
        **frozen,
        "parameters": summary["parameters"],
        # The study is named in the run's tags; the name (a time by default)
        # stays out of the parameters, so equivalent runs log equal ones.
        "trial": f"optuna#{summary['best_trial']}",
        "validation_macro_f1": summary["best_tuning_macro_f1"],
    }


def defined_configuration(frozen, path):
    """The frozen configuration with XGBoost parameters read from ``path``.

    The file is a YAML or JSON mapping of XGBoost parameters, optionally under
    ``xgb``; parameters it leaves out keep their frozen values."""
    import yaml

    raw = Path(path).read_bytes()
    values = yaml.safe_load(raw) or {}
    values = values.get("xgb", values)
    unknown = set(values) - set(frozen["parameters"]["xgb"])
    if not values or unknown:
        raise ValueError(
            f"{path} must map frozen XGBoost parameters (unknown: {sorted(unknown)})"
        )
    parameters = {
        **frozen["parameters"],
        "xgb": {**frozen["parameters"]["xgb"], **values},
    }
    sha = hashlib.sha256(raw).hexdigest()
    return {**frozen, "parameters": parameters, "trial": f"file:{sha[:12]}"}, sha
