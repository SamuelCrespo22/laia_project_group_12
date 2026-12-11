"""Framework-neutral experiment orchestration over the documented strategy contract."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    TimeSeriesSplit,
)
from sklearn.model_selection import cross_validate as sklearn_cross_validate
from threadpoolctl import threadpool_info, threadpool_limits

from src.data.preprocessor import CLASSES
from src.data.temporal_split import load_published_splits, load_split_config
from src.models import artifacts
from src.models.dataset import eligible_training_days as eligible_training_days
from src.models.dataset import prepare_split, prepared_batches
from src.models.evaluation import EvaluationAccumulator, evaluate
from src.models.factory import create_model
from src.models.tracking import check_server, load_tracking_config, log_training


def expanding_folds(X, n_splits):
    """Expanding windows over unique days, never split a day across partitions."""
    days = np.array(sorted(pd.to_datetime(X["FL_DATE"]).dt.normalize().unique()))
    if n_splits < 2 or len(days) < n_splits + 1:
        raise ValueError("Insufficient unique training days for temporal CV")
    dates = pd.to_datetime(X["FL_DATE"]).dt.normalize()
    for train, validation in TimeSeriesSplit(n_splits=n_splits).split(days):
        yield (
            np.flatnonzero(dates.isin(days[train])),
            np.flatnonzero(dates.isin(days[validation])),
        )


def temporal_blocks(train_path, cv_splits, batch_size, *, days=None):
    """Use the existing fold builder with all eligible days in published train."""
    if days is None:
        days = eligible_training_days(train_path, batch_size)
    calendar = pd.DataFrame({"FL_DATE": days})
    for train, validation in expanding_folds(calendar, cv_splits):
        yield tuple(
            (calendar.FL_DATE.iloc[indices[0]], calendar.FL_DATE.iloc[indices[-1]])
            for indices in (train, validation)
        )


def _fit(experiment, preprocessing, seed, threads, X, y):
    if set(y) != set(CLASSES):
        raise ValueError("Every training partition must contain all target classes")
    model, order = create_model(experiment, preprocessing, seed, threads, CLASSES)
    with threadpool_limits(limits=threads):
        start = time.perf_counter()
        model.fit(X, y)
        duration = time.perf_counter() - start
        pools = threadpool_info()
    return model, tuple(model.classes_), duration, pools


def _evaluate(model, order, X, y, metadata, threads=1):
    with threadpool_limits(limits=threads):
        start = time.perf_counter()
        predictions, probabilities = model.predict(X), model.predict_proba(X)
        duration = time.perf_counter() - start
    metrics = evaluate(y, predictions, probabilities, order, metadata)
    metrics["inference_seconds"] = duration
    return metrics


def cross_validate(experiment, preprocessing, seed, threads, X, y, metadata, folds):
    """The single CV implementation used by baselines, ablations and A/B/C."""
    for a, _ in folds:
        if set(y.iloc[a]) != set(CLASSES):
            raise ValueError("Every training partition must contain all target classes")
    model, _ = create_model(experiment, preprocessing, seed, threads, CLASSES)
    reports = []

    def scoring(estimator, rows, labels):
        metrics = _evaluate(
            estimator,
            estimator.classes_,
            rows,
            labels,
            metadata.loc[rows.index],
            threads,
        )
        reports.append(metrics)
        return {"macro_f1": metrics["macro_f1"], "neg_log_loss": -metrics["log_loss"]}

    with threadpool_limits(limits=threads):
        scores = sklearn_cross_validate(
            model, X, y, cv=folds, scoring=scoring, n_jobs=1, error_score="raise"
        )
        pools = threadpool_info()
    results = [
        {
            "fold": number,
            "train_rows": len(a),
            "validation_rows": len(b),
            "train_end": str(X.iloc[a].FL_DATE.max()),
            "validation_start": str(X.iloc[b].FL_DATE.min()),
            "fit_seconds": float(scores["fit_time"][number]),
            "native_pools": pools,
            "metrics": reports[number],
        }
        for number, (a, b) in enumerate(folds)
    ]
    return {
        "cv_macro_f1": float(np.mean([f["metrics"]["macro_f1"] for f in results])),
        "cv_log_loss": float(np.mean([f["metrics"]["log_loss"] for f in results])),
        "folds": results,
    }


def _evaluate_split(model, order, path, period, preprocessing, settings):
    accumulator = EvaluationAccumulator(order)
    duration = 0.0
    counts = {"raw": 0, "eligible": 0, "used": 0, "classes": {c: 0 for c in CLASSES}}
    with threadpool_limits(limits=settings["threads"]):
        for X, y, metadata, raw_rows in prepared_batches(
            path,
            period,
            preprocessing,
            settings.get("evaluation_batch_size", 50000),
            (settings["history_column"],) if settings.get("history_column") else (),
        ):
            counts["raw"] += raw_rows
            if not len(y):
                continue
            start = time.perf_counter()
            predictions, probabilities = model.predict(X), model.predict_proba(X)
            duration += time.perf_counter() - start
            accumulator.update(y, predictions, probabilities, metadata)
            counts["eligible"] += len(y)
            counts["used"] += len(y)
            for c in CLASSES:
                counts["classes"][c] += int(y.eq(c).sum())
    metrics = accumulator.result()
    metrics["inference_seconds"] = duration
    return metrics, counts


def _run(
    config,
    config_path,
    preprocessing,
    output_dir,
    snapshot,
    final_test=False,
    tracking=None,
):
    settings = config["training"]
    serialization = settings.get("serialization", "joblib")
    filename = artifacts.model_filename(serialization)
    seed, threads = settings["seed"], settings["threads"]
    if threads < 1:
        raise ValueError("threads must be positive")
    paths = snapshot["paths"]
    boundaries = load_split_config(config_path)
    data = {
        "train": prepare_split(
            paths["train"],
            boundaries["train"],
            preprocessing,
            settings.get("sample_size"),
            seed,
            settings.get("read_batch_size", 50000),
            settings.get("memory_budget_mb", 1024),
            (settings["history_column"],) if settings.get("history_column") else (),
        )
    }
    X, y, _, _ = data["train"]
    folds = list(expanding_folds(X, settings["cv_splits"]))
    mode = settings.get("mode", "baseline")
    cache = {}
    output = Path(output_dir)
    reference_name = None
    search_records = []

    def score(candidate):
        return cross_validate(
            candidate, preprocessing, seed, threads, X, y, data["train"][2], folds
        )

    if mode == "baseline":
        experiments = settings["experiments"]
    elif mode == "ablations":
        experiments = ablations(settings["ablations"])
        reference_name = experiments[0]["name"]
    elif mode == "sequential":
        experiments = []

        def record(result):
            search_records.append(result)
            artifacts.write_json(output / "search.json", search_records)

        search_settings = settings["search"]
        references = search_settings["references"]
        if not references or set(references) - {"logistic", "lightgbm"}:
            raise ValueError("Search references must be logistic and/or lightgbm")
        for name, reference in references.items():
            if reference["model"] != name:
                raise ValueError("Search reference model does not match its key")
            best, _ = sequential(
                reference,
                search_settings,
                preprocessing,
                X,
                y,
                folds,
                seed,
                threads,
                record,
            )
            best["name"] = name + "_selected"
            experiments.append(best)
            cache[best["name"]] = score(best)
    else:
        raise ValueError(f"Unknown experiment mode: {mode}")
    names = [e["name"] for e in experiments]
    if not names or len(set(names)) != len(names):
        raise ValueError("Experiment names must be nonempty and unique")
    if any(
        Path(name).name != name or name in (".", "..") or "/" in name or "\\" in name
        for name in names
    ):
        raise ValueError("Experiment names must be plain directory names")
    results = []
    for experiment in experiments:
        directory = output / experiment["name"]
        directory.mkdir()
        artifacts.write_json(directory / "status.json", {"state": "running"})
        cv = cache.get(experiment["name"])
        if cv is None:
            cv = score(experiment)
        fold_results = cv["folds"]
        model, order, duration, pools = _fit(
            experiment, preprocessing, seed, threads, X, y
        )
        metrics, validation_counts = _evaluate_split(
            model,
            order,
            paths["validation"],
            boundaries["validation"],
            preprocessing,
            settings,
        )
        metrics["fit_seconds"] = duration
        size = artifacts.save_model(model, directory / filename, serialization)
        # Pipeline inspection belongs to artifact export, outside orchestration.
        diagnostics = artifacts.training_diagnostics(model, X)
        metrics.update(diagnostics)
        metrics["model_bytes"] = size
        summary = {
            "name": experiment["name"],
            "cv_macro_f1": cv["cv_macro_f1"],
            "cv_log_loss": cv["cv_log_loss"],
            "validation": metrics,
        }
        results.append(summary)
        effective = copy.deepcopy(config)
        resolved = artifacts.describe_pipeline(model)
        actual_experiment = copy.deepcopy(experiment)
        if "params" in resolved:
            actual_experiment["params"] = resolved["params"]
        effective["training"]["experiments"] = [actual_experiment]
        effective["resolved_model"] = resolved
        effective["resource_limits"] = {"native_threads": threads, "fit_pools": pools}
        artifacts.write_json(directory / "config.json", effective)
        artifacts.write_json(directory / "metrics.json", metrics)
        artifacts.write_json(directory / "cv.json", fold_results)
        artifacts.write_json(
            directory / "manifest.json",
            {
                **snapshot["provenance"],
                "state": "completed",
                "native_thread_limit": threads,
                "native_pools": pools,
                "seed": seed,
                "serialization": serialization,
                "model_bytes": size,
                "class_order": list(order),
                "splits": snapshot["splits"],
                "split_manifest": snapshot["split_manifest"],
                "counts": {"train": data["train"][3], "validation": validation_counts},
                "fit_seconds": duration,
                "inference_seconds": metrics["inference_seconds"],
            },
        )
        artifacts.write_json(directory / "status.json", {"state": "completed"})
    ranked = sorted(
        results, key=lambda r: (-r["cv_macro_f1"], r["cv_log_loss"], r["name"])
    )
    selected = ranked[0]["name"]
    report = {
        "selection": "CV macro F1 descending, log loss ascending",
        "selected": selected,
        "results": results,
    }
    if reference_name:
        reference_result = next(r for r in results if r["name"] == reference_name)
        report["reference"] = reference_name
        report["deltas"] = {
            r["name"]: {
                "cv_macro_f1": r["cv_macro_f1"] - reference_result["cv_macro_f1"],
                "cv_log_loss": r["cv_log_loss"] - reference_result["cv_log_loss"],
                "validation_macro_f1": r["validation"]["macro_f1"]
                - reference_result["validation"]["macro_f1"],
                "validation_log_loss": r["validation"]["log_loss"]
                - reference_result["validation"]["log_loss"],
            }
            for r in results
        }
    if mode == "sequential":
        report["search_candidates"] = len(search_records)
    if final_test:
        model = artifacts.load_model(output / selected / filename, serialization)
        manifest = json.loads((output / selected / "manifest.json").read_text())
        report["test"], report["test_counts"] = _evaluate_split(
            model,
            manifest["class_order"],
            paths["test"],
            boundaries["test"],
            preprocessing,
            settings,
        )
        report["test_identity"] = snapshot["splits"]["test"]
    if tracking is not None:
        report["mlflow"] = log_training(
            tracking, config, output, report, snapshot, list(X.columns)
        )
    report["state"] = "completed"
    artifacts.write_json(output / "summary.json", report)
    return report


def run(config, config_path, preprocessing, output_dir, final_test=False):
    """Publish explicit run state; only a completed root status denotes success."""
    if final_test and config["training"].get("mode", "baseline") != "baseline":
        raise ValueError("Final test is unavailable during ablations/search")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite run: {output}")
    output.mkdir(parents=True)
    artifacts.write_json(output / "status.json", {"state": "running"})
    try:
        settings = config["training"]
        tracking = load_tracking_config(config)
        if tracking is not None:
            check_server(tracking.tracking_uri)
        paths = load_published_splits(settings["manifest_path"])
        names = (
            ("train", "validation", "test") if final_test else ("train", "validation")
        )
        snapshot = {
            "paths": paths,
            "provenance": artifacts.provenance(config_path),
            "splits": {name: artifacts.file_identity(paths[name]) for name in names},
            "split_manifest": artifacts.file_identity(settings["manifest_path"]),
        }
        if settings.get("experiment_config_path"):
            snapshot["experiment_config"] = artifacts.file_identity(
                settings["experiment_config_path"]
            )
        artifacts.write_json(output / "requested_config.json", config)
        artifacts.write_json(
            output / "inputs.json", {k: v for k, v in snapshot.items() if k != "paths"}
        )
        report = _run(
            config,
            config_path,
            preprocessing,
            output_dir,
            snapshot,
            final_test,
            tracking,
        )
        artifacts.write_json(
            output / "status.json",
            {"state": "completed", "selected": report["selected"]},
        )
        return report
    except BaseException as error:
        for directory in output.iterdir():
            status = directory / "status.json"
            if directory.is_dir() and status.exists():
                state = json.loads(status.read_text(encoding="utf-8"))
                if state["state"] == "running":
                    artifacts.write_json(
                        status, {"state": "failed", "error": str(error)}
                    )
        artifacts.write_json(
            output / "status.json",
            {
                "state": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def apply_option(reference, family, value):
    result = copy.deepcopy(reference)
    if family == "normalization":
        result["scaling"] = value
    elif family == "imbalance":
        sampling = dict(value)
        method = sampling.pop("method")
        result.setdefault("params", {})["class_weight"] = sampling.pop(
            "class_weight", None
        )
        result["sampling"] = dict(
            sampling, method="passthrough" if method == "weights" else method
        )
    elif family.startswith("params."):
        result.setdefault("params", {})[family.removeprefix("params.")] = value
    elif family in (
        "outliers",
        "missing",
        "binning",
        "encoding",
        "engineering",
        "tsfresh",
        "selection",
    ):
        result.setdefault("features", {})[family] = copy.deepcopy(value)
    else:
        raise ValueError(f"Unknown experiment family: {family}")
    return result


def ablations(settings):
    reference = copy.deepcopy(settings["reference"])
    if not settings.get("families"):
        raise ValueError("Ablations need explicit families and a reference")
    experiments = [reference]
    for family, variants in settings["families"].items():
        for index, value in enumerate(variants):
            candidate = apply_option(reference, family, value)
            candidate["name"] = (
                f"{reference['name']}_{family.replace('.', '_')}_{index + 1}"
            )
            candidate["ablation_family"] = family
            experiments.append(candidate)
    return experiments


def rank(score):
    return (-score["cv_macro_f1"], score["cv_log_loss"])


def _default_spaces(model):
    return {
        "A": {
            "outliers": [
                {"method": "passthrough"},
                {"method": "zscore", "threshold": 3.0},
            ],
            "missing": [
                {"method": "simple", "strategy": "median"},
                {"method": "knn", "n_neighbors": 3},
            ],
            "normalization": ["standard", "robust", "minmax", "passthrough"],
            "binning": [
                {"enabled": False},
                {
                    "enabled": True,
                    "columns": ["DISTANCE"],
                    "n_bins": 5,
                    "encode": "onehot",
                },
            ],
            "encoding": ["passthrough", "onehot"],
            "engineering": [
                {"cyclic": False, "interactions": False},
                {"cyclic": True, "interactions": True},
            ],
        },
        "B": {
            "selection": [
                {"method": "passthrough"},
                {"method": "kbest", "k": 5},
                {"method": "percentile", "percentile": 50},
            ]
        },
        "C": {
            **(
                {"params.C": [0.1, 1.0, 10.0]}
                if model == "logistic"
                else {
                    "params.n_estimators": [50, 100],
                    "params.num_leaves": [15, 31],
                    "params.learning_rate": [0.05, 0.1],
                }
            ),
            "imbalance": [
                {"method": "weights", "class_weight": None},
                {"method": "weights", "class_weight": "balanced"},
                {"method": "over", "strategy": "auto"},
                {"method": "under", "strategy": "auto"},
            ],
        },
    }


def sequential(reference, settings, preprocessing, X, y, folds, seed, threads, record):
    """Native random candidates per stage; propagate configurations, never models."""
    current = copy.deepcopy(reference)
    stages = settings.get("stages", ["A", "B", "C"])
    if (
        not stages
        or len(set(stages)) != len(stages)
        or stages != sorted(stages)
        or set(stages) - {"A", "B", "C"}
    ):
        raise ValueError("Stages must be an ordered subset of A, B, C")
    allowed = {
        "A": {
            "outliers",
            "missing",
            "normalization",
            "binning",
            "encoding",
            "engineering",
            "tsfresh",
        },
        "B": {"selection"},
    }
    model = reference["model"]
    spaces = _default_spaces(model)
    chosen_score = None
    for stage in stages:
        space = settings.get("spaces", {}).get(stage, spaces[stage])
        if (
            not space
            or any(not isinstance(v, list) or not v for v in space.values())
            or (stage in allowed and set(space) - allowed[stage])
            or (
                stage == "C"
                and any(k != "imbalance" and not k.startswith("params.") for k in space)
            )
        ):
            raise ValueError(f"Invalid search space for stage {stage}")
        budget = settings.get("budget", 10)
        budget = budget.get(stage, 10) if isinstance(budget, dict) else budget
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("Search budget must be a positive integer")
        # Translate the YAML alternatives once. SearchCV receives native pipeline
        # step parameters; correlated options (e.g. engineering + column routing)
        # stay together in each parameter dictionary.
        candidates = [copy.deepcopy(current)]
        count = min(budget, len(ParameterGrid(space)))
        for parameters in ParameterSampler(space, n_iter=count, random_state=seed):
            candidate = copy.deepcopy(current)
            for family, value in parameters.items():
                candidate = apply_option(candidate, family, value)
            candidates.append(candidate)
        distributions = []
        base_pipeline = None
        for candidate in candidates:
            pipeline, _ = create_model(candidate, preprocessing, seed, threads, CLASSES)
            parameters = {name: [step] for name, step in pipeline.steps}
            distributions.append(parameters)
            # An imbalanced-learn pipeline also accepts passthrough sampling;
            # a sklearn pipeline cannot host a fit_resample-only step.
            if (
                base_pipeline is None
                or pipeline.named_steps["sampling"] != "passthrough"
            ):
                base_pipeline = pipeline
        # Include the incoming reference, so at least one valid candidate remains
        # even if every random alternative fails. sklearn handles cloning and CV.
        search = GridSearchCV(
            base_pipeline,
            distributions,
            scoring={
                "macro_f1": make_scorer(
                    f1_score,
                    labels=sorted(CLASSES),
                    average="macro",
                    zero_division=0,
                    pos_label=None,
                ),
                "neg_log_loss": "neg_log_loss",
            },
            cv=folds,
            refit=False,
            n_jobs=1,
            error_score=np.nan,
        )
        with threadpool_limits(limits=threads):
            search.fit(X, y)
        cv = search.cv_results_
        evaluations = []
        for index, params in enumerate(cv["params"]):
            candidate = candidates[index]
            f1 = float(cv["mean_test_macro_f1"][index])
            loss = float(-cv["mean_test_neg_log_loss"][index])
            entry = {
                "model": model,
                "stage": stage,
                "candidate": "reference" if index == 0 else index - 1,
                "config": copy.deepcopy(candidate),
            }
            if not np.isfinite([f1, loss]).all():
                record(
                    {
                        **entry,
                        "state": "failed",
                        "error": "Nonfinite SearchCV scores; see sklearn fit warnings",
                    }
                )
                continue
            result = {
                "cv_macro_f1": f1,
                "cv_log_loss": loss,
                "mean_fit_seconds": float(cv["mean_fit_time"][index]),
                "folds": [
                    {
                        "fold": fold,
                        "train_rows": len(a),
                        "validation_rows": len(b),
                        "train_end": str(X.iloc[a].FL_DATE.max()),
                        "validation_start": str(X.iloc[b].FL_DATE.min()),
                        "metrics": {
                            "macro_f1": float(cv[f"split{fold}_test_macro_f1"][index]),
                            "log_loss": float(
                                -cv[f"split{fold}_test_neg_log_loss"][index]
                            ),
                        },
                    }
                    for fold, (a, b) in enumerate(folds)
                ],
            }
            record({**entry, "state": "completed", **result})
            evaluations.append((candidate, result))
        if not evaluations:
            raise ValueError(f"No valid search candidates for stage {stage}")
        current, chosen_score = min(evaluations, key=lambda item: rank(item[1]))
    return current, chosen_score


def suggest(trial, space, base, context=None):
    """Translate a YAML space (dotted path -> distribution) into one candidate.

    The Optuna parameter is the last path segment, so stored studies keep their
    names. A nested family (e.g. ``xgb``) is rebuilt from the space, never merged
    with the base. String bounds or choices are resolved from ``context``; a
    callable there receives the candidate suggested so far.
    """
    context = context or {}
    candidate = copy.deepcopy(base)
    for parent in {path.split(".")[0] for path in space if "." in path}:
        candidate[parent] = {}

    def resolve(value):
        if not isinstance(value, str):
            return value
        value = context[value]
        return value(candidate) if callable(value) else value

    for path, spec in space.items():
        name = path.rsplit(".", 1)[-1]
        kind = spec["type"]
        if kind == "categorical":
            value = trial.suggest_categorical(name, list(resolve(spec["choices"])))
        elif kind in ("int", "float"):
            options = {k: spec[k] for k in ("step", "log") if k in spec}
            value = getattr(trial, "suggest_" + kind)(
                name, resolve(spec["low"]), resolve(spec["high"]), **options
            )
        else:
            raise ValueError(f"Unknown distribution for {path}: {kind}")
        *parents, last = path.split(".")
        target = candidate
        for key in parents:
            target = target.setdefault(key, {})
        target[last] = value
    return candidate


def optimize(
    study,
    space,
    base,
    evaluate,
    trials,
    *,
    context=None,
    batch=1,
    enqueue_base=False,
    after_batch=None,
):
    """Run ``trials`` completed Optuna trials over ``base`` (resumable).

    ``evaluate(trials, candidates)`` scores one batch and returns one value per
    candidate. With ``enqueue_base`` the base itself is the first trial
    (marked ``reference``) and is evaluated as is. ``after_batch(study)`` runs
    once the batch's results are stored, e.g. to snapshot the study.
    """
    import optuna

    states = optuna.trial.TrialState
    for stale in study.get_trials(states=(states.RUNNING,)):
        study.tell(stale.number, state=states.FAIL)
    if enqueue_base and not any(
        t.user_attrs.get("reference")
        for t in study.get_trials(states=(states.COMPLETE, states.WAITING))
    ):
        study.enqueue_trial({}, user_attrs={"reference": True})
    while (done := len(study.get_trials(states=(states.COMPLETE,)))) < trials:
        asked = [study.ask() for _ in range(min(batch, trials - done))]
        candidates = [
            (
                copy.deepcopy(base)
                if trial.user_attrs.get("reference")
                else suggest(trial, space, base, context)
            )
            for trial in asked
        ]
        for trial, candidate in zip(asked, candidates):
            trial.set_user_attr("configuration", candidate)
        try:
            values = evaluate(asked, candidates)
        except BaseException:
            for trial in asked:
                study.tell(trial, state=states.FAIL)
            raise
        for trial, value in zip(asked, values):
            study.tell(trial, value)
        if after_batch is not None:
            after_batch(study)
    return study
