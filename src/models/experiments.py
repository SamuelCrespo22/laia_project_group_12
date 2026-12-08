"""Framework-neutral experiment orchestration over the documented strategy contract."""

import copy
import json
import time
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import xgboost as xgb
from filelock import FileLock
from joblib import Parallel, cpu_count, delayed, parallel_config
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    TimeSeriesSplit,
)
from sklearn.model_selection import cross_validate as sklearn_cross_validate
from threadpoolctl import threadpool_info, threadpool_limits

from src.data.preprocessor import CLASSES, load_config
from src.data.temporal_split import load_published_splits, load_split_config
from src.features.flightsense import V2
from src.features.selection_dataset import prepare_days, prepare_months
from src.models import artifacts
from src.models.artifacts import configuration, key, read_json, resume_json
from src.models.dataset import eligible_training_days as eligible_training_days
from src.models.dataset import prepare_split, prepared_batches
from src.models.evaluation import EvaluationAccumulator, evaluate
from src.models.factory import build_pipeline, create_model
from src.models.feature_rankings import ranked, train_rankings
from src.models.leverage_sampling import class_quotas, leverage_bases, sampled_positions
from src.models.resources import measure
from src.models.search import ablations, sequential
from src.models.tracking import check_server, load_tracking_config, log_training


def run_experimental(config, config_path, stages, output_dir=None):
    """Execute the temporal experiment stages through the official train entrypoint."""
    order = ["prepare", "baseline", "ranking", "optimize", "refit"]
    if not stages or stages != [stage for stage in order if stage in stages]:
        raise ValueError(
            "Experimental stages must follow prepare, baseline, ranking, optimize, refit"
        )
    settings = config["training"]["experimental"]
    modules = {}
    required = ["experiments"]
    for stage, module in (
        ("ranking", "feature_rankings"),
        ("optimize", "search"),
        ("refit", "train"),
    ):
        if stage in stages:
            required.append(module)
    try:
        if set(stages) & {"optimize", "refit"}:
            import_module("optuna")
        for name in required:
            modules[name] = import_module("src.models." + name)
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install requirements.txt for the experimental pipeline"
        ) from error
    workspace = Path(output_dir or settings["workspace"])
    paths = {
        name: workspace / settings[name + "_dir"]
        for name in ("prepared", "cache", "remaining_cache", "study", "final")
    }
    parameters = modules["experiments"].configuration(Path(settings["settings_config"]))
    manifest = Path(config["training"]["manifest_path"])
    airports = Path(settings["airports_path"])
    workspace.mkdir(parents=True, exist_ok=True)
    with FileLock(str(workspace / "experimental.lock"), timeout=0):
        for stage in stages:
            if stage == "prepare":
                from scripts.create_temporal_splits import build_splits

                build_splits(config_path)
                modules["experiments"].prepare(
                    parameters, manifest, airports, paths["prepared"]
                )
            elif stage == "baseline":
                experiment = modules["experiments"].TemporalExperiment(
                    parameters,
                    paths["prepared"],
                    paths["cache"],
                    manifest,
                    airports,
                )
                experiment.run(
                    settings["baseline_step"], settings["folds"], step_only=True
                )
            elif stage == "ranking":
                rank_config = dict(parameters)
                saved = json.loads((paths["cache"] / "run.json").read_text())
                rank_config["seed"] = saved["configuration"]["seed"]
                for fold in settings["ranking_folds"]:
                    modules["feature_rankings"].run_rankings(
                        fold,
                        paths["prepared"],
                        paths["cache"],
                        rank_config,
                    )
            else:
                destination = paths["study"] if stage == "optimize" else paths["final"]
                destination.mkdir(parents=True, exist_ok=True)
                args = SimpleNamespace(
                    config=Path(settings["settings_config"]),
                    prepared=paths["prepared"],
                    cache=paths["cache"],
                    manifest=manifest,
                    airports=airports,
                    output=destination,
                    remaining_cache=paths["remaining_cache"],
                    trials=settings["trials"],
                    study=paths["study"],
                )
                module = "search" if stage == "optimize" else "train"
                with FileLock(str(paths["study"] / "study.lock"), timeout=0):
                    if stage == "refit":
                        with FileLock(str(destination / "final.lock"), timeout=0):
                            (
                                modules[module].run_joint_search
                                if stage == "optimize"
                                else modules[module].run_refit
                            )(args)
                    else:
                        (
                            modules[module].run_joint_search
                            if stage == "optimize"
                            else modules[module].run_refit
                        )(args)
    return {"mode": "experimental", "stages": stages, "workspace": str(workspace)}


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


BASE = Path("configs/config.yaml")
FEATURES = Path("configs/feature_selection.yaml")
TOP25 = Path("configs/sampling_features.json")
COMPATIBLE_SOURCE = Path("configs/preparation_compatible.json")
DEFAULT = {
    "fraction": 0.05,
    "balance": 0.0,
    "group": "all",
    "ranking": None,
    "k": None,
    "months": None,
    "half_life": None,
    "class_weight": "uniform",
    "xgb": {},
}
STAGES = (
    "baseline",
    "size",
    "balance",
    "engineering",
    "ranking",
    "window",
    "temporal_weight",
    "class_weight",
    "optuna",
    "refinement",
)


def resume_preparation_compatible(path, identity):
    """Keep checkpoints from the previous Colab bundle with identical features."""
    if path.exists() and COMPATIBLE_SOURCE.exists():
        previous = read_json(path).get("source")
        if previous == read_json(COMPATIBLE_SOURCE)["previous_source"]:
            identity = {**identity, "source": previous}
    resume_json(path, identity)


def temporal_plan(days, blocks, fraction):
    if not 0 < fraction < 1:
        raise ValueError("inner_validation_fraction must be between zero and one")
    folds = []
    for (start, end), (test_start, test_end) in blocks:
        development = days[(days >= start) & (days <= end)]
        n = max(1, int(np.ceil(len(development) * fraction)))
        if n >= len(development):
            raise ValueError(
                "The outer train window must contain independent TrS and V days"
            )
        window = lambda first, last: [first.date().isoformat(), last.date().isoformat()]
        folds.append(
            {
                "TrS": window(development[0], development[-n - 1]),
                "V": window(development[-n], development[-1]),
                "Te": window(test_start, test_end),
            }
        )
    return folds


def prepare(config, manifest, airports, output):
    train = load_published_splits(manifest, names=("train",))["train"]
    periods = load_split_config(BASE)
    options = configuration(FEATURES)["features"]
    identity = {
        "train": artifacts.file_identity(train)["sha256"],
        "airports": artifacts.file_identity(airports)["sha256"],
        "inner_fraction": config["inner_validation_fraction"],
        "split_count": configuration(BASE)["training"]["cv_splits"],
        "feature_options": options,
        "period": periods["train"],
        "source": artifacts.source_fingerprint(config_path=BASE)["sha256"],
    }
    output.mkdir(parents=True, exist_ok=True)
    resume_preparation_compatible(output / "inputs.json", identity)
    if (output / "prepared.json").exists():
        return
    days = eligible_training_days(train, config["batch_size"])
    blocks = list(
        temporal_blocks(train, identity["split_count"], config["batch_size"], days=days)
    )
    folds = temporal_plan(days, blocks, config["inner_validation_fraction"])
    paths, _ = prepare_days(
        train,
        days,
        periods["train"],
        load_config(BASE),
        options,
        output / "datasets",
        airports,
        include_history=False,
        base_only=True,
        compact=True,
    )
    artifacts.write_json(
        output / "prepared.json",
        {
            **identity,
            "mode": "top25-sample-first",
            "days": [day.date().isoformat() for day in paths],
            "folds": folds,
            "manifest_path": str(Path(manifest).resolve()),
            "airports_path": str(Path(airports).resolve()),
        },
    )


def candidate_groups(catalog):
    baseline = list(dict.fromkeys([*catalog["original"], *V2, "flightsense_holiday"]))
    engineered = catalog["engineered"]
    individual = [n for n, d in engineered.items() if d["family"] == "individual"]
    history = {n: d for n, d in engineered.items() if d["family"] == "history"}
    groups = {
        "all": [*baseline, *engineered, *catalog.get("global_history", ())],
        "original": catalog["original"],
        "flightsense": baseline,
        "individual": [*baseline, *individual],
    }
    entities = {
        "aircraft": {"AV", "AVO", "AVR"},
        "airport": {"A", "O", "D"},
        "airline": {"C", "CO", "CD", "CR"},
        "route": {"R", "R_reverse", "RN"},
    }
    for entity, codes in entities.items():
        selected = {
            n: d
            for n, d in history.items()
            if d["entity"] in codes or ("A" in codes and d["entity"].startswith("A_"))
        }
        for window in sorted({d["window_and_resolution"] for d in selected.values()}):
            groups[f"{entity}/{window}"] = [
                *baseline,
                *individual,
                *(
                    n
                    for n, d in selected.items()
                    if d["window_and_resolution"] == window
                ),
            ]
        if selected:
            groups[entity] = [*baseline, *individual, *selected]
    return groups


def training_window(span, months, incremental_start=None):
    if months is None:
        return span
    if months == "incremental":
        start = max(span[0], incremental_start or span[0])
        return [start, span[1]] if start <= span[1] else None
    end = pd.Timestamp(span[1]) + pd.Timedelta(days=1)
    start = end - pd.DateOffset(months=months)
    if start < pd.Timestamp(span[0]):
        return None
    return [start.date().isoformat(), span[1]]


def quotas(counts, fraction, balance):
    original = class_quotas(counts, fraction)
    if not balance:
        return original
    total = int(original.sum())
    target = (1 - balance) * total * counts / counts.sum() + balance * total / len(
        counts
    )
    result = np.minimum(counts, np.maximum(1, target.astype(int)))
    while result.sum() != total:
        if result.sum() < total:
            i = np.argmax(np.where(result < counts, target - result, -np.inf))
            result[i] += 1
        else:
            i = np.argmax(np.where(result > 1, result - target, -np.inf))
            result[i] -= 1
    return result


def worker_limits(config, candidate_rows, width, jobs):
    cpus = cpu_count()
    estimated_bytes = candidate_rows * width * 24 + 8 * len(CLASSES) * width**2
    peak = max(float(config["worker_ram_gib"]), estimated_bytes / 2**30 + 1)
    available = max(0, psutil.virtual_memory().available / 2**30 - 0.75)
    workers = min(config["n_workers"], cpus, jobs, max(1, int(available / peak)))
    if config["device"] == "cuda" or config["parallel_axis"] == "serial":
        workers = 1
    return (workers, max(1, min(config["max_xgboost_threads"], cpus // workers)))


def parallel(tasks, function, workers, threads):
    if workers == 1:
        return [function(task) for task in tasks]
    with parallel_config(backend="loky", inner_max_num_threads=threads):
        return Parallel(n_jobs=workers)((delayed(function)(task) for task in tasks))


class TemporalExperiment:

    def __init__(self, config, prepared, output, manifest=None, airports=None):
        self.cfg, self.prepared, self.output = (config, Path(prepared), Path(output))
        self.preparation_workers = config.get("preparation_workers", 2)
        if self.preparation_workers < 1:
            raise ValueError("preparation_workers must be positive")
        if (
            config["device"] == "cpu"
            and config["parallel_axis"] != "serial"
            and (config["n_workers"] > 1)
        ):
            self.preparation_workers = 1
        self.output.mkdir(parents=True, exist_ok=True)
        self.plan = read_json(self.prepared / "prepared.json")
        if self.plan.get("mode") != "top25-sample-first":
            raise ValueError(
                "Prepare the lightweight sampling catalogue in a new prepared directory"
            )
        self.train_input = load_published_splits(
            manifest or self.plan["manifest_path"], names=("train",)
        )["train"]
        self.airports = Path(airports or self.plan["airports_path"])
        if (
            artifacts.file_identity(self.train_input)["sha256"] != self.plan["train"]
            or artifacts.file_identity(self.airports)["sha256"] != self.plan["airports"]
        ):
            raise ValueError(
                "The BTS training Parquet or airport table changed since preparation"
            )
        self.endpoints = tuple(
            (
                pd.Timestamp(day)
                for day in sorted(
                    {
                        window[1]
                        for fold in self.plan["folds"]
                        for window in fold.values()
                    }
                )
            )
        )
        if (
            self.plan.get("inner_fraction") != config["inner_validation_fraction"]
            or self.plan.get("feature_options") != configuration(FEATURES)["features"]
            or self.plan.get("period") != load_split_config(BASE)["train"]
            or (
                len(self.plan.get("folds", ()))
                != configuration(BASE)["training"]["cv_splits"]
            )
        ):
            raise ValueError(
                "Prepared temporal boundaries differ from the requested configuration"
            )
        for fold in self.plan["folds"]:
            a, b = fold["TrS"]
            c, d = fold["V"]
            e, f = fold["Te"]
            if not a <= b < c <= d < e <= f:
                raise ValueError(
                    "Expected strictly ordered, disjoint TrS, V and Te windows"
                )
        if (
            config["n_workers"] < 1
            or config["max_xgboost_threads"] < 1
            or config["worker_ram_gib"] <= 0
            or (config["parallel_axis"] not in {"serial", "folds", "candidates"})
        ):
            raise ValueError("Invalid worker configuration")
        self.catalog = read_json(self.prepared / "datasets" / "catalog.json")
        self.top25 = read_json(TOP25)
        if self.top25["original"] != self.catalog["original"]:
            raise ValueError(
                "The fixed Top 25 was prepared against a different LAIA feature catalogue"
            )
        self.relief = configuration(FEATURES)["relieff"]
        self.rows = {
            day: pq.ParquetFile(
                self.prepared / "datasets" / f"{day}.parquet"
            ).metadata.num_rows
            for day in self.plan["days"]
        }
        self.fingerprint = artifacts.source_fingerprint(config_path=BASE)["sha256"]
        identity = {
            k: v
            for k, v in config.items()
            if k
            not in {
                "n_workers",
                "parallel_axis",
                "max_xgboost_threads",
                "worker_ram_gib",
                "preparation_workers",
            }
        }
        resume_preparation_compatible(
            self.output / "run.json",
            {
                "configuration": identity,
                "prepared": artifacts.file_identity(self.prepared / "prepared.json")[
                    "sha256"
                ],
                "source": self.fingerprint,
                "xgboost": xgb.__version__,
                "top25": artifacts.file_identity(TOP25)["sha256"],
            },
        )

    @property
    def groups(self):
        return candidate_groups(read_json(self.output / "feature_catalog.json"))

    def estimated_width(self):
        return (
            len(self.groups["all"])
            if (self.output / "feature_catalog.json").exists()
            else 512
        )

    def fold_data(self, train, validation, boundary, identity):
        from src.models.feature_selection import FoldData

        directory = self.output / "transforms" / identity
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / "fit.lock")):
            return FoldData(
                train,
                validation,
                self.catalog["original"],
                directory,
                self.cfg["batch_size"],
                freeze_at=boundary,
            )

    def sample(self, candidate, fit):
        from scripts.evaluate_top25_cvtt import partition, prepare_selected

        files = partition(self.prepared, self.plan, fit)
        directory = self.output / "samples"
        directory.mkdir(exist_ok=True)
        names = self.top25["features"]
        name = key([fit, candidate["fraction"], candidate["balance"]])
        path = directory / f"{name}.npy"
        info = directory / f"{name}.json"
        with FileLock(str(path) + ".lock"):
            if not (path.exists() and info.exists()):
                with measure("cpu") as resources:
                    top25 = self.output / "sampling_top25"
                    top25.mkdir(exist_ok=True)
                    with FileLock(str(top25 / "prepare.lock")):
                        prepare = partial(
                            prepare_selected,
                            pads.dataset(self.train_input, format="parquet"),
                            period=self.plan["period"],
                            airports=self.airports,
                            selection=self.plan["feature_options"],
                            datasets=top25,
                            catalog=self.top25,
                            names=names,
                            reuse=None,
                        )
                        batches = prepare_months(
                            pd.DatetimeIndex([file.stem for file in files]),
                            prepare,
                            self.preparation_workers,
                        )
                    top25_files = [path for paths in batches for path in paths.values()]
                    if any(
                        (
                            pq.ParquetFile(file).metadata.num_rows
                            != self.rows[file.stem]
                            for file in top25_files
                        )
                    ):
                        raise ValueError(
                            "Top 25 rows differ from the lightweight sampling catalogue"
                        )
                    fold = self.fold_data(top25_files, [], fit[1], key(["top25", fit]))
                    stream = lambda: fold.stream(names, training=True)
                    counts, bases, _ = leverage_bases(
                        stream(), len(names), len(CLASSES)
                    )
                    quota = quotas(counts, candidate["fraction"], candidate["balance"])
                    indices = sampled_positions(
                        stream(), quota, self.cfg["seed"], bases
                    )

                def save(temporary):
                    with Path(temporary).open("wb") as target:
                        np.save(target, indices, allow_pickle=False)

                artifacts._atomic(path, save)
                artifacts.write_json(
                    info, {"resources": resources, "counts": quota.tolist()}
                )
            indices, metadata = (np.load(path, allow_pickle=False), read_json(info))
        position = 0
        targets = {}
        for file in files:
            end = position + self.rows[file.stem]
            a, b = indices.searchsorted([position, end])
            if a < b:
                targets[file.stem] = indices[a:b] - position
            position = end
        if sum(map(len, targets.values())) != sum(metadata["counts"]):
            raise ValueError("Training coreset rows or class quotas changed")
        return (name, targets, metadata)

    def enrich(self, days, cache, targets=None):
        directory = self.output / "features" / cache
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / "prepare.lock")):
            prepare = partial(
                prepare_days,
                self.train_input,
                period=self.plan["period"],
                preprocessing=load_config(BASE),
                settings=self.plan["feature_options"],
                output=directory,
                airports=self.airports,
                global_history_ends=self.endpoints,
                compact=True,
                target_positions=targets,
            )
            batches = prepare_months(
                pd.DatetimeIndex(days), prepare, self.preparation_workers
            )
        catalog = batches[0][1]
        catalog_path = self.output / "feature_catalog.json"
        with FileLock(str(catalog_path) + ".lock"):
            if not catalog_path.exists():
                artifacts.write_json(catalog_path, catalog)
            elif key(read_json(catalog_path)) != key(catalog):
                raise ValueError(
                    "Engineered feature catalogues differ across partitions"
                )
        return [path for paths, _ in batches for path in paths.values()]

    def sampled_fold(self, candidate, fit, score, *, training_only=False, test=False):
        from scripts.evaluate_top25_cvtt import partition

        sample_id, targets, metadata = self.sample(candidate, fit)
        with measure("cpu") as engineering:
            train = self.enrich(list(targets), sample_id, targets)
            validation = []
            if not training_only:
                days = [
                    file.stem for file in partition(self.prepared, self.plan, score)
                ]
                validation = self.enrich(days, "test" if test else "validation")
        fold = self.fold_data(train, validation, score[0], key([sample_id, score[0]]))
        if fold.train_rows != sum(metadata["counts"]):
            raise ValueError("Engineered training rows differ from the selected sample")
        return (fold, {**metadata, "engineering": engineering, "sample_id": sample_id})

    def rank(self, fold, names, method, candidate, fit, score, threads):
        directory = self.output / "rankings"
        directory.mkdir(exist_ok=True)
        identity = [
            fit,
            score[0],
            names,
            method,
            candidate["fraction"],
            candidate["balance"],
        ]
        if method == "gain":
            identity.extend(
                (
                    candidate[k]
                    for k in ("xgb", "fraction", "balance", "half_life", "class_weight")
                )
            )
        path = directory / f"{key(identity)}.json"
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                with measure(
                    self.cfg["device"] if method == "gain" else "cpu"
                ) as resources:
                    if method in {"fisher", "relieff"}:
                        result = train_rankings(
                            fold.stream(names, training=True),
                            names,
                            fold.categorical,
                            len(CLASSES),
                            self.relief if method == "relieff" else None,
                            self.cfg["seed"],
                        )[method]
                    elif method == "mutual_information":
                        rng = np.random.default_rng(self.cfg["seed"])
                        X, y, priorities = (
                            np.empty((0, len(names))),
                            np.empty(0, dtype=int),
                            np.empty(0),
                        )
                        for values, labels in fold.stream(names, training=True):
                            scores = np.concatenate(
                                (priorities, rng.random(len(labels)))
                            )
                            k = min(len(scores), self.cfg["mi_rows"])
                            take = np.argpartition(scores, k - 1)[:k]
                            X = np.concatenate((X, values))[take]
                            y = np.concatenate((y, labels))[take]
                            priorities = scores[take]
                        encoded = SimpleImputer(
                            strategy="most_frequent", keep_empty_features=True
                        ).fit_transform(X)
                        result = ranked(
                            names,
                            mutual_info_classif(
                                encoded,
                                y,
                                discrete_features=[
                                    n in fold.categorical for n in names
                                ],
                                random_state=self.cfg["seed"],
                                n_jobs=threads,
                            ),
                        )
                    elif method == "gain":
                        model, _, _ = self.model(
                            fold, names, candidate, fit, score, threads
                        )
                        gains = (
                            model.named_steps["model"]
                            .get_booster()
                            .get_score(importance_type="total_gain")
                        )
                        result = ranked(
                            names, [gains.get(f"f{i}", 0) for i in range(len(names))]
                        )
                    else:
                        raise ValueError(f"Unknown ranking: {method}")
                artifacts.write_json(path, {"ranking": result, "resources": resources})
        return read_json(path)

    def model(self, fold, names, candidate, fit, score, threads):
        with measure("cpu") as loading:
            fold.load_into_ram(names, training_only=True, reserve_bytes=512 * 1024**2)
            X, y = fold.resident[True]
            fold.resident = None
        weights = np.ones(len(y), dtype=np.float32)
        if candidate["class_weight"] == "inverse":
            counts = np.bincount(y, minlength=len(CLASSES))
            weights *= (len(y) / (len(CLASSES) * counts))[y]
        if candidate["half_life"] is not None:
            sizes = [pq.ParquetFile(file).metadata.num_rows for file in fold.train]
            ages = np.array(
                [
                    (pd.Timestamp(fit[1]) - pd.Timestamp(file.stem)).days
                    for file in fold.train
                ]
            )
            weights *= np.repeat(np.exp2(-ages / candidate["half_life"]), sizes)
        weights /= weights.mean()
        estimator = xgb.XGBClassifier(
            **candidate["xgb"],
            objective="multi:softprob",
            num_class=len(CLASSES),
            random_state=self.cfg["seed"],
            n_jobs=threads,
            device=self.cfg["device"],
            tree_method="hist",
        )
        pipeline = build_pipeline(
            estimator,
            {"features": {"mode": "precomputed", "columns": list(range(len(names)))}},
            None,
        )
        with measure(self.cfg["device"]) as resources:
            pipeline.fit(X, y, model__sample_weight=weights)
        return (pipeline, loading, resources)

    def incremental_start(self, index):
        if index == 0:
            return self.plan["folds"][0]["TrS"][0]
        previous_end = pd.Timestamp(self.plan["folds"][index - 1]["TrS"][1])
        return (previous_end + pd.Timedelta(days=1)).date().isoformat()

    def score(
        self,
        candidate,
        fit,
        score,
        directory,
        threads,
        *,
        refit=False,
        export=False,
        incremental_start=None,
    ):
        fit = (
            fit
            if refit
            else training_window(fit, candidate["months"], incremental_start)
        )
        if fit is None:
            raise ValueError("Requested training window is unavailable")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{key(candidate)}.json"
        if path.exists() and (not export):
            return read_json(path)
        with threadpool_limits(limits=threads):
            fold, selection = self.sampled_fold(
                candidate, fit, score, training_only=export
            )
        names = self.groups[candidate["group"]]
        ranking = None
        if candidate["ranking"]:
            with threadpool_limits(limits=threads):
                ranking = self.rank(
                    fold, names, candidate["ranking"], candidate, fit, score, threads
                )
            names = [entry["feature"] for entry in ranking["ranking"][: candidate["k"]]]
        if not names:
            raise ValueError("Feature selection found no usable columns")
        with threadpool_limits(limits=threads):
            model, loading, resources = self.model(
                fold, names, candidate, fit, score, threads
            )
        result = {
            "candidate": candidate,
            "features": names,
            "train_rows": sum(selection["counts"]),
            "fit_window": fit,
            "score_window": score,
            "selection": {**selection, "loading": loading},
            "fit": resources,
            "ranking": ranking["resources"] if ranking else None,
        }
        if export:
            artifacts.save_model(model, directory / "model.joblib")
            transform = (
                self.output / "transforms" / key([selection["sample_id"], score[0]])
            )
            result["preprocessing"] = str(transform.relative_to(self.output))
        else:
            with threadpool_limits(limits=threads):
                result["metrics"], result["evaluation"] = self.predict(
                    model, fold, names
                )
        artifacts.write_json(path, result)
        return result

    def predict(self, model, fold, names):
        from src.models.evaluation import EvaluationAccumulator

        accumulator = EvaluationAccumulator(CLASSES)
        order = np.asarray(CLASSES)
        scores, labels = ([], [])
        with measure(self.cfg["device"]) as resources:
            for X, y in fold.stream(names, training=False):
                p = model.predict_proba(X).astype(np.float64)
                p /= p.sum(axis=1, keepdims=True)
                accumulator.update(order[y], order[p.argmax(axis=1)], p)
                scores.append(p.astype(np.float32))
                labels.append(y)
            y = np.concatenate(labels)
            p = np.concatenate(scores)
            report = accumulator.result()
            report["macro_roc_auc_ovr"] = (
                float(
                    roc_auc_score(
                        y, p, labels=np.arange(len(CLASSES)), multi_class="ovr"
                    )
                )
                if len(np.unique(y)) == len(CLASSES)
                else None
            )
        return (report, resources)

    def candidates(self, step, best, span, previous):
        if step == 1:
            return [{**best, "fraction": v} for v in self.cfg["coreset_sizes"]]
        if step == 2:
            return [{**best, "balance": v} for v in (0, 0.5, 1)]
        if step == 3:
            return [{**best, "group": group} for group in self.groups]
        if step == 4:
            return [
                {**best, "ranking": None, "k": None},
                {**best, "group": "all", "ranking": None, "k": None},
                *(
                    {**best, "ranking": method, "k": k}
                    for method, k in product(
                        ("fisher", "relieff", "mutual_information", "gain"),
                        self.cfg["top_k"],
                    )
                    if k < len(self.groups[best["group"]])
                ),
            ]
        if step == 5:
            return [
                {**best, "months": month}
                for month in self.cfg["training_months"]
                if training_window(span, month) is not None
            ]
        if step == 6:
            return [{**best, "half_life": half} for half in self.cfg["half_lives"]]
        if step == 7:
            return [
                {**best, "class_weight": weight} for weight in ("uniform", "inverse")
            ]
        if step == 9:
            values = [best]
            for stage, keys in (
                (1, ("fraction",)),
                (2, ("balance",)),
                (3, ("group",)),
                (4, ("ranking", "k")),
                (5, ("months",)),
                (6, ("half_life",)),
                (7, ("class_weight",)),
            ):
                alternatives = sorted(
                    previous[stage]["trials"], key=quality, reverse=True
                )
                choice = next(
                    (
                        trial["candidate"]
                        for trial in alternatives
                        if any((trial["candidate"][k] != best[k] for k in keys))
                    ),
                    None,
                )
                if choice:
                    values.append({**best, **{k: choice[k] for k in keys}})
            if len(values) >= 3:
                values.insert(
                    1,
                    {
                        **best,
                        **{
                            k: v
                            for option in values[1:3]
                            for k, v in option.items()
                            if v != best[k]
                        },
                    },
                )
            return values[: self.cfg["combined_limit"]]
        raise ValueError(f"Unknown step {step}")

    def fold(self, index, stop, threads, candidate_workers, step_only=False):
        definition = self.plan["folds"][index]
        directory = self.output / "exactness" / f"fold-{index}"
        directory.mkdir(parents=True, exist_ok=True)
        fit, score = (definition["TrS"], definition["V"])
        incremental_start = self.incremental_start(index)
        baseline = {**DEFAULT, "months": "incremental"}
        previous = []
        for step in range(min(stop, 9) + 1):
            stage = directory / f"{step:02d}-{STAGES[step]}"
            stage.mkdir(exist_ok=True)
            path = stage / "winner.json"
            if path.exists():
                previous.append(read_json(path))
                continue
            if step_only and step != stop:
                raise FileNotFoundError(
                    f"Run step {step} for fold {index} before step {stop}"
                )
            best = previous[-1]["winner"]["candidate"] if previous else baseline

            def evaluate_candidate(candidate):
                return self.score(
                    candidate,
                    fit,
                    score,
                    directory / "trials",
                    threads,
                    incremental_start=incremental_start,
                )

            print(
                f"fold-{index} · step {step} {STAGES[step]} · em execução", flush=True
            )
            if step == 8:
                trials = self.optuna(
                    best, evaluate_candidate, candidate_workers, threads
                )
            else:
                choices = (
                    [baseline]
                    if step == 0
                    else self.candidates(step, best, fit, previous)
                )
                candidates = {key(v): v for v in [best, *choices]}
                trials = parallel(
                    list(candidates.values()),
                    evaluate_candidate,
                    candidate_workers,
                    threads,
                )
            record = {
                "step": step,
                "name": STAGES[step],
                "winner": max(trials, key=quality),
                "trials": trials,
            }
            artifacts.write_json(path, record)
            print(
                f"fold-{index} · {step} {STAGES[step]} · {record['winner']['metrics']['macro_f1']:.5f}",
                flush=True,
            )
            previous.append(record)
        if stop >= 10:
            refit = directory / "refit"
            refit.mkdir(exist_ok=True)
            marker = refit / "complete.json"
            candidate = previous[-1]["winner"]["candidate"]
            fit_span = [fit[0], score[1]]
            fit_span = training_window(fit_span, candidate["months"], incremental_start)
            if not marker.exists():
                if step_only and stop == 11:
                    raise FileNotFoundError(
                        f"Run retraining for fold {index} before its test"
                    )
                result = self.score(
                    candidate,
                    fit_span,
                    definition["Te"],
                    refit,
                    threads,
                    refit=True,
                    export=True,
                )
                artifacts.write_json(marker, result)
            if stop == 11:
                path = directory / "test.json"
                if not path.exists():
                    result = read_json(marker)
                    fold, _ = self.sampled_fold(
                        candidate, fit_span, definition["Te"], test=True
                    )
                    model = artifacts.load_model(refit / "model.joblib")
                    metrics, resources = self.predict(model, fold, result["features"])
                    artifacts.write_json(
                        path, {**result, "metrics": metrics, "evaluation": resources}
                    )
        return previous

    def optuna(self, best, evaluate_candidate, workers, threads):
        import optuna

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.cfg["seed"]),
        )
        results = [evaluate_candidate(best)]
        while len(study.trials) < self.cfg["optuna_trials"]:
            count = min(
                self.cfg["optuna_batch_size"],
                self.cfg["optuna_trials"] - len(study.trials),
            )
            trials = [study.ask() for _ in range(count)]
            candidates = []
            for trial in trials:
                params = {
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.02, 0.3, log=True
                    ),
                    "n_estimators": trial.suggest_int("n_estimators", 75, 400, step=25),
                    "min_child_weight": trial.suggest_float(
                        "min_child_weight", 1, 16, log=True
                    ),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float(
                        "colsample_bytree", 0.65, 1.0
                    ),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
                }
                candidates.append({**best, "xgb": params})
            completed = parallel(candidates, evaluate_candidate, workers, threads)
            for trial, result in zip(trials, completed):
                study.tell(trial, result["metrics"]["macro_f1"])
                results.append(result)
        return results

    def run(self, stop, indices=None, *, step_only=False):
        indices = (
            list(range(len(self.plan["folds"]))) if indices is None else list(indices)
        )
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any((index < 0 or index >= len(self.plan["folds"]) for index in indices))
        ):
            raise ValueError("Invalid fold selection")
        largest = max(
            (
                sum(
                    (
                        n
                        for day, n in self.rows.items()
                        if self.plan["folds"][i]["TrS"][0]
                        <= day
                        <= self.plan["folds"][i]["V"][1]
                    )
                )
                for i in indices
            )
        )
        workers, threads = worker_limits(
            self.cfg,
            largest * max(self.cfg["coreset_sizes"]),
            self.estimated_width(),
            len(indices) if self.cfg["parallel_axis"] == "folds" else 16,
        )
        print(
            f"{self.cfg['device']} · {self.cfg['parallel_axis']} · {workers} workers · {threads} XGBoost threads por worker",
            flush=True,
        )
        if self.cfg["parallel_axis"] == "folds":
            parallel(
                indices,
                lambda i: self.fold(i, stop, threads, 1, step_only),
                workers,
                threads,
            )
        else:
            for i in indices:
                self.fold(i, stop, threads, workers, step_only)
        self.summarize()

    def summarize(self):
        folds = []
        for i in range(len(self.plan["folds"])):
            directory = self.output / "exactness" / f"fold-{i}"
            stages = [read_json(p) for p in sorted(directory.glob("*/winner.json"))]
            test = directory / "test.json"
            if stages:
                folds.append(
                    {
                        "fold": i,
                        "stages": stages,
                        "selected": stages[-1]["winner"]["candidate"],
                        "test": read_json(test) if test.exists() else None,
                    }
                )
        reports = [f["test"]["metrics"] for f in folds if f["test"] is not None]
        aggregates = {}
        if reports:

            def aggregate(values):
                values = [v for v in values if v is not None]
                return (
                    {
                        "mean": float(np.mean(values)),
                        "std": (
                            float(np.std(values, ddof=1)) if len(values) > 1 else None
                        ),
                        "folds": len(values),
                    }
                    if values
                    else None
                )

            for name in (
                "macro_f1",
                "balanced_accuracy",
                "macro_roc_auc_ovr",
                "accuracy",
                "log_loss",
            ):
                aggregates[name] = aggregate([m[name] for m in reports])
            for label, metric in product(CLASSES, ("precision", "recall", "f1")):
                aggregates[f"{label}/{metric}"] = aggregate(
                    [m["per_class"][label][metric] for m in reports]
                )
        artifacts.write_json(
            self.output / "exactness.json",
            {
                "folds": folds,
                "test_aggregate": aggregates,
                "test_confusion_sum": (
                    np.sum(
                        [report["confusion_matrix"] for report in reports], axis=0
                    ).tolist()
                    if reports
                    else None
                ),
            },
        )

    def deployment(self):
        directory = self.output / "deployment"
        directory.mkdir(exist_ok=True)
        finalists = {}
        for i in range(len(self.plan["folds"])):
            winner = read_json(
                self.output
                / "exactness"
                / f"fold-{i}"
                / "09-refinement"
                / "winner.json"
            )["winner"]
            finalists[key(winner["candidate"])] = winner["candidate"]
        folds = self.plan["folds"]
        candidates = [
            c
            for c in finalists.values()
            if all(
                (
                    training_window(fold["TrS"], c["months"]) is not None
                    for fold in folds
                )
            )
        ][: self.cfg["deployment_limit"]]
        if not candidates:
            raise ValueError("No finalist is available in all development folds")
        by_fold = self.cfg["parallel_axis"] == "folds"
        budget = sum(self.rows.values()) * max(self.cfg["coreset_sizes"])
        workers, threads = worker_limits(
            self.cfg,
            budget,
            len(self.groups["all"]),
            len(folds) if by_fold else len(candidates),
        )

        def evaluate(candidate, index):
            fold = folds[index]
            return self.score(
                candidate,
                fold["TrS"],
                fold["V"],
                directory / f"fold-{index}",
                threads,
                incremental_start=self.incremental_start(index),
            )["metrics"]["macro_f1"]

        def compare(candidate):
            scores = parallel(
                list(range(len(folds))),
                lambda i: evaluate(candidate, i),
                workers if by_fold else 1,
                threads,
            )
            return {
                "candidate": candidate,
                "development_macro_f1": float(np.mean(scores)),
            }

        rows = (
            [compare(c) for c in candidates]
            if by_fold
            else parallel(candidates, compare, workers, threads)
        )
        winner = max(rows, key=lambda row: row["development_macro_f1"])
        _, threads = worker_limits(self.cfg, budget, len(self.groups["all"]), 1)
        dates = self.plan["days"]
        span = training_window(
            [dates[0], dates[-1]],
            winner["candidate"]["months"],
            self.incremental_start(len(folds) - 1),
        )
        boundary = (pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)).date().isoformat()
        result = self.score(
            winner["candidate"],
            span,
            [boundary, boundary],
            directory,
            threads,
            refit=True,
            export=True,
        )
        artifacts.write_json(
            directory / "summary.json",
            {
                "selection": winner,
                "candidates": rows,
                "refit": result,
                "estimate": "development_only",
            },
        )


def quality(result):
    return (
        result["metrics"]["macro_f1"],
        -len(result["features"]),
        -result["train_rows"],
    )
