"""Run baseline experiments or retrain the frozen configuration: python -m src.models.train --help."""

import argparse
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from scripts.create_temporal_splits import build_splits
from src.data.preprocessor import load_config
from src.data.temporal_split import load_published_splits, load_split_config
from src.features.temporal_audit import FEATURE_SEMANTICS
from src.models import artifacts
from src.models.dataset import eligible_training_days
from src.models.evaluation import evaluate_bundle
from src.models.experiments import run, run_experimental
from src.models.factory import fit_precomputed
from src.models.feature_selection import FoldData, enrich_sample, prepare_sample
from src.models.resources import measure
from src.models.tracking import check_server, register_fixed_candidate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--experiment-config", help="YAML overlay containing only training settings"
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "ablations", "sequential", "fixed", "experimental"],
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["A", "B", "C", "prepare", "baseline", "ranking", "optimize", "refit"],
    )
    parser.add_argument(
        "--output-dir", help="New directory; existing runs are never overwritten"
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Evaluate selected model on held-out test after CV selection",
    )
    parser.add_argument(
        "--no-tracking", action="store_true", help="Do not log this run to MLflow"
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Alias of --promotion disabled: keep the fixed candidate in staging",
    )
    parser.add_argument(
        "--promotion",
        choices=["disabled", "dry-run", "apply"],
        help="Fixed mode: skip, report or apply the promotion rule (default apply)",
    )
    parser.add_argument(
        "--profile",
        choices=["full", "smoke"],
        default="full",
        help="Fixed mode: smoke limits the days of every sampling block and of "
        "validation; it registers under the smoke-test alias, never staging",
    )
    parser.add_argument(
        "--smoke-days",
        type=int,
        default=5,
        help="Days per sampling block and validation days of the smoke profile",
    )
    args = parser.parse_args(argv)
    if args.no_promote and args.promotion not in (None, "disabled"):
        parser.error("--no-promote contradicts --promotion")
    default = "dry-run" if args.profile == "smoke" else "apply"
    promotion = "disabled" if args.no_promote else (args.promotion or default)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.no_tracking:
        config["training"]["tracking"] = {"enabled": False}
    if args.experiment_config:
        overlay = yaml.safe_load(
            Path(args.experiment_config).read_text(encoding="utf-8")
        )
        if set(overlay) != {"training"}:
            raise ValueError("Experiment overlay may only change training settings")
        config["training"].update(overlay["training"])
        config["training"]["experiment_config_path"] = args.experiment_config
    if args.mode:
        config["training"]["mode"] = args.mode
    if config["training"].get("mode") == "experimental":
        if args.experiment_config or args.final_test or args.no_promote:
            parser.error(
                "Experimental stages use training.experimental and local study outputs"
            )
        stages = args.stages or ["prepare", "baseline", "ranking", "optimize", "refit"]
        report = run_experimental(config, args.config, stages, args.output_dir)
        print(json.dumps(report))
        return report
    if args.stages:
        if config["training"].get("mode") != "sequential":
            raise ValueError("--stages requires sequential mode")
        if set(args.stages) - {"A", "B", "C"}:
            parser.error("Sequential stages are A, B and C")
        config["training"].setdefault("search", {})["stages"] = args.stages
    if config["training"].get("mode") == "fixed":
        if args.experiment_config or args.final_test:
            parser.error(
                "Fixed training uses its frozen configuration and official validation"
            )
        output = args.output_dir or str(
            Path(config["training"]["fixed"]["output_dir"])
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
        if args.profile == "smoke" and promotion == "apply":
            parser.error("A smoke run can only use --promotion disabled or dry-run")
        report = run_fixed(
            args.config,
            output,
            tracking=not args.no_tracking and config["training"]["tracking"]["enabled"],
            promotion=promotion,
            profile=args.profile,
            smoke_days=args.smoke_days,
        )
        print(json.dumps({"output": output, "registry": report.get("registry")}))
        return report
    if args.no_promote or args.promotion or args.profile != "full":
        parser.error("--no-promote, --promotion and --profile require --mode fixed")
    output = args.output_dir or str(
        Path(config["training"]["output_dir"])
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    report = run(config, args.config, load_config(args.config), output, args.final_test)
    print(f"Selected: {report['selected']}; artifacts: {output}")
    return report


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_fixed(config, frozen):
    settings = config["training"]["fixed"]
    for key, width in (("features", 217), ("sampling_features", 25)):
        if len(frozen[key]) != width or len(set(frozen[key])) != width:
            raise ValueError(f"Expected {width} distinct ordered {key}")
    boundaries = list(map(pd.Timestamp, settings["sampling_boundaries"]))
    train = config["temporal_split"]["train"]
    if (
        len(boundaries) != 4
        or boundaries != sorted(set(boundaries))
        or boundaries[0] < pd.Timestamp(train["start"])
        or boundaries[-1] != pd.Timestamp(train["end"])
        or settings["threads"] < 1
        or settings["batch_size"] < 1
        or settings["memory_reserve_mb"] < 0
    ):
        raise ValueError("Invalid incremental sampling boundaries or resource settings")
    if config["temporal_split"]["validation"]["start"] < train["end"]:
        raise ValueError("Training overlaps validation")
    if frozen["parameters"]["class_weight"] != "balanced":
        raise ValueError("The frozen winner requires balanced class weights")


def limit_days(days, boundaries, count):
    """Keep the first ``count`` days of every block delimited by ``boundaries``."""
    kept = []
    for start, end in zip(boundaries, boundaries[1:]):
        kept.extend(days[(days >= start) & (days < end)][:count])
    return pd.DatetimeIndex(kept)


def cgroup_memory_peak():
    """Peak memory of this container's cgroup, including page cache, if exposed."""
    for path in (
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    ):
        try:
            return int(Path(path).read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def verification_rows(paths, bundle, count=500):
    """Named float32 rows of the trained sample, encoded by the bundle's frozen
    transform exactly as evaluation and serving encode them."""
    from src.features.replay import FrozenTransform

    transform = FrozenTransform.from_package(bundle)
    frame = pd.read_parquet(paths[0]).head(count)
    return pd.DataFrame(
        transform.matrix(frame), columns=transform.features
    ).astype("float32")


def run_fixed(
    config_path,
    output,
    *,
    tracking=True,
    promotion="apply",
    profile="full",
    smoke_days=5,
    promote=None,
):
    if promote is not None:  # Compatibility with the former boolean argument.
        promotion = "apply" if promote else "disabled"
    if profile not in ("full", "smoke") or (profile == "smoke" and smoke_days < 1):
        raise ValueError("Profile must be full, or smoke with at least one day")
    if profile == "smoke" and promotion == "apply":
        raise ValueError("A smoke run cannot apply the promotion rule")
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    settings = {**config["training"]["fixed"], "seed": config["training"]["seed"]}
    frozen = yaml.safe_load(
        Path(settings["winner_config"]).read_text(encoding="utf-8")
    )["fixed_model"]
    validate_fixed(config, frozen)
    if version("scikit-learn") != settings["serving_sklearn_version"]:
        raise ValueError(
            "Training scikit-learn must match serving. Install "
            "docker/requirements-training.txt in the training environment."
        )
    periods = load_split_config(config_path)
    preprocessing = load_config(config_path)
    if (preprocessing.on_time_max, preprocessing.moderate_delay_max) != (15, 60):
        raise ValueError(
            "feature pipeline serving requires the frozen target thresholds"
        )
    airports = Path(settings["airports_path"])
    if artifacts.file_identity(airports)["sha256"] != frozen["airports_sha256"]:
        raise ValueError("Airport snapshot differs from the frozen configuration")
    published_manifest = (
        Path(config["temporal_split"]["output_dir"]) / "temporal_split_manifest.json"
    )
    if (
        published_manifest.resolve()
        != Path(config["training"]["manifest_path"]).resolve()
    ):
        raise ValueError(
            "Training manifest must reference the official splitter output"
        )
    if tracking:
        mlflow.set_tracking_uri(
            os.environ.get("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"]
        )
        check_server(mlflow.get_tracking_uri())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    artifacts.write_json(
        output / "status.json",
        {"state": "running", "profile": profile, "promotion": promotion},
    )
    stages = {}
    try:
        with threadpool_limits(limits=settings["threads"]), measure("cpu") as resources:
            # Rebuild with the official splitter rather than reuse a stale manifest.
            with measure("cpu") as stages["splits"]:
                build_splits(config_path)
                splits = load_published_splits(
                    config["training"]["manifest_path"], names=("train", "validation")
                )
            source = [str(splits["train"]), str(splits["validation"])]
            days = eligible_training_days(splits["train"], settings["batch_size"])
            if profile == "smoke":
                days = limit_days(
                    days,
                    list(map(pd.Timestamp, settings["sampling_boundaries"])),
                    smoke_days,
                )
            plan = {
                "period": periods["train"],
                "feature_options": frozen["feature_options"],
                "folds": frozen["history_folds"],
            }
            sample_dir = output / "samples"
            sample_dir.mkdir()
            with measure("cpu") as stages["sampling"]:
                sampled, total = prepare_sample(
                    str(splits["train"]),
                    days,
                    frozen,
                    plan,
                    preprocessing,
                    airports,
                    sample_dir,
                    settings,
                )
            with measure("cpu") as stages["engineering"]:
                enriched = enrich_sample(
                    str(splits["train"]),
                    sampled,
                    frozen,
                    plan,
                    preprocessing,
                    airports,
                    output / "features",
                )
            model_dir = output / "fitted"
            model_dir.mkdir()
            with measure("cpu") as stages["fitting"]:
                fold = FoldData(
                    enriched,
                    [],
                    frozen["catalog"]["original"],
                    model_dir,
                    settings["batch_size"],
                    freeze_at=periods["train"]["end"],
                )
                fold.load_into_ram(
                    frozen["features"],
                    training_only=True,
                    reserve_bytes=settings["memory_reserve_mb"] * 1024**2,
                )
                model, cost = fit_precomputed(
                    fold,
                    frozen["features"],
                    frozen["parameters"],
                    {"seed": settings["seed"], "device": "cpu"},
                    settings["threads"],
                )
                artifacts.save_model(model, model_dir / "model.joblib")
                artifacts.write_json(
                    model_dir / "fit.json", {"rows": fold.train_rows, "fit": cost}
                )
                del model
                fold.resident = None
            with measure("cpu") as stages["bundle"]:
                bundle, digest = artifacts.build_feature_bundle(
                    output, model_dir, frozen, plan, config_path, airports
                )
            validation_days = smoke_days if profile == "smoke" else None

            def evaluate(candidate):
                return evaluate_bundle(
                    candidate,
                    source,
                    splits["validation"],
                    periods["validation"],
                    batch_size=settings["batch_size"],
                    threads=settings["threads"],
                    max_days=validation_days,
                )

            with measure("cpu") as stages["evaluation"]:
                validation = evaluate(bundle)
            report = {
                "profile": profile,
                "promotion_mode": promotion,
                "fit": cost,
                "train_rows": fold.train_rows,
                "eligible": total,
                "training_days": len(days),
                "validation": validation,
                "validation_sha256": artifacts.file_identity(splits["validation"])[
                    "sha256"
                ],
                "train_sha256": artifacts.file_identity(splits["train"])["sha256"],
                "split_manifest_sha256": artifacts.file_identity(
                    Path(config["training"]["manifest_path"])
                )["sha256"],
                "frozen_sha256": artifacts.file_identity(settings["winner_config"])[
                    "sha256"
                ],
                "provenance": artifacts.provenance(config_path),
                "feature_semantics": FEATURE_SEMANTICS,
                "bundle_sha256": digest,
                "stages": stages,
                # Former keys, kept for readers of earlier reports.
                "sampling": stages["sampling"],
                "engineering": stages["engineering"],
                "evaluation": stages["evaluation"],
            }
            artifacts.write_json(output / "report.json", report)
            if tracking:
                with measure("cpu") as stages["registry"]:
                    report["registry"] = register_fixed_candidate(
                        config,
                        output,
                        bundle,
                        digest,
                        report,
                        evaluate,
                        promotion=promotion,
                        alias="staging" if profile == "full" else "smoke-test",
                        profile=profile,
                        verification_rows=verification_rows(enriched, bundle),
                    )
        report["resources"] = {**resources, "cgroup_peak_bytes": cgroup_memory_peak()}
        artifacts.write_json(output / "report.json", report)
        if tracking:
            client = mlflow.MlflowClient()
            run_id = report["registry"]["run_id"]
            client.log_artifact(run_id, str(output / "report.json"))
            for name, value in stages["registry"].items():
                if value is not None:
                    client.log_metric(run_id, f"stage.registry.{name}", value)
            for name, value in report["resources"].items():
                if value is not None:
                    client.log_metric(run_id, f"total.{name}", value)
        artifacts.write_json(
            output / "status.json",
            {"state": "completed", "profile": profile, "promotion": promotion},
        )
        return report
    except Exception:
        artifacts.write_json(output / "status.json", {"state": "failed"})
        raise


def run_refit(args):
    from functools import partial

    import optuna
    import pyarrow.parquet as pq

    from src.features.selection_dataset import prepare_days, prepare_months
    from src.models.artifacts import read_json, resume_json
    from src.models.evaluation import evaluate_precomputed as evaluate
    from src.models.experiments import BASE, configuration
    from src.models.factory import fit_precomputed as fit
    from src.models.feature_selection import FoldData, mature, supplement, take_rows
    from src.models.search import existing_fold, recover_fold_two

    config = configuration(args.config)
    config["seed"] = read_json(args.study / "inputs.json")["seed"]
    plan = read_json(args.prepared / "prepared.json")
    db = args.study / "study.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(db)
    study = optuna.load_study(
        study_name=config.get("study_name", "flight-delay-joint-search"),
        storage=f"sqlite:///{db.as_posix()}",
    )
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if len(completed) < 70:
        raise ValueError(
            f"O estudo tem {len(completed)} trials concluídos. São necessários os 70 pedidos."
        )
    best = max(
        sorted(completed, key=lambda trial: trial.number)[:70],
        key=lambda trial: trial.value,
    )
    params = best.user_attrs["configuration"]
    features = next(
        (row["features"] for row in best.user_attrs["fold_results"] if row["fold"] == 2)
    )
    if len(features) != params["k"] or len(set(features)) != len(features):
        raise ValueError("A lista de colunas do melhor trial está incompleta.")
    freeze = {
        "trial": best.number,
        "validation_macro_f1": best.value,
        "parameters": params,
        "features": features,
        "fold": 2,
    }
    resume_json(args.output / "frozen.json", freeze)
    print(
        f"Trial {best.number} · {len(features)} features fixas · Macro-F1 V {best.value:.6f}",
        flush=True,
    )
    try:
        fold = existing_fold(2, args.cache, args.prepared)
    except FileNotFoundError:
        first = existing_fold(1, args.cache, args.prepared)
        fold = recover_fold_two(
            args.cache,
            args.prepared,
            args.study,
            first.baseline["candidate"],
            args.manifest,
            args.airports,
        )
    definition = plan["folds"][2]
    test_start, test_end = definition["Te"]
    cutoff = pd.Timestamp(test_start, tz="UTC")
    final_cutoff = pd.Timestamp(test_end, tz="UTC") + pd.Timedelta(days=1)
    train_cache = args.output / "mature_tr"
    train_cache.mkdir(exist_ok=True)
    original_train = []
    for path in fold.train:
        positions = mature(path, cutoff)
        if len(positions):
            original_train.append(
                path
                if len(positions) == pq.ParquetFile(path).metadata.num_rows
                else take_rows(path, train_cache / path.name, positions)
            )
    training_total = sum(
        (
            len(mature(args.prepared / "datasets" / f"{day}.parquet", cutoff))
            for day in plan["days"]
            if fold.span[0] <= day <= fold.span[1]
        )
    )
    combined, eligible = supplement(
        fold.validation,
        original_train,
        fold.original,
        cutoff,
        training_total,
        args.output / "sample_v",
        config,
    )

    def train_model(paths, name, boundary):
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        data = FoldData(
            paths,
            [],
            fold.original,
            directory,
            config["batch_size"],
            freeze_at=boundary,
        )
        model_path = directory / "model.joblib"
        report = directory / "fit.json"
        if not (model_path.is_file() and report.is_file()):
            data.load_into_ram(features, training_only=True)
            print(f"{name} · {data.train_rows:,} voos · treino XGBoost", flush=True)
            model, cost = fit(
                data, features, params, config, config["max_xgboost_threads"]
            )
            artifacts.save_model(model, model_path)
            artifacts.write_json(report, {"rows": data.train_rows, "fit": cost})
            data.resident = None
        return (data, model_path)

    data, model_path = train_model(combined, "tr_v", test_start)
    test_dir = args.output / "test_features"
    raw = load_published_splits(args.manifest, names=("train",))["train"]
    if (
        artifacts.file_identity(raw)["sha256"] != plan["train"]
        or artifacts.file_identity(args.airports)["sha256"] != plan["airports"]
    ):
        raise ValueError("Os dados BTS não correspondem à preparação da experiência.")
    days = pd.DatetimeIndex(
        [day for day in plan["days"] if test_start <= day <= test_end]
    )
    endpoints = tuple(
        (
            pd.Timestamp(day)
            for day in sorted(
                {
                    block[1]
                    for definition in plan["folds"]
                    for block in definition.values()
                }
            )
        )
    )
    prep = partial(
        prepare_days,
        raw,
        period=plan["period"],
        preprocessing=load_config(BASE),
        settings=plan["feature_options"],
        output=test_dir,
        airports=args.airports,
        global_history_ends=endpoints,
        compact=True,
    )
    test = [
        path for paths, _ in prepare_months(days, prep, 2) for path in paths.values()
    ]
    test_report = args.output / "tr_v" / "test.json"
    if not test_report.exists():
        data.validation = test
        metrics, cost = evaluate(
            artifacts.load_model(model_path), data, features, config["device"]
        )
        artifacts.write_json(
            test_report,
            {
                "metrics": metrics,
                "evaluation": cost,
                "test_window": [test_start, test_end],
            },
        )
    print(
        f"Tr + V · Macro-F1 em T {read_json(test_report)['metrics']['macro_f1']:.6f}",
        flush=True,
    )
    final_previous = sum(
        (
            len(mature(args.prepared / "datasets" / f"{day}.parquet", final_cutoff))
            for day in plan["days"]
            if fold.span[0] <= day <= definition["V"][1]
        )
    )
    final_train, final_total = supplement(
        test,
        combined,
        fold.original,
        final_cutoff,
        final_previous,
        args.output / "sample_t",
        config,
    )
    _, final_model = train_model(final_train, "tr_v_t", final_cutoff.date().isoformat())
    artifacts.write_json(
        args.output / "summary.json",
        {
            **freeze,
            "tr_v": {
                **read_json(model_path.parent / "fit.json"),
                "eligible": eligible,
                "test": read_json(test_report),
            },
            "tr_v_t": {
                **read_json(final_model.parent / "fit.json"),
                "eligible": final_total,
                "model": str(final_model),
                "cutoff_utc": final_cutoff.isoformat(),
            },
        },
    )


if __name__ == "__main__":
    main()
