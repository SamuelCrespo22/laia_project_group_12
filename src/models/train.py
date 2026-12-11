"""Run baseline experiments or retrain the frozen configuration: python -m src.models.train --help.

``--mode fixed`` is the one training pipeline that Docker (docker/Dockerfile.train,
training.yml on VM 1) and Google Colab (notebooks/colab_training.ipynb) both run:
the frozen hyperparameters, a given set (``--hyperparameters``) or an Optuna
study followed by the final fit (``--tuning optuna``). See docs/training.md.
"""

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

from src.data.preprocessor import load_config
from src.data.temporal_split import (
    build_splits,
    load_published_splits,
    load_split_config,
)
from src.features.temporal_audit import FEATURE_SEMANTICS
from src.models import artifacts
from src.models.coreset import (
    FoldData,
    enrich_sample,
    feature_plan,
    limit_days,
    prepare_sample,
)
from src.models.dataset import eligible_training_days
from src.models.evaluation import evaluate_bundle, measure
from src.models.factory import fit_precomputed
from src.models.tracking import (
    check_server,
    coreset_sha256,
    register_fixed_candidate,
)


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
        help="Fixed mode: skip, report or apply the promotion rule (default "
        "dry-run: the champion alias only moves with an explicit apply)",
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
    tuning = parser.add_argument_group(
        "fixed mode: hyperparameters (one pipeline for Docker and Colab)"
    )
    tuning.add_argument(
        "--tuning",
        choices=["none", "optuna"],
        default="none",
        help="optuna: search the hyperparameters on the coreset, then fit the "
        "final model with the best trial (training.tuning)",
    )
    tuning.add_argument(
        "--trials", type=int, help="Completed trials the study must reach"
    )
    tuning.add_argument(
        "--resume-study",
        metavar="RUN_ID",
        help="Continue the study stored in this MLflow study run",
    )
    tuning.add_argument("--study-name", help="Name of a new study")
    tuning.add_argument(
        "--hyperparameters",
        metavar="FILE",
        help="YAML/JSON XGBoost parameters replacing the frozen ones",
    )
    resources = parser.add_argument_group(
        "fixed mode: computational resources (never change what is computed)"
    )
    resources.add_argument("--threads", type=int, help="CPU threads")
    resources.add_argument(
        "--memory-reserve-mb", type=int, help="RAM kept free while training"
    )
    args = parser.parse_args(argv)
    if args.no_promote and args.promotion not in (None, "disabled"):
        parser.error("--no-promote contradicts --promotion")
    promotion = "disabled" if args.no_promote else (args.promotion or "dry-run")
    fixed_only = {
        "--tuning": args.tuning != "none",
        "--trials": args.trials is not None,
        "--resume-study": args.resume_study is not None,
        "--study-name": args.study_name is not None,
        "--hyperparameters": args.hyperparameters is not None,
        "--threads": args.threads is not None,
        "--memory-reserve-mb": args.memory_reserve_mb is not None,
    }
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
    used = [name for name, given in fixed_only.items() if given]
    if used and config["training"].get("mode") != "fixed":
        parser.error(f"{', '.join(used)} require --mode fixed")
    if config["training"].get("mode") == "experimental":
        if args.experiment_config or args.final_test or args.no_promote:
            parser.error(
                "Experimental stages use training.experimental and local study outputs"
            )
        stages = args.stages or ["prepare", "baseline", "ranking", "optimize", "refit"]
        from src.models.experimental import run_experimental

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
        if args.tuning == "none" and any(
            fixed_only[name] for name in ("--trials", "--resume-study", "--study-name")
        ):
            parser.error(
                "--trials, --resume-study and --study-name need --tuning optuna"
            )
        if args.tuning == "optuna" and args.hyperparameters:
            parser.error("--hyperparameters and --tuning optuna are exclusive")
        report = run_fixed(
            args.config,
            output,
            tracking=not args.no_tracking and config["training"]["tracking"]["enabled"],
            promotion=promotion,
            profile=args.profile,
            smoke_days=args.smoke_days,
            tuning=args.tuning,
            trials=args.trials,
            resume_study=args.resume_study,
            study_name=args.study_name,
            hyperparameters=args.hyperparameters,
            compute={
                "threads": args.threads,
                "memory_reserve_mb": args.memory_reserve_mb,
            },
        )
        print(json.dumps({"output": output, "registry": report.get("registry")}))
        return report
    if args.no_promote or args.promotion or args.profile != "full":
        parser.error("--no-promote, --promotion and --profile require --mode fixed")
    output = args.output_dir or str(
        Path(config["training"]["output_dir"])
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    from src.models.experiments import run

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


def fit_bundle(features, frozen, plan, settings, config_path, airports, output, stages):
    """One CPU XGBoost fit on the engineered sample, frozen into a serving bundle.

    ``features`` are the per-day engineered files in date order. Rates and
    vocabularies come from them only, and freeze at ``plan["period"]["end"]``.
    ``stages`` receives the fitting and bundle measures. Returns the bundle,
    its digest, the training rows and the fit cost.
    """
    model_dir = output / "fitted"
    model_dir.mkdir()
    with measure("cpu") as stages["fitting"]:
        train_rows, cost = _fit(features, frozen, plan, settings, model_dir)
    with measure("cpu") as stages["bundle"]:
        bundle, digest = artifacts.build_feature_bundle(
            output, model_dir, frozen, plan, config_path, airports
        )
    return bundle, digest, train_rows, cost


def _fit(features, frozen, plan, settings, model_dir):
    fold = FoldData(
        features,
        [],
        frozen["catalog"]["original"],
        model_dir,
        settings["batch_size"],
        freeze_at=plan["period"]["end"],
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
    artifacts.write_json(model_dir / "fit.json", {"rows": fold.train_rows, "fit": cost})
    del model
    fold.resident = None
    return fold.train_rows, cost


def verification_rows(paths, bundle, count=500):
    """Named float32 rows of the trained sample, encoded by the bundle's frozen
    transform exactly as evaluation and serving encode them."""
    from src.features.replay import FrozenTransform

    transform = FrozenTransform.from_package(bundle)
    frame = pd.read_parquet(paths[0]).head(count)
    return pd.DataFrame(transform.matrix(frame), columns=transform.features).astype(
        "float32"
    )


def run_fixed(
    config_path,
    output,
    *,
    tracking=True,
    promotion="dry-run",
    profile="full",
    smoke_days=5,
    promote=None,
    tuning="none",
    trials=None,
    resume_study=None,
    study_name=None,
    hyperparameters=None,
    compute=None,
):
    """The training pipeline that Docker and Colab both run.

    ``tuning="optuna"`` searches the hyperparameters on the engineered coreset
    (``src.models.tuning``) and fits the final model with the best trial;
    ``hyperparameters`` is a file replacing the frozen XGBoost parameters;
    otherwise the frozen winner is fitted. ``compute`` overrides the threads
    and memory reserve. The candidate is registered; the champion alias only
    moves with ``promotion="apply"``.
    """
    from src.models.runtime import apply_resources, check_runtime

    if promote is not None:  # Compatibility with the former boolean argument.
        promotion = "apply" if promote else "disabled"
    if profile not in ("full", "smoke") or (profile == "smoke" and smoke_days < 1):
        raise ValueError("Profile must be full, or smoke with at least one day")
    if profile == "smoke" and promotion == "apply":
        raise ValueError("A smoke run cannot apply the promotion rule")
    if tuning not in ("none", "optuna"):
        raise ValueError("Tuning must be none or optuna")
    if tuning == "optuna" and hyperparameters is not None:
        raise ValueError("Defined hyperparameters and an Optuna study are exclusive")
    if resume_study is not None and (tuning != "optuna" or not tracking):
        raise ValueError("Resuming a study needs --tuning optuna and MLflow")
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    runtime = check_runtime(config["training"]["runtime"])
    effective = apply_resources(config, **(compute or {}))
    settings = {**config["training"]["fixed"], "seed": config["training"]["seed"]}
    frozen = yaml.safe_load(
        Path(settings["winner_config"]).read_text(encoding="utf-8")
    )["fixed_model"]
    validate_fixed(config, frozen)
    source_of_parameters = {"source": "frozen", "trial": frozen["trial"]}
    if hyperparameters is not None:
        from src.models.tuning import defined_configuration

        frozen, sha = defined_configuration(frozen, hyperparameters)
        source_of_parameters = {"source": "file", "file_sha256": sha}
    options = None
    if tuning == "optuna":
        options = dict(config["training"]["tuning"])
        if trials is None:
            trials = options["smoke_trials" if profile == "smoke" else "trials"]
        if trials < 1:
            raise ValueError("A study needs at least one trial")
        inner = settings["sampling_boundaries"][1:-1]
        if str(options["validation_start"]) not in inner:
            raise ValueError(
                "training.tuning.validation_start must be an inner sampling "
                f"boundary ({', '.join(inner)}), so tuning rows matured before it"
            )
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
    experiment = settings["experiment_name"] + (
        "" if profile == "full" else f"/{profile}"
    )
    run_tags = {
        "training.platform": runtime["platform"],
        "env.python": runtime["python"],
        "env.runtime_verified": str(runtime["verified"]),
        "hyperparameters.source": source_of_parameters["source"],
        **{f"resources.{key}": str(value) for key, value in effective.items()},
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    artifacts.write_json(output / "runtime.json", runtime)
    artifacts.write_json(
        output / "status.json",
        {"state": "running", "profile": profile, "promotion": promotion},
    )
    stages = {}
    study_run = None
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
            plan = feature_plan(periods["train"], frozen)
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
            identity = {
                # The split files' contents; the manifest names a random run id.
                "train_sha256": artifacts.file_identity(splits["train"])["sha256"],
                "frozen_sha256": artifacts.file_identity(settings["winner_config"])[
                    "sha256"
                ],
                "coreset_sha256": coreset_sha256(sample_dir),
                "profile": profile,
                "smoke_days": smoke_days if profile == "smoke" else None,
            }
            provenance = artifacts.provenance(config_path)
            if options is not None:
                from src.models.tuning import tune, tuned_configuration

                with measure("cpu") as stages["tuning"]:
                    study, study_run = tune(
                        enriched,
                        frozen,
                        settings,
                        options,
                        output / "tuning",
                        identity=identity,
                        trials=trials,
                        study_name=study_name,
                        experiment=experiment if tracking else None,
                        resume_run=resume_study,
                        run_tags={
                            **run_tags,
                            "git.commit": provenance["git_commit"] or "unknown",
                            "run_profile": profile,
                        },
                    )
                frozen = tuned_configuration(frozen, study)
                source_of_parameters = {
                    "source": "optuna",
                    **{
                        key: study[key]
                        for key in (
                            "study_name",
                            "study_run_id",
                            "best_trial",
                            "best_tuning_macro_f1",
                            "reference_tuning_macro_f1",
                            "trials_complete",
                        )
                    },
                }
            bundle, digest, train_rows, cost = fit_bundle(
                enriched, frozen, plan, settings, config_path, airports, output, stages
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
                "train_rows": train_rows,
                "eligible": total,
                "training_days": len(days),
                "validation": validation,
                "validation_sha256": artifacts.file_identity(splits["validation"])[
                    "sha256"
                ],
                "train_sha256": identity["train_sha256"],
                "split_manifest_sha256": artifacts.file_identity(
                    Path(config["training"]["manifest_path"])
                )["sha256"],
                "frozen_sha256": identity["frozen_sha256"],
                "coreset_sha256": identity["coreset_sha256"],
                "hyperparameters": {
                    **source_of_parameters,
                    "parameters": frozen["parameters"],
                },
                "runtime": runtime,
                "compute": effective,
                "provenance": provenance,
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
                extra = [(output / "runtime.json", "environment")]
                tags = {
                    **run_tags,
                    "hyperparameters.source": source_of_parameters["source"],
                }
                if options is not None:
                    extra.append((output / "tuning/summary.json", "tuning"))
                    tags.update(
                        {
                            "optuna.study_name": study["study_name"],
                            "optuna.study_run_id": study["study_run_id"],
                            "optuna.best_trial": str(study["best_trial"]),
                        }
                    )
                if hyperparameters is not None:
                    extra.append((Path(hyperparameters), "hyperparameters"))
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
                        tags=tags,
                        params={
                            "hyperparameters_source": tags["hyperparameters.source"]
                        },
                        extra_artifacts=extra,
                        version_tags={
                            "hyperparameters.source": tags["hyperparameters.source"],
                            "training.platform": runtime["platform"],
                        },
                        parent_run_id=study_run and study_run.run_id,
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
        if study_run is not None:
            study_run.finish(
                tags={
                    "candidate_run_id": report["registry"]["run_id"],
                    "registered_version": report["registry"]["version"],
                }
            )
        artifacts.write_json(
            output / "status.json",
            {"state": "completed", "profile": profile, "promotion": promotion},
        )
        return report
    except Exception:
        artifacts.write_json(output / "status.json", {"state": "failed"})
        if study_run is not None:
            study_run.finish("FAILED")
        raise


if __name__ == "__main__":
    main()
