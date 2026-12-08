"""Experimental pipeline entrypoint: python -m src.models.train --mode experimental.

Stages follow the original Colab order: prepare, baseline, ranking, optimize, refit.
"""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock


def run_experimental(config, config_path, stages, output_dir=None):
    """Execute the temporal experiment stages through the official train entrypoint."""
    order = ["prepare", "baseline", "ranking", "optimize", "refit"]
    if not stages or stages != [stage for stage in order if stage in stages]:
        raise ValueError(
            "Experimental stages must follow prepare, baseline, ranking, optimize, refit"
        )
    settings = config["training"]["experimental"]
    modules = {}
    required = ["temporal"]
    for stage, module in (
        ("ranking", "rankings"),
        ("optimize", "joint_search"),
        ("refit", "refit"),
    ):
        if stage in stages:
            required.append(module)
    try:
        if set(stages) & {"optimize", "refit"}:
            import_module("optuna")
        for name in required:
            modules[name] = import_module("src.models.experimental." + name)
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install requirements.txt for the experimental pipeline"
        ) from error
    workspace = Path(output_dir or settings["workspace"])
    paths = {
        name: workspace / settings[name + "_dir"]
        for name in ("prepared", "cache", "remaining_cache", "study", "final")
    }
    parameters = modules["temporal"].configuration(Path(settings["settings_config"]))
    manifest = Path(config["training"]["manifest_path"])
    airports = Path(settings["airports_path"])
    workspace.mkdir(parents=True, exist_ok=True)
    with FileLock(str(workspace / "experimental.lock"), timeout=0):
        for stage in stages:
            if stage == "prepare":
                from src.data.temporal_split import build_splits

                build_splits(config_path)
                modules["temporal"].prepare(
                    parameters, manifest, airports, paths["prepared"]
                )
            elif stage == "baseline":
                experiment = modules["temporal"].TemporalExperiment(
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
                    modules["rankings"].run_rankings(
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
                run = (
                    modules["joint_search"].run_joint_search
                    if stage == "optimize"
                    else modules["refit"].run_refit
                )
                with FileLock(str(paths["study"] / "study.lock"), timeout=0):
                    if stage == "refit":
                        with FileLock(str(destination / "final.lock"), timeout=0):
                            run(args)
                    else:
                        run(args)
    return {"mode": "experimental", "stages": stages, "workspace": str(workspace)}
