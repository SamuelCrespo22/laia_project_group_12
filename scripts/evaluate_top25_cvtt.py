"""Prepare published training days and evaluate one frozen Top 25 on CVTT."""

import argparse
import os
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import yaml

from src.data.preprocessor import filter_valid_flights, load_config
from src.data.temporal_split import load_published_splits, load_split_config
from src.features.dataset import build_feature_dataset
from src.features.flightsense import RATE_KEYS, airport_zones, timed_flights
from src.features.generate import _timed_histories
from src.features.history import history_entity_name
from src.features.relations import RELATIONS
from src.features.selection_dataset import (
    _features_for_day,
    _period_rows,
    month_source,
    prepare_days,
)
from src.models import artifacts
from src.models.artifacts import read_json as read_json
from src.models.artifacts import resume_json as resume_json
from src.models.experiments import eligible_training_days, temporal_blocks
from src.models.feature_selection import FoldData, fit_and_evaluate
from src.models.transformers import validate_scheduled_features

CONFIG = Path("configs/config.yaml")
SELECTION = Path("configs/feature_selection.yaml")
CORETAB_PERCENTAGES = (0.01, 0.03, 0.05, 0.10, 0.20)
RANDOM_FRACTIONS = (0.50, 0.25, 0.10, 0.05)
MAX_MACRO_F1_LOSS = 0.01


def settings():
    return (
        yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["training"],
        yaml.safe_load(SELECTION.read_text(encoding="utf-8")),
    )


def copy_checkpoint(source, target):
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        artifacts._atomic(target, lambda temporary: shutil.copyfile(source, temporary))


def selective_histories(catalog, names):
    histories = {}
    relations = {}
    for name in names:
        definition = catalog["engineered"].get(name)
        if not definition or definition["family"] == "individual":
            continue
        if definition["family"] == "relation":
            relation = name.split("__", 1)[0]
            relations[relation] = RELATIONS[relation]
            inputs = definition["inputs"]
        else:
            inputs = [name]
        for column in inputs:
            entity, signal, period, calculator = column.split("__")
            if calculator != "mean":
                raise ValueError(
                    f"Unsupported selectively extracted calculator: {calculator}"
                )
            window, resolution = period.split("_")
            histories.setdefault((window, resolution), set()).add((entity, signal))
    return histories, relations


def prepare_selected(
    source,
    days,
    period,
    airports,
    selection,
    datasets,
    catalog,
    names,
    reuse,
    *,
    cache_month=False,
):
    """Read completed checkpoints by column and compute only required histories."""
    zones = airport_zones(airports)
    preprocessing = load_config(CONFIG)
    history_specs, relations = selective_histories(catalog, names)
    fields = list(
        dict.fromkeys(
            [
                "prediction_at",
                "outcome_available",
                "delay_severity",
                *catalog["original"],
                *(name for name in names if name not in RATE_KEYS),
            ]
        )
    )
    if set(names).intersection(catalog.get("global_history", ())):
        raise ValueError(
            "This selective preprocessor expects the saved Top 25 without global-history columns"
        )
    paths = {}
    first = pd.Timestamp(period["start"])
    if cache_month and any(
        not (datasets / f"{day.date()}.{ext}").is_file()
        for day in days
        for ext in ("json", "parquet")
    ):
        source = month_source(source, days[0].to_period("M"))
    for day in days:
        stamp = day.date().isoformat()
        target = datasets / f"{stamp}.parquet"
        checkpoint = target.with_suffix(".json")
        paths[day] = target
        if target.is_file() and checkpoint.is_file():
            continue
        if shutil.disk_usage(datasets).free < 512 * 1024**2:
            raise OSError(
                "Less than 512 MiB free. Free space before resuming preparation."
            )
        started = perf_counter()
        cached = reuse / "datasets" / target.name if reuse is not None else None
        reused = (
            cached is not None
            and cached.is_file()
            and cached.with_suffix(".json").is_file()
        )
        if reused:
            frame = pd.read_parquet(cached, columns=fields)
        else:
            start, end = max(first, day - pd.Timedelta(days=3)), day + pd.Timedelta(
                days=1
            )
            raw = _period_rows(source, start, end)
            frame, _ = _features_for_day(
                raw,
                day,
                start,
                zones,
                preprocessing,
                selection,
                None,
                include_history=False,
            )
            observations = timed_flights(
                validate_scheduled_features(raw),
                zones,
                selection["release_lag_minutes"],
                bts_tail_at_cutoff=selection["bts_tail_at_cutoff"],
            )
            targets = filter_valid_flights(
                observations.loc[observations.FL_DATE.eq(day)]
            )
            options = [
                {
                    "coverage_start": start.tz_localize("UTC") + pd.Timedelta(hours=12),
                    "coverage_end": (day + pd.Timedelta(days=2)).tz_localize("UTC"),
                    "windows": [window],
                    "resolution": resolution,
                    "calculators": {"mean": None},
                }
                for window, resolution in history_specs
            ]
            pairs = set().union(*history_specs.values())
            _, histories, _ = _timed_histories(targets, observations, options, pairs)
            streams = []
            for observed, stream in histories:
                airport = stream.get("airport_column", "ORIGIN")
                role = history_entity_name(
                    stream["entities"][0],
                    airport,
                    stream.get("query_airport_column", airport),
                )
                window_pairs = history_specs[stream["windows"][0], stream["resolution"]]
                signals = tuple(
                    signal
                    for signal in stream["signals"]
                    if (role, signal) in window_pairs
                )
                if signals:
                    streams.append((observed, {**stream, "signals": signals}))
            derived, _ = build_feature_dataset(targets, streams, relations=relations)
            missing = [name for name in fields if name not in frame]
            frame = pd.concat(
                [frame, derived[missing].reset_index(drop=True).astype("float32")],
                axis=1,
            )
            frame = frame[fields]
        artifacts._atomic(
            target, lambda path: frame.to_parquet(path, index=False, compression="zstd")
        )
        elapsed = perf_counter() - started
        artifacts.write_json(
            checkpoint, {"rows": len(frame), "seconds": elapsed, "reused": reused}
        )
        print(f"{stamp} · {len(frame):,} voos · {elapsed:.1f}s", flush=True)
    return paths


def prepare(train, airports, output, reuse=None, top25=None):
    """Reuse completed compatible daily Parquet and prepare missing CVTT days."""
    training, selection = settings()
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "source": artifacts.source_fingerprint(config_path=CONFIG)["sha256"],
        "features": selection["features"],
        "train_sha256": artifacts.file_identity(train)["sha256"],
        "airports_sha256": artifacts.file_identity(airports)["sha256"],
        "assignments_sha256": None,
    }
    if top25:
        identity["selected_features"] = read_json(top25)["features"]
        if not reuse or len(set(identity["selected_features"])) != 25:
            raise ValueError(
                "Selective preparation requires the Top 25 and previous daily cache"
            )
    resume_json(output / "run.json", identity)
    if (output / "prepared.json").is_file():
        return
    batch_size = training["read_batch_size"]
    days = eligible_training_days(train, batch_size)
    blocks = list(temporal_blocks(train, training["cv_splits"], batch_size, days=days))
    boundaries = sorted({window[1] for block in blocks for window in block})
    datasets = output / "datasets"
    datasets.mkdir(exist_ok=True)
    if reuse:
        previous = read_json(reuse / "run.json")
        prior_features = previous.get("features") or previous["settings"]["features"]
        if prior_features != identity["features"] or any(
            previous[key] != identity[key]
            for key in (
                "source",
                "train_sha256",
                "airports_sha256",
                "assignments_sha256",
            )
        ):
            raise ValueError("The previous feature checkpoints use different inputs")
        existing = reuse / "datasets"
        copy_checkpoint(existing / "catalog.json", datasets / "catalog.json")
        # The previous job used the first fold's global observation boundaries.
        # Recompute the February boundary only if the reusable source covers it.
        first_boundaries = {window[1] for window in blocks[0]}
        for day in (() if top25 else days):
            if day in boundaries and day not in first_boundaries:
                continue
            stem = day.date().isoformat()
            files = [existing / f"{stem}.parquet", existing / f"{stem}.json"]
            if all(file.is_file() for file in files):
                for file in files:
                    copy_checkpoint(file, datasets / file.name)
    period = load_split_config(CONFIG)["train"]
    if top25:
        paths = prepare_selected(
            pads.dataset(train, format="parquet"),
            days,
            period,
            airports,
            selection["features"],
            datasets,
            read_json(datasets / "catalog.json"),
            identity["selected_features"],
            reuse,
        )
    else:
        paths, _ = prepare_days(
            train,
            days,
            period,
            load_config(CONFIG),
            selection["features"],
            datasets,
            airports,
            include_history=True,
            global_history_ends=boundaries,
            compact=True,
        )
    artifacts.write_json(
        output / "prepared.json",
        {
            **identity,
            "complete": True,
            "scope": "cvtt_top25_full",
            "days": [day.date().isoformat() for day in paths],
            "blocks": [
                [[day.date().isoformat() for day in window] for window in block]
                for block in blocks
            ],
        },
    )


def compare_subsets(fold, names, full, directory, params, device, seed, threads):
    from scripts.compare_top25_coresets import TrainingSubset, save_indices
    from src.data.preprocessor import CLASSES
    from src.models.coretab import MulticlassCoreTab
    from src.models.resources import measure

    directory.mkdir(exist_ok=True)
    X, y = fold.resident[True]
    core_names = {percent: f"coretab_{percent:.2f}" for percent in CORETAB_PERCENTAGES}
    requested = [
        percent
        for percent, name in core_names.items()
        if not (directory / f"{name}_selection.json").is_file()
    ]
    if requested:
        print(f"{directory.parent.name} · CoreTab: a construir grupos", flush=True)
        labels = pd.Series(y, dtype=int)
        with measure(device) as grouping:
            selector = MulticlassCoreTab(len(CLASSES), device).fit_groups(
                pd.DataFrame(X, columns=names, copy=False), labels
            )
        for percent in requested:
            name = core_names[percent]
            with measure("cpu") as selection:
                indices = selector.select_indices(labels, percent, seed)
            path = directory / f"{name}_indices.npy"
            save_indices(path, indices)
            artifacts.write_json(
                directory / f"{name}_selection.json",
                {
                    "rows": len(indices),
                    "grouping": grouping,
                    "selection": selection,
                    "indices_sha256": artifacts.file_identity(path)["sha256"],
                },
            )
        del selector, labels

    def trial(name, indices, selection):
        path = directory / f"{name}.json"
        if not path.is_file():
            if len(indices) == len(y):
                scored = {**full, "reused_full": True}
            else:
                scored = fit_and_evaluate(
                    TrainingSubset(fold, indices), names, params, device, seed, threads
                )
            if scored["metrics"]["support"] != full["metrics"]["support"]:
                raise ValueError(
                    "Subset validation must include the same flights as Full"
                )
            artifacts.write_json(path, {**scored, "row_selection": selection})
        scored = read_json(path)
        print(
            f"{directory.parent.name} · {name} · {len(indices):,} voos · "
            f"Macro-F1 {scored['metrics']['macro_f1']:.6f}",
            flush=True,
        )
        return scored

    def random_trial(size):
        name = f"random_n_{size}"
        path = directory / f"{name}_indices.npy"
        if (directory / f"{name}.json").is_file():
            return read_json(directory / f"{name}.json")
        with measure("cpu") as selection:
            indices = np.sort(
                np.random.default_rng(seed).choice(len(y), size, replace=False)
            )
        save_indices(path, indices)
        return trial(name, indices, {"selection": selection})

    results = {
        f"random_{fraction:.0%}": random_trial(round(len(y) * fraction))
        for fraction in RANDOM_FRACTIONS
    }
    for name in core_names.values():
        metadata = read_json(directory / f"{name}_selection.json")
        path = directory / f"{name}_indices.npy"
        if metadata["indices_sha256"] != artifacts.file_identity(path)["sha256"]:
            raise ValueError(f"CoreTab row indices have changed: {path}")
        indices = np.load(path, allow_pickle=False)
        results[name] = trial(name, indices, metadata)
        results[f"random_matched_{name}"] = random_trial(len(indices))
    return results


def summarize_subsets(reports, subsets):
    models = {"full": reports}
    for name in subsets[0]:
        models[name] = [fold[name] for fold in subsets]
    reference = sum(model["metrics"]["macro_f1"] for model in reports) / len(reports)
    rows = {}
    for name, folds in models.items():
        score = sum(fold["metrics"]["macro_f1"] for fold in folds) / len(folds)
        retained = sum(fold["train_rows"] for fold in folds) / sum(
            fold["train_rows"] for fold in reports
        )
        rows[name] = {
            "cv_macro_f1": score,
            "macro_f1_loss": reference - score,
            "retained_fraction": retained,
            "eligible": reference - score <= MAX_MACRO_F1_LOSS + 1e-12,
        }
    selected = min(
        (name for name in rows if rows[name]["eligible"]),
        key=lambda name: (
            rows[name]["retained_fraction"],
            -rows[name]["cv_macro_f1"],
            name,
        ),
    )
    return {
        "selected": selected,
        "max_macro_f1_loss": MAX_MACRO_F1_LOSS,
        "experiments": rows,
        "folds": subsets,
    }


def evaluate(prepared, top25, output, device, *, coresets=False, leverage=False):
    training, selection = settings()
    plan = read_json(prepared / "prepared.json")
    if not plan["complete"] or plan["scope"] != "cvtt_top25_full":
        raise ValueError("Expected the complete CVTT feature dataset, not a pilot")
    if (
        len(plan["blocks"]) != training["cv_splits"]
        or plan["features"] != selection["features"]
    ):
        raise ValueError("The prepared dataset and current CVTT configuration differ")
    chosen = read_json(top25)
    previous = read_json(top25.parent / "run.json")
    prior = previous["plan"]
    if previous["previous"]["settings"] != selection:
        raise ValueError(
            "The frozen Top 25 came from a different experiment configuration"
        )
    for name in ("train_sha256", "airports_sha256", "assignments_sha256"):
        if prior[name] != plan[name]:
            raise ValueError(
                f"The Top 25 was produced with different input data: {name}"
            )
    # Both the ranking days and the validation used to settle on k=25 must
    # be inside the training window of every fold evaluated below.
    for (train_start, train_end), _ in plan["blocks"]:
        if any(not train_start <= day <= train_end for day in prior["days"]):
            raise ValueError(
                "The Top 25 was selected using data outside a CVTT training window"
            )
    names = chosen["features"]
    if len(names) != 25 or len(set(names)) != 25:
        raise ValueError("Expected the saved list of 25 distinct features")
    if plan.get("selected_features", names) != names:
        raise ValueError("The prepared Parquet contain a different set of features")
    output.mkdir(parents=True, exist_ok=True)
    resume_json(
        output / "run.json",
        {
            "prepared_sha256": artifacts.file_identity(prepared / "prepared.json")[
                "sha256"
            ],
            "top25_sha256": artifacts.file_identity(top25)["sha256"],
            "settings": selection,
            "device": device,
            "seed": training["seed"],
            "threads": training["threads"],
        },
    )
    catalog = read_json(prepared / "datasets" / "catalog.json")
    reports = []
    subsets = []
    leverage_results = []
    if leverage:
        from scripts.compare_top25_leverage import FRACTION, compare

        resume_json(
            output / "leverage_plan.json",
            {
                "algorithm": "class_stratified_leverage_v1",
                "sample_fraction": FRACTION,
            },
        )
        summary = output / "summary.json"
        if summary.is_file() and "leverage" in read_json(summary):
            return
    if coresets:
        from src.models.coretab import CORETAB_REVISION

        resume_json(
            output / "coreset_plan.json",
            {
                "coretab_revision": CORETAB_REVISION,
                "coretab_percentages": list(CORETAB_PERCENTAGES),
                "random_fractions": list(RANDOM_FRACTIONS),
                "max_macro_f1_loss": MAX_MACRO_F1_LOSS,
            },
        )
        summary = output / "summary.json"
        if summary.is_file() and "coresets" in read_json(summary):
            return
    for i, (train_window, val_window) in enumerate(plan["blocks"]):
        directory = output / f"fold-{i}"
        directory.mkdir(exist_ok=True)
        path = directory / "full.json"
        if not path.is_file() or coresets or leverage:
            train = partition(prepared, plan, train_window)
            validation = partition(prepared, plan, val_window)
            fold = FoldData(
                train,
                validation,
                catalog["original"],
                directory,
                training["read_batch_size"],
            )
            if not leverage:
                fold.load_into_ram(names, training_only=True)
            if not path.is_file():
                result = fit_and_evaluate(
                    fold,
                    names,
                    selection["xgboost"],
                    device,
                    training["seed"],
                    training["threads"],
                )
                result.update(train_window=train_window, validation_window=val_window)
                artifacts.write_json(path, result)
            if coresets:
                subsets.append(
                    compare_subsets(
                        fold,
                        names,
                        read_json(path),
                        directory / "coresets",
                        selection["xgboost"],
                        device,
                        training["seed"],
                        training["threads"],
                    )
                )
            if leverage:
                leverage_results.append(
                    compare(
                        fold,
                        names,
                        read_json(path),
                        directory / "leverage",
                        selection["xgboost"],
                        device,
                        training["seed"],
                        training["threads"],
                    )
                )
            del fold
        reports.append(read_json(path))
        print(
            f"fold-{i} · Macro-F1 {reports[-1]['metrics']['macro_f1']:.6f}", flush=True
        )
    report = {
        "features": names,
        "folds": reports,
        "cv_macro_f1": sum(r["metrics"]["macro_f1"] for r in reports) / len(reports),
    }
    if coresets:
        report["coresets"] = summarize_subsets(reports, subsets)
    if leverage:
        report["leverage"] = summarize_subsets(reports, leverage_results)
    artifacts.write_json(output / "summary.json", report)


def partition(prepared, plan, window):
    start, end = window
    return [
        prepared / "datasets" / f"{day}.parquet"
        for day in plan["days"]
        if start <= day <= end
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--airports", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--reuse", type=Path)
    prep.add_argument("--top25", type=Path)
    train = commands.add_parser("evaluate")
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--top25", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = train.add_mutually_exclusive_group()
    mode.add_argument("--coresets", action="store_true")
    mode.add_argument("--leverage", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        source = load_published_splits(args.manifest, names=("train",))["train"]
        prepare(source, args.airports, args.output, args.reuse, args.top25)
    else:
        evaluate(
            args.prepared,
            args.top25,
            args.output,
            args.device,
            coresets=args.coresets,
            leverage=args.leverage,
        )


if __name__ == "__main__":
    main()
