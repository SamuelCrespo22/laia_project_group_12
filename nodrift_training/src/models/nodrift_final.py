"""Fit the frozen Optuna winner on Tr+V and then on Tr+V+T."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock

from scripts.evaluate_top25_cvtt import read_json, resume_json
from src.data.preprocessor import CLASSES, load_config
from src.data.temporal_split import load_published_splits
from src.features.flightsense import RATE_KEYS
from src.features.selection_dataset import RATES_INPUT, prepare_days, prepare_months
from src.models import artifacts
from src.models.feature_selection import FoldData
from src.models.leverage_sampling import class_quotas, leverage_bases, sampled_positions
from src.models.nodrift import BASE, TOP25, configuration
from src.models.nodrift_joint import existing_fold, recover_fold_two
from src.models.nodrift_progressive import evaluate, fit


def mature(path, cutoff):
    observed = pq.read_table(path, columns=["outcome_available"]).to_pandas()["outcome_available"]
    return np.flatnonzero(observed.lt(cutoff).to_numpy())


def take_rows(source, path, positions, columns=None):
    if not path.is_file():
        table = pq.read_table(source, columns=columns).take(positions)
        artifacts._atomic(path, lambda temporary: pq.write_table(table, temporary))
    return path


def supplement(source, train, original, cutoff, previous_total, output, config):
    """Keep the original sample, adding Leverage rows only from the incoming block."""
    output.mkdir(parents=True, exist_ok=True)
    names = read_json(TOP25)["features"]
    columns = list(dict.fromkeys([*RATES_INPUT, *original, *(n for n in names if n not in RATE_KEYS)]))
    eligible = output / "eligible"
    eligible.mkdir(exist_ok=True)
    files = []
    for path in source:
        rows = mature(path, cutoff)
        if len(rows):
            files.append((path, take_rows(path, eligible / path.name, rows, columns), rows))
    total = previous_total + sum(len(rows) for _, _, rows in files)
    existing = sum(pq.ParquetFile(path).metadata.num_rows for path in train)
    budget = total // 20 - existing
    if budget < len(CLASSES):
        raise ValueError(f"O bloco só permite adicionar {budget} voos dentro dos 5%.")
    transform = output / "sampling_transform"
    transform.mkdir(exist_ok=True)
    data = FoldData([path for _, path, _ in files], [], original, transform,
                    config["batch_size"], freeze_at=cutoff.date().isoformat())
    def stream():
        return data.stream(names, training=True)
    index = output / "indices.npy"
    if not index.is_file():
        counts, bases, _ = leverage_bases(stream(), len(names), len(CLASSES))
        quotas = class_quotas(counts, budget / int(counts.sum()))
        positions = sampled_positions(stream(), quotas, config["seed"], bases)
        def write(path):
            with Path(path).open("wb") as target:
                np.save(target, positions, allow_pickle=False)
        artifacts._atomic(index, write)
    positions = np.load(index, allow_pickle=False)
    if len(positions) != budget:
        raise ValueError("O número de índices guardados difere do orçamento de 5%.")
    added = []
    offset = 0
    for path, _, rows in files:
        end = offset + len(rows)
        a, b = positions.searchsorted([offset, end])
        if a < b:
            added.append(take_rows(path, output / path.name, rows[positions[a:b] - offset]))
        offset = end
    artifacts.write_json(output / "sampling.json", {"eligible": total, "previous": existing, "added": budget})
    return [*train, *added], total


def run(args):
    config = configuration(args.config)
    config["seed"] = read_json(args.study / "inputs.json")["seed"]
    plan = read_json(args.prepared / "prepared.json")
    db = args.study / "study.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(db)
    study = optuna.load_study(
        study_name="laia-nodrift-joint-feature-windows-gain",
        storage=f"sqlite:///{db.as_posix()}",
    )
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if len(completed) < 70:
        raise ValueError(f"O estudo tem {len(completed)} trials concluídos. São necessários os 70 pedidos.")
    best = max(sorted(completed, key=lambda trial: trial.number)[:70], key=lambda trial: trial.value)
    params = best.user_attrs["configuration"]
    features = next(row["features"] for row in best.user_attrs["fold_results"] if row["fold"] == 2)
    if len(features) != params["k"] or len(set(features)) != len(features):
        raise ValueError("A lista de colunas do melhor trial está incompleta.")
    freeze = {"trial": best.number, "validation_macro_f1": best.value, "parameters": params,
              "features": features, "fold": 2}
    resume_json(args.output / "frozen.json", freeze)
    print(f"Trial {best.number} · {len(features)} features fixas · Macro-F1 V {best.value:.6f}", flush=True)
    try:
        fold = existing_fold(2, args.cache, args.prepared)
    except FileNotFoundError:
        first = existing_fold(1, args.cache, args.prepared)
        fold = recover_fold_two(args.cache, args.prepared, args.study, first.baseline["candidate"],
                                args.manifest, args.airports)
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
            original_train.append(path if len(positions) == pq.ParquetFile(path).metadata.num_rows
                                  else take_rows(path, train_cache / path.name, positions))
    training_total = sum(len(mature(args.prepared / "datasets" / f"{day}.parquet", cutoff))
                         for day in plan["days"] if fold.span[0] <= day <= fold.span[1])
    combined, eligible = supplement(fold.validation, original_train, fold.original, cutoff, training_total,
                                    args.output / "sample_v", config)

    def train_model(paths, name, boundary):
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        data = FoldData(paths, [], fold.original, directory, config["batch_size"], freeze_at=boundary)
        model_path = directory / "model.joblib"
        report = directory / "fit.json"
        if not (model_path.is_file() and report.is_file()):
            data.load_into_ram(features, training_only=True)
            print(f"{name} · {data.train_rows:,} voos · treino XGBoost", flush=True)
            model, cost = fit(data, features, params, config, config["max_xgboost_threads"])
            artifacts.save_model(model, model_path)
            artifacts.write_json(report, {"rows": data.train_rows, "fit": cost})
            data.resident = None
        return data, model_path

    data, model_path = train_model(combined, "tr_v", test_start)
    test_dir = args.output / "test_features"
    raw = load_published_splits(args.manifest, names=("train",))["train"]
    if (artifacts.file_identity(raw)["sha256"] != plan["train"]
        or artifacts.file_identity(args.airports)["sha256"] != plan["airports"]):
        raise ValueError("Os dados BTS não correspondem à preparação da experiência.")
    days = pd.DatetimeIndex([day for day in plan["days"] if test_start <= day <= test_end])
    endpoints = tuple(pd.Timestamp(day) for day in sorted({
        block[1] for definition in plan["folds"] for block in definition.values()
    }))
    prep = partial(prepare_days, raw, period=plan["period"], preprocessing=load_config(BASE),
                   settings=plan["feature_options"], output=test_dir, airports=args.airports,
                   global_history_ends=endpoints, compact=True)
    test = [path for paths, _ in prepare_months(days, prep, 2) for path in paths.values()]
    test_report = args.output / "tr_v" / "test.json"
    if not test_report.exists():
        data.validation = test
        metrics, cost = evaluate(artifacts.load_model(model_path), data, features, config["device"])
        artifacts.write_json(test_report, {"metrics": metrics, "evaluation": cost,
                                           "test_window": [test_start, test_end]})
    print(f"Tr + V · Macro-F1 em T {read_json(test_report)['metrics']['macro_f1']:.6f}", flush=True)

    # Count the now-mature Tr and V population at the later deployment cutoff.
    final_previous = sum(len(mature(args.prepared / "datasets" / f"{day}.parquet", final_cutoff))
                         for day in plan["days"] if fold.span[0] <= day <= definition["V"][1])
    final_train, final_total = supplement(test, combined, fold.original, final_cutoff, final_previous,
                                          args.output / "sample_t", config)
    _, final_model = train_model(final_train, "tr_v_t", final_cutoff.date().isoformat())
    artifacts.write_json(args.output / "summary.json", {
        **freeze, "tr_v": {**read_json(model_path.parent / "fit.json"), "eligible": eligible,
                          "test": read_json(test_report)},
        "tr_v_t": {**read_json(final_model.parent / "fit.json"), "eligible": final_total,
                   "model": str(final_model), "cutoff_utc": final_cutoff.isoformat()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cache", "prepared", "study", "output", "manifest", "airports"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.study / "study.lock"), timeout=0), FileLock(str(args.output / "final.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
