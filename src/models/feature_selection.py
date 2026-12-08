"""Train-only feature selection on all rows of the existing LAIA CVTT folds."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow
import pyarrow.parquet as pq
import xgboost as xgb
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.contract import SPECS
from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    assert_no_leakage_columns,
    load_config,
)
from src.data.temporal_split import load_published_splits, load_split_config
from src.features.flightsense import RATE_KEYS, V2, FoldDelayRates
from src.features.replay import Replay, category_mappings, encode_matrix, labelled_day
from src.features.selection_dataset import RATES_INPUT, prepare_days, stage_train
from src.features.temporal_audit import month_end
from src.models import artifacts
from src.models.evaluation import EvaluationAccumulator
from src.models.experiments import eligible_training_days, temporal_blocks
from src.models.feature_rankings import ranked, train_rankings
from src.models.leverage_sampling import class_quotas, leverage_bases, sampled_positions
from src.models.resources import measure


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def batches(files, columns, batch_size):
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=batch_size, columns=list(columns)
        ):
            yield batch.to_pandas()


class FoldData:
    """Persist train vocabularies and historical rates; stream full partitions."""

    def __init__(
        self, train, validation, original, directory, batch_size, *, freeze_at=None
    ):
        self.train = train
        self.validation = validation
        self.batch_size = batch_size
        self.resident = None
        self.rate_cache = directory / "daily_rates"
        self.rate_cache.mkdir(exist_ok=True)
        self.rates = FoldDelayRates()
        self.categorical = [
            name for name in original if SPECS[name].kind in {"code", "text"}
        ]
        columns = list(dict.fromkeys([*RATES_INPUT, *self.categorical]))
        state = directory / "transform.json"
        if state.is_file():
            saved = _json(state)
            for name in RATE_KEYS:
                self.rates.tables[name] = pd.read_parquet(directory / f"{name}.parquet")
        else:
            vocabs = {name: set() for name in self.categorical}
            counts = np.zeros(len(CLASSES), dtype=np.int64)
            with measure("cpu") as resources:
                for frame in batches(train, columns, batch_size):
                    labels = frame[TARGET_COLUMN].to_numpy()
                    counts += np.bincount(labels, minlength=len(CLASSES))
                    self.rates.update(frame.assign(delayed=labels != 0))
                    for name, vocab in vocabs.items():
                        vocab.update(frame[name].dropna().astype(str).unique())
                self.rates.finish()
                for name, table in self.rates.tables.items():
                    artifacts._atomic(
                        directory / f"{name}.parquet",
                        lambda path: table.to_parquet(path, index=False),
                    )
            saved = {
                "vocabularies": {
                    name: sorted(values) for name, values in vocabs.items()
                },
                "class_counts": counts.tolist(),
                "resources": resources,
            }
            artifacts.write_json(state, saved)
        self.categories = category_mappings(saved["vocabularies"])
        counts = np.array(saved["class_counts"])
        if (counts == 0).any():
            raise ValueError("Every training fold must contain all LAIA classes")
        self.weights = (counts.sum() / (len(CLASSES) * counts)).astype("float32")
        self.train_rows = int(counts.sum())
        # Freeze aggregate-rate state at the start of the validation block.
        self.freeze_rates_at = pd.Timestamp(freeze_at or validation[0].stem, tz="UTC")

    def stream(self, names, training):
        assert_no_leakage_columns(names)
        if self.resident is None or training not in self.resident:
            yield from self._stream_parquet(names, training)
            return
        X, y = self.resident[training]
        indices = [self.column_positions[name] for name in names]
        all_columns = names == self.resident_names
        for start in range(0, len(y), self.batch_size):
            batch = slice(start, start + self.batch_size)
            values = (
                X[batch] if all_columns else np.ascontiguousarray(X[batch][:, indices])
            )
            yield values, y[batch]

    def load_into_ram(self, names, *, training_only=False, reserve_bytes=2 * 1024**3):
        """Materialize encoded train and validation once for repeated selection."""
        sizes = {True: self.train_rows}
        if not training_only:
            sizes[False] = sum(
                pq.ParquetFile(file).metadata.num_rows for file in self.validation
            )
        required = sum(sizes.values()) * (4 * len(names) + 1)
        if required + reserve_bytes > psutil.virtual_memory().available:
            raise MemoryError(
                f"The fold needs {required / 1024**3:.2f} GiB for the float32 matrices "
                "alone. Use a high-RAM runtime; the adaptive run does not spill the dataset to disk."
            )
        self.resident_names = list(names)
        self.column_positions = {name: i for i, name in enumerate(names)}
        resident = {}
        for training, size in sizes.items():
            values = np.empty((size, len(names)), dtype=np.float32)
            labels = np.empty(size, dtype=np.int8)
            position = 0
            for X, y in self._stream_parquet(names, training):
                end = position + len(y)
                values[position:end] = X
                labels[position:end] = y
                position = end
            if position != size:
                raise ValueError("Unexpected row count while loading the fold into RAM")
            resident[training] = values, labels
        self.resident = resident
        if not training_only:
            self.rates.tables.clear()
        return {
            "matrix_bytes": required,
            "train_rows": sizes[True],
            "validation_rows_in_ram": sizes.get(False, 0),
            "columns": len(names),
        }

    def _stream_parquet(self, names, training):
        rate_names = [name for name in names if name in RATE_KEYS]
        columns = [TARGET_COLUMN, *(name for name in names if name not in RATE_KEYS)]
        files = self.train if training else self.validation
        for file in files:
            rate_iter = None
            if rate_names:
                rates = self._daily_rates(file, training)
                rate_iter = iter(
                    rates.iter_batches(batch_size=self.batch_size, columns=rate_names)
                )
            for frame in batches([file], columns, self.batch_size):
                labels = frame.pop(TARGET_COLUMN).to_numpy()
                if rate_iter is not None:
                    rates = next(rate_iter).to_pandas()
                    if len(rates) != len(frame):
                        raise ValueError(
                            f"Rates and feature rows are misaligned: {file.name}"
                        )
                    frame = pd.concat([frame, rates], axis=1)
                yield encode_matrix(frame, names, self.categories), labels

    def _daily_rates(self, file, training):
        output = self.rate_cache / file.name
        if not output.is_file():
            rows = pd.read_parquet(file, columns=list(RATES_INPUT[:-2]))
            rates = pd.DataFrame(
                dict(
                    self.rates.transform(
                        rows, freeze_at=None if training else self.freeze_rates_at
                    )
                )
            )
            artifacts._atomic(output, lambda path: rates.to_parquet(path, index=False))
        return pq.ParquetFile(output)


class ParquetIterator(xgb.DataIter):
    def __init__(self, fold, features, array_module, cache_prefix, device):
        self.fold = fold
        self.features = features
        self.xp = array_module
        self.reset()
        super().__init__(cache_prefix=cache_prefix, on_host=device == "cuda")

    def reset(self):
        self.iterator = iter(self.fold.stream(self.features, training=True))

    def next(self, input_data):
        batch = next(self.iterator, None)
        if batch is None:
            return False
        values, labels = batch
        input_data(
            data=self.xp.asarray(values),
            label=self.xp.asarray(labels),
            weight=self.xp.asarray(self.fold.weights[labels]),
            feature_names=self.features,
        )
        return True


def fit_and_evaluate(fold, names, settings, device, seed, threads):
    if device == "cuda":
        import cupy as xp
    else:
        xp = np
    params = dict(settings)
    rounds = params.pop("num_boost_round")
    params.update(
        objective="multi:softprob",
        num_class=len(CLASSES),
        tree_method="hist",
        device=device,
        seed=seed,
        nthread=threads,
    )
    with tempfile.TemporaryDirectory() as cache, measure(device) as fit:
        in_memory_cpu = fold.resident is not None and device == "cpu"
        cache_prefix = None if in_memory_cpu else str(Path(cache) / "matrix")
        data = ParquetIterator(fold, names, xp, cache_prefix, device)
        matrix_type = (
            xgb.QuantileDMatrix if in_memory_cpu else xgb.ExtMemQuantileDMatrix
        )
        matrix = matrix_type(data, nthread=threads)
        if matrix.num_row() != fold.train_rows:
            raise ValueError("XGBoost did not receive every training flight")
        model = xgb.train(params, matrix, num_boost_round=rounds)
        del matrix, data
    with measure(device) as evaluation:
        counts = EvaluationAccumulator(CLASSES)
        labels, probabilities = [], []
        order = np.array(CLASSES)
        for X, y in fold.stream(names, training=False):
            scores = model.inplace_predict(xp.asarray(X))
            scores = scores.get() if device == "cuda" else scores
            scores = scores.astype(np.float64)
            scores /= scores.sum(axis=1, keepdims=True)
            counts.update(order[y], order[scores.argmax(axis=1)], scores)
            labels.append(y)
            probabilities.append(scores)
        y, proba = np.concatenate(labels), np.concatenate(probabilities)
        indicator = y[:, None] == np.arange(len(CLASSES))
        metrics = counts.result()
        metrics["macro_roc_auc_ovr"] = (
            float(roc_auc_score(indicator, proba, average="macro"))
            if indicator.any(axis=0).all() and (~indicator).any(axis=0).all()
            else None
        )
        metrics["macro_average_precision"] = (
            float(average_precision_score(indicator, proba, average="macro"))
            if indicator.any(axis=0).all()
            else None
        )
    return {
        "features": names,
        "train_rows": fold.train_rows,
        "metrics": metrics,
        "fit": fit,
        "evaluation": evaluation,
        "total_gain": model.get_score(importance_type="total_gain"),
    }


def compare_fold(
    fold,
    catalog,
    directory,
    settings,
    device,
    seed,
    threads,
    *,
    pilot=False,
    adaptive=False,
):
    original = catalog["original"]
    v2 = [*original, *V2]
    all_features = [
        *v2,
        "flightsense_holiday",
        *sorted(catalog["engineered"]),
        *catalog.get("global_history", ()),
    ]
    if len(set(all_features)) != len(all_features):
        raise ValueError("Duplicate feature definitions")
    screened_fisher = None
    if adaptive:
        screen = directory / "fisher_screen.json"
        if not screen.is_file():
            with measure("cpu") as resources:
                scoring = train_rankings(
                    fold.stream(all_features, training=True),
                    all_features,
                    fold.categorical,
                    len(CLASSES),
                    None,
                    seed,
                )
            artifacts.write_json(screen, {**scoring, "resources": resources})
        screened_fisher = _json(screen)["fisher"][:500]
        all_features = [entry["feature"] for entry in screened_fisher]
        if not all_features:
            raise ValueError("No usable training features after Fisher screening")
        with measure("cpu") as resources:
            matrix = fold.load_into_ram(all_features, training_only=True)
        matrix["resources"] = resources
        artifacts.write_json(directory / "matrix.json", matrix)
        print(
            f"{directory.name} · {matrix['matrix_bytes'] / 1024**3:.2f} GiB em RAM",
            flush=True,
        )
    results = {}
    fitted = {}

    def evaluate_trial(name, columns):
        checkpoint = directory / f"{name}.json"
        key = frozenset(columns)
        if not checkpoint.is_file():
            if adaptive and key in fitted:
                original_name = fitted[key]
                result = {**results[original_name], "reused_from": original_name}
            else:
                result = fit_and_evaluate(
                    fold, columns, settings["xgboost"], device, seed, threads
                )
            artifacts.write_json(checkpoint, result)
            print(
                f"{directory.name} · {name} · Macro-F1 {result['metrics']['macro_f1']:.4f}",
                flush=True,
            )
        results[name] = _json(checkpoint)
        fitted.setdefault(key, name)

    if pilot and not adaptive and catalog.get("global_history"):
        evaluate_trial(
            "original_flightsense_v2_global", [*v2, *catalog["global_history"]]
        )
        return results
    if not adaptive:
        evaluate_trial("original", original)
        evaluate_trial("original_flightsense_v2", v2)
        if pilot:
            return results
    evaluate_trial("all", all_features)
    checkpoint = directory / "rankings.json"
    if not checkpoint.is_file():
        with measure("cpu") as resources:
            ranking = train_rankings(
                fold.stream(all_features, training=True),
                all_features,
                fold.categorical,
                len(CLASSES),
                settings["relieff"],
                seed,
                fisher_ranking=screened_fisher,
            )
            gain = results["all"]["total_gain"]
            unusable = set(ranking["unusable_features"])
            candidates = [name for name in all_features if name not in unusable]
            if not candidates:
                raise ValueError("No nonconstant feature with observed training values")
            ranking["total_gain"] = ranked(
                candidates, [gain.get(name, 0) for name in candidates]
            )
        ranking["resources"] = resources
        artifacts.write_json(checkpoint, ranking)
    ranking = _json(checkpoint)
    for method in ("fisher", "relieff", "total_gain"):
        if adaptive:
            available = len(ranking[method])
            sizes = [*range(50, available, 50), available]
            best, stale = -math.inf, 0
            for k in sizes:
                name = f"{method}_top_{k}"
                evaluate_trial(name, [item["feature"] for item in ranking[method][:k]])
                score = results[name]["metrics"]["macro_f1"]
                if score > best:
                    best, stale = score, 0
                else:
                    stale += 1
                    if stale == 2:
                        break
            continue
        for fraction in settings["proportions"]:
            k = max(1, math.ceil(len(ranking[method]) * fraction))
            columns = [item["feature"] for item in ranking[method][:k]]
            evaluate_trial(f"{method}_{fraction:.0%}".replace("%", "pct"), columns)
    return results


def run(
    config_path,
    selection_path,
    output,
    airports,
    device,
    train_path,
    assignments=None,
    *,
    pilot=False,
    global_history=False,
    adaptive=False,
    prepare_only=False,
    prepared=None,
):
    if (prepare_only or prepared) and not adaptive:
        raise ValueError("Prepared feature bundles are supported in adaptive mode")
    if adaptive:
        pilot, global_history = True, True
    if global_history and not pilot:
        raise ValueError("Global history currently runs in the first-fold pilot")
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    settings = yaml.safe_load(Path(selection_path).read_text(encoding="utf-8"))
    preprocessing = load_config(config_path)
    period = load_split_config(config_path)["train"]
    training = config["training"]
    seed, threads = training["seed"], training["threads"]
    batch_size = training["read_batch_size"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_sha = artifacts.source_fingerprint(config_path=config_path)["sha256"]
    source_root = Path(__file__).resolve().parents[2]
    feature_sources = [
        *sorted((source_root / "src/features").glob("*.py")),
        *(
            source_root / name
            for name in (
                "src/data/preprocessor.py",
                "src/data/contract.py",
                "src/data/temporal_split.py",
                "src/models/dataset.py",
                "src/models/transformers.py",
                "src/models/experiments.py",
            )
        ),
        Path(config_path),
    ]
    feature_sha = hashlib.sha256(
        b"".join(hashlib.sha256(path.read_bytes()).digest() for path in feature_sources)
    ).hexdigest()
    if prepared:
        prepared = Path(prepared)
        plan = _json(prepared / "prepared.json")
        if (
            not plan.get("complete")
            or plan["source"] != feature_sha
            or plan["features"] != settings["features"]
        ):
            raise ValueError(
                "Prepared features are incomplete or use a different configuration or source"
            )
    identity = {
        "source": source_sha,
        "settings": settings,
        "device": device,
        "pilot": pilot,
        "global_history": global_history,
        "adaptive": adaptive,
        "train_sha256": (
            plan["train_sha256"]
            if prepared
            else artifacts.file_identity(train_path)["sha256"]
        ),
        "airports_sha256": (
            plan["airports_sha256"]
            if prepared
            else artifacts.file_identity(airports)["sha256"]
        ),
        "assignments_sha256": (
            plan["assignments_sha256"]
            if prepared
            else artifacts.file_identity(assignments)["sha256"] if assignments else None
        ),
        "prepare_only": prepare_only,
        "versions": {
            "xgboost": xgb.__version__,
            "pyarrow": pyarrow.__version__,
            "pandas": pd.__version__,
        },
    }
    checkpoint = output / "run.json"
    if checkpoint.is_file() and _json(checkpoint) != identity:
        raise ValueError(
            "Run configuration or input changed. Choose a new output directory."
        )
    artifacts.write_json(checkpoint, identity)
    if (output / "summary.json").is_file():
        return _json(output / "summary.json")
    if prepared:
        blocks = [
            tuple(tuple(pd.Timestamp(day) for day in window) for window in block)
            for block in plan["blocks"]
        ]
        paths = {
            pd.Timestamp(day): prepared / "datasets" / f"{day}.parquet"
            for day in plan["days"]
        }
        if missing := [path.name for path in paths.values() if not path.is_file()]:
            raise FileNotFoundError(
                f"Missing prepared Parquet files: {', '.join(missing[:5])}"
            )
        catalog = _json(prepared / "datasets" / "catalog.json")
    else:
        days = eligible_training_days(train_path, batch_size)
        blocks = list(
            temporal_blocks(train_path, training["cv_splits"], batch_size, days=days)
        )
        if pilot:
            blocks = blocks[:1]
            (first_day, _), (_, last_day) = blocks[0]
            days = days[(days >= first_day) & (days <= last_day)]
        global_ends = tuple(window[1] for window in blocks[0]) if global_history else ()
        paths, catalog = prepare_days(
            train_path,
            days,
            period,
            preprocessing,
            settings["features"],
            output / "datasets",
            airports,
            assignments,
            include_history=adaptive or not pilot,
            global_history_ends=global_ends,
            compact=prepare_only,
        )
        if prepare_only:
            plan = {
                "complete": True,
                "source": feature_sha,
                "features": settings["features"],
                "blocks": [
                    [[day.date().isoformat() for day in window] for window in block]
                    for block in blocks
                ],
                "days": [day.date().isoformat() for day in paths],
                **{
                    key: identity[key]
                    for key in ("train_sha256", "airports_sha256", "assignments_sha256")
                },
            }
            artifacts.write_json(output / "prepared.json", plan)
            return plan
    reports = []
    for number, (train_days, validation_days) in enumerate(blocks):
        directory = output / f"fold-{number}"
        directory.mkdir(exist_ok=True)
        train = [
            path for day, path in paths.items() if train_days[0] <= day <= train_days[1]
        ]
        validation = [
            path
            for day, path in paths.items()
            if validation_days[0] <= day <= validation_days[1]
        ]
        fold = FoldData(train, validation, catalog["original"], directory, batch_size)
        artifacts.write_json(
            directory / "partitions.json",
            {
                "train": [file.stem for file in train],
                "validation": [file.stem for file in validation],
                "class_weights": dict(zip(CLASSES, fold.weights.tolist())),
            },
        )
        reports.append(
            compare_fold(
                fold,
                catalog,
                directory,
                settings,
                device,
                seed,
                threads,
                pilot=pilot,
                adaptive=adaptive,
            )
        )
    summary = output / "summary.json"
    if pilot:
        result = {"pilot": True, "fold": 0, "experiments": reports[0]}
        if adaptive:
            subsets = {
                name: trial for name, trial in reports[0].items() if name != "all"
            }
            best_by_method = {
                method: max(
                    (name for name in subsets if name.startswith(f"{method}_top_")),
                    key=lambda name: (
                        subsets[name]["metrics"]["macro_f1"],
                        -len(subsets[name]["features"]),
                    ),
                )
                for method in ("fisher", "relieff", "total_gain")
            }
            selected = max(
                best_by_method.values(),
                key=lambda name: (
                    subsets[name]["metrics"]["macro_f1"],
                    -len(subsets[name]["features"]),
                ),
            )
            result.update(
                best_by_method=best_by_method,
                selected=selected,
                selected_features=subsets[selected]["features"],
            )
        artifacts.write_json(summary, result)
        return result
    averages = {
        name: float(
            np.mean([report[name]["metrics"]["macro_f1"] for report in reports])
        )
        for name in reports[0]
    }
    selected = max(averages, key=averages.get)
    result = {
        "selected": selected,
        "cv_macro_f1": averages,
        "selected_features_by_fold": [
            report[selected]["features"] for report in reports
        ],
        "folds": [
            {name: trial["metrics"] for name, trial in report.items()}
            for report in reports
        ],
        "future_studies": {
            "hyperparameter_optimization": "pending",
            "dataset_subset": "pending",
        },
    }
    artifacts.write_json(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--selection", default="configs/feature_selection.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--airports")
    parser.add_argument("--assignments")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Compare two baselines on the complete first CVTT fold",
    )
    parser.add_argument(
        "--global-history",
        action="store_true",
        help="Run the combined original, FlightSense V2 and global history pilot",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Run top-k selection in steps of 50 on the first CVTT fold",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--raw")
    source.add_argument("--train-parquet")
    source.add_argument("--prepared")
    args = parser.parse_args()
    if not args.prepared and not args.airports:
        parser.error("--airports is required when preparing features")
    if args.prepared:
        if args.prepare_only or args.assignments:
            parser.error(
                "--prepared cannot be combined with --prepare-only or --assignments"
            )
        train = None
    elif args.manifest:
        train = load_published_splits(args.manifest, names=("train",))["train"]
    elif args.train_parquet:
        train = Path(args.train_parquet)
    else:
        period = load_split_config(args.config)["train"]
        train = stage_train(
            args.raw, period, Path(args.output) / "inputs" / "train.parquet"
        )
    run(
        args.config,
        args.selection,
        args.output,
        args.airports,
        args.device,
        train,
        args.assignments,
        pilot=args.pilot or args.global_history,
        global_history=args.global_history,
        adaptive=args.adaptive,
        prepare_only=args.prepare_only,
        prepared=args.prepared,
    )


def mature(path, cutoff):
    observed = pq.read_table(path, columns=["outcome_available"]).to_pandas()[
        "outcome_available"
    ]
    return np.flatnonzero(observed.lt(cutoff).to_numpy())


def take_rows(source, path, positions, columns=None):
    if not path.is_file():
        table = pq.read_table(source, columns=columns).take(positions)
        artifacts._atomic(path, lambda temporary: pq.write_table(table, temporary))
    return path


def supplement(
    source,
    train,
    original,
    cutoff,
    previous_total,
    output,
    config,
    *,
    sampling_features=None,
):
    """Keep the original sample, adding Leverage rows only from the incoming block."""
    output.mkdir(parents=True, exist_ok=True)
    names = sampling_features or _json(Path("configs/sampling_features.json"))["features"]
    columns = list(
        dict.fromkeys(
            [*RATES_INPUT, *original, *(n for n in names if n not in RATE_KEYS)]
        )
    )
    eligible = output / "eligible"
    eligible.mkdir(exist_ok=True)
    files = []
    for path in source:
        rows = mature(path, cutoff)
        if len(rows):
            files.append(
                (path, take_rows(path, eligible / path.name, rows, columns), rows)
            )
    total = previous_total + sum(len(rows) for _, _, rows in files)
    existing = sum(pq.ParquetFile(path).metadata.num_rows for path in train)
    budget = (round(total * 0.05) if not train else total // 20) - existing
    if budget < len(CLASSES):
        raise ValueError(f"O bloco só permite adicionar {budget} voos dentro dos 5%.")
    transform = output / "sampling_transform"
    transform.mkdir(exist_ok=True)
    data = FoldData(
        [path for _, path, _ in files],
        [],
        original,
        transform,
        config["batch_size"],
        freeze_at=cutoff.date().isoformat(),
    )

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
            added.append(
                take_rows(path, output / path.name, rows[positions[a:b] - offset])
            )
        offset = end
    artifacts.write_json(
        output / "sampling.json",
        {
            "eligible": total,
            "previous": existing,
            "added": budget,
            "seed": config["seed"],
            "sampling_features": names,
            "source_files": [artifacts.file_identity(path) for path in source],
            "indices_sha256": artifacts.file_identity(index)["sha256"],
        },
    )
    return [*train, *added], total


def prepare_sample(
    source, days, frozen, plan, preprocessing, airports, output, settings
):
    """Use original class quotas and leverage races for each incremental block."""
    original = frozen["catalog"]["original"]
    names = list(dict.fromkeys([*frozen["sampling_features"], *original]))
    replay = Replay(
        source,
        plan,
        preprocessing,
        airports,
        names,
        frozen["catalog"],
        future_block_end=month_end,
    )
    boundaries = list(map(pd.Timestamp, settings["sampling_boundaries"]))
    train, previous_files = [], []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        directory = output / f"block-{index}"
        directory.mkdir()
        paths = []
        for day in days[(days >= start) & (days < end)]:
            path = directory / f"{day.date()}.parquet"
            frame = labelled_day(replay, day)
            frame.to_parquet(path, index=False)
            paths.append(path)
        # TrS and V mature at the start of T, as in the original final refit.
        cutoff = boundaries[max(2, index + 1)].tz_localize("UTC")
        previous_total = sum(len(mature(path, cutoff)) for path in previous_files)
        train, total = supplement(
            paths,
            train,
            original,
            cutoff,
            previous_total,
            output / f"sample-{index}",
            settings,
            sampling_features=frozen["sampling_features"],
        )
        previous_files.extend(paths)
    return train, total


def enrich_sample(source, sampled, frozen, plan, preprocessing, airports, output):
    names = list(dict.fromkeys([*frozen["features"], *frozen["catalog"]["original"]]))
    replay = Replay(
        source,
        plan,
        preprocessing,
        airports,
        names,
        frozen["catalog"],
        future_block_end=month_end,
    )
    output.mkdir()
    paths = []
    for sample in sorted(sampled, key=lambda path: path.name):
        positions = pq.read_table(sample, columns=["raw_position"]).column(0).to_numpy()
        frame = labelled_day(replay, pd.Timestamp(sample.stem), positions=positions)
        path = output / sample.name
        frame.to_parquet(path, index=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    main()
