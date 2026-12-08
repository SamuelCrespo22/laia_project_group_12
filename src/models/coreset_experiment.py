"""Resumable CoreTab comparison over the published LAIA temporal protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import confusion_matrix

from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    load_config,
)
from src.data.temporal_split import load_published_splits, load_split_config
from src.models import artifacts
from src.models.coretab import CORETAB_REVISION, MulticlassCoreTab
from src.models.dataset import prepare_split, raw_batches, training_frame
from src.models.experiments import temporal_blocks
from src.models.resources import measure

PERCENTAGES = (0.01, 0.03, 0.05, 0.10, 0.20)
MODEL_PARAMS = {
    "objective": "multi:softprob",
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "tree_method": "hist",
}


def numeric_frame(X, y, columns):
    # Use the project's minimal numeric feature set and XGBoost's missing routing.
    features = X.loc[:, columns].astype("float32")
    labels = pd.Series(pd.Categorical(y, categories=CLASSES).codes, index=X.index)
    if (labels < 0).any():
        raise ValueError("Unexpected target class")
    return features, labels


def load_rows(path, period, preprocessing, batch_size, columns, window=None):
    """Materialize only compact numeric features, in published row order."""
    features, labels = [], []
    for raw in raw_batches(path, period, preprocessing, batch_size):
        if window is not None:
            raw = raw.loc[raw.FL_DATE.between(*window)]
        if raw.empty:
            continue
        frame = training_frame(raw, preprocessing)
        X, y = numeric_frame(frame, frame[TARGET_COLUMN], columns)
        features.append(X.to_numpy())
        labels.append(y.to_numpy())
    if not labels or not any(len(chunk) for chunk in labels):
        raise ValueError("Empty temporal partition")
    return pd.DataFrame(np.concatenate(features), columns=columns), pd.Series(
        np.concatenate(labels)
    )


def score(model, X, y, batch_size):
    labels = np.arange(len(CLASSES))
    counts = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for start in range(0, len(y), batch_size):
        batch = slice(start, start + batch_size)
        counts += confusion_matrix(y.iloc[batch], model.predict(X.iloc[batch]), labels=labels)
    divisor = counts.sum(axis=0) + counts.sum(axis=1)
    f1 = np.divide(2 * counts.diagonal(), divisor, out=np.zeros(len(labels)), where=divisor > 0)
    return {
        "rows": int(counts.sum()),
        "macro_f1": float(f1.mean()),
        "f1_per_class": dict(zip(CLASSES, f1.tolist())),
    }


def checkpoint_indices(directory, X, y, percent, seed, device, selector):
    selection_file = directory / "selection.json"
    indices_file = directory / "indices.npy"
    if selection_file.exists():
        metadata = json.loads(selection_file.read_text(encoding="utf-8"))
        if artifacts.file_identity(indices_file)["sha256"] != metadata["sha256"]:
            raise ValueError(f"Indices checkpoint mismatch: {indices_file}")
        return np.load(indices_file, allow_pickle=False), metadata, selector

    with measure(device) as resources:
        if directory.name.startswith("coretab-"):
            if selector is None:
                selector = MulticlassCoreTab(len(CLASSES), device).fit_groups(X, y)
            indices = selector.select_indices(y, percent, seed)
        elif directory.name.startswith("random-"):
            coretab = directory.with_name(directory.name.replace("random-", "coretab-", 1))
            size = json.loads((coretab / "selection.json").read_text(encoding="utf-8"))["size"]
            indices = np.sort(np.random.default_rng(seed).choice(len(y), size, replace=False))
        else:
            indices = np.arange(len(y))
    directory.mkdir(parents=True, exist_ok=True)

    def write_indices(path):
        with Path(path).open("wb") as handle:
            np.save(handle, indices, allow_pickle=False)

    artifacts._atomic(indices_file, write_indices)
    metadata = {
        "size": len(indices),
        "sha256": artifacts.file_identity(indices_file)["sha256"],
        "resources": resources,
    }
    artifacts.write_json(selection_file, metadata)
    return indices, metadata, selector


def trial_specs(percentages):
    yield "full", None
    for percent in percentages:
        yield f"coretab-{percent:.2f}", percent
        yield f"random-{percent:.2f}", percent


def compare(directory, train, evaluation, specs, settings, device):
    X, y = train
    X_eval, y_eval = evaluation
    selector = None
    records = {}
    seed = settings["seed"]
    for name, percent in specs:
        trial = directory / name
        result_file = trial / "metrics.json"
        indices, selection, selector = checkpoint_indices(
            trial, X, y, percent, seed, device, selector
        )
        if result_file.exists():
            records[name] = json.loads(result_file.read_text(encoding="utf-8"))
            continue
        with measure(device) as fit:
            model = xgb.XGBClassifier(
                **MODEL_PARAMS, device=device, random_state=seed, n_jobs=settings["threads"]
            )
            subset = y.iloc[indices]
            if subset.nunique() != len(CLASSES):
                raise ValueError(f"{name} training subset is missing a target class")
            model.fit(X.iloc[indices], subset)
        with measure(device) as inference:
            metrics = score(model, X_eval, y_eval, settings["evaluation_batch_size"])
        records[name] = {
            **metrics,
            "train_rows": len(y),
            "coreset_size": len(indices),
            "sample_percent": percent,
            "selection": selection["resources"],
            "fit": fit,
            "inference": inference,
        }
        artifacts.write_json(result_file, records[name])
    return records


def run(config_path, manifest, output, device="cpu", smoke=True, final_test=False):
    if smoke and final_test:
        raise ValueError("Run the complete CV and validation before opening test")
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = config["training"]
    columns = settings["experiments"][0]["features"]["columns"]
    preprocessing = load_config(config_path)
    periods = load_split_config(config_path)
    paths = load_published_splits(manifest)
    batch_size = settings["read_batch_size"]
    percentages = (0.03,) if smoke else PERCENTAGES
    specs = list(trial_specs(percentages))
    file_names = ("train",) if smoke else ("train", "validation")
    identity = {
        "splits": {name: artifacts.file_identity(paths[name])["sha256"] for name in file_names},
        "config": artifacts.file_identity(config_path)["sha256"],
        "source": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("coretab.py", "coreset_experiment.py", "dataset.py", "experiments.py")
        },
        "coretab_revision": CORETAB_REVISION,
        "xgboost": xgb.__version__,
        "device": device,
        "smoke": smoke,
        "model_params": MODEL_PARAMS,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "run.json"
    if metadata.exists() and identity != json.loads(metadata.read_text(encoding="utf-8")):
        raise ValueError("Run identity changed. Choose a new output directory.")
    artifacts.write_json(metadata, identity)
    summary_file = output / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if not final_test:
            return summary
    else:
        summary = None
    blocks = list(temporal_blocks(paths["train"], settings["cv_splits"], batch_size))

    def read(name, window=None):
        return load_rows(paths[name], periods[name], preprocessing, batch_size, columns, window)

    def phase(directory, phase_specs, get_train, get_evaluation, windows=None):
        report = directory / "summary.json"
        if report.exists():
            return json.loads(report.read_text(encoding="utf-8"))["metrics"]
        directory.mkdir(parents=True, exist_ok=True)
        with measure(device) as data_load:
            train = get_train()
            evaluation = get_evaluation()
        results = compare(directory, train, evaluation, phase_specs, settings, device)
        artifacts.write_json(
            report, {"metrics": results, "data_load": data_load, "windows": windows}
        )
        return results

    def smoke_train(window):
        X, y, _, _ = prepare_split(
            paths["train"], periods["train"], preprocessing,
            sample_size=settings["sample_size"], seed=settings["seed"], batch_size=batch_size,
            memory_budget_mb=settings["memory_budget_mb"], window=window,
        )
        return numeric_frame(X, y, columns)

    if summary is None:
        folds = []
        for number, (train_days, validation_days) in enumerate(blocks[:1] if smoke else blocks):
            folds.append(phase(
                output / f"fold-{number}", specs,
                lambda: smoke_train(train_days) if smoke else read("train", train_days),
                lambda: read("train", validation_days),
                [[str(day.date()) for day in window] for window in (train_days, validation_days)],
            ))
        means = {name: float(np.mean([fold[name]["macro_f1"] for fold in folds])) for name, _ in specs}
        selected = max(percentages, key=lambda p: means[f"coretab-{p:.2f}"])
        summary = {"cv_macro_f1": means, "selected_percent": selected, "folds": folds}
        if not smoke:
            summary["validation"] = phase(
                output / "validation", specs, lambda: read("train"), lambda: read("validation")
            )
        artifacts.write_json(summary_file, summary)
    if final_test:
        selected = summary["selected_percent"]
        test_root = output / "test"
        test_root.mkdir(exist_ok=True)
        test_identity = artifacts.file_identity(paths["test"])["sha256"]
        test_metadata = test_root / "input.json"
        if test_metadata.exists() and json.loads(test_metadata.read_text()) != test_identity:
            raise ValueError("Published test changed since final evaluation started")
        artifacts.write_json(test_metadata, test_identity)
        validation_root = output / "validation"
        selected_specs = list(trial_specs((selected,)))
        for name, _ in selected_specs:
            source = validation_root / name
            target = test_root / name
            target.mkdir(exist_ok=True)
            # Reuse the exact final-training indices selected before test was read.
            if not (target / "selection.json").exists():
                artifacts._atomic(
                    target / "indices.npy",
                    lambda path: Path(path).write_bytes((source / "indices.npy").read_bytes()),
                )
                artifacts.write_json(
                    target / "selection.json",
                    json.loads((source / "selection.json").read_text(encoding="utf-8")),
                )
        summary["test"] = phase(
            test_root, selected_specs, lambda: read("train"), lambda: read("test")
        )
        artifacts.write_json(summary_file, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--manifest", default="data/processed/temporal_split_manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--full", action="store_true", help="Execute all CV blocks and validation")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(
        args.config, args.manifest, args.output, args.device, not args.full, args.final_test
    ), indent=2))
