"""Compare matched training row subsets with the fixed pilot Top 25."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.preprocessor import CLASSES
from src.models.artifacts import _atomic, file_identity, write_json
from src.models.coretab import CORETAB_REVISION, MulticlassCoreTab
from src.models.feature_selection import FoldData, fit_and_evaluate
from src.models.resources import measure


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TrainingSubset:
    """Change only the training rows. Use the original weights and validation."""

    def __init__(self, fold, indices):
        self.fold = fold
        self.indices = indices
        self.weights = fold.weights
        self.resident = fold.resident
        self.train_rows = len(indices)

    def stream(self, names, training):
        if not training:
            yield from self.fold.stream(names, training=False)
            return
        if names != self.fold.resident_names:
            raise ValueError("All comparisons must use the same frozen columns")
        X, y = self.fold.resident[True]
        for start in range(0, len(self.indices), self.fold.batch_size):
            rows = self.indices[start : start + self.fold.batch_size]
            yield X[rows], y[rows]


def save_indices(path, indices):
    def save(temporary):
        with Path(temporary).open("wb") as target:
            np.save(target, indices, allow_pickle=False)

    _atomic(path, save)


def run(prepared, results, output, device, percent):
    plan = read_json(prepared / "prepared.json")
    previous = read_json(results / "run.json")
    baseline_path = results / "total_gain_top_25.json"
    baseline = read_json(baseline_path)
    names = baseline["features"]
    if not plan["complete"] or previous["plan"] != plan:
        raise ValueError(
            "The Top 25 and the Parquet data must come from the same experiment"
        )
    if len(names) != 25 or len(set(names)) != 25:
        raise ValueError("Expected exactly 25 unique features in the saved pilot model")
    if previous["previous"]["device"] != device:
        raise ValueError(
            "Use the same device as the baseline to compare training times"
        )
    if not 0 < percent <= 1:
        raise ValueError("sample_percent must be in (0, 1]")
    settings = yaml.safe_load(
        Path("configs/feature_selection.yaml").read_text(encoding="utf-8")
    )
    if settings != previous["previous"]["settings"]:
        raise ValueError("The model settings differ from the completed pilot")
    config = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))[
        "training"
    ]
    seed, threads = config["seed"], config["threads"]
    identity = {
        "features": names,
        "sample_percent": percent,
        "seed": seed,
        "device": device,
        "coretab_revision": CORETAB_REVISION,
        "baseline_sha256": file_identity(baseline_path)["sha256"],
        "prepared_sha256": file_identity(prepared / "prepared.json")["sha256"],
    }
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "run.json"
    if checkpoint.exists() and read_json(checkpoint) != identity:
        raise ValueError("Choose a new output for a different coreset comparison")
    write_json(checkpoint, identity)
    if (output / "summary.json").is_file():
        return read_json(output / "summary.json")

    (train_start, train_end), (val_start, val_end) = plan["blocks"][0]
    train = [
        prepared / "datasets" / f"{d}.parquet"
        for d in plan["days"]
        if train_start <= d <= train_end
    ]
    validation = [
        prepared / "datasets" / f"{d}.parquet"
        for d in plan["days"]
        if val_start <= d <= val_end
    ]
    original = read_json(prepared / "datasets" / "catalog.json")["original"]
    fold = FoldData(train, validation, original, output, config["read_batch_size"])
    fold.load_into_ram(names, training_only=True)
    X, y = fold.resident[True]
    if len(y) != baseline["train_rows"]:
        raise ValueError(
            "Expected the training rows used by the previously scored full model"
        )
    selection_path = output / "selection.json"
    core_path = output / "coretab_indices.npy"
    if selection_path.is_file():
        selection = read_json(selection_path)
        if file_identity(core_path)["sha256"] != selection["sha256"]:
            raise ValueError("The saved coreset indices have changed")
        core = np.load(core_path, allow_pickle=False)
    else:
        labels = pd.Series(y, dtype=int)
        with measure(device) as resources:
            selector = MulticlassCoreTab(len(CLASSES), device).fit_groups(
                pd.DataFrame(X, columns=names), labels
            )
            core = selector.select_indices(labels, percent, seed)
            del selector
        save_indices(core_path, core)
        selection = {
            "resources": resources,
            "sha256": file_identity(core_path)["sha256"],
        }
        write_json(selection_path, selection)
    with measure("cpu") as random_resources:
        random_rows = np.sort(
            np.random.default_rng(seed).choice(len(y), len(core), replace=False)
        )
    save_indices(output / "random_indices.npy", random_rows)

    experiments = {"full": {**baseline, "selection": None, "reused_baseline": True}}
    for method, indices, resources in (
        ("random", random_rows, random_resources),
        ("coretab", core, selection["resources"]),
    ):
        path = output / f"{method}.json"
        if not path.is_file():
            if len(indices) == len(y):
                fitted = {**baseline, "reused_baseline": True}
            else:
                fitted = fit_and_evaluate(
                    TrainingSubset(fold, indices),
                    names,
                    settings["xgboost"],
                    device,
                    seed,
                    threads,
                )
            if fitted["metrics"]["support"] != baseline["metrics"]["support"]:
                raise ValueError("Validation coverage differs from the full model")
            write_json(path, {**fitted, "selection": resources})
        experiments[method] = read_json(path)
    report = {"features": names, "full_train_rows": len(y), "experiments": experiments}
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--sample-percent", type=float, default=0.03)
    args = parser.parse_args()
    run(args.prepared, args.results, args.output, args.device, args.sample_percent)
