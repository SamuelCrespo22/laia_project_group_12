"""Evaluate Leverage Score and uniform stratified sampling with a fixed budget."""

import json
from pathlib import Path

import numpy as np

from src.data.preprocessor import CLASSES, TARGET_COLUMN
from src.models import artifacts
from src.models.feature_selection import batches, fit_and_evaluate
from src.models.leverage_sampling import class_quotas, leverage_bases, sampled_positions
from src.models.resources import measure

FRACTION = 0.05


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_indices(path, indices):
    def save(temporary):
        with Path(temporary).open("wb") as handle:
            np.save(handle, indices, allow_pickle=False)

    artifacts._atomic(path, save)


class SampledFold:
    def __init__(self, fold, X, y):
        self.fold = fold
        self.resident = True
        self.X, self.y = X, y
        self.train_rows = len(y)
        self.weights = fold.weights

    def stream(self, names, training):
        if not training:
            yield from self.fold.stream(names, training=False)
            return
        for start in range(0, self.train_rows, self.fold.batch_size):
            span = slice(start, start + self.fold.batch_size)
            yield self.X[span], self.y[span]


def materialize(fold, names, indices):
    """Load selected rows from both methods in one pass over the training stream."""
    arrays = {
        method: (
            np.empty((len(rows), len(names)), dtype=np.float32),
            np.empty(len(rows), dtype=np.int8),
        )
        for method, rows in indices.items()
    }
    offset = 0
    for X, y in fold.stream(names, training=True):
        end = offset + len(y)
        for method, rows in indices.items():
            left, right = rows.searchsorted([offset, end])
            local = rows[left:right] - offset
            values, labels = arrays[method]
            values[left:right] = X[local]
            labels[left:right] = y[local]
        offset = end
    if offset != fold.train_rows:
        raise ValueError("Training row count changed while loading the subsets")
    return {method: SampledFold(fold, *array) for method, array in arrays.items()}


def compare(fold, names, full, directory, params, device, seed, threads):
    directory.mkdir(exist_ok=True)

    def checkpoint(method, build):
        metadata_path = directory / f"{method}_selection.json"
        indices_path = directory / f"{method}_indices.npy"
        if metadata_path.is_file():
            metadata = read_json(metadata_path)
            if (
                artifacts.file_identity(indices_path)["sha256"]
                != metadata["indices_sha256"]
            ):
                raise ValueError(f"Saved indices changed: {indices_path}")
            return np.load(indices_path, allow_pickle=False), metadata
        with measure("cpu") as resources:
            indices, metadata = build()
        write_indices(indices_path, indices)
        metadata.update(
            resources=resources,
            indices_sha256=artifacts.file_identity(indices_path)["sha256"],
        )
        artifacts.write_json(metadata_path, metadata)
        return indices, metadata

    def leverage():
        counts, bases, ranks = leverage_bases(
            fold.stream(names, training=True), len(names), len(CLASSES)
        )
        if counts.sum() != fold.train_rows:
            raise ValueError("Leverage scores must use all training rows")
        quotas = class_quotas(counts, FRACTION)
        indices = sampled_positions(
            fold.stream(names, training=True), quotas, seed, bases
        )
        return indices, {
            "class_counts": counts.tolist(),
            "class_quotas": quotas.tolist(),
            "ranks": ranks,
        }

    def random():
        def labels():
            for batch in batches(fold.train, [TARGET_COLUMN], fold.batch_size):
                yield None, batch[TARGET_COLUMN].to_numpy()

        quotas = np.asarray(leverage_info["class_quotas"])
        return sampled_positions(labels(), quotas, seed), {
            "class_quotas": quotas.tolist()
        }

    print(
        f"{directory.parent.name} · Leverage Score: a ler treino por lotes", flush=True
    )
    leverage_rows, leverage_info = checkpoint("leverage5", leverage)
    random_rows, random_info = checkpoint("random_stratified5", random)
    rows = {"leverage5": leverage_rows, "random_stratified5": random_rows}
    metadata = {"leverage5": leverage_info, "random_stratified5": random_info}
    paths = {name: directory / f"{name}.json" for name in rows}
    pending = {
        name: indices for name, indices in rows.items() if not paths[name].exists()
    }
    if pending:
        with measure("cpu") as load:
            samples = materialize(fold, names, pending)
        for name, subset in samples.items():
            expected = metadata[name]["class_quotas"]
            if np.bincount(subset.y, minlength=len(CLASSES)).tolist() != expected:
                raise ValueError("The selected rows do not match the stratified quotas")
            result = fit_and_evaluate(subset, names, params, device, seed, threads)
            if result["metrics"]["support"] != full["metrics"]["support"]:
                raise ValueError("Validation coverage differs from Full")
            artifacts.write_json(
                paths[name],
                {
                    **result,
                    "row_selection": metadata[name],
                    "subset_loading": load,
                },
            )
    results = {name: read_json(path) for name, path in paths.items()}
    for name, result in results.items():
        print(
            f"{directory.parent.name} · {name} · {result['train_rows']:,} voos · "
            f"Macro-F1 {result['metrics']['macro_f1']:.6f}",
            flush=True,
        )
    return results
