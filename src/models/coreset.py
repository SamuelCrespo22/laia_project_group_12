"""Incremental Leverage coreset, fold vocabularies/rates and streamed fold matrices.

class_quotas, leverage_bases and sampled_positions are the original two-pass,
class-stratified leverage sampling on streamed training rows.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from src.data.contract import SPECS
from src.data.preprocessor import (
    CLASSES,
    TARGET_COLUMN,
    assert_no_leakage_columns,
)
from src.features.flightsense import RATE_KEYS, FoldDelayRates
from src.features.replay import Replay, category_mappings, encode_matrix, labelled_day
from src.features.selection_dataset import RATES_INPUT
from src.features.temporal_audit import month_end
from src.models import artifacts
from src.models.evaluation import measure

CGROUP_ROOT = Path("/sys/fs/cgroup")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cgroup_headroom(root):
    """Bytes left under a cgroup v2 memory limit, or None when no limit applies.

    Reclaimable page cache (inactive_file) is not counted as used.
    """
    try:
        limit = (root / "memory.max").read_text().strip()
        if limit == "max":
            return None
        used = int((root / "memory.current").read_text())
        stat = dict(
            line.split() for line in (root / "memory.stat").read_text().splitlines()
        )
        return max(0, int(limit) - used + int(stat.get("inactive_file", 0)))
    except (OSError, ValueError):
        return None


def available_memory():
    """RAM this process can still allocate: host memory capped by its container limit."""
    available = psutil.virtual_memory().available
    headroom = _cgroup_headroom(CGROUP_ROOT)
    return available if headroom is None else min(available, headroom)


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
        available = available_memory()
        if required + reserve_bytes > available:
            raise MemoryError(
                f"The fold needs {required / 1024**3:.2f} GiB for the float32 matrices "
                f"alone plus a {reserve_bytes / 1024**3:.2f} GiB reserve, but only "
                f"{available / 1024**3:.2f} GiB is available (container limit included). "
                "Use a high-RAM runtime; the adaptive run does not spill the dataset to disk."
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


def limit_days(days, boundaries, count):
    """Keep the first ``count`` days of every block delimited by ``boundaries``."""
    kept = []
    for start, end in zip(boundaries, boundaries[1:]):
        kept.extend(days[(days >= start) & (days < end)][:count])
    return pd.DatetimeIndex(kept)


def feature_plan(period, frozen):
    """Replay plan of the frozen configuration; ``period`` ends where the rates freeze."""
    return {
        "period": period,
        "feature_options": frozen["feature_options"],
        "folds": frozen["history_folds"],
    }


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
    fraction=None,
):
    """Keep the original sample, adding Leverage rows only from the incoming block.

    By default the cumulative sample stays at 5% of every eligible flight seen
    so far (the original rule). ``fraction`` instead adds that share of the
    incoming block's eligible flights; 1 adds them all.
    """
    output.mkdir(parents=True, exist_ok=True)
    names = (
        sampling_features or _json(Path("configs/sampling_features.json"))["features"]
    )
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
    incoming = sum(len(rows) for _, _, rows in files)
    total = previous_total + incoming
    existing = sum(pq.ParquetFile(path).metadata.num_rows for path in train)
    if fraction is None:
        budget = (round(total * 0.05) if not train else total // 20) - existing
    elif 0 < fraction <= 1:
        budget = round(incoming * fraction)
    else:
        raise ValueError("The block sampling fraction must be in (0, 1]")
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
            "fraction": fraction,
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


def class_quotas(counts, fraction):
    counts = np.asarray(counts, dtype=np.int64)
    budget = round(int(counts.sum()) * fraction)
    if not 0 < fraction <= 1 or (counts < 1).any() or budget < len(counts):
        raise ValueError("The sampling budget must preserve every training class")
    ideal = counts * (budget / counts.sum())
    quotas = np.maximum(1, np.floor(ideal).astype(np.int64))
    while quotas.sum() > budget:
        removable = np.where(quotas > 1, quotas - ideal, -np.inf)
        quotas[np.argmax(removable)] -= 1
    while quotas.sum() < budget:
        deficit = np.where(quotas < counts, ideal - quotas, -np.inf)
        quotas[np.argmax(deficit)] += 1
    return quotas


def leverage_bases(batches, width, classes):
    """Calculate centered Gram matrices after class-wise mean imputation."""
    counts = np.zeros(classes, dtype=np.int64)
    moments = np.zeros((classes, 2 * width, 2 * width), dtype=np.float64)
    for X, y in batches:
        for label in range(classes):
            block = X[y == label]
            counts[label] += len(block)
            if not len(block):
                continue
            mask = np.isfinite(block)
            joint = np.concatenate(
                (np.where(mask, block, 0), mask), axis=1, dtype=np.float64
            )
            moments[label] += joint.T @ joint
    if (counts == 0).any():
        raise ValueError("Every class must occur in the training fold")

    bases, ranks = [], []
    for gram, count in zip(moments, counts):
        observed = gram[width:, width:]
        cross = gram[:width, width:]
        diagonal = np.diag(observed)
        means = np.divide(
            np.diag(cross), diagonal, out=np.zeros(width), where=diagonal > 0
        )
        offset = cross * means[None, :]
        centered = (
            gram[:width, :width] - offset - offset.T + observed * np.outer(means, means)
        )
        variance = np.diag(centered) / count
        valid = variance > np.finfo(np.float64).eps * np.maximum(
            1, np.diag(gram)[:width] / count
        )
        scale = np.sqrt(variance[valid])
        standardized = centered[np.ix_(valid, valid)] / np.outer(scale, scale)
        eigenvalues, eigenvectors = np.linalg.eigh(standardized)
        cutoff = max(1.0, float(eigenvalues.max(initial=0))) * 1e-10
        keep = eigenvalues > cutoff
        transform = eigenvectors[:, keep] / scale[:, None] / np.sqrt(eigenvalues[keep])
        bases.append((valid, means[valid], transform, 1 / count))
        ranks.append(int(keep.sum()) + 1)
    return counts, bases, ranks


def sampled_positions(batches, quotas, seed, bases=None):
    """Bounded per-class exponential races for weighted sampling without replacement."""
    rng = np.random.default_rng(seed)
    rows = [np.empty(0, dtype=np.int64) for _ in quotas]
    priorities = [np.empty(0) for _ in quotas]
    offset = 0
    for X, y in batches:
        for label, quota in enumerate(quotas):
            positions = np.flatnonzero(y == label)
            if not len(positions):
                continue
            keys = rng.exponential(size=len(positions))
            if bases is not None:
                valid, means, transform, intercept = bases[label]
                block = X[positions][:, valid]
                centered = np.where(np.isfinite(block), block - means, 0)
                projected = centered @ transform
                leverage = np.einsum("ij,ij->i", projected, projected) + intercept
                keys /= leverage
            keys = np.concatenate((priorities[label], keys))
            candidates = np.concatenate((rows[label], offset + positions))
            keep = min(quota, len(keys))
            order = np.argpartition(keys, keep - 1)[:keep]
            rows[label], priorities[label] = candidates[order], keys[order]
        offset += len(y)
    if [len(group) for group in rows] != list(quotas):
        raise ValueError(
            "The training stream did not contain the expected class quotas"
        )
    return np.sort(np.concatenate(rows))
