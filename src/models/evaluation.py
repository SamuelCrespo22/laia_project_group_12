"""Sklearn metrics with bounded-memory accumulation for full split evaluation."""

from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)


class EvaluationAccumulator:
    """Exact sufficient statistics; memory scales with classes and subgroup counts."""

    def __init__(self, class_order):
        self.classes = list(class_order)
        self.matrix = np.zeros((len(self.classes), len(self.classes)), dtype=np.int64)
        self.loss = 0.0
        self.groups = {}

    def update(self, labels, predictions, probabilities, metadata=None):
        report = evaluate(labels, predictions, probabilities, self.classes)
        self.matrix += np.asarray(report["confusion_matrix"])
        self.loss += report["log_loss"] * report["support"]
        if metadata is not None:
            if len(metadata) != len(labels):
                raise ValueError("Metadata is not aligned with evaluated rows")
            for column in ("OP_UNIQUE_CARRIER", "ORIGIN"):
                values = metadata[column].astype("string").fillna("<missing>")
                groups = self.groups.setdefault(column, {})
                for value in values.unique():
                    mask = values.eq(value).to_numpy(dtype=bool)
                    if str(value) not in groups:
                        groups[str(value)] = EvaluationAccumulator(self.classes)
                    group = groups[str(value)]
                    group.update(
                        np.asarray(labels)[mask],
                        np.asarray(predictions)[mask],
                        np.asarray(probabilities)[mask],
                    )

    def result(self):
        if not self.matrix.sum():
            raise ValueError("Empty evaluation split")
        report = _summarize(self.matrix, self.loss, self.classes)
        if self.groups:
            report["subgroups"] = {
                c: {v: g.result() for v, g in groups.items()}
                for c, groups in self.groups.items()
            }
        return report


def _summarize(matrix, total_loss, classes):
    # A weighted class-pair table reproduces all classification counts without
    # retaining individual predictions across evaluation batches.
    labels = np.repeat(classes, len(classes))
    predictions = np.tile(classes, len(classes))
    weights = matrix.ravel()
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=classes, sample_weight=weights, zero_division=0
    )
    return {
        "support": int(support.sum()),
        "class_order": list(classes),
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(labels, predictions, sample_weight=weights)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "log_loss": float(total_loss / support.sum()),
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(labels, predictions, probabilities, class_order, metadata=None):
    classes = list(class_order)
    y, pred = np.asarray(labels), np.asarray(predictions)
    proba = np.asarray(probabilities, dtype=float)
    if not len(y) or pred.shape != y.shape or proba.shape != (len(y), len(classes)):
        raise ValueError("Invalid or empty evaluation shapes")
    if len(set(classes)) != len(classes) or not set(y).union(pred).issubset(classes):
        raise ValueError("Invalid class order or unknown labels")
    if (
        not np.isfinite(proba).all()
        or (proba < 0).any()
        or (proba > 1).any()
        or not np.allclose(proba.sum(axis=1), 1)
    ):
        raise ValueError("Invalid probabilities")
    matrix = confusion_matrix(y, pred, labels=classes)
    # sklearn expects probability columns in sorted label order.
    order = np.argsort(classes)
    loss = log_loss(y, proba[:, order], labels=sorted(classes), normalize=False)
    result = _summarize(matrix, loss, classes)
    if metadata is not None:
        if len(metadata) != len(y):
            raise ValueError("Metadata is not aligned with evaluated rows")
        result["subgroups"] = {}
        for column in ("OP_UNIQUE_CARRIER", "ORIGIN"):
            values = metadata[column].astype("string").fillna("<missing>")
            result["subgroups"][column] = {}
            for value in sorted(values.unique()):
                mask = values.eq(value).to_numpy(dtype=bool)
                result["subgroups"][column][str(value)] = evaluate(
                    y[mask], pred[mask], proba[mask], classes
                )
    return result


def evaluate_bundle(
    bundle,
    source,
    validation,
    period,
    *,
    batch_size,
    threads,
    max_days=None,
    targets=None,
):
    """Replay the official validation through ``bundle``; ``max_days`` keeps the
    first days only (smoke runs). The population hash identifies the rows scored.

    ``targets`` replaces the eligible validation flights with explicit ones:
    {service day: (raw positions, class codes)}, for example held-out labelled
    rounds. Their labels replace the labels derived from ``source``."""
    import hashlib
    import json

    import joblib
    import pandas as pd

    from src.data.preprocessor import CLASSES
    from src.features.replay import FrozenTransform, Replay, labelled_day
    from src.features.temporal_audit import month_end
    from src.models.dataset import eligible_training_days

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    manifest = read_json(bundle / "manifest.json")
    if pd.Timestamp(manifest["rate_freeze_at"]).tz_convert(None) > pd.Timestamp(
        period["start"]
    ):
        raise ValueError("Bundle training cutoff overlaps evaluation")
    replay = Replay.from_package(source, bundle, future_block_end=month_end)
    transform = FrozenTransform.from_package(bundle)
    model = joblib.load(bundle / "model.joblib")
    model.named_steps["model"].set_params(device="cpu", n_jobs=threads)
    counts = EvaluationAccumulator(CLASSES)
    dummy = EvaluationAccumulator(CLASSES)
    class_counts = np.asarray(read_json(bundle / "transform.json")["class_counts"])
    prior = class_counts / class_counts.sum()
    population = hashlib.sha256()
    # Predicted classes in population order: equal hashes mean equal predictions.
    predicted = hashlib.sha256()
    days = (
        eligible_training_days(validation, batch_size)
        if targets is None
        else pd.DatetimeIndex(sorted(targets))
    )
    if max_days is not None:
        days = days[:max_days]
    order = np.asarray(CLASSES)
    for day in days:
        if not pd.Timestamp(period["start"]) <= day < pd.Timestamp(period["end"]):
            raise ValueError("Validation contains rows outside the official window")
        if targets is None:
            frame = labelled_day(replay, day)
        else:
            positions, labels = targets[day]
            frame = labelled_day(replay, day, positions=np.asarray(positions))
            frame["delay_severity"] = np.asarray(labels, dtype="int8")
        population.update(str(day.date()).encode())
        population.update(frame.raw_position.to_numpy(dtype="<i8").tobytes())
        population.update(frame.delay_severity.to_numpy(dtype="i1").tobytes())
        for start in range(0, len(frame), batch_size):
            block = frame.iloc[start : start + batch_size]
            matrix = transform.matrix(block)
            proba = model.predict_proba(matrix).astype(np.float64)
            proba /= proba.sum(axis=1, keepdims=True)
            labels = order[block.delay_severity.to_numpy()]
            classes = proba.argmax(axis=1)
            predicted.update(classes.astype("i1").tobytes())
            counts.update(labels, order[classes], proba)
            dummy.update(
                labels,
                np.repeat(CLASSES[int(prior.argmax())], len(block)),
                np.broadcast_to(prior, proba.shape),
            )
    return {
        **counts.result(),
        "dummy_macro_f1": dummy.result()["macro_f1"],
        "population_sha256": population.hexdigest(),
        "predictions_sha256": predicted.hexdigest(),
    }


def evaluate_precomputed(model, fold, names, device):
    from sklearn.metrics import roc_auc_score

    from src.data.preprocessor import CLASSES

    accumulator = EvaluationAccumulator(CLASSES)
    order = np.asarray(CLASSES)
    scores, labels = ([], [])
    with measure(device) as resources:
        for X, y in fold.stream(names, training=False):
            probabilities = model.predict_proba(X).astype(np.float64)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            accumulator.update(
                order[y], order[probabilities.argmax(axis=1)], probabilities
            )
            scores.append(probabilities.astype(np.float32))
            labels.append(y)
        p, y = (np.concatenate(scores), np.concatenate(labels))
        metrics = accumulator.result()
        metrics["macro_roc_auc_ovr"] = (
            float(
                roc_auc_score(y, p, labels=np.arange(len(CLASSES)), multi_class="ovr")
            )
            if len(np.unique(y)) == len(CLASSES)
            else None
        )
    return (metrics, resources)


@contextmanager
def measure(device):
    """Sample process RSS and, on CUDA, this process's allocated GPU memory."""
    process = psutil.Process()
    stop = Event()
    stats = {"rss_peak_bytes": 0, "gpu_peak_bytes": None}
    if device == "cuda":
        import pynvml

        pynvml.nvmlInit()
        handles = [
            pynvml.nvmlDeviceGetHandleByIndex(i)
            for i in range(pynvml.nvmlDeviceGetCount())
        ]

    def sample():
        stats["rss_peak_bytes"] = max(
            stats["rss_peak_bytes"], process.memory_info().rss
        )
        if device == "cuda":
            used = sum(
                p.usedGpuMemory
                for handle in handles
                for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if p.pid == process.pid
            )
            stats["gpu_peak_bytes"] = max(stats["gpu_peak_bytes"] or 0, used)

    def monitor():
        while not stop.wait(0.05):
            sample()

    sample()
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    start = perf_counter()
    try:
        yield stats
    finally:
        stats["seconds"] = perf_counter() - start
        stop.set()
        thread.join()
        sample()
        if device == "cuda":
            pynvml.nvmlShutdown()
