"""Train-only multiclass rankings and a bounded-memory ReliefF approximation."""

import numpy as np
from scipy.spatial.distance import cdist


def ranked(names, scores):
    return [
        {"feature": str(names[i]), "score": float(scores[i])}
        for i in sorted(range(len(names)), key=lambda i: (-scores[i], i))
    ]


def train_rankings(batches, names, categorical, classes, relieff, seed, *, fisher_ranking=None):
    """Use all rows for Fisher. Sample only the ReliefF reference and neighbor sets."""
    width = len(names)
    shape = (classes, width)
    count, total, square = (np.zeros(shape) for _ in range(3))
    minima, maxima = np.full(width, np.inf), np.full(width, -np.inf)
    class_rows = np.zeros(classes, dtype=np.int64)
    reservoirs = [np.empty((0, width), dtype=np.float32) for _ in range(classes)]
    priority = [np.empty(0) for _ in range(classes)]
    rng = np.random.default_rng(seed)
    capacity = relieff["references_per_class"] + relieff["candidates_per_class"] if relieff else 0
    for X, y in batches:
        for cls in range(classes):
            block = X[y == cls]
            if not len(block):
                continue
            class_rows[cls] += len(block)
            count[cls] += np.isfinite(block).sum(axis=0)
            total[cls] += np.nansum(block, axis=0, dtype=np.float64)
            square[cls] += np.einsum("ij,ij->j", np.nan_to_num(block), np.nan_to_num(block), dtype=np.float64)
            minima = np.minimum(minima, np.fmin.reduce(block, axis=0, initial=np.inf))
            maxima = np.maximum(maxima, np.fmax.reduce(block, axis=0, initial=-np.inf))
            if not capacity:
                continue
            random_keys = rng.random(len(block))
            keep = np.argpartition(random_keys, min(capacity, len(block)) - 1)[:capacity]
            keys = np.concatenate((priority[cls], random_keys[keep]))
            data = np.concatenate((reservoirs[cls], block[keep]))
            order = np.argsort(keys, kind="stable")[:capacity]
            reservoirs[cls], priority[cls] = data[order], keys[order]
    if relieff and (class_rows < 2).any():
        raise ValueError("ReliefF needs at least two training flights per class")
    centroids = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    all_count = count.sum(axis=0)
    usable = (all_count > 0) & (
        (minima < maxima) | (all_count < class_rows.sum())
    )
    means = np.divide(total.sum(axis=0), all_count, out=np.zeros(width), where=all_count > 0)
    candidates_names = np.asarray(names)[usable]
    if fisher_ranking is None:
        between = (count * (centroids - means) ** 2).sum(axis=0)
        within = np.maximum(0, (square - total * centroids).sum(axis=0))
        fisher = np.divide(between, np.maximum(within, 1e-12))
        fisher_ranking = ranked(candidates_names, fisher[usable])
    result = {
        "fisher": fisher_ranking,
        "unusable_features": np.asarray(names)[~usable].tolist(),
    }
    if not relieff:
        return result
    nominal = np.array([name in categorical for name in names])
    span = maxima - minima
    scale = np.where(np.isfinite(span) & (span > 0), span, 1)
    origin = np.where(np.isfinite(minima), minima, 0)

    def normalize(values):
        result = (np.where(np.isfinite(values), values, means) - origin) / scale
        result[:, nominal] = np.nan_to_num(values[:, nominal], nan=-1)
        return result

    references, candidates = [], []
    for reservoir in reservoirs:
        split = min(relieff["references_per_class"], max(1, len(reservoir) // 2))
        references.append(normalize(reservoir[:split]))
        candidates.append(normalize(reservoir[split:]))
    relief = np.zeros(width)
    priors = class_rows / class_rows.sum()
    for cls, refs in enumerate(references):
        for other, pool in enumerate(candidates):
            distance = cdist(refs[:, ~nominal], pool[:, ~nominal], metric="cityblock")
            if nominal.any():
                distance += cdist(refs[:, nominal], pool[:, nominal], metric="hamming") * nominal.sum()
            k = min(relieff["neighbors"], len(pool))
            neighbors = np.argpartition(distance, k - 1, axis=1)[:, :k]
            weight = -1 if other == cls else priors[other] / (1 - priors[cls])
            for row, near in zip(refs, neighbors):
                diffs = np.abs(pool[near] - row)
                diffs[:, nominal] = pool[near][:, nominal] != row[nominal]
                relief += priors[cls] * weight * diffs.mean(axis=0) / len(refs)
    return {
        **result,
        "relieff": ranked(candidates_names, relief[usable]),
        "relieff_sample": {
            "references_per_class": [len(values) for values in references],
            "candidates_per_class": [len(values) for values in candidates],
        },
    }
