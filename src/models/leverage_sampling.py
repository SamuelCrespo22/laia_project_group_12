"""Two-pass, class-stratified leverage sampling on streamed training rows."""

import numpy as np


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
