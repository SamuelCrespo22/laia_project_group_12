"""Population Stability Index, shared by input drift and label shift."""

import math

EPSILON = 1e-4  # floor for empty buckets, so PSI stays finite


def psi(expected, actual):
    """Population Stability Index between two {bucket: share} distributions."""
    total = 0.0
    for bucket in expected.keys() | actual.keys():
        e = max(expected.get(bucket, 0.0), EPSILON)
        a = max(actual.get(bucket, 0.0), EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def shares(counts):
    total = sum(counts.values())
    return {str(key): n / total for key, n in counts.items()} if total else {}
