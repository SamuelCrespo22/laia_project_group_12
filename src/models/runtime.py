"""Training runtime: the same Python and locked packages in Docker and Colab.

``docker/Dockerfile.train`` sets ``TRAINING_PLATFORM=docker`` and
``notebooks/colab_training.ipynb`` sets ``colab``. On those platforms the
training entrypoint refuses to start unless the interpreter is the configured
Python version and every package of the training lock applicable to this
platform is installed at its locked version. Other platforms (a developer's
checkout, CI) only record the result.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import re
from pathlib import Path

ENFORCED_PLATFORMS = ("docker", "colab")
# "name==version", optionally followed by "; marker" and the continuation "\".
LOCK_LINE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)"
    r"\s*(?:;\s*(?P<marker>[^\\]+?))?\s*\\?\s*$"
)


def locked_versions(lock):
    """{name: version} for the lock entries whose marker holds on this platform."""
    from packaging.markers import Marker

    pins = {}
    for line in Path(lock).read_text(encoding="utf-8").splitlines():
        match = LOCK_LINE.match(line)
        if match is None:
            continue
        marker = match["marker"]
        if marker is None or Marker(marker).evaluate():
            pins[match["name"]] = match["version"]
    return pins


def lock_mismatches(lock):
    """Locked packages that are missing or installed at another version."""
    mismatches = {}
    for name, expected in locked_versions(lock).items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != expected:
            mismatches[name] = {"locked": expected, "installed": installed}
    return mismatches


def check_runtime(settings):
    """Describe this runtime; on Docker or Colab, refuse one that differs.

    ``settings`` is ``training.runtime`` of the configuration: the Python
    version (that of the pinned base image of ``docker/Dockerfile.train``) and
    the lock file both platforms install with ``--require-hashes``.
    """
    import psutil

    name = os.environ.get("TRAINING_PLATFORM") or "local"
    lock = Path(settings["lock_file"])
    report = {
        "platform": name,
        "python": platform.python_version(),
        "python_expected": str(settings["python_version"]),
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
        "lock_file": lock.as_posix(),
        "lock_sha256": None,
        "lock_mismatches": None,
    }
    if lock.is_file():
        report["lock_sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()
        report["lock_mismatches"] = lock_mismatches(lock)
    report["verified"] = (
        report["python"] == report["python_expected"]
        and report["lock_mismatches"] == {}
    )
    if name in ENFORCED_PLATFORMS and not report["verified"]:
        problems = []
        if report["python"] != report["python_expected"]:
            problems.append(
                f"Python {report['python']} instead of {report['python_expected']}"
            )
        if report["lock_mismatches"] is None:
            problems.append(f"{lock} is missing")
        elif report["lock_mismatches"]:
            shown = ", ".join(
                f"{package} {pins['installed']} (locked {pins['locked']})"
                for package, pins in sorted(report["lock_mismatches"].items())[:10]
            )
            problems.append(f"packages differ from the lock: {shown}")
        raise RuntimeError(
            f"The {name} training environment differs from the locked one: "
            + "; ".join(problems)
            + ". Rebuild the image, or rerun the Colab setup cells."
        )
    return report


def apply_resources(config, threads=None, memory_reserve_mb=None):
    """Override the computational resources of ``training.fixed`` in place.

    They set how much of the machine training uses, never what it computes:
    the same threads give the same model, so equivalence runs keep them equal.
    Returns the effective values, which every run records.
    """
    fixed = config["training"]["fixed"]
    if threads is not None:
        if threads < 1:
            raise ValueError("Training needs at least one thread")
        fixed["threads"] = threads
    if memory_reserve_mb is not None:
        if memory_reserve_mb < 0:
            raise ValueError("The memory reserve cannot be negative")
        fixed["memory_reserve_mb"] = memory_reserve_mb
    return {
        "threads": fixed["threads"],
        "memory_reserve_mb": fixed["memory_reserve_mb"],
    }
