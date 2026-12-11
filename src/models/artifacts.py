"""Local persistence boundary; add formats here without changing the runner."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import yaml

SERIALIZERS = {"joblib": (joblib.dump, joblib.load)}


def model_filename(format="joblib"):
    if format not in SERIALIZERS:
        raise ValueError(f"Unknown serialization format: {format}")
    return "pipeline." + format


def save_model(model, path, format="joblib"):
    _atomic(path, lambda temporary: SERIALIZERS[format][0](model, temporary))
    return Path(path).stat().st_size


def load_model(path, format="joblib"):
    return SERIALIZERS[format][1](path)


def write_json(path, payload):
    content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic(
        path, lambda temporary: Path(temporary).write_text(content, encoding="utf-8")
    )


def _atomic(path, writer):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix="." + path.name, suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def source_fingerprint(root=None, config_path=None):
    """Fingerprint relevant source contents, including untracked files and deletions."""
    root = Path(root or Path(__file__).resolve().parents[2])
    files = set((root / "src").rglob("*.py")) | set((root / "configs").rglob("*.yaml"))
    files |= set(root.glob("*requirements*.txt"))
    hashes = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
        if p.is_file()
    }
    if config_path is not None:
        hashes["effective-input-config"] = hashlib.sha256(
            Path(config_path).read_bytes()
        ).hexdigest()
    encoded = json.dumps(hashes, sort_keys=True).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": hashes}


def file_identity(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(Path(path).resolve()),
        "sha256": digest.hexdigest(),
        "bytes": Path(path).stat().st_size,
    }


def provenance(config_path=None):
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=root
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, cwd=root
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        # The training image has no Git, so the commit is passed in.
        commit, dirty = os.environ.get("GIT_COMMIT") or None, None
    versions = {"python": platform.python_version()}
    for package in (
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "threadpoolctl",
        "imbalanced-learn",
        "tsfresh",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "versions": versions,
        "environment": environment(root),
        "source_fingerprint": source_fingerprint(root, config_path),
    }


def environment(root):
    """The training image: training.yml passes it in, a checkout reads its files.

    training.yml keeps the image in GHCR under image_digest; the commit, its
    pinned base image and its hashed lock file also rebuild it.
    """
    dockerfile = root / "docker/Dockerfile.train"
    lock = root / "docker/requirements-training.lock"
    base = None
    if dockerfile.is_file():
        base = next(
            (
                line.split()[1]
                for line in dockerfile.read_text().splitlines()
                if line.startswith("FROM ")
            ),
            None,
        )
    return {
        # docker (Dockerfile.train) or colab (colab_training.ipynb); None locally.
        "platform": os.environ.get("TRAINING_PLATFORM"),
        "python": platform.python_version(),
        "branch": os.environ.get("GIT_BRANCH"),
        "image": os.environ.get("TRAINING_IMAGE"),
        "image_digest": os.environ.get("TRAINING_IMAGE_DIGEST"),
        "image_id": os.environ.get("TRAINING_IMAGE_ID"),
        "base_image": os.environ.get("TRAINING_BASE_IMAGE") or base,
        "lock_sha256": os.environ.get("TRAINING_LOCK_SHA256")
        or (file_identity(lock)["sha256"] if lock.is_file() else None),
    }


def describe_pipeline(pipeline):
    """Resolved estimator defaults and preprocessing overrides, JSON-ready."""
    estimator = pipeline.named_steps["model"]
    result = {
        "estimator": type(estimator).__name__,
        "params": estimator.get_params(deep=False),
        "feature_steps": list(pipeline.named_steps),
    }
    steps = pipeline.named_steps
    if "columns" in steps:
        columns = steps["columns"]
        numeric = columns.named_transformers_.get("numeric")
        if numeric is not None:
            imputer, scaler = (
                numeric.named_steps["imputer"],
                numeric.named_steps["scaler"],
            )
            result["numeric_columns"] = list(columns.transformers_[0][2])
            result["imputation"] = {
                "strategy": getattr(imputer, "strategy", "knn"),
                "keep_empty_features": imputer.keep_empty_features,
                "missing_values": "NaN",
            }
            result["scaling"] = (
                {"type": "passthrough"}
                if scaler == "passthrough"
                else {
                    "type": type(scaler).__name__,
                    "params": scaler.get_params(deep=False),
                }
            )
    result["column_steps"] = {}
    for name, branch, columns in steps["columns"].transformers_:
        if name == "remainder":
            continue
        result["column_steps"][name] = {}
        for step_name, step in branch.steps:
            if step == "passthrough":
                continue
            params = step.get_params(deep=False)
            if "missing_values" in params:
                params["missing_values"] = (
                    "pd.NA" if params["missing_values"] is pd.NA else "NaN"
                )
            params = {k: str(v) if callable(v) else v for k, v in params.items()}
            result["column_steps"][name][step_name] = {
                "type": type(step).__name__,
                "params": params,
            }
    for name in ("engineering", "outliers", "tsfresh", "sampling"):
        if name in steps and steps[name] != "passthrough":
            result[name] = steps[name].get_params(deep=False)
    if "selection" in steps and steps["selection"] != "passthrough":
        selector = steps["selection"]
        result["selection"] = {
            "type": type(selector).__name__,
            "score_func": "f_classif",
        }
        result["selection"].update(
            {k: v for k, v in selector.get_params().items() if k != "score_func"}
        )
    return result


def training_diagnostics(pipeline, X):
    """Inspect fitted transforms without adding behavior to the pipeline."""
    from sklearn.pipeline import Pipeline

    transforms = Pipeline(
        [(name, step) for name, step in pipeline.steps[:-1] if name != "sampling"]
    )
    return {"transformed_features": transforms.transform(X.iloc[:1]).shape[1]}


def verify_bundle(bundle, digest):
    from src.data.preprocessor import CLASSES

    manifest_path = bundle / "manifest.json"
    if file_identity(manifest_path)["sha256"] != digest:
        raise ValueError("Bundle manifest digest differs")
    manifest = json.loads(manifest_path.read_bytes())
    root = Path(os.path.abspath(bundle))
    for name, expected in manifest["files"].items():
        path = Path(os.path.abspath(root / name))
        if not path.is_relative_to(root) or file_identity(path)["sha256"] != expected:
            raise ValueError(f"Bundle artifact digest differs: {name}")
    if (
        manifest["refit"] != "tr_v_t"
        or manifest["class_order"] != list(CLASSES)
        or len(manifest["features"]) != 217
        or len(set(manifest["features"])) != 217
    ):
        raise ValueError("Unexpected baseline package")
    return manifest


def build_feature_bundle(output, model_dir, frozen, plan, config_path, airports):
    """Freeze the fitted state and source/configuration used by replay."""
    import shutil
    from importlib.metadata import version

    import xgboost as xgb

    from src.data.preprocessor import CLASSES
    from src.features.temporal_audit import FEATURE_SEMANTICS

    bundle = output / "bundle"
    bundle.mkdir()
    for name in (
        "model.joblib",
        "transform.json",
        "airline_delay_rate.parquet",
        "route_delay_rate.parquet",
        "fit.json",
    ):
        shutil.copyfile(model_dir / name, bundle / name)
    write_json(bundle / "frozen.json", frozen)
    write_json(bundle / "feature_catalog.json", frozen["catalog"])
    write_json(bundle / "prepared.json", plan)
    source = bundle / "training_source"
    (source / "configs").mkdir(parents=True)
    shutil.copyfile(config_path, source / "configs/config.yaml")
    airport_target = source / "data/interim/feature-selection-airports.dat"
    airport_target.parent.mkdir(parents=True)
    shutil.copyfile(airports, airport_target)
    for path in Path("src").rglob("*.py"):
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    packages = (
        "mlflow",
        "cloudpickle",
        "joblib",
        "numpy",
        "pandas",
        "psutil",
        "pyarrow",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "tsfresh",
        "tzdata",
        "xgboost-cpu",
    )
    requirements = [
        f"{name}=={xgb.__version__ if name == 'xgboost-cpu' else version(name)}"
        for name in packages
    ]
    (bundle / "model-requirements.txt").write_text(
        "\n".join(requirements) + "\n", encoding="utf-8"
    )
    manifest = {
        "format": 1,
        "refit": "tr_v_t",
        "selection_trial": frozen["trial"],
        "features": frozen["features"],
        "class_order": list(CLASSES),
        "class_thresholds_minutes": [15, 60],
        "rate_freeze_at": plan["period"]["end"] + "T00:00:00+00:00",
        "feature_semantics": FEATURE_SEMANTICS,
        "input_dtype": "float32",
        "output": "class and raw predict_proba by class",
        "training_versions_confirmed": {
            "scikit-learn": version("scikit-learn"),
            "xgboost": xgb.__version__,
        },
        "files": {
            path.relative_to(bundle).as_posix(): file_identity(path)["sha256"]
            for path in sorted(bundle.rglob("*"))
            if path.is_file()
        },
    }
    write_json(bundle / "manifest.json", manifest)
    digest = file_identity(bundle / "manifest.json")["sha256"]
    verify_bundle(bundle, digest)
    return bundle, digest


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resume_json(path, payload):
    if path.exists() and read_json(path) != payload:
        raise ValueError(
            f"Inputs changed for {path.parent}. Use a new output directory."
        )
    write_json(path, payload)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def configuration(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
