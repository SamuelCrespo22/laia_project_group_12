"""Verify the stored study, both packages and prediction parity on saved BTS features."""

import argparse
import hashlib
import tempfile
import warnings
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow import MlflowClient
from sklearn.exceptions import InconsistentVersionWarning

from scripts.import_colab_runs import (
    BASELINE,
    CLASSES,
    IMPORT_SETTINGS,
    MODEL_NAME,
    read_json,
    read_study,
    scalars,
    sha256,
)
from src.features.replay import FrozenTransform


def verify_study(client, source):
    _, trials = read_study(source / "study.sqlite3")
    experiment = client.get_experiment_by_name(IMPORT_SETTINGS["study_experiment"])
    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    (parent,) = [run for run in runs if "optuna.trial_number" not in run.data.tags]
    with tempfile.TemporaryDirectory() as working:
        snapshot = client.download_artifacts(
            parent.info.run_id, "study/study.sqlite3", working
        )
        assert sha256(Path(snapshot)) == sha256(source / "study.sqlite3")
    by_number = {
        int(run.data.tags["optuna.trial_number"]): run for run in runs if run != parent
    }
    assert len(by_number) == len(trials) == len(runs) - 1
    folds = 0
    for trial in trials:
        run = by_number[trial["number"]]
        assert run.data.tags["optuna.state"] == trial["state"]
        assert run.data.tags["mlflow.parentRunId"] == parent.info.run_id
        assert run.data.tags[IMPORT_SETTINGS["import_complete_tag"]] == "true"
        if trial["values"]:
            assert (
                run.data.metrics["validation_macro_f1_mean"]
                == trial["values"][0]["value"]
            )
        else:
            assert "validation_macro_f1_mean" not in run.data.metrics
        assert all(
            run.data.params[key] == str(value)
            for key, value in scalars(trial["user"]["configuration"])
        )
        expected = trial["user"].get("fold_results", [])
        folds_uri = run.info.artifact_uri.rstrip("/") + "/folds"
        assert len(expected) == len(
            mlflow.artifacts.list_artifacts(artifact_uri=folds_uri)
        )
        for fold in expected:
            prefix = f"fold.{fold['fold']}"
            for block, name in (
                ("metrics", prefix),
                ("fit", f"{prefix}.fit"),
                ("evaluation", f"{prefix}.evaluation"),
            ):
                assert all(
                    run.data.metrics[key] == value
                    for key, value in scalars(fold[block], name)
                )
        folds += len(expected)
    print(f"Verified {len(trials)} trial runs and {folds} persisted fold results")
    return by_number


def verify_model(source, run, name, model_dir, limit):
    original = source / name
    model_dir = Path(model_dir)
    bundle = model_dir / "artifacts" / "bundle"
    manifest = read_json(bundle / "manifest.json")
    for path, digest in manifest["files"].items():
        assert sha256(bundle / path) == digest, path
    assert sha256(original / "model.joblib") == sha256(bundle / "model.joblib")
    assert sha256(bundle / "manifest.json") == run.data.tags["bundle_sha256"]
    assert manifest["class_order"] == list(CLASSES)
    names = manifest["features"]
    samples = pq.ParquetFile(source / "reference.parquet").iter_batches(
        batch_size=limit
    )
    transform = FrozenTransform(original, names, manifest["rate_freeze_at"])
    matrix = transform.matrix(next(samples).to_pandas())
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        original_model = joblib.load(original / "model.joblib")
        original_model.named_steps["model"].set_params(device="cpu")
        reference = original_model.predict_proba(matrix)
        loaded = mlflow.pyfunc.load_model(str(model_dir))
        actual = loaded.predict(pd.DataFrame(matrix, columns=names))
    actual_probabilities = actual[[f"p_{name}" for name in CLASSES]].to_numpy()
    np.testing.assert_array_equal(actual_probabilities, reference)
    np.testing.assert_array_equal(
        actual["prediction"], np.asarray(CLASSES)[reference.argmax(axis=1)]
    )
    print(f"{name}: {len(matrix)} real BTS rows, probability max absolute difference 0")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tracking-uri", default=mlflow.get_tracking_uri())
    parser.add_argument("--rows", type=int, default=128)
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    trials = verify_study(client, args.source)
    experiment = client.get_experiment_by_name(IMPORT_SETTINGS["refit_experiment"])
    runs = {
        run.data.tags["mlflow.runName"]: run
        for run in client.search_runs([experiment.experiment_id])
    }
    assert len(runs) == 3
    final = runs["tr_v_t"]
    evaluation = runs["tr_v"]
    assert final.data.tags["selection_run_id"] == trials[66].info.run_id
    assert final.data.tags["evaluation_run_id"] == evaluation.info.run_id
    assert "test.macro_f1" not in final.data.metrics
    assert (
        evaluation.data.metrics["test.macro_f1"]
        == read_json(args.source / "tr_v/test.json")["metrics"]["macro_f1"]
    )
    version = client.get_model_version_by_alias(MODEL_NAME, BASELINE)
    assert version.run_id == final.info.run_id
    assert version.tags["bundle_sha256"] == final.data.tags["bundle_sha256"]
    with tempfile.TemporaryDirectory() as working:
        evaluated_model = mlflow.artifacts.download_artifacts(
            evaluation.info.artifact_uri.rstrip("/") + "/model",
            dst_path=working,
        )
        verify_model(args.source, evaluation, "tr_v", evaluated_model, args.rows)
    with tempfile.TemporaryDirectory() as working:
        registered_model = mlflow.artifacts.download_artifacts(
            client.get_model_version_download_uri(MODEL_NAME, version.version),
            dst_path=working,
        )
        verify_model(args.source, final, "tr_v_t", registered_model, args.rows)
    champion = client.get_registered_model(MODEL_NAME).aliases.get("champion")
    identities = [trial.info.run_id for _, trial in sorted(trials.items())]
    identities.extend(run.info.run_id for _, run in sorted(runs.items()))
    digest = hashlib.sha256("\n".join(identities).encode()).hexdigest()
    print(
        f"Verified baseline version {version.version}; champion={champion}; run IDs SHA-256={digest}"
    )


if __name__ == "__main__":
    main()
