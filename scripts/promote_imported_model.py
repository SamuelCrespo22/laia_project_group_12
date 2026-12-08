"""Compare the verified July–September feature pipeline replay with the serving champion."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from joblib import numpy_pickle
from mlflow import MlflowClient
from sklearn.metrics import confusion_matrix

from scripts.import_colab_runs import BASELINE, IMPORT_SETTINGS, MODEL_NAME
from src.data.preprocessor import CLASSES, load_config
from src.models import artifacts
from src.models.dataset import prepared_batches
from src.models.tracking import CHAMPION_ALIAS, _current_champion, decide_promotion

TARGET = "flight-delay-severity"
AUDIT = Path(IMPORT_SETTINGS["audit_root"])
# These exact reports were matched to the validation parquet, including duplicate
# rows, via the source BTS partitions. The training cutoff was 2023-07-01.
VALIDATION = "caa5f09b399bd16ddf2589a2684fe19b96856a7ee82fd690bb2afb6be4253530"
REPORTS = {
    "2023-07": "a25057d3a1d69c288dd128fafcc39b536efacfbcb6be0b08f75e1b82131fc928",
    "2023-08": "9014bfc638e45088f3ef6a235ef484cbd8dea40a10348ebdffc6428326493085",
    "2023-09": "fceff81b6c4d73fdc1d7d1533f2d0d038a4072b6a7d8fb726a97cc6b405c9dc5",
}


def evaluation():
    matrix = np.zeros((3, 3), dtype=np.int64)
    digests = set()
    for month, expected in REPORTS.items():
        raw = (AUDIT / month / "summary.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Audit report changed for {month}")
        report = json.loads(raw)
        digests.add(report["bundle_sha256"])
        matrix += np.asarray(report["variant_confusion_matrix"], dtype=np.int64)
    (digest,) = digests
    score = float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))
    # The project's dummy_prior always predicts on_time.
    dummy = float(2 * matrix[0].sum() / (matrix.sum() + matrix[0].sum()) / 3)
    return digest, score, dummy, matrix.sum(1)


class _WindowsModelUnpickler(numpy_pickle.NumpyUnpickler):
    def find_class(self, module, name):
        # Training paths in the Linux model configuration are metadata for inference.
        if (module, name) == ("pathlib", "PosixPath"):
            return PurePosixPath
        return super().find_class(module, name)


def load_incumbent(path, fmt):
    if os.name == "nt" and fmt == "joblib":
        with patch.object(numpy_pickle, "NumpyUnpickler", _WindowsModelUnpickler):
            return artifacts.load_model(path, fmt)
    return artifacts.load_model(path, fmt)


def rescore_incumbent(client, incumbent, support):
    root = Path("data/processed")
    manifest = json.loads((root / "temporal_split_manifest.json").read_text())
    path = Path(manifest["splits"]["validation"]["path"])
    if artifacts.file_identity(path)["sha256"] != VALIDATION:
        raise ValueError("Local validation file differs from the audited snapshot")
    with TemporaryDirectory() as working:
        config_path = client.download_artifacts(
            incumbent.run_id, "config.json", working
        )
        config = json.loads(Path(config_path).read_text())
        period = {"start": "2023-07-01", "end": "2023-10-01"}
        if str(config["temporal_split"]["train"]["end"]) > period["start"]:
            raise ValueError("Champion training overlaps the evaluation window")
        settings = config["training"]
        fmt = settings.get("serialization", "joblib")
        model_path = client.download_artifacts(
            incumbent.run_id, artifacts.model_filename(fmt), working
        )
        model = load_incumbent(model_path, fmt)
        history = settings.get("history_column")
        matrix = np.zeros((3, 3), dtype=np.int64)
        for X, y, _, _ in prepared_batches(
            path,
            period,
            load_config(config_path),
            extra_columns=(history,) if history else (),
        ):
            if len(y):
                matrix += confusion_matrix(y, model.predict(X), labels=CLASSES)
        if not np.array_equal(matrix.sum(1), support):
            raise ValueError(
                "Re-evaluation class supports differ from the audited replay"
            )
        return float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    digest, score, dummy, support = evaluation()
    client = MlflowClient(args.tracking_uri)
    source = client.get_model_version_by_alias(MODEL_NAME, BASELINE)
    if source.tags.get("bundle_sha256") != digest or source.status != "READY":
        raise ValueError("The baseline alias does not identify the audited bundle")
    current = _current_champion(client, TARGET)
    if current is None:
        raise ValueError(f"No current champion found for {TARGET}")
    incumbent = client.get_model_version(TARGET, current["version"])
    if (
        incumbent.run_id == source.run_id
        and incumbent.tags.get("bundle_sha256") == digest
    ):
        print(f"Already champion: {TARGET}/{incumbent.version}")
        return
    if current["validation_sha256"] != VALIDATION:
        print(
            f"Re-evaluating champion v{incumbent.version} on the common validation set",
            flush=True,
        )
        comparison_f1 = rescore_incumbent(client, incumbent, support)
        current = dict(current, macro_f1=comparison_f1, validation_sha256=VALIDATION)
    passed, reason = decide_promotion(score, dummy, current, VALIDATION)
    print(
        f"feature pipeline={score:.9f} dummy={dummy:.9f} champion v{incumbent.version}={current['macro_f1']:.9f}"
    )
    print(
        f"Validation SHA-256: candidate={VALIDATION} champion={current['validation_sha256']}"
    )
    print(reason)
    if not passed or not args.apply:
        return
    matches = [
        v
        for v in client.search_model_versions(f"name = '{TARGET}'")
        if v.run_id == source.run_id and v.tags.get("bundle_sha256") == digest
    ]
    if len(matches) > 1:
        raise ValueError("Multiple candidate versions refer to the same bundle")
    run = client.get_run(source.run_id)
    if run.data.tags.get("data.validation_sha256", VALIDATION) != VALIDATION:
        raise ValueError("Existing validation provenance differs")
    if run.data.metrics.get("val_macro_f1", score) != score:
        raise ValueError("Existing validation score differs")
    if "val_macro_f1" not in run.data.metrics:
        client.log_metric(source.run_id, "val_macro_f1", score)
    client.set_tag(source.run_id, "data.validation_sha256", VALIDATION)
    candidate = (
        matches[0]
        if matches
        else client.create_model_version(
            TARGET,
            source.source,
            source.run_id,
            tags={
                "bundle_sha256": digest,
                "training_strategy": "fixed",
                "promotion": reason,
            },
        )
    )
    if candidate.status != "READY" or candidate.source != source.source:
        raise RuntimeError("Candidate version is not ready with the expected artifacts")
    client.set_model_version_tag(
        TARGET, candidate.version, "comparison.champion_run_id", incumbent.run_id
    )
    client.set_model_version_tag(
        TARGET,
        candidate.version,
        "comparison.champion_macro_f1",
        str(current["macro_f1"]),
    )
    if (
        client.get_model_version_by_alias(TARGET, CHAMPION_ALIAS).version
        != incumbent.version
    ):
        raise RuntimeError("Champion changed during comparison; rerun")
    client.set_registered_model_alias(TARGET, CHAMPION_ALIAS, candidate.version)
    active = client.get_model_version_by_alias(TARGET, CHAMPION_ALIAS)
    if active.version != candidate.version:
        raise RuntimeError("Champion readback differs")
    print(f"Verified champion: {TARGET}/{active.version} (feature pipeline Tr+V+T)")


if __name__ == "__main__":
    main()
