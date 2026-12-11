"""Continuous training on labelled rounds (Issue 5.2): DVC stages and registration."""

import json
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.ingest_bts import sha256
from src.data.preprocessor import CLASSES
from src.models import continuous
from src.models.artifacts import verify_bundle
from src.models.coreset import supplement
from src.models.tracking import coreset_sha256

TRAIN_DAYS = ("2022-08-08", "2022-11-25", "2023-02-15", "2023-07-01")
ROUND_DAYS = ("2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08")
DELAYS = (0.0, 30.0, 90.0)


def flights(day, count=180, **changes):
    rows = []
    for i in range(count):
        rows.append(
            {
                "FL_DATE": pd.Timestamp(day),
                "ARR_DELAY": DELAYS[i % 3],
                "DEP_DELAY": 0.0,
                "CANCELLED": 0.0,
                "DIVERTED": 0.0,
                "OP_UNIQUE_CARRIER": "AA",
                "OP_CARRIER_FL_NUM": str(i + 1),
                "ORIGIN": "JFK",
                "DEST": "LAX",
                "TAIL_NUM": f"N{i}",
                "ORIGIN_STATE_ABR": "NY",
                "DEST_STATE_ABR": "CA",
                "CRS_DEP_TIME": 900.0,
                "CRS_ARR_TIME": 1200.0,
                "CRS_ELAPSED_TIME": 360.0,
                "DISTANCE": 2475.0,
                "TAXI_IN": 5.0,
                "TAXI_OUT": 10.0,
                "TOTAL_ADD_GTIME": 0.0,
                **changes,
            }
        )
    return rows


def bts_month(days):
    frame = pd.DataFrame([row for day in days for row in flights(day)])
    # A flight number shared by two rows cannot be matched, and a cancelled
    # flight has no label: both rounds flights below are skipped.
    frame.loc[
        frame.FL_DATE.eq(ROUND_DAYS[0]) & frame.OP_CARRIER_FL_NUM.eq("2"),
        "OP_CARRIER_FL_NUM",
    ] = "1"
    frame.loc[
        frame.FL_DATE.eq(ROUND_DAYS[1]) & frame.OP_CARRIER_FL_NUM.eq("4"), "CANCELLED"
    ] = 1.0
    frame.loc[
        frame.FL_DATE.eq(ROUND_DAYS[1]) & frame.OP_CARRIER_FL_NUM.eq("4"), "ARR_DELAY"
    ] = np.nan
    return frame


def labelled_rounds():
    """Round flights as src.data.rounds exports them, labelled from BTS."""
    rows = []
    for day in ROUND_DAYS:
        for i in range(150):
            rows.append(
                {
                    "request_id": f"round-{day}",
                    "position": i,
                    "predicted_at": f"{day}T08:00:00+00:00",
                    "model_version": "4",
                    "FL_DATE": pd.Timestamp(day),
                    "OP_UNIQUE_CARRIER": "AA",
                    "OP_CARRIER_FL_NUM": i + 1,
                    "ORIGIN": "JFK",
                    "DEST": "LAX",
                    "CRS_DEP_TIME": 900,
                    "CRS_ARR_TIME": 1200,
                    "CRS_ELAPSED_TIME": 360.0,
                    "DISTANCE": 2475.0,
                    "label": CLASSES[i % 3],
                }
            )
    frame = pd.DataFrame(rows)
    # The same flight served again in a later round counts once.
    return pd.concat([frame, frame.iloc[[10]].assign(request_id="again")])


@pytest.fixture
def pipeline_config(tmp_path, monkeypatch):
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    raw, archive = tmp_path / "raw", tmp_path / "bts"
    raw.mkdir()
    archive.mkdir()
    pd.DataFrame([row for day in TRAIN_DAYS for row in flights(day)]).to_parquet(
        raw / "flights_fixture.parquet", index=False
    )
    bts_month(["2024-01-30"]).to_parquet(
        archive / "flights_2024_01.parquet", index=False
    )
    bts_month(ROUND_DAYS).to_parquet(archive / "flights_2024_02.parquet", index=False)
    downloads = []

    def fetch(session, output, settings, year, month, **kwargs):
        """Stands in for the BTS download of scripts.ingest_bts.ensure_month."""
        name = f"flights_{year}_{month:02d}.parquet"
        (output / name).write_bytes((archive / name).read_bytes())
        manifest = output / "manifest.json"
        entries = json.loads(manifest.read_text()) if manifest.is_file() else {}
        entries[f"{year}-{month:02d}"] = {
            "file": name,
            "rows": len(pd.read_parquet(output / name)),
            "sha256": sha256(output / name),
        }
        manifest.write_text(json.dumps(entries))
        downloads.append(name)
        return output / name, entries[f"{year}-{month:02d}"]["sha256"]

    monkeypatch.setattr(continuous, "ensure_month", fetch)
    rounds = tmp_path / "rounds" / "labelled_rounds.parquet"
    rounds.parent.mkdir()
    labelled_rounds().to_parquet(rounds, index=False)

    config["data"]["raw_dir"] = str(raw)
    config["temporal_split"]["output_dir"] = str(tmp_path / "processed")
    config["temporal_split"]["batch_size"] = 100
    config["training"]["manifest_path"] = str(
        tmp_path / "processed" / "temporal_split_manifest.json"
    )
    fixed = config["training"]["fixed"]
    fixed.update(batch_size=32, memory_reserve_mb=0)
    fixed["serving_sklearn_version"] = version("scikit-learn")
    frozen = yaml.safe_load(Path(fixed["winner_config"]).read_text())["fixed_model"]
    frozen["parameters"]["xgb"].update(n_estimators=2, max_depth=2)
    fixed["winner_config"] = str(tmp_path / "feature_selection.yaml")
    Path(fixed["winner_config"]).write_text(yaml.safe_dump({"fixed_model": frozen}))
    settings = config["continuous_training"]
    settings["rounds"]["output_path"] = rounds.as_posix()
    settings.update(
        workspace=str(tmp_path / "continuous"),
        model_dir=str(tmp_path / "models"),
        registry_dir=str(tmp_path / "registry"),
        dvc_lock=str(tmp_path / "dvc.lock"),
        # The local test registry has no version 6; registration sets one.
        control_version=None,
        holdout={"days": 1},
        coreset={"strategy": "incremental", "fraction": 0.05},
        splits={
            "run_id": "continuous",
            "manifest_path": str(tmp_path / "processed" / "continuous_split.json"),
        },
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, downloads


def run_stages(config_path):
    for stage in continuous.STAGES:
        continuous.main([stage, "--config", str(config_path)])
    return continuous.Pipeline(config_path)


def write_lock(pipeline, md5="0123456789abcdef0123456789abcdef"):
    """The dvc.lock entries that registration reads (written by dvc repro)."""
    lock = {
        "schema": "2.0",
        "stages": {
            "months": {
                "cmd": "python -m src.models.continuous months",
                "deps": [
                    {
                        "path": pipeline.rounds_input.as_posix(),
                        "hash": "md5",
                        "md5": md5,
                    }
                ],
                "outs": [
                    {
                        "path": "data/continuous/months.json",
                        "hash": "md5",
                        "md5": "f" * 32,
                    }
                ],
            }
        },
    }
    Path(pipeline.settings["dvc_lock"]).write_text(yaml.safe_dump(lock))


def test_stages_build_a_candidate_from_coreset_and_rounds(pipeline_config):
    config_path, downloads = pipeline_config
    pipeline = run_stages(config_path)

    assert continuous.read_json(pipeline.path("months.json"))["months"] == [
        "2024-01",
        "2024-02",
    ]
    assert downloads == ["flights_2024_01.parquet", "flights_2024_02.parquet"]
    assert not (pipeline.path("context") / ".archive.lock").exists()

    summary = continuous.read_json(pipeline.path("rounds.json"))
    assert summary["cutoff"] == "2024-02-08" and summary["end"] == "2024-02-09"
    assert summary["duplicate_flights"] == 1
    assert summary["skipped"] == {"not_completed_in_bts": 1, "unmatched": 2}
    assert summary["label_disagreements_with_bts"] == 0
    assert summary["train"]["days"] == 3 and summary["holdout"]["days"] == 1
    rounds = pd.read_parquet(pipeline.path("rounds.parquet"))
    assert rounds.groupby("split")["FL_DATE"].max()["train"] < pd.Timestamp(
        "2024-02-08"
    )
    assert rounds.groupby("split")["FL_DATE"].min()["holdout"] == pd.Timestamp(
        "2024-02-08"
    )

    # The 2022-2023 coreset is the fixed retraining's: 5% of each block.
    base = continuous.read_json(pipeline.path("base_samples", "sample.json"))
    assert base["sampled_rows"] == 27 and base["labelled_rows"] == 540
    assert not list(pipeline.path("base_samples").rglob("eligible"))
    assert not list(pipeline.path("base_samples").glob("block-*"))
    assert len(list(pipeline.path("base_samples").rglob("indices.npy"))) == 3
    # The rounds add a Leverage sample of 5% of the mature training flights.
    added = continuous.read_json(pipeline.path("round_samples", "sample.json"))
    assert added["strategy"] == "incremental"
    assert added["eligible"] == base["labelled_rows"] + summary["train"]["flights"]
    assert added["sampled_rows"] == round(summary["train"]["flights"] * 0.05)
    assert (pipeline.path("round_samples") / "coreset" / "indices.npy").is_file()
    assert not (pipeline.path("round_samples") / "days").exists()

    trained = continuous.read_json(pipeline.model_dir / "candidate" / "train.json")
    assert trained["train_rows"] == base["sampled_rows"] + added["sampled_rows"]
    bundle = pipeline.model_dir / "candidate" / "bundle"
    manifest = verify_bundle(bundle, trained["bundle_sha256"])
    assert manifest["rate_freeze_at"] == "2024-02-08T00:00:00+00:00"
    # DVC's symlink cache links each output file to a cache outside the bundle.
    cache = pipeline.model_dir / "dvc-cache"
    linked = pipeline.model_dir / "linked"
    shutil.copytree(bundle, cache)
    for stored in cache.rglob("*"):
        if stored.is_file():
            link = linked / stored.relative_to(cache)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(stored)
    assert verify_bundle(linked, trained["bundle_sha256"]) == manifest

    holdout = continuous.read_json(pipeline.model_dir / "holdout.json")
    assert holdout["support"] == summary["holdout"]["flights"] == 150
    assert holdout["bundle_sha256"] == trained["bundle_sha256"]
    request = holdout["smoke_request"]["instances"][0]
    assert request["FL_DATE"] == "2024-02-08" and request["OP_CARRIER_FL_NUM"] == 1

    # A model whose training data reaches the held-out days, such as an earlier
    # continuous champion trained on later rounds, is never scored on them.
    leaked = pipeline.model_dir / "leaked"
    shutil.copytree(bundle, leaked)
    manifest["rate_freeze_at"] = "2024-02-09T00:00:00+00:00"
    (leaked / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlaps evaluation"):
        continuous.evaluate_holdout(
            pipeline, leaked, rounds[rounds["split"].eq("holdout")], summary
        )


def test_registration_records_data_versions_and_compares_on_the_holdout(
    pipeline_config, tmp_path, monkeypatch
):
    """Real registrations against a local SQLite registry, never VM1."""
    from mlflow.tracking import MlflowClient

    config_path, _ = pipeline_config
    pipeline = run_stages(config_path)
    with pytest.raises(FileNotFoundError, match="dvc repro"):
        continuous.register(pipeline, promotion="dry-run")
    write_lock(pipeline)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.setenv("TRAINING_IMAGE_ID", "sha256:" + "1" * 64)
    monkeypatch.setenv("GIT_BRANCH", "feature/x")
    monkeypatch.setenv(
        "TRAINING_IMAGE_DIGEST", "ghcr.io/x/y-training@sha256:" + "2" * 64
    )
    client = MlflowClient(uri)
    client.create_experiment(
        pipeline.settings["experiment_name"],
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    name = pipeline.config["mlflow"]["registered_model_name"]

    first = continuous.register(pipeline, promotion="apply")
    registry = first["registry"]
    # Synthetic labels ignore the features, so the rule keeps Dummy's tie out.
    assert registry["promoted"] is False and "Dummy" in registry["reason"]
    run = client.get_run(registry["run_id"])
    assert run.data.tags["training_strategy"] == "continuous"
    assert run.data.tags["data.version"] == "0123456789abcdef0123456789abcdef"
    assert run.data.tags["dvc.lock_sha256"] == first["dvc"]["dvc_lock_sha256"]
    assert run.data.tags["git.commit"] in {"abc123", first["provenance"]["git_commit"]}
    assert run.data.tags["data.holdout_start"] == "2024-02-08"
    assert run.data.params["rounds_fraction"] == "0.05"
    assert "val_macro_f1" in run.data.metrics
    assert "stage.base_sampling.seconds" in run.data.metrics
    logged = {a.path for a in client.list_artifacts(run.info.run_id, "dvc")}
    assert "dvc/dvc.lock" in logged and "dvc/dvc.yaml" in logged
    sampling = {a.path for a in client.list_artifacts(run.info.run_id, "sampling")}
    assert sampling == {"sampling/base_samples", "sampling/round_samples"}
    for folder in sampling:
        files = {a.path for a in client.list_artifacts(run.info.run_id, folder)}
        assert f"{folder}/sample.json" in files
    candidate = client.get_model_version(name, registry["version"])
    smoke = json.loads(candidate.tags["smoke_request"])
    assert smoke["instances"][0]["FL_DATE"] == "2024-02-08"
    assert candidate.tags["data_version"] == run.data.tags["data.version"]
    # The image is identified on the run and the version, and its lock file and
    # pinned base image rebuild it.
    lock = sha256(Path("docker/requirements-training.lock"))
    for tags in (run.data.tags, candidate.tags):
        assert tags["docker.image_id"] == "sha256:" + "1" * 64
        assert tags["git.branch"] == "feature/x"
        assert tags["docker.image_digest"].endswith("@sha256:" + "2" * 64)
        assert tags["env.lock_sha256"] == lock
        assert tags["docker.base_image"].startswith("python:3.12-slim@sha256:")
    assert candidate.tags["git.commit"] == run.data.tags["git.commit"]
    assert "control_macro_f1" not in run.data.metrics and "control" not in first

    client.set_registered_model_alias(name, "champion", registry["version"])
    # As dvc repro leaves it with cache.type symlink: every bundle file links
    # to a cache outside the bundle, which MLflow will not copy into a model.
    bundle = pipeline.model_dir / "candidate" / "bundle"
    cache = tmp_path / "dvc-cache"
    shutil.move(bundle, cache)
    for stored in cache.rglob("*"):
        if stored.is_file():
            link = bundle / stored.relative_to(cache)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(stored)
    # The first version, scored again as a control on the same held-out rounds.
    pipeline.settings["control_version"] = registry["version"]
    second = continuous.register(pipeline, promotion="dry-run")
    control = second["control"]
    assert control["version"] == registry["version"]
    assert control["population_sha256"] == second["validation"]["population_sha256"]
    assert control["macro_f1"] == pytest.approx(second["validation"]["macro_f1"])
    run = client.get_run(second["registry"]["run_id"])
    assert run.data.metrics["control_macro_f1"] == pytest.approx(control["macro_f1"])
    assert run.data.tags["control.version"] == registry["version"]
    assert run.data.tags["base_coreset_sha256"] == coreset_sha256(
        pipeline.path("base_samples")
    )
    # The first version's coreset also holds the rounds, so it is not the base.
    assert run.data.tags["control.same_base_coreset"] == "False"
    evaluation = {a.path for a in client.list_artifacts(run.info.run_id, "evaluation")}
    assert "evaluation/control.json" in evaluation
    comparison = second["registry"]["comparison"]
    assert comparison["champion_version"] == registry["version"]
    assert comparison["population_sha256"] == second["validation"]["population_sha256"]
    assert comparison["champion_macro_f1"] == pytest.approx(
        comparison["candidate_macro_f1"]
    )
    assert (
        str(client.get_registered_model(name).aliases["champion"])
        == registry["version"]
    )
    report = json.loads((Path(second["output"]) / "report.json").read_text())
    assert report["registry"]["promotion_mode"] == "dry-run"


def test_registration_refuses_mismatched_profile_and_stale_metrics(pipeline_config):
    config_path, _ = pipeline_config
    pipeline = run_stages(config_path)
    write_lock(pipeline)
    with pytest.raises(ValueError, match="smoke run cannot apply"):
        continuous.register(pipeline, promotion="apply", profile="smoke")
    with pytest.raises(ValueError, match="smoke_days"):
        continuous.register(pipeline, promotion="dry-run", profile="smoke")
    holdout = pipeline.model_dir / "holdout.json"
    metrics = json.loads(holdout.read_text())
    holdout.write_text(json.dumps({**metrics, "bundle_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another candidate"):
        continuous.register(pipeline, promotion="dry-run")


def test_append_strategy_adds_every_mature_training_flight(pipeline_config):
    config_path, _ = pipeline_config
    config = yaml.safe_load(config_path.read_text())
    config["continuous_training"]["coreset"] = {"strategy": "append", "fraction": 0.05}
    config["continuous_training"]["smoke_days"] = 1
    config_path.write_text(yaml.safe_dump(config))
    pipeline = continuous.Pipeline(config_path)
    for stage in (
        "splits",
        "months",
        "context",
        "rounds",
        "base_sample",
        "rounds_sample",
    ):
        continuous.STAGES[stage](pipeline)
    summary = continuous.read_json(pipeline.path("rounds.json"))
    assert summary["train"]["days"] == 1 and summary["holdout"]["days"] == 1
    added = continuous.read_json(pipeline.path("round_samples", "sample.json"))
    assert added["strategy"] == "append" and added["fraction"] == 1.0
    assert added["sampled_rows"] == summary["train"]["flights"]


def test_holdout_must_follow_the_official_training_period(pipeline_config):
    config_path, _ = pipeline_config
    config = yaml.safe_load(config_path.read_text())
    config["temporal_split"]["train"]["end"] = "2024-03-01"
    config_path.write_text(yaml.safe_dump(config))
    pipeline = continuous.Pipeline(config_path)
    continuous.months(pipeline)
    continuous.context(pipeline)
    with pytest.raises(ValueError, match="overlap the official training"):
        continuous.rounds(pipeline)
    config["temporal_split"]["train"]["end"] = "2023-07-01"
    config["continuous_training"]["holdout"]["days"] = 4
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cannot hold out 4 days"):
        continuous.rounds(continuous.Pipeline(config_path))


def test_context_copies_verified_raw_months(tmp_path, monkeypatch, pipeline_config):
    config_path, downloads = pipeline_config
    config = yaml.safe_load(config_path.read_text())
    raw = Path(config["data"]["raw_dir"])
    frame = bts_month(["2024-01-30"])
    frame.to_parquet(raw / "flights_2024_01.parquet", index=False)
    (raw / "manifest.json").write_text(
        json.dumps(
            {
                "2024-01": {
                    "file": "flights_2024_01.parquet",
                    "rows": len(frame),
                    "sha256": sha256(raw / "flights_2024_01.parquet"),
                }
            }
        )
    )
    pipeline = continuous.Pipeline(config_path)
    continuous.months(pipeline)
    continuous.context(pipeline)
    manifest = continuous.read_json(pipeline.path("context", "manifest.json"))
    assert manifest["2024-01"]["source"] == "data/raw"
    assert manifest["2024-02"]["source"] == "bts"
    assert downloads == ["flights_2024_02.parquet"]


def test_match_positions_requires_one_bts_row_per_key():
    raw = pd.DataFrame(flights("2024-02-05", count=4))
    raw.loc[3, "OP_CARRIER_FL_NUM"] = "3"  # flight 3 now has two rows
    requested = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": ["AA", "AA", "AA", "AA", "UA"],
            "ORIGIN": ["JFK"] * 5,
            "DEST": ["LAX"] * 5,
            "CRS_DEP_TIME": [900, 900, 900, None, 900],
            "OP_CARRIER_FL_NUM": [2, 1, 3, 1, 1],
        }
    )
    assert continuous.match_positions(raw, requested).tolist() == [1, 0, -1, -1, -1]


def test_block_fraction_supplement_and_original_rule(tmp_path):
    with pytest.raises(ValueError, match="fraction"):
        supplement(
            [],
            [],
            [],
            pd.Timestamp("2024-01-01", tz="UTC"),
            0,
            tmp_path,
            {},
            fraction=0,
        )


def test_coreset_hash_of_one_directory_is_unchanged(tmp_path):
    root = tmp_path / "samples" / "sample-0"
    root.mkdir(parents=True)
    np.save(root / "indices.npy", np.arange(3))
    single = coreset_sha256(tmp_path / "samples")
    assert coreset_sha256([tmp_path / "samples"]) == single
    other = tmp_path / "more"
    other.mkdir()
    np.save(other / "indices.npy", np.arange(2))
    assert coreset_sha256([tmp_path / "samples", other]) != single


def test_dvc_pipeline_runs_these_stages_with_central_settings():
    pipeline = yaml.safe_load(Path("dvc.yaml").read_text())
    assert pipeline["vars"] == ["configs/config.yaml:continuous_training,data"]
    assert set(pipeline["stages"]) == set(continuous.STAGES)
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    for name, stage in pipeline["stages"].items():
        assert stage["cmd"] == f"python -m src.models.continuous {name}"
        for entry in stage.get("params", []):
            for path, keys in entry.items():
                source = yaml.safe_load(Path(path).read_text())
                for key in keys:
                    value = source
                    for part in key.split("."):
                        value = value[part]
        for dep in stage["deps"]:
            if "${" not in dep:
                assert Path(dep).exists(), dep
    settings = config["continuous_training"]
    assert settings["coreset"]["strategy"] in continuous.STRATEGIES
    assert settings["smoke_days"] is None
    # Only settings that change a stage's result rerun it.
    train = pipeline["stages"]["train"]["params"][0]["configs/config.yaml"]
    assert "training.fixed.memory_reserve_mb" not in train
    assert {"training.seed", "training.fixed.threads"} <= set(train)
    dvc = Path(".dvc/config").read_text()
    assert 'remote "vm1"' in dvc and "analytics = false" in dvc
