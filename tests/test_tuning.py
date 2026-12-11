"""One training pipeline for Docker and Colab: Optuna, runtime and equivalence (#84).

Every test uses a temporary SQLite MLflow; none contacts the VM 1 server.
"""

import json
from pathlib import Path

import pytest
import yaml

from scripts import compare_training_runs
from src.models import runtime
from src.models import train as training
from src.models import tuning
from tests.test_training import training_config  # noqa: F401 (shared fixture)

NAME = "flight-delay-severity"


@pytest.fixture
def small_space(training_config):  # noqa: F811
    """The shipped space with tiny forests, so each trial fits in a moment."""
    config = yaml.safe_load(training_config.read_text())
    space = config["training"]["tuning"]["search_space"]
    space["xgb.n_estimators"] = {"type": "int", "low": 2, "high": 4}
    space["xgb.max_depth"] = {"type": "int", "low": 2, "high": 3}
    training_config.write_text(yaml.safe_dump(config))
    return training_config


@pytest.fixture
def registry(small_space, tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.delenv("TRAINING_PLATFORM", raising=False)
    config = yaml.safe_load(small_space.read_text())
    config["training"]["tracking"] = {"enabled": True}
    small_space.write_text(yaml.safe_dump(config))
    client = MlflowClient(uri)
    base = config["training"]["fixed"]["experiment_name"]
    for name in (base, f"{base}/smoke"):
        client.create_experiment(
            name, artifact_location=(tmp_path / "artifacts").as_uri()
        )
    return client, small_space


def children(client, run, role):
    found = client.search_runs(
        [run.info.experiment_id],
        f"tags.mlflow.parentRunId = '{run.info.run_id}'",
    )
    return [r for r in found if r.data.tags.get("optuna.role") == role]


def test_study_trials_are_nested_runs_and_the_final_model_is_registered(
    registry, tmp_path
):
    import optuna

    client, config = registry
    report = training.run_fixed(
        config, tmp_path / "first", tuning="optuna", trials=3, promotion="dry-run"
    )
    chosen = report["hyperparameters"]
    assert chosen["source"] == "optuna" and chosen["trials_complete"] == 3
    study = client.get_run(chosen["study_run_id"])
    assert study.info.status == "FINISHED"
    assert study.data.tags["optuna.role"] == "study"
    assert study.data.tags["study.coreset_sha256"] == report["coreset_sha256"]
    assert study.data.tags["registered_version"] == report["registry"]["version"]
    assert study.data.metrics["complete_trials"] == 3
    logged = {a.path for a in client.list_artifacts(study.info.run_id, "tuning")}
    assert {
        "tuning/study.db",
        "tuning/trials.csv",
        "tuning/search_space.json",
    } <= logged

    trials = sorted(
        children(client, study, "trial"),
        key=lambda r: int(r.data.tags["optuna.trial_number"]),
    )
    assert [r.data.tags["optuna.trial_number"] for r in trials] == ["0", "1", "2"]
    assert all(r.info.status == "FINISHED" for r in trials)
    assert trials[0].data.tags["optuna.reference"] == "True"
    frozen = yaml.safe_load(
        Path(
            yaml.safe_load(config.read_text())["training"]["fixed"]["winner_config"]
        ).read_text()
    )["fixed_model"]
    # Trial 0 is the frozen winner; the others come from the space.
    assert trials[0].data.params["xgb.n_estimators"] == str(
        frozen["parameters"]["xgb"]["n_estimators"]
    )
    for trial in trials:
        assert {"tuning_macro_f1", "tuning_log_loss", "fit_seconds"} <= set(
            trial.data.metrics
        )
        assert int(trial.data.params["xgb.n_estimators"]) in range(2, 5)

    # The final model: nested under the study, with the best trial's parameters.
    candidate = client.get_run(report["registry"]["run_id"])
    assert candidate.data.tags["mlflow.parentRunId"] == study.info.run_id
    assert candidate.data.tags["hyperparameters.source"] == "optuna"
    best = next(
        r
        for r in trials
        if r.data.tags["optuna.trial_number"] == str(chosen["best_trial"])
    )
    for name in ("n_estimators", "max_depth", "learning_rate"):
        assert candidate.data.params[name] == best.data.params[f"xgb.{name}"]
    bundle = json.loads((tmp_path / "first/bundle/frozen.json").read_text())
    assert bundle["parameters"] == chosen["parameters"]
    assert bundle["trial"] == f"optuna#{chosen['best_trial']}"
    aliases = client.get_registered_model(NAME).aliases
    assert str(aliases["staging"]) == report["registry"]["version"]
    assert "champion" not in aliases
    assert report["validation"]["predictions_sha256"]
    files = {a.path for a in client.list_artifacts(candidate.info.run_id, "registry")}
    assert "registry/verification_predictions.csv" in files
    environment = client.list_artifacts(candidate.info.run_id, "environment")
    assert {a.path for a in environment} == {"environment/runtime.json"}
    version = client.get_model_version(NAME, report["registry"]["version"])
    assert version.tags["hyperparameters.source"] == "optuna"
    assert version.tags["env.python"] == report["runtime"]["python"]

    # Retrieval: the stored study is a complete Optuna study.
    path = client.download_artifacts(
        study.info.run_id, "tuning/study.db", str(tmp_path)
    )
    stored = optuna.load_study(study_name=None, storage=f"sqlite:///{path}")
    assert (
        len(stored.trials) == 3 and stored.best_value == chosen["best_tuning_macro_f1"]
    )


def test_a_study_resumes_from_mlflow_and_refuses_other_data(registry, tmp_path):
    client, config = registry
    first = training.run_fixed(config, tmp_path / "a", tuning="optuna", trials=2)
    study_id = first["hyperparameters"]["study_run_id"]

    second = training.run_fixed(
        config, tmp_path / "b", tuning="optuna", trials=3, resume_study=study_id
    )
    assert second["hyperparameters"]["study_run_id"] == study_id
    assert second["hyperparameters"]["trials_complete"] == 3
    study = client.get_run(study_id)
    assert study.info.status == "FINISHED"
    numbers = sorted(
        int(r.data.tags["optuna.trial_number"])
        for r in children(client, study, "trial")
    )
    assert numbers == [0, 1, 2]  # The resumed session only ran trial 2.
    candidates = [
        r
        for r in client.search_runs(
            [study.info.experiment_id], f"tags.mlflow.parentRunId = '{study_id}'"
        )
        if "optuna.role" not in r.data.tags
    ]
    assert len(candidates) == 2  # One final model per session.

    # The smoke profile builds another coreset, so the study cannot continue.
    with pytest.raises(ValueError, match="differs: .*profile"):
        training.run_fixed(
            config,
            tmp_path / "c",
            tuning="optuna",
            trials=4,
            resume_study=study_id,
            profile="smoke",
            smoke_days=1,
        )
    assert client.get_run(study_id).info.status == "FINISHED"


def test_defined_hyperparameters_replace_the_frozen_ones(small_space, tmp_path):
    chosen = tmp_path / "chosen.yaml"
    chosen.write_text(yaml.safe_dump({"xgb": {"n_estimators": 3, "max_depth": 3}}))
    report = training.main(
        [
            "--config",
            str(small_space),
            "--mode",
            "fixed",
            "--output-dir",
            str(tmp_path / "run"),
            "--no-tracking",
            "--hyperparameters",
            str(chosen),
            "--threads",
            "2",
        ]
    )
    assert report["hyperparameters"]["source"] == "file"
    xgb = report["hyperparameters"]["parameters"]["xgb"]
    assert (xgb["n_estimators"], xgb["max_depth"]) == (3, 3)
    assert report["compute"]["threads"] == 2
    frozen = json.loads((tmp_path / "run/bundle/frozen.json").read_text())
    assert frozen["parameters"]["xgb"]["n_estimators"] == 3
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"num_leaves": 3}))
    with pytest.raises(ValueError, match="unknown"):
        training.run_fixed(
            small_space, tmp_path / "x", tracking=False, hyperparameters=bad
        )


def test_two_equal_runs_pass_the_equivalence_check(registry, tmp_path):
    client, config = registry
    runs = [
        training.run_fixed(config, tmp_path / name, tuning="optuna", trials=2)
        for name in ("docker", "colab")
    ]
    result = compare_training_runs.compare(
        client, runs[0]["registry"]["run_id"], runs[1]["registry"]["run_id"]
    )
    assert not result.failed, result.failed
    names = {name for name, _, _ in result.rows}
    assert {
        "tag coreset_sha256",
        "validation predictions_sha256",
        "verification probabilities",
        "trial 1 parameters",
        "metric val_macro_f1",
    } <= names
    # A different model fails the check.
    other = training.run_fixed(config, tmp_path / "other", tuning="none")
    result = compare_training_runs.compare(
        client, runs[0]["registry"]["run_id"], other["registry"]["run_id"]
    )
    assert any(name == "tag hyperparameters.source" for name, _, _ in result.failed)


def test_options_are_validated_before_any_work(small_space, tmp_path):
    base = ["--config", str(small_space), "--no-tracking"]
    for extra in (
        ["--mode", "fixed", "--trials", "3"],
        ["--mode", "fixed", "--resume-study", "abc"],
        ["--mode", "fixed", "--tuning", "optuna", "--hyperparameters", "x.yaml"],
        ["--mode", "baseline", "--threads", "2"],
        ["--mode", "baseline", "--tuning", "optuna"],
    ):
        with pytest.raises(SystemExit):
            training.main([*base, *extra, "--output-dir", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="needs --tuning optuna and MLflow"):
        training.run_fixed(
            small_space,
            tmp_path / "x",
            tracking=False,
            tuning="optuna",
            resume_study="a",
        )
    config = yaml.safe_load(small_space.read_text())
    config["training"]["tuning"]["validation_start"] = "2023-01-01"
    small_space.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="inner sampling boundary"):
        training.run_fixed(small_space, tmp_path / "x", tracking=False, tuning="optuna")
    with pytest.raises(ValueError, match="at least one thread"):
        training.run_fixed(
            small_space, tmp_path / "x", tracking=False, compute={"threads": 0}
        )
    assert not (tmp_path / "x").exists()
    base = {"xgb": {"max_depth": 3, "gamma": 1.0}, "class_weight": "balanced"}
    with pytest.raises(ValueError, match="missing: \\['xgb.gamma'\\]"):
        tuning.validate_space({"xgb.max_depth": {"type": "int"}}, base)


def test_runtime_is_enforced_on_docker_and_colab_only(tmp_path, monkeypatch):
    lock = tmp_path / "requirements.lock"
    lock.write_text(
        "# header\n"
        "pyyaml==6.0.4 \\\n    --hash=sha256:00\n"
        "pywin32==312 ; sys_platform == 'never' \\\n    --hash=sha256:11\n"
        "not-installed-package==1.0 \\\n    --hash=sha256:22\n"
    )
    pins = runtime.locked_versions(lock)
    assert pins == {"pyyaml": "6.0.4", "not-installed-package": "1.0"}
    settings = {"python_version": "0.0.0", "lock_file": str(lock)}
    monkeypatch.delenv("TRAINING_PLATFORM", raising=False)
    report = runtime.check_runtime(settings)
    assert report["platform"] == "local" and report["verified"] is False
    assert "not-installed-package" in report["lock_mismatches"]
    for platform in ("docker", "colab"):
        monkeypatch.setenv("TRAINING_PLATFORM", platform)
        with pytest.raises(RuntimeError, match="Python .* instead of 0.0.0"):
            runtime.check_runtime(settings)


def test_shipped_runtime_matches_the_training_image():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    settings = config["training"]["runtime"]
    dockerfile = Path("docker/Dockerfile.train").read_text()
    assert "python:3.12-slim@sha256:" in dockerfile
    assert settings["python_version"].startswith("3.12.")
    assert f"COPY {settings['lock_file']} /app/{settings['lock_file']}" in dockerfile
    assert "ENV TRAINING_PLATFORM=docker" in dockerfile
    assert "optuna==" in Path(settings["lock_file"]).read_text()
    tuning.validate_space(
        config["training"]["tuning"]["search_space"],
        yaml.safe_load(Path("configs/feature_selection.yaml").read_text())[
            "fixed_model"
        ]["parameters"],
    )


def test_workflow_and_notebook_run_the_same_entrypoint():
    workflow = Path(".github/workflows/training.yml").read_text()
    inputs = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    assert inputs["tuning"]["default"] == "none"
    assert '"${study[@]}"' in workflow and "--resume-study" in workflow
    notebook = json.loads(Path("notebooks/colab_training.ipynb").read_text())
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert '"-m", "src.models.train"' in source and '"--mode", "fixed"' in source
    assert '"TRAINING_PLATFORM": "colab"' in source
    assert "--require-hashes" in source and 'runtime["lock_file"]' in source
    assert 'secret("TS_AUTHKEY")' in source
    # Training logic stays in the repository: the notebook imports none of it.
    assert "import xgboost" not in source and "from src.models" not in source.replace(
        "from src.models.runtime import check_runtime", ""
    )
    for cell in notebook["cells"]:
        assert not cell.get("outputs")
