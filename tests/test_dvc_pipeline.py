"""DVC in CI: the project's pipeline graph, and repro, push and pull on a tiny
pipeline built like the continuous training one (dvc.lock and the rounds' .dvc
file are logged to MLflow, not committed), recovered with an empty cache."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.models import restore

pytest.importorskip("dvc")
if shutil.which("git") is None:
    pytest.skip("DVC needs git", allow_module_level=True)

ENV = {**os.environ, "DVC_NO_ANALYTICS": "1", "PYTHONUTF8": "1"}


def dvc(cwd, *args):
    result = subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=ENV,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_project_pipeline_graph_is_valid():
    """dvc.yaml resolves its vars and forms an acyclic graph with no clashes."""
    stages = dvc(Path.cwd(), "stage", "list", "--name-only").split()
    assert stages == list(yaml.safe_load(Path("dvc.yaml").read_text())["stages"])
    graph = dvc(Path.cwd(), "dag", "--md")
    assert "splits" in graph and "evaluate" in graph


COUNT = """import pathlib
out = pathlib.Path("out")
out.mkdir(exist_ok=True)
rows = pathlib.Path("data/rounds/r.csv").read_text().splitlines()
(out / "count.txt").write_text(str(len(rows)))
"""
SCALE = """import pathlib, yaml
scale = yaml.safe_load(open("configs/config.yaml"))["scale"]
count = int(pathlib.Path("out/count.txt").read_text())
pathlib.Path("out/result.txt").write_text(str(count * scale))
"""


def stages():
    python = Path(sys.executable).as_posix()
    return {
        "stages": {
            "count": {
                "cmd": f'"{python}" count.py',
                "deps": ["count.py", "data/rounds"],
                "outs": ["out/count.txt"],
            },
            "scale": {
                "cmd": f'"{python}" scale.py',
                "deps": ["scale.py", "out/count.txt"],
                "params": [{"configs/config.yaml": ["scale"]}],
                "outs": ["out/result.txt"],
            },
        }
    }


def write_config(repo, scale):
    config = {
        "scale": scale,
        "continuous_training": {"rounds": {"output_path": "data/rounds/r.csv"}},
    }
    (repo / "configs/config.yaml").write_text(yaml.safe_dump(config))


def ran(output):
    return {
        line.split("'")[1] for line in output.splitlines() if "Running stage" in line
    }


def test_repro_push_and_restore_from_mlflow_with_an_empty_cache(tmp_path):
    from mlflow.tracking import MlflowClient

    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "data/rounds").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "ci@example.com")
    git(repo, "config", "user.name", "CI")
    dvc(repo, "init", "-q")
    dvc(repo, "config", "core.analytics", "false")
    # Relative to .dvc/, so the restored worktree (a sibling of repo) finds it too.
    dvc(repo, "remote", "add", "-d", "vm1", "../remote")
    (repo / "count.py").write_text(COUNT)
    (repo / "scale.py").write_text(SCALE)
    (repo / "dvc.yaml").write_text(yaml.safe_dump(stages(), sort_keys=False))
    write_config(repo, 2)
    (repo / "data/rounds/r.csv").write_text("a\nb\nc\n")
    dvc(repo, "add", "-q", "data/rounds")

    assert ran(dvc(repo, "repro")) == {"count", "scale"}
    assert (repo / "out/result.txt").read_text() == "6"
    # Unchanged stages are reused, not rerun.
    assert ran(dvc(repo, "repro")) == set()
    # A parameter change reruns only the stage that reads it.
    write_config(repo, 3)
    assert ran(dvc(repo, "repro")) == {"scale"}
    assert (repo / "out/result.txt").read_text() == "9"
    # New rounds rerun everything downstream of them.
    (repo / "data/rounds/r.csv").write_text("a\nb\nc\nd\n")
    dvc(repo, "add", "-q", "data/rounds")
    assert ran(dvc(repo, "repro")) == {"count", "scale"}
    dvc(repo, "push", "-q")
    # As on VM 1, dvc.lock and the rounds' .dvc file stay out of Git.
    git(repo, "add", "-A")
    git(repo, "reset", "-q", "dvc.lock", "data/rounds.dvc")
    git(repo, "commit", "-q", "-m", "pipeline")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()

    # The workflow logs these files to the MLflow run, as register() does.
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    experiment = client.create_experiment(
        "dvc", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run = client.create_run(experiment).info.run_id
    lock = (repo / "dvc.lock").read_bytes()
    client.set_tag(run, "git.commit", commit)
    client.set_tag(run, "dvc.lock_sha256", hashlib.sha256(lock).hexdigest())
    client.log_artifact(run, str(repo / "dvc.lock"), "dvc")
    client.log_artifact(run, str(repo / "data/rounds.dvc"), "dvc")
    client.log_artifact(run, str(repo / "configs/config.yaml"), "config")

    # A fresh worktree has its own, empty DVC cache: everything comes from the remote.
    target = tmp_path / "restored"
    report = restore.restore(client, run, target, repo=repo, pull=True)
    assert report["git_commit"] == commit
    assert {"dvc.lock", "data/rounds.dvc", "configs/config.yaml"} <= set(
        report["restored"]
    )
    assert json.loads(report["verified"]["dvc_status"]) == {}
    assert (target / "out/result.txt").read_text() == "12"
    assert (target / "data/rounds/r.csv").read_text() == "a\nb\nc\nd\n"
    assert json.loads((target / "restore.json").read_text())["run_id"] == run

    # A dvc.lock that does not match the run's tag is refused.
    client.set_tag(run, "dvc.lock_sha256", "0" * 64)
    with pytest.raises(ValueError, match="dvc.lock_sha256"):
        restore.restore(client, run, tmp_path / "tampered", repo=repo)
    assert restore.resolve_run(client, run_id=run) == run
    with pytest.raises(ValueError, match="run id"):
        restore.resolve_run(client)
