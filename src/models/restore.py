"""Recover a registered training from MLflow: code, configuration and data.

    python -m src.models.restore --run-id <id> --target <dir> [--pull]
    python -m src.models.restore --version 7 --target <dir> --pull

The run's Git commit is checked out into a new worktree at ``--target``. The
configuration the run logged (``config/``) replaces the checked-out one, since
the smoke profile edits it inside the container. The DVC files the run logged
(``dvc/dvc.lock`` and ``dvc/rounds.dvc``) are put back and their hashes are
checked against the run's tags. ``--pull`` then fetches every DVC-tracked input
and output from the remote into the worktree's own, empty cache.

The coreset indices and feature lists (``sampling/``, ``features/``) of fixed
runs, which do not use DVC, are downloaded to ``restored/``. ``restore.json``
lists what was recovered and verified, and how to rebuild the training image:
``docker/Dockerfile.train`` installs the hashed lock file the run recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from src.models import artifacts

LOCK = "docker/requirements-training.lock"
COPIED = ("sampling", "features", "evaluation")


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _dvc(target, *args):
    return subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=target,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "DVC_NO_ANALYTICS": "1", "PYTHONUTF8": "1"},
    ).stdout


def resolve_run(client, *, run_id=None, name=None, version=None):
    """The run id of ``run_id``, or of a registered model version."""
    if run_id:
        return run_id
    if not (name and version):
        raise ValueError("Pass a run id, or a registered model name and version")
    return client.get_model_version(name, str(version)).run_id


def _download(client, run_id, path, destination):
    with tempfile.TemporaryDirectory() as temporary:
        local = Path(client.download_artifacts(run_id, path, temporary))
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if local.is_dir():
            shutil.copytree(local, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(local, destination)
    return destination


def _rounds_dvc(target):
    """Where the rounds' .dvc file lives at the restored commit, if it has one."""
    config = yaml.safe_load((target / "configs/config.yaml").read_text())
    rounds = config.get("continuous_training", {}).get("rounds", {})
    if "output_path" not in rounds:
        return None
    return Path(str(Path(rounds["output_path"]).parent) + ".dvc")


def restore(client, run_id, target, *, repo=".", pull=False, remote_url=None):
    run = client.get_run(run_id)
    tags = run.data.tags
    commit = tags.get("git.commit") or tags.get("mlflow.source.git.commit")
    if not commit or commit == "unknown":
        raise ValueError(f"Run {run_id} records no Git commit")
    target = Path(target).resolve()
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    _git(repo, "worktree", "add", "--detach", str(target), commit)
    logged = {item.path for item in client.list_artifacts(run_id)}
    report = {
        "run_id": run_id,
        "git_commit": commit,
        "target": str(target),
        "training_strategy": tags.get("training_strategy"),
        "run_profile": tags.get("run_profile"),
        "restored": [],
        "verified": {},
    }
    if "config" in logged:
        for item in client.list_artifacts(run_id, "config"):
            name = Path(item.path).name
            _download(client, run_id, item.path, target / "configs" / name)
            report["restored"].append(f"configs/{name}")
    if "dvc" in logged:
        files = {Path(item.path).name for item in client.list_artifacts(run_id, "dvc")}
        lock = _download(client, run_id, "dvc/dvc.lock", target / "dvc.lock")
        digest = artifacts.file_identity(lock)["sha256"]
        if digest != tags.get("dvc.lock_sha256"):
            raise ValueError("The logged dvc.lock does not match dvc.lock_sha256")
        report["verified"]["dvc.lock_sha256"] = digest
        report["restored"].append("dvc.lock")
        rounds = _rounds_dvc(target)
        if "rounds.dvc" in files and rounds is not None:
            _download(client, run_id, "dvc/rounds.dvc", target / rounds)
            report["restored"].append(rounds.as_posix())
    for name in COPIED:
        if name in logged:
            _download(client, run_id, name, target / "restored" / name)
            report["restored"].append(f"restored/{name}")
    environment = {
        key: tags[key]
        for key in (
            "git.branch",
            "docker.image",
            "docker.image_digest",
            "docker.image_id",
            "docker.base_image",
            "env.lock_sha256",
        )
        if key in tags
    }
    if (target / LOCK).is_file():
        digest = artifacts.file_identity(target / LOCK)["sha256"]
        environment["checked_out_lock_sha256"] = digest
        if "env.lock_sha256" in tags:
            report["verified"]["env.lock_sha256"] = digest == tags["env.lock_sha256"]
    report["environment"] = {
        **environment,
        "rebuild": f"docker build -f docker/Dockerfile.train -t training:{commit} .",
    }
    if "docker.image_digest" in tags:
        report["environment"]["pull"] = f"docker pull {tags['docker.image_digest']}"
    if pull:
        if not (target / "dvc.lock").is_file():
            raise ValueError(f"Run {run_id} logged no dvc.lock to pull")
        if remote_url:
            remote = _dvc(target, "remote", "default").strip()
            _dvc(target, "remote", "modify", "--local", remote, "url", remote_url)
        _dvc(target, "pull")
        report["verified"]["dvc_status"] = _dvc(target, "status", "--json").strip()
    artifacts.write_json(target / "restore.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id")
    parser.add_argument("--name", default="flight-delay-severity")
    parser.add_argument("--version")
    parser.add_argument("--target", required=True)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--pull", action="store_true")
    parser.add_argument("--remote-url", help="Override the DVC remote, e.g. a path")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args(argv)
    from mlflow.tracking import MlflowClient

    client = MlflowClient(args.tracking_uri)
    run_id = resolve_run(
        client, run_id=args.run_id, name=args.name, version=args.version
    )
    report = restore(
        client,
        run_id,
        args.target,
        repo=args.repo,
        pull=args.pull,
        remote_url=args.remote_url,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
