"""Recovery from MLflow with a fake client: errors, fixed runs and the CLI."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models import restore

LOCK = b"numpy==1.26.4 --hash=sha256:abc\n"


class FakeClient:
    """Artifacts as a {path: bytes} mapping; folders are path prefixes."""

    def __init__(self, tags, files):
        self.tags, self.files = tags, files

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(tags=self.tags))

    def get_model_version(self, name, version):
        return SimpleNamespace(run_id=f"run-of-{name}-{version}")

    def list_artifacts(self, run_id, path=None):
        prefix = f"{path}/" if path else ""
        children = {
            prefix + name[len(prefix) :].split("/", 1)[0]
            for name in self.files
            if name.startswith(prefix)
        }
        return [SimpleNamespace(path=child) for child in sorted(children)]

    def download_artifacts(self, run_id, path, destination):
        for name, content in self.files.items():
            if name == path or name.startswith(path + "/"):
                local = Path(destination) / name
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
        return str(Path(destination) / path)


@pytest.fixture
def worktree(monkeypatch):
    """Stand in for `git worktree add`: the checkout has the image's lock file."""
    calls = []

    def git(repo, *args):
        calls.append(args)
        target = Path(args[3])
        (target / "docker").mkdir(parents=True)
        (target / "docker/requirements-training.lock").write_bytes(LOCK)
        (target / "configs").mkdir()
        (target / "configs/config.yaml").write_text("seed: 1\n")
        return ""

    monkeypatch.setattr(restore, "_git", git)
    return calls


def test_resolve_run_uses_the_registered_version():
    client = FakeClient({}, {})
    assert restore.resolve_run(client, run_id="abc") == "abc"
    assert restore.resolve_run(client, name="m", version=7) == "run-of-m-7"
    with pytest.raises(ValueError, match="registered model name and version"):
        restore.resolve_run(client, name="m")


def test_restore_refuses_runs_without_commit_and_existing_targets(tmp_path, worktree):
    with pytest.raises(ValueError, match="records no Git commit"):
        restore.restore(FakeClient({"git.commit": "unknown"}, {}), "r", tmp_path / "a")
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        restore.restore(FakeClient({"git.commit": "abc"}, {}), "r", tmp_path / "taken")
    assert worktree == []


def test_restore_of_a_fixed_run_recovers_its_artifacts_and_image(tmp_path, worktree):
    from src.models.artifacts import file_identity

    lock = tmp_path / "lock"
    lock.write_bytes(LOCK)
    digest = "ghcr.io/x/y-training@sha256:" + "2" * 64
    tags = {
        "mlflow.source.git.commit": "abc123",
        "training_strategy": "fixed",
        "docker.image_digest": digest,
        "docker.base_image": "python:3.12-slim@sha256:1",
        "env.lock_sha256": file_identity(lock)["sha256"],
    }
    files = {
        "config/config.yaml": b"seed: 42\n",
        "sampling/indices.json": b"[1, 2]",
        "features/selected.json": b'["DISTANCE"]',
    }
    target = tmp_path / "restored-run"
    report = restore.restore(FakeClient(tags, files), "r1", target)
    assert worktree[0][:3] == ("worktree", "add", "--detach")
    assert worktree[0][4] == "abc123"
    assert (target / "configs/config.yaml").read_text() == "seed: 42\n"
    assert (target / "restored/sampling/indices.json").read_bytes() == b"[1, 2]"
    assert report["restored"] == [
        "configs/config.yaml",
        "restored/sampling",
        "restored/features",
    ]
    assert report["verified"] == {"env.lock_sha256": True}
    environment = report["environment"]
    assert environment["pull"] == f"docker pull {digest}"
    assert environment["rebuild"].endswith("-t training:abc123 .")
    assert json.loads((target / "restore.json").read_text()) == report
    with pytest.raises(ValueError, match="logged no dvc.lock"):
        restore.restore(FakeClient(tags, files), "r1", tmp_path / "again", pull=True)


def test_restore_rejects_a_tampered_dvc_lock(tmp_path, worktree):
    tags = {"git.commit": "abc", "dvc.lock_sha256": "0" * 64}
    files = {"dvc/dvc.lock": b"schema: '2.0'\n"}
    with pytest.raises(ValueError, match="does not match"):
        restore.restore(FakeClient(tags, files), "r", tmp_path / "t")


def test_main_resolves_the_version_and_prints_the_report(monkeypatch, capsys):
    import mlflow.tracking

    calls = {}
    monkeypatch.setattr(mlflow.tracking, "MlflowClient", lambda uri: FakeClient({}, {}))

    def fake_restore(client, run_id, target, **options):
        calls.update(run_id=run_id, target=target, **options)
        return {"run_id": run_id}

    monkeypatch.setattr(restore, "restore", fake_restore)
    restore.main(["--version", "7", "--target", "out", "--pull"])
    assert calls == {
        "run_id": "run-of-flight-delay-severity-7",
        "target": "out",
        "repo": ".",
        "pull": True,
        "remote_url": None,
    }
    assert json.loads(capsys.readouterr().out) == {
        "run_id": "run-of-flight-delay-severity-7"
    }
