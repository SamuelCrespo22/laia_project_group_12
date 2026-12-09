"""backup_mlflow.sh tests.

docker and crontab are stubs. The docker stub runs the script's own snapshot
(Python) and archive (sh) code on temporary folders standing in for the MLflow
volume (/mlflow) and the backup folder (/backup).
"""

import os
import pty
import sqlite3
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path("scripts/backup_mlflow.sh").resolve()
STUBS = {
    "docker": """#!/usr/bin/env bash
echo "docker $*" >> "$STUB_DIR/calls"
args=()
for arg in "$@"; do
  case "$arg" in
    /mlflow*) arg="$VOLUME_DIR${arg#/mlflow}" ;;
    /backup*) arg="$BACKUP_DIR${arg#/backup}" ;;
  esac
  args+=("$arg")
done
set -- "${args[@]}"
case "$*" in
  "compose -f compose.vm1.yml ps -q mlflow")
    [ -f "$STUB_DIR/stopped" ] || echo abc123 ;;
  "compose -f compose.vm1.yml exec -T mlflow python -c "*)
    shift 7
    exec "$PYTHON" "$@" ;;
  "run --rm --volumes-from abc123:ro -v "*" alpine:3.20 sh -c "*)
    [ -f "$STUB_DIR/archive_lost" ] && exit 0
    while [ "$1" != sh ]; do shift; done
    exec "$@" ;;
  *) echo "unexpected docker call: $*" >&2; exit 2 ;;
esac
""",
    "crontab": """#!/usr/bin/env bash
if [ "${1:-}" = "-l" ]; then
  cat "$STUB_DIR/crontab" 2>/dev/null
else
  cat > "$STUB_DIR/crontab.new"
  mv "$STUB_DIR/crontab.new" "$STUB_DIR/crontab"
fi
""",
}
# Put first on PATH to break the archive step; other calls reach the real tar.
BROKEN_TAR = """#!/usr/bin/env bash
if [ "$1" = czf ]; then
  echo partial > "$2"
  [ "$TAR_MODE" = corrupt ] && exit 0
  exit 1
fi
PATH=${PATH#*:} exec tar "$@"
"""
OLD_BACKUPS = [f"mlflow-202611{day:02d}T030001Z.tar.gz" for day in range(20, 28)]
OTHER_FILE = "mlflow-db-20261127T170937Z.db"


def executable(path, content):
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class VM1:
    def __init__(self, root):
        self.stubs = root / "stubs"
        self.home = root / "flight-delay"
        self.volume = root / "volume"
        self.backups = root / "backups"
        self.bin = root / "bin"
        for path in (self.stubs, self.home, self.volume, self.backups, self.bin):
            path.mkdir()
        for name, content in STUBS.items():
            executable(self.bin / name, content)
        self.script = self.home / "backup_mlflow.sh"
        self.script.write_bytes(SCRIPT.read_bytes())
        with sqlite3.connect(self.volume / "mlflow.db") as database:
            database.execute("CREATE TABLE experiments (name TEXT)")
            database.execute("INSERT INTO experiments VALUES ('flight-delay')")
        (self.volume / "artifacts/1/run1").mkdir(parents=True)
        (self.volume / "artifacts/1/run1/pipeline.joblib").write_text("model")
        self.path = f"{self.bin}{os.pathsep}{os.environ['PATH']}"

    def run(self, *args, check=True, stdin=None, **env):
        environment = {
            **os.environ,
            "PATH": self.path,
            "STUB_DIR": str(self.stubs),
            "VOLUME_DIR": str(self.volume),
            "BACKUP_DIR": str(self.backups),
            "PYTHON": sys.executable,
            **env,
        }
        return subprocess.run(
            ["bash", str(self.script), *args],
            env=environment,
            stdin=stdin,
            capture_output=True,
            text=True,
            check=check,
            timeout=60,
        )

    def break_tar(self):
        broken = self.stubs / "broken"
        broken.mkdir()
        executable(broken / "tar", BROKEN_TAR)
        self.path = f"{broken}{os.pathsep}{self.path}"

    def add_old_backups(self):
        for name in OLD_BACKUPS:
            (self.backups / name).write_text("old")
        (self.backups / OTHER_FILE).write_text("pre-upgrade copy")

    def files(self):
        return sorted(path.name for path in self.backups.iterdir())

    def archives(self):
        """Archives written by the script, without the ones made up by the test."""
        found = self.backups.glob("mlflow-*.tar.gz")
        return sorted(path for path in found if path.name not in OLD_BACKUPS)

    @property
    def calls(self):
        path = self.stubs / "calls"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def vm1(tmp_path):
    return VM1(tmp_path)


def test_backup_archives_a_consistent_copy(vm1, tmp_path):
    result = vm1.run()

    [archive] = vm1.archives()
    assert archive.name.startswith("mlflow-20") and archive.name.endswith("Z.tar.gz")
    assert vm1.files() == [archive.name]
    with tarfile.open(archive) as backup:
        assert "artifacts/1/run1/pipeline.joblib" in backup.getnames()
        backup.extract("mlflow-backup.db", tmp_path / "restore")
    with sqlite3.connect(tmp_path / "restore/mlflow-backup.db") as database:
        assert database.execute("SELECT name FROM experiments").fetchall() == [
            ("flight-delay",)
        ]
    assert f"backup ok: {archive.name}" in result.stdout
    assert any("--volumes-from abc123:ro" in call for call in vm1.calls)


def test_retention_keeps_the_newest_and_never_touches_other_files(vm1):
    vm1.add_old_backups()

    vm1.run()

    [new] = vm1.archives()
    assert vm1.files() == sorted([*OLD_BACKUPS[-6:], new.name, OTHER_FILE])


def test_retention_never_asks_from_a_terminal(vm1):
    """On VM 1 the archives belong to root; rm must not prompt for them."""
    vm1.add_old_backups()
    for name in OLD_BACKUPS:
        (vm1.backups / name).chmod(0o444)
    primary, secondary = pty.openpty()
    try:
        vm1.run(stdin=secondary)
    finally:
        os.close(primary)
        os.close(secondary)

    [new] = vm1.archives()
    assert vm1.files() == sorted([*OLD_BACKUPS[-6:], new.name, OTHER_FILE])


@pytest.mark.parametrize("mode", ["fails", "corrupt"])
def test_failed_archive_leaves_no_backup_and_deletes_nothing(vm1, mode):
    vm1.add_old_backups()
    vm1.break_tar()

    result = vm1.run(check=False, TAR_MODE=mode)

    assert result.returncode != 0
    assert "backup FAILED: archive" in result.stdout
    assert vm1.files() == sorted([*OLD_BACKUPS, OTHER_FILE])


def test_archive_missing_on_the_host_is_a_failure(vm1):
    """The container may write to a folder the host does not see (Docker
    Desktop does so for paths it does not share)."""
    vm1.add_old_backups()
    (vm1.stubs / "archive_lost").touch()

    result = vm1.run(check=False)

    assert result.returncode != 0
    assert "is missing from" in result.stdout
    assert "backup ok" not in result.stdout
    assert vm1.files() == sorted([*OLD_BACKUPS, OTHER_FILE])


def test_partial_file_of_an_interrupted_run_is_removed(vm1):
    (vm1.backups / ".mlflow-20261206T030001Z.tar.gz.partial").write_text("half")

    vm1.run()

    assert vm1.files() == [vm1.archives()[0].name]


def test_unreadable_database_stops_before_archiving(vm1):
    (vm1.volume / "mlflow.db").write_text("not a database" * 100)

    result = vm1.run(check=False)

    assert result.returncode != 0
    assert "backup FAILED: database snapshot" in result.stdout
    assert not any(call.startswith("docker run") for call in vm1.calls)
    assert vm1.files() == []


def test_stopped_server_stops_the_backup(vm1):
    (vm1.stubs / "stopped").touch()

    result = vm1.run(check=False)

    assert result.returncode != 0
    assert "the mlflow service is not running" in result.stdout
    assert vm1.calls == ["docker compose -f compose.vm1.yml ps -q mlflow"]


@pytest.mark.parametrize("keep", ["0", "-1", "seven"])
def test_invalid_retention_is_rejected(vm1, keep):
    vm1.add_old_backups()

    result = vm1.run(check=False, KEEP=keep)

    assert result.returncode != 0
    assert "KEEP must be a positive integer" in result.stdout
    assert vm1.calls == []
    assert vm1.files() == sorted([*OLD_BACKUPS, OTHER_FILE])


def test_cron_line_is_the_one_on_vm1_and_is_installed_once(vm1):
    (vm1.stubs / "crontab").write_text("*/5 * * * * bash /other/deploy_model.sh\n")

    vm1.run("--install-cron")
    vm1.run("--install-cron")

    lines = (vm1.stubs / "crontab").read_text().splitlines()
    assert lines == [
        "*/5 * * * * bash /other/deploy_model.sh",
        f"0 3 * * * bash {vm1.script} >> {vm1.home}/backup_mlflow.log 2>&1",
    ]
    assert not any(call.startswith("docker") for call in vm1.calls)
