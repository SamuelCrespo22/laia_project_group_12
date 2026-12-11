"""collect_evidence.sh tests.

docker, curl, crontab and systemctl are stubs that log their calls; jq, df and
the rest are real. The script is copied into a temporary deploy folder, as on
a VM.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path("scripts/collect_evidence.sh").resolve()
STUBS = {
    "docker": """#!/usr/bin/env bash
echo "docker $*" >> "$STUB_DIR/calls"
case "$*" in
  "compose -f compose.vm"?".yml ps --format "*) echo "api  serving:abc  Up 1 hour (healthy)" ;;
  "system df") echo "Images 5 4 2.9GB" ;;
  *) echo "unexpected docker call: $*" >&2; exit 2 ;;
esac
""",
    "curl": """#!/usr/bin/env bash
echo "curl $*" >> "$STUB_DIR/calls"
case "$*" in
  *:8080/health) echo '{"status":"ok","model":{"version":"4"}}' ;;
  *:9090/api/v1/targets)
    echo '{"data":{"activeTargets":[{"labels":{"job":"flight-delay-api"},"health":"up","lastScrape":"t"}]}}' ;;
  *:9093/api/v2/alerts) echo '[]' ;;
  *:5000/health) echo OK ;;
  *registered-models/alias*)
    echo '{"model_version":{"version":"4","run_id":"r1","creation_timestamp":1,"tags":[]}}' ;;
  *) exit 22 ;;
esac
""",
    "crontab": '#!/usr/bin/env bash\necho "*/5 * * * * bash deploy_model.sh"\n',
    "systemctl": '#!/usr/bin/env bash\necho "actions.runner.x.service loaded active running"\n',
}


def executable(path, content):
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def vm(tmp_path):
    bin_dir, deploy = tmp_path / "bin", tmp_path / "flight-delay"
    bin_dir.mkdir()
    deploy.mkdir()
    for name, content in STUBS.items():
        executable(bin_dir / name, content)
    shutil.copy(SCRIPT, deploy / SCRIPT.name)

    def run(*args):
        environment = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "STUB_DIR": str(tmp_path),
            "REPORTS_DIR": str(tmp_path / "reports"),
            "BACKUP_DIR": str(tmp_path / "backups"),
        }
        result = subprocess.run(
            ["bash", str(deploy / SCRIPT.name), *args],
            cwd=deploy,
            env=environment,
            capture_output=True,
            text=True,
        )
        calls = tmp_path / "calls"
        return result, calls.read_text().splitlines() if calls.exists() else []

    return deploy, tmp_path, run


def test_vm2_evidence_shows_service_and_reports_without_secrets(vm):
    deploy, root, run = vm
    (deploy / "compose.vm2.yml").write_text("services: {}\n")
    (deploy / ".env").write_text(
        "IMAGE_TAG=abc123\nGRAFANA_ADMIN_PASSWORD=topsecret\n"
        "MLFLOW_URL=http://10.0.0.1:5000\nMODEL_VERSION=4\nPERIOD_CLASSIFY=1\n"
    )
    (deploy / "deploy_model.log").write_text("x Deployed champion version 4\n")
    report = root / "reports/performance/live/performance.md"
    report.parent.mkdir(parents=True)
    report.write_text("# Performance report\n\nMacro F1 0.3854\n")

    result, calls = run()

    assert result.returncode == 0, result.stderr
    output = Path(result.stdout.strip())
    assert output.parent == deploy and output.name.startswith("evidence-")
    text = output.read_text()
    assert "# Evidence from" in text and "(vm2)" in text
    assert "IMAGE_TAG=abc123" in text and "MODEL_VERSION=4" in text
    assert "PERIOD_CLASSIFY=1" in text
    assert '"status":"ok"' in text
    assert "flight-delay-api up" in text
    assert "Deployed champion version 4" in text
    assert "### Performance report" in text and "Macro F1 0.3854" in text
    assert "sandbox/performance.md is missing" in text
    assert "topsecret" not in text and "10.0.0.1" not in text
    assert "Smoke test" not in text
    docker = [call for call in calls if call.startswith("docker")]
    assert docker == [
        "docker compose -f compose.vm2.yml ps --format table "
        "{{.Service}}\\t{{.Image}}\\t{{.Status}}",
        "docker system df",
    ]


def test_vm1_evidence_shows_champion_and_backups(vm):
    deploy, root, run = vm
    (deploy / "compose.vm1.yml").write_text("services: {}\n")
    (deploy / "backup_mlflow.log").write_text("t backup ok: mlflow-1.tar.gz (78M)\n")
    (root / "backups").mkdir()
    (root / "backups/mlflow-1.tar.gz").write_text("x")

    result, _ = run()

    assert result.returncode == 0, result.stderr
    text = Path(result.stdout.strip()).read_text()
    assert "(vm1)" in text
    assert '"version": "4"' in text and '"run_id": "r1"' in text
    assert "backup ok: mlflow-1.tar.gz" in text and "mlflow-1.tar.gz" in text


def test_a_failing_command_is_recorded_and_the_rest_still_runs(vm):
    deploy, _, run = vm
    (deploy / "compose.vm2.yml").write_text("services: {}\n")
    (deploy / ".env").write_text("IMAGE_TAG=abc123\n")

    result, _ = run("--smoke")

    assert result.returncode == 0, result.stderr
    text = Path(result.stdout.strip()).read_text()
    assert "(exit status" in text
    assert "smoke_test.py is not next to this script" in text
    assert "## Disk" in text


def test_without_a_compose_file_or_with_a_wrong_option_it_stops(vm):
    deploy, _, run = vm

    assert run()[0].returncode == 1
    (deploy / "compose.vm2.yml").write_text("services: {}\n")
    assert run("--bad")[0].returncode == 2
