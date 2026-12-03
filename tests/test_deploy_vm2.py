"""Tests for VM2 image deployment using simulated Docker and curl commands."""

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("flock") is None,
    reason="These deployment tests require the flock command",
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy_vm2.sh"

OLD_TAG = "a" * 40
NEW_TAG = "b" * 40


STUBS = {
    "docker": r"""#!/usr/bin/env bash
echo "docker $*" >> "$STUB_DIR/calls"

if [[ "${1:-}" == "pull" ]]; then
    [[ -f "$STUB_DIR/pull_fails" ]] && exit 1
    exit 0
fi

if [[ "${1:-}" == "compose" ]]; then
    if [[ "$*" == *"ps -q api"* ]]; then
        echo "fake-api-container"
        exit 0
    fi

    if [[ "$*" == *"up -d"* ]]; then
        [[ -f "$STUB_DIR/compose_fails" ]] && exit 1
        exit 0
    fi
fi

if [[ "${1:-}" == "inspect" ]]; then
    tag=$(grep '^IMAGE_TAG=' .env | cut -d= -f2-)

    # Simulate Docker reporting a different image.
    if [[ -f "$STUB_DIR/wrong_image_tag" ]] &&
       [[ "$tag" == "$(cat "$STUB_DIR/wrong_image_tag")" ]]; then
        tag="cccccccccccccccccccccccccccccccccccccccc"
    fi

    echo "ghcr.io/samuelcrespo22/laia_project_group_12-serving:$tag"
    exit 0
fi

exit 0
""",
    "curl": r"""#!/usr/bin/env bash
echo "curl $*" >> "$STUB_DIR/calls"

tag=$(grep '^IMAGE_TAG=' .env | cut -d= -f2-)
version=$(grep '^MODEL_VERSION=' .env | cut -d= -f2-)

if [[ -f "$STUB_DIR/unhealthy_tag" ]] &&
   [[ "$tag" == "$(cat "$STUB_DIR/unhealthy_tag")" ]]; then
    echo '{"status":"error"}'
    exit 0
fi

printf '{"status":"ok","model":{"version":"%s"}}\n' "$version"
""",
}


@pytest.fixture
def deployment(tmp_path):
    home = tmp_path / "flight-delay"
    home.mkdir()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    stubs = tmp_path / "stubs"
    stubs.mkdir()

    for name, content in STUBS.items():
        path = bin_dir / name
        path.write_text(content)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    env_file = home / ".env"
    env_file.write_text(
        f"IMAGE_TAG={OLD_TAG}\n"
        "MLFLOW_URL=http://vm1:5000\n"
        "GRAFANA_ADMIN_PASSWORD=test-only-secret\n"
        "MODEL_VERSION=3\n"
    )

    (home / "compose.vm2.yml").write_text("services: {}\n")

    return {
        "home": home,
        "env_file": env_file,
        "stubs": stubs,
        "bin": bin_dir,
    }


def run_deployment(deployment, tag=NEW_TAG, verify_main_head=False):
    environment = {
        **os.environ,
        "PATH": f"{deployment['bin']}{os.pathsep}{os.environ['PATH']}",
        "STUB_DIR": str(deployment["stubs"]),
        "DEPLOY_DIR": str(deployment["home"]),
        "HEALTH_RETRIES": "1",
        "HEALTH_DELAY": "0",
        "LOCK_TIMEOUT": "1",
        "VERIFY_MAIN_HEAD": "true" if verify_main_head else "false",
    }

    return subprocess.run(
        ["bash", str(SCRIPT), tag],
        cwd=deployment["home"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def env_values(deployment):
    return dict(
        line.split("=", 1) for line in deployment["env_file"].read_text().splitlines()
    )


def calls(deployment):
    path = deployment["stubs"] / "calls"
    return path.read_text().splitlines() if path.exists() else []


def test_successful_deployment(deployment):
    result = run_deployment(deployment)

    assert result.returncode == 0, result.stderr
    assert env_values(deployment)["IMAGE_TAG"] == NEW_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"
    assert env_values(deployment)["GRAFANA_ADMIN_PASSWORD"] == "test-only-secret"
    assert any(call.startswith("docker pull ") for call in calls(deployment))
    assert any("--no-deps" in call for call in calls(deployment))


def test_pull_failure_preserves_existing_image(deployment):
    (deployment["stubs"] / "pull_fails").touch()

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert not any("compose" in call for call in calls(deployment))


def test_unhealthy_api_triggers_rollback(deployment):
    (deployment["stubs"] / "unhealthy_tag").write_text(NEW_TAG)

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    compose_calls = [
        call
        for call in calls(deployment)
        if call.startswith("docker compose") and " up -d " in call
    ]
    assert len(compose_calls) == 2
    assert all("--no-deps" in call for call in compose_calls)
    assert "Rollback succeeded" in result.stdout


def test_same_commit_does_not_recreate_api(deployment):
    result = run_deployment(deployment, OLD_TAG)

    assert result.returncode == 0, result.stderr
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert not any(call.startswith("docker ") for call in calls(deployment))


def test_compose_failure_preserves_previous_image(deployment):
    # Simulate a Docker Compose failure.
    (deployment["stubs"] / "compose_fails").touch()

    result = run_deployment(deployment)

    # The deployment must report failure.
    assert result.returncode != 0

    # The previous image tag must be restored.
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG

    # Model configuration must remain untouched.
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    # The deployment must attempt to restore the previous API.
    assert "Starting rollback" in result.stdout

    compose_up_calls = [
        call
        for call in calls(deployment)
        if call.startswith("docker compose") and " up -d " in call
    ]
    assert len(compose_up_calls) == 2


def test_wrong_running_image_triggers_rollback(deployment):
    # Docker reports the wrong image after deployment.
    (deployment["stubs"] / "wrong_image_tag").write_text(NEW_TAG)

    result = run_deployment(deployment)

    # The deployment must fail.
    assert result.returncode != 0

    # The previous image configuration must be restored.
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG

    # The model configuration must remain unchanged.
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    # The script must attempt and complete rollback in the simulation.
    assert "Rollback succeeded" in result.stdout

    compose_up_calls = [
        call
        for call in calls(deployment)
        if call.startswith("docker compose") and " up -d " in call
    ]

    assert len(compose_up_calls) == 2


def test_sigterm_during_deployment_restores_previous_image(deployment):
    """A SIGTERM during deployment should trigger rollback."""

    # Replace the Docker stub with one that interrupts the deployment
    # while the new API is being recreated.
    docker_stub = deployment["bin"] / "docker"

    original = docker_stub.read_text()

    interrupt = r"""
if [[ "${1:-}" == "compose" && "$*" == *"up -d"* ]]; then
    tag=$(grep '^IMAGE_TAG=' .env | cut -d= -f2-)

    if [[ "$tag" == "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" ]]; then
        kill -TERM "$PPID"
        sleep 1
        exit 1
    fi
fi
"""

    docker_stub.write_text(
        original.replace(
            'echo "docker $*" >> "$STUB_DIR/calls"',
            'echo "docker $*" >> "$STUB_DIR/calls"\n' + interrupt,
        )
    )

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"
    assert "Attempting rollback after interruption" in result.stdout
    assert "Rollback after interruption succeeded" in result.stdout


def test_unexpected_error_triggers_rollback(deployment):
    """An unexpected error must trigger the ERR recovery handler."""

    python_stub = deployment["bin"] / "python3"

    python_stub.write_text("""#!/usr/bin/env bash
echo "python3 $*" >> "$STUB_DIR/calls"

if [[ ! -f "$STUB_DIR/python_failed_once" ]]; then
    touch "$STUB_DIR/python_failed_once"
    exit 42
fi

exec python "$@"
""")

    python_stub.chmod(python_stub.stat().st_mode | stat.S_IEXEC)

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert "Unexpected deployment error" in result.stdout
    assert "Rollback after unexpected error succeeded" in result.stdout

    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    # The first Python call fails; rollback uses the real interpreter.
    assert (deployment["stubs"] / "python_failed_once").exists()


def test_deployment_fails_when_lock_is_held(deployment):
    """A deployment must not proceed while another process holds the lock."""

    # Use the real Linux flock to hold the deployment lock.
    lock_file = deployment["home"] / ".deploy.lock"

    environment = {
        **os.environ,
        "PATH": f"{deployment['bin']}{os.pathsep}{os.environ['PATH']}",
        "STUB_DIR": str(deployment["stubs"]),
    }

    holder = subprocess.Popen(
        ["flock", "-x", str(lock_file), "sleep", "5"],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Confirm the lock is actually held before testing.

        time.sleep(0.2)

        result = run_deployment(deployment)

        assert result.returncode != 0
        assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG

        # No Docker operations should have been executed.
        assert not any(call.startswith("docker ") for call in calls(deployment))
    finally:
        holder.terminate()
        holder.wait(timeout=10)


def test_interrupted_deployment_recovers_previous_image(deployment):
    """Recover the previous image after an interrupted deployment."""

    # Simulate a deployment interrupted after changing IMAGE_TAG.
    deployment["env_file"].write_text(
        f"IMAGE_TAG={NEW_TAG}\n"
        "MLFLOW_URL=http://vm1:5000\n"
        "GRAFANA_ADMIN_PASSWORD=test-only-secret\n"
        "MODEL_VERSION=3\n"
    )

    state_file = deployment["home"] / ".deploy-image.previous"
    state_file.write_text(f"{OLD_TAG}\n")

    # Simulate the current image being unhealthy.
    (deployment["stubs"] / "unhealthy_tag").write_text(NEW_TAG)

    result = run_deployment(deployment, OLD_TAG)

    assert result.returncode == 0, result.stdout + result.stderr

    # The previous version must be restored.
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    # A successful recovery must clear the pending state.
    assert not state_file.exists()

    # Docker Compose must have been used to restore the API.
    assert any(
        " up -d " in call
        for call in calls(deployment)
        if call.startswith("docker compose")
    )

    assert "Interrupted deployment recovered successfully" in result.stdout


def test_outdated_commit_is_not_deployed(deployment):
    """An outdated commit must not replace the running API."""

    newer_tag = "c" * 40

    git_stub = deployment["bin"] / "git"
    git_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "ls-remote" ]]; then\n'
        f'    printf "%s\\trefs/heads/main\\n" "{newer_tag}"\n'
        "    exit 0\n"
        "fi\n"
        "exit 1\n"
    )
    git_stub.chmod(git_stub.stat().st_mode | stat.S_IEXEC)

    result = run_deployment(
        deployment,
        tag=NEW_TAG,
        verify_main_head=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Skipping outdated deployment" in result.stdout
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    docker_calls = calls(deployment)

    assert any(call.startswith("docker pull ") for call in docker_calls)
    assert not any(" up -d " in call for call in docker_calls)

    assert not (deployment["home"] / ".deploy-image.previous").exists()


def test_main_head_lookup_failure_preserves_existing_image(deployment):
    """A failed main branch lookup must not change the running API."""

    git_stub = deployment["bin"] / "git"
    git_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "ls-remote" ]]; then\n'
        '    echo "Simulated GitHub connection failure" >&2\n'
        "    exit 1\n"
        "fi\n"
        "exit 1\n"
    )
    git_stub.chmod(git_stub.stat().st_mode | stat.S_IEXEC)

    result = run_deployment(
        deployment,
        tag=NEW_TAG,
        verify_main_head=True,
    )

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert env_values(deployment)["MODEL_VERSION"] == "3"

    docker_calls = calls(deployment)

    assert not any(" up -d " in call for call in docker_calls)
    assert not (deployment["home"] / ".deploy-image.previous").exists()
