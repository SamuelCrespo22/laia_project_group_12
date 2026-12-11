"""Tests for scripts/deploy_vm2.sh, with docker and curl replaced by stubs.

The stubs read IMAGE_TAG from .env, so "the running image" is whatever the
script last wrote there. Files in the stub directory switch on failures.
"""

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("flock") is None or shutil.which("jq") is None,
    reason="needs flock and jq (Linux)",
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy_vm2.sh"
IMAGE = "ghcr.io/samuelcrespo22/laia_project_group_12-serving"
OLD_TAG = "a" * 40
NEW_TAG = "b" * 40

STUBS = {
    "docker": r"""#!/usr/bin/env bash
echo "docker $*" >> "$STUB_DIR/calls"
tag=${IMAGE_TAG:-$(sed -n 's/^IMAGE_TAG=//p' .env)}
case "$1" in
    pull) [[ ! -f "$STUB_DIR/pull_fails" ]] ;;
    compose)
        if [[ "$*" == *"ps -q api"* ]]; then
            echo fake-api-container
        elif [[ "$*" == *"up -d"* ]]; then
            [[ ! -f "$STUB_DIR/compose_fails" ]]
        fi ;;
    image)
        if [[ "$2" == ls ]]; then
            cat "$STUB_DIR/images" 2> /dev/null || true
        elif [[ "$2" == rm ]]; then
            [[ ! -f "$STUB_DIR/rm_fails" ]]
        fi ;;
    inspect)
        if [[ "$tag" == "$(cat "$STUB_DIR/wrong_image" 2> /dev/null)" ]]; then
            tag=cccccccccccccccccccccccccccccccccccccccc
        fi
        echo "__IMAGE__:$tag" ;;
esac
""".replace(
        "__IMAGE__", IMAGE
    ),
    "curl": r"""#!/usr/bin/env bash
echo "curl $*" >> "$STUB_DIR/calls"
tag=$(sed -n 's/^IMAGE_TAG=//p' .env)
if [[ "$tag" == "$(cat "$STUB_DIR/unhealthy" 2> /dev/null)" ]]; then
    echo '{"status": "error"}'
else
    echo '{"status": "ok", "model": {"version": 3}}'
fi
""",
}


@pytest.fixture
def deployment(tmp_path):
    home = tmp_path / "flight-delay"
    stubs = tmp_path / "stubs"
    bin_dir = tmp_path / "bin"
    for directory in (home, stubs, bin_dir):
        directory.mkdir()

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
    env_file.chmod(0o600)
    (home / "compose.vm2.yml").write_text("services: {}\n")

    return {"home": home, "env_file": env_file, "stubs": stubs, "bin": bin_dir}


def environment(deployment):
    return {
        **os.environ,
        "PATH": f"{deployment['bin']}{os.pathsep}{os.environ['PATH']}",
        "STUB_DIR": str(deployment["stubs"]),
        "DEPLOY_DIR": str(deployment["home"]),
        "HEALTH_RETRIES": "1",
        "HEALTH_DELAY": "0",
        "LOCK_TIMEOUT": "1",
        "VERIFY_MAIN_HEAD": "false",
    }


def run_deployment(deployment, tag=NEW_TAG, main_head=None):
    env = environment(deployment)
    if main_head is not None:
        # git stub for "git ls-remote": prints main_head, or fails if empty.
        git = deployment["bin"] / "git"
        git.write_text(
            "#!/usr/bin/env bash\n"
            + (
                f'printf "%s\\trefs/heads/main\\n" {main_head}\n'
                if main_head
                else "exit 1\n"
            )
        )
        git.chmod(git.stat().st_mode | stat.S_IEXEC)
        env["VERIFY_MAIN_HEAD"] = "true"
    return subprocess.run(
        ["bash", str(SCRIPT), tag],
        cwd=deployment["home"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def env_values(deployment):
    lines = deployment["env_file"].read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def calls(deployment):
    path = deployment["stubs"] / "calls"
    return path.read_text().splitlines() if path.exists() else []


def compose_up_calls(deployment):
    return [call for call in calls(deployment) if " up -d " in call]


def state_file(deployment):
    return deployment["home"] / ".deploy-image.previous"


def assert_rolled_back(deployment, result):
    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert "Rollback succeeded" in result.stdout
    assert len(compose_up_calls(deployment)) == 2
    assert not state_file(deployment).exists()


@pytest.mark.parametrize("unhealthy", [False, True])
def test_cd_installs_operational_files_and_restores_them_on_failure(
    deployment, monkeypatch, unhealthy
):
    monkeypatch.setenv("INSTALL_DEPLOY_CONFIG", "1")
    monkeypatch.setenv("IMAGE_TAG", NEW_TAG)
    installer = deployment["home"] / "deploy_model.sh"
    installer.write_text("# previous script\n")
    if unhealthy:
        (deployment["stubs"] / "unhealthy").write_text(NEW_TAG)
    result = run_deployment(deployment)
    compose = deployment["home"] / "compose.vm2.yml"
    if unhealthy:
        assert_rolled_back(deployment, result)
        assert installer.read_text() == "# previous script\n"
        assert compose.read_text() == "services: {}\n"
    else:
        assert result.returncode == 0, result.stderr
        assert (
            installer.read_bytes() == SCRIPT.with_name("deploy_model.sh").read_bytes()
        )
        assert "PERIOD_MODEL_ROOT" in compose.read_text()
    assert not (deployment["home"] / ".deploy-config.previous").exists()


def test_successful_deployment(deployment):
    result = run_deployment(deployment)

    assert result.returncode == 0, result.stdout + result.stderr
    values = env_values(deployment)
    assert values["IMAGE_TAG"] == NEW_TAG
    assert values["MODEL_VERSION"] == "3"
    assert values["GRAFANA_ADMIN_PASSWORD"] == "test-only-secret"
    assert stat.S_IMODE(deployment["env_file"].stat().st_mode) == 0o600
    assert f"docker pull {IMAGE}:{NEW_TAG}" in calls(deployment)
    assert all("--no-deps" in call for call in compose_up_calls(deployment))
    assert not state_file(deployment).exists()


def test_successful_deployment_removes_older_images(deployment):
    older = ["c" * 40, "d" * 40]
    (deployment["stubs"] / "images").write_text(
        "\n".join([NEW_TAG, OLD_TAG, *older, "<none>", "latest"]) + "\n"
    )

    result = run_deployment(deployment)

    assert result.returncode == 0, result.stdout + result.stderr
    removed = [call for call in calls(deployment) if call.startswith("docker image rm")]
    assert removed == [f"docker image rm {IMAGE}:{tag}" for tag in older]


def test_failed_image_removal_keeps_the_deployment(deployment):
    (deployment["stubs"] / "images").write_text(f"{OLD_TAG}\n{'c' * 40}\n")
    (deployment["stubs"] / "rm_fails").touch()

    result = run_deployment(deployment)

    assert result.returncode == 0, result.stdout + result.stderr
    assert env_values(deployment)["IMAGE_TAG"] == NEW_TAG
    assert "Could not remove old image" in result.stdout


@pytest.mark.parametrize(
    "flag, verified",
    [
        ("PERIOD_CLASSIFY=1", True),
        ("NODRIFT_CLASSIFY=1", True),
        ("PERIOD_CLASSIFY=0\nNODRIFT_CLASSIFY=1", False),
        ("", False),
    ],
)
def test_bundle_is_verified_under_the_new_and_the_old_flag(deployment, flag, verified):
    with deployment["env_file"].open("a") as env_file:
        env_file.write(f"{flag}\n" if flag else "")
    verifier = deployment["home"] / "deploy_model.sh"
    verifier.write_text(f'echo "$*" >> "{deployment["stubs"]}/verified"\n')

    result = run_deployment(deployment)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (deployment["stubs"] / "verified").exists() == verified


def test_rejects_a_tag_that_is_not_a_full_sha(deployment):
    result = run_deployment(deployment, "latest")

    assert result.returncode == 2
    assert calls(deployment) == []


def test_same_healthy_commit_is_not_recreated(deployment):
    result = run_deployment(deployment, OLD_TAG)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "already running and healthy" in result.stdout
    assert not any("pull" in call for call in calls(deployment))
    assert compose_up_calls(deployment) == []


def test_pull_failure_leaves_the_api_alone(deployment):
    (deployment["stubs"] / "pull_fails").touch()

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert compose_up_calls(deployment) == []


def test_unhealthy_api_triggers_rollback(deployment):
    (deployment["stubs"] / "unhealthy").write_text(NEW_TAG)
    (deployment["stubs"] / "images").write_text(f"{'c' * 40}\n")

    assert_rolled_back(deployment, run_deployment(deployment))
    assert not any(call.startswith("docker image rm") for call in calls(deployment))


def test_wrong_running_image_triggers_rollback(deployment):
    (deployment["stubs"] / "wrong_image").write_text(NEW_TAG)

    assert_rolled_back(deployment, run_deployment(deployment))


def test_failed_rollback_keeps_the_state_file(deployment):
    (deployment["stubs"] / "compose_fails").touch()

    result = run_deployment(deployment)

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert "CRITICAL: rollback failed" in result.stdout
    assert state_file(deployment).read_text().strip() == OLD_TAG


def test_sigterm_during_deployment_triggers_rollback(deployment):
    # The docker stub sends SIGTERM to the script while starting the new image,
    # as GitHub Actions does when a job is cancelled.
    docker = deployment["bin"] / "docker"
    docker.write_text(
        docker.read_text().replace(
            "case",
            f'[[ "$*" == *"up -d"* && "$tag" == {NEW_TAG} ]] && kill -TERM "$PPID"\n'
            "case",
            1,
        )
    )

    result = run_deployment(deployment)

    assert result.returncode == 143
    assert_rolled_back(deployment, result)


def test_deployment_waits_for_the_lock(deployment):
    holder = subprocess.Popen(
        ["flock", str(deployment["home"] / ".deploy.lock"), "sleep", "5"]
    )
    try:
        time.sleep(0.2)
        result = run_deployment(deployment)
    finally:
        holder.terminate()
        holder.wait(timeout=10)

    assert result.returncode != 0
    assert "holds the lock" in result.stdout
    assert calls(deployment) == []


def test_unfinished_deployment_restores_the_last_good_image(deployment):
    # An earlier run stopped after switching .env to a broken image.
    deployment["env_file"].write_text(
        deployment["env_file"].read_text().replace(OLD_TAG, NEW_TAG)
    )
    state_file(deployment).write_text(f"{OLD_TAG}\n")
    (deployment["stubs"] / "unhealthy").write_text(NEW_TAG)

    result = run_deployment(deployment, OLD_TAG)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Unfinished deployment found" in result.stdout
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert not state_file(deployment).exists()


def test_unfinished_deployment_can_be_completed(deployment):
    deployment["env_file"].write_text(
        deployment["env_file"].read_text().replace(OLD_TAG, NEW_TAG)
    )
    state_file(deployment).write_text(f"{OLD_TAG}\n")

    result = run_deployment(deployment, NEW_TAG)

    assert result.returncode == 0, result.stdout + result.stderr
    assert env_values(deployment)["IMAGE_TAG"] == NEW_TAG
    assert not state_file(deployment).exists()


def test_deploys_when_the_commit_is_still_the_head_of_main(deployment):
    result = run_deployment(deployment, main_head=NEW_TAG)

    assert result.returncode == 0, result.stdout + result.stderr
    assert env_values(deployment)["IMAGE_TAG"] == NEW_TAG


def test_outdated_commit_is_not_deployed(deployment):
    result = run_deployment(deployment, main_head="c" * 40)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Skipping outdated deployment" in result.stdout
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert compose_up_calls(deployment) == []
    assert not state_file(deployment).exists()


def test_unreadable_head_of_main_leaves_the_api_alone(deployment):
    result = run_deployment(deployment, main_head="")

    assert result.returncode != 0
    assert env_values(deployment)["IMAGE_TAG"] == OLD_TAG
    assert compose_up_calls(deployment) == []
