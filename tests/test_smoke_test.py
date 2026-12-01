"""The smoke test passes against the real API and fails on contract violations."""

import json

import pytest
from fastapi.testclient import TestClient

from scripts import smoke_test
from src.api.app import app


@pytest.fixture
def api():
    # Without a context manager, startup is skipped and conftest's model is used.
    client = TestClient(app)

    def send(method, url, body=None):
        path = url.removeprefix("http://vm2:8080")
        if method == "GET":
            response = client.get(path)
        else:
            content = body if isinstance(body, bytes) else json.dumps(body)
            response = client.post(
                path, content=content, headers={"content-type": "application/json"}
            )
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, None

    return send


def fake_api(classifications=None, health=None, malformed_status=400):
    """An API that answers with fixed responses."""
    health = health or {"status": "ok", "model": {"name": "m", "version": "3"}}

    def send(method, url, body=None):
        if url.endswith("/health"):
            return 200, health
        if isinstance(body, bytes) or not body["instances"]:
            return malformed_status, {"detail": "bad request"}
        classes = classifications or ["on_time"] * len(body["instances"])
        return 200, {"classifications": classes}

    return send


def test_passes_against_the_real_api(api):
    assert smoke_test.run_checks("http://vm2:8080", send=api) == []


def test_accepts_the_registered_classify_url(api):
    assert smoke_test.run_checks("http://vm2:8080/classify/", send=api) == []


def test_fails_on_a_different_model_version():
    failures = smoke_test.run_checks("http://x", fake_api(), expected_version="4")
    assert any("expected model version 4" in failure for failure in failures)


@pytest.mark.parametrize(
    "classes, message",
    [
        (["on_time"], "4 instances sent, 1 classes returned"),
        (["on_time", "on_time", "late", "on_time"], "invalid classes ['late']"),
        (["on_time", "on_time", "on_time", "severe_delay"], "identical flights"),
    ],
)
def test_fails_on_a_broken_classify_contract(classes, message):
    failures = smoke_test.run_checks("http://x", fake_api(classifications=classes))
    assert any(message in failure for failure in failures)


def test_fails_when_malformed_requests_are_accepted():
    failures = smoke_test.run_checks("http://x", fake_api(malformed_status=200))
    assert len(failures) == 2


def test_fails_when_unhealthy():
    failures = smoke_test.run_checks("http://x", fake_api(health={"status": "down"}))
    assert failures and failures[0].startswith("/health")


def test_main_reports_an_unreachable_api(capsys):
    assert smoke_test.main(["http://127.0.0.1:9"]) == 1
    assert "unreachable" in capsys.readouterr().err
