import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = PROJECT_ROOT / "docker"


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_compose():
    return load_yaml(DOCKER_DIR / "docker-compose.yml")


def test_serving_dockerfile_installs_the_lock_and_runs_unprivileged():
    content = (DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    for token in (
        "--require-hashes",
        "requirements-serving.lock",
        "USER appuser",
        "HEALTHCHECK",
        "src.api.app:app",
    ):
        assert token in content


def test_training_dockerfile_installs_the_lock_and_runs_unprivileged():
    content = (DOCKER_DIR / "Dockerfile.train").read_text(encoding="utf-8")
    for token in (
        "--require-hashes",
        "requirements-training.lock",
        "USER trainer",
        "src.models.train",
    ):
        assert token in content


def test_requirements_are_separated():
    serving = (DOCKER_DIR / "requirements-serving.txt").read_text().lower()
    training = (DOCKER_DIR / "requirements-training.txt").read_text().lower()
    assert "fastapi" in serving and "uvicorn" in serving
    assert "jupyterlab" not in serving and "pytest" not in serving
    assert "mlflow" in training and "scikit-learn" in training


def test_compose_services():
    services = load_compose()["services"]
    assert {"api", "mlflow", "training"} <= set(services)
    assert "training" in services["training"]["profiles"]


def test_mlflow_storage_is_persistent():
    compose = load_compose()
    mlflow = compose["services"]["mlflow"]
    assert "mlflow-data:/mlflow" in mlflow["volumes"]
    assert "mlflow-data" in compose["volumes"]
    command = " ".join(mlflow["command"])
    assert "--serve-artifacts" in command
    assert "--artifacts-destination" in command
    assert "sqlite:////mlflow/mlflow.db" in command


def test_training_uses_mlflow_network_and_reads_data_read_only():
    training = load_compose()["services"]["training"]
    assert training["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert training["depends_on"]["mlflow"]["condition"] == "service_started"
    assert "../data:/app/data:ro" in training["volumes"]


def test_third_party_images_are_versioned():
    for service in load_compose()["services"].values():
        assert not service.get("image", "").endswith(":latest")


MONITORING_DIR = DOCKER_DIR / "monitoring"


def monitored_composes():
    return [load_compose(), load_yaml(DOCKER_DIR / "compose.vm2.yml")]


def test_monitoring_services_are_pinned_and_persistent():
    for compose in monitored_composes():
        services = compose["services"]
        prometheus, grafana = services["prometheus"], services["grafana"]

        assert prometheus["image"] == "prom/prometheus:v3.1.0"
        assert grafana["image"] == "grafana/grafana:11.4.0"
        assert "prometheus-data:/prometheus" in prometheus["volumes"]
        assert "grafana-data:/var/lib/grafana" in grafana["volumes"]
        assert {"prometheus-data", "grafana-data"} <= set(compose["volumes"])
        assert "--storage.tsdb.path=/prometheus" in prometheus["command"]


def test_monitoring_mounts_exist():
    for compose in monitored_composes():
        for name in ("prometheus", "grafana"):
            for volume in compose["services"][name]["volumes"]:
                source = volume.split(":")[0]
                if source.startswith("./"):
                    assert (DOCKER_DIR / source).exists(), source


def test_vm2_grafana_requires_a_password():
    grafana = load_yaml(DOCKER_DIR / "compose.vm2.yml")["services"]["grafana"]
    password = grafana["environment"]["GF_SECURITY_ADMIN_PASSWORD"]
    assert password.startswith("${GRAFANA_ADMIN_PASSWORD:?")


def test_vm2_publishes_the_api_where_the_deploy_script_checks_it():
    # Port 8000 is blocked on the DEI VMs; the leaderboard uses 8080.
    api = load_yaml(DOCKER_DIR / "compose.vm2.yml")["services"]["api"]
    assert api["ports"] == ["8080:8000"]
    script = (PROJECT_ROOT / "scripts" / "deploy_model.sh").read_text(encoding="utf-8")
    assert "HEALTH_URL=${HEALTH_URL:-http://localhost:8080/health}" in script


def test_prometheus_scrapes_the_api_metrics():
    config = load_yaml(MONITORING_DIR / "prometheus.yml")
    api = next(
        job for job in config["scrape_configs"] if job["job_name"] == "flight-delay-api"
    )
    assert api["metrics_path"] == "/metrics"
    assert api["static_configs"][0]["targets"] == ["api:8000"]


def test_grafana_dashboard_uses_the_provisioned_data_source():
    datasource = load_yaml(
        MONITORING_DIR / "grafana/provisioning/datasources/prometheus.yml"
    )["datasources"][0]
    dashboard = json.loads(
        (MONITORING_DIR / "grafana/dashboards/flight-delay-api.json").read_text()
    )
    panels = [panel for panel in dashboard["panels"] if panel["type"] != "row"]
    uids = {panel["datasource"]["uid"] for panel in panels}
    assert uids == {datasource["uid"]}
    assert len({panel["id"] for panel in dashboard["panels"]}) == len(
        dashboard["panels"]
    )


def test_dashboard_and_alerts_query_only_metrics_the_api_exposes():
    from fastapi.testclient import TestClient

    from src.api.app import app

    # The HTTP metrics are registered when the middleware handles a request.
    TestClient(app).get("/health")

    suffixes = ("", "_total", "_bucket", "_count", "_sum", "_info")
    exposed = {
        family.name + suffix for family in REGISTRY.collect() for suffix in suffixes
    }
    for path in (
        MONITORING_DIR / "grafana/dashboards/flight-delay-api.json",
        MONITORING_DIR / "alert_rules.yml",
    ):
        queried = set(
            re.findall(r"\b((?:flight_delay|http)_[a-z0-9_]+)", path.read_text())
        )
        assert queried <= exposed, (path.name, queried - exposed)


@pytest.mark.skipif(
    not Path("/proc/self/stat").exists(), reason="process metrics need Linux /proc"
)
def test_dashboard_process_metrics_come_from_the_api_registry():
    from src.api.app import app  # noqa: F401

    exposed = {family.name for family in REGISTRY.collect()}
    dashboard = (
        MONITORING_DIR / "grafana/dashboards/flight-delay-api.json"
    ).read_text()
    queried = set(re.findall(r"\b(process_[a-z_]+?)(?:_total)?\b", dashboard))
    assert queried == {
        "process_cpu_seconds",
        "process_resident_memory_bytes",
        "process_start_time_seconds",
    }
    assert queried <= exposed


def test_prometheus_loads_the_alert_rules_and_sends_to_alertmanager():
    config = load_yaml(MONITORING_DIR / "prometheus.yml")
    assert config["rule_files"] == ["alert_rules.yml"]
    assert (MONITORING_DIR / "alert_rules.yml").exists()
    targets = config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    assert targets == ["alertmanager:9093"]
    for compose in monitored_composes():
        volumes = compose["services"]["prometheus"]["volumes"]
        assert "./monitoring/alert_rules.yml:/etc/prometheus/alert_rules.yml:ro" in (
            volumes
        )


def test_vm2_alertmanager_reads_the_discord_webhook_from_an_ignored_secret():
    services = load_yaml(DOCKER_DIR / "compose.vm2.yml")["services"]
    alertmanager = services["alertmanager"]
    assert alertmanager["image"] == "prom/alertmanager:v0.28.1"
    assert "./monitoring/secrets:/etc/alertmanager/secrets:ro" in (
        alertmanager["volumes"]
    )
    # Prometheus keeps evaluating rules if Alertmanager cannot start.
    assert "alertmanager" not in services["prometheus"].get("depends_on", [])

    config = load_yaml(MONITORING_DIR / "alertmanager.yml")
    receivers = {receiver["name"]: receiver for receiver in config["receivers"]}
    (discord,) = receivers[config["route"]["receiver"]]["discord_configs"]
    assert "webhook_url" not in discord
    assert discord["webhook_url_file"].startswith("/etc/alertmanager/secrets/")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/docker/monitoring/secrets/" in gitignore.splitlines()


def test_info_alerts_stay_on_the_dashboard():
    config = load_yaml(MONITORING_DIR / "alertmanager.yml")
    receivers = {receiver["name"]: receiver for receiver in config["receivers"]}
    (info,) = config["route"]["routes"]
    assert info["matchers"] == ['severity="info"']
    assert set(receivers[info["receiver"]]) == {"name"}

    rules = load_yaml(MONITORING_DIR / "alert_rules.yml")
    severities = {
        rule["labels"]["severity"]
        for group in rules["groups"]
        for rule in group["rules"]
    }
    assert severities == {"critical", "warning", "info"}


def test_prometheus_keeps_history_for_the_whole_evaluation():
    for compose in monitored_composes():
        command = compose["services"]["prometheus"]["command"]
        assert "--storage.tsdb.retention.time=90d" in command
        assert "--storage.tsdb.retention.size=2GB" in command
