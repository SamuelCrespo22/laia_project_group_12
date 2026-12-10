"""The shipped configs/config.yaml, checked before anything reads it in production.

The loaders validate their own sections; these tests also cover the serving and
monitoring sections, which only the API and the cron jobs read, and the
references between sections.
"""

import pytest
import yaml

from src.api.app import serving_settings
from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH, load_config
from src.data.temporal_split import load_split_config


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_loaders_accept_the_shipped_config():
    load_config(DEFAULT_CONFIG_PATH)
    load_split_config(DEFAULT_CONFIG_PATH)


def test_serving_settings_load(monkeypatch):
    for name in ("MODEL_PATH", "MODEL_NAME", "TRAFFIC_DIR", "REPORTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    assert serving_settings()["fallback_class"] in CLASSES


def test_served_model_is_the_registered_model(config):
    assert config["serving"]["model_name"] == config["mlflow"]["registered_model_name"]


def test_drift_features_are_the_allowlist_without_the_date(config):
    drift = config["monitoring"]["drift"]
    features = drift["numeric_features"] + drift["categorical_features"]
    allowlist = config["preprocessing"]["feature_allowlist"]
    assert len(features) == len(set(features))
    assert set(features) == set(allowlist) - {"FL_DATE"}
    assert set(drift["calendar_features"]) <= set(drift["categorical_features"])
    assert set(drift["round"]["by_construction"]) <= set(features)


def test_drift_limits_are_consistent(config):
    drift = config["monitoring"]["drift"]
    assert 0 < drift["psi_warning"] < drift["psi_drift"]
    assert 0 < drift["max_unseen_share"] < 1
    assert 0 < drift["min_category_share"] <= drift["round"]["min_category_share"] < 1
    assert 0 < drift["round"]["min_flights"] <= drift["min_flights"]
    assert drift["numeric_bins"] >= 2


def test_performance_limits_are_consistent(config):
    performance = config["monitoring"]["performance"]
    assert performance["min_subgroup_support"] > 0
    assert 0 < performance["degradation_margin"] < 1
    assert performance["window_days"] >= 1
    assert performance["label_shift"]["min_flights"] > 0
    assert performance["label_shift"]["psi_limit"] > 0
