"""Tests for the Prometheus alert rules generator."""

import sys

import pytest
import yaml

from scripts import generate_alert_rules as generator


def test_generated_rules_match_committed_file():
    """The committed rules must match the central configuration."""
    generated = generator.render_rules()
    committed = generator.OUTPUT.read_text(encoding="utf-8")

    assert generated == committed

    rules = yaml.safe_load(generated)
    alerts = [rule["alert"] for group in rules["groups"] for rule in group["rules"]]

    assert len(alerts) == 9
    assert len(set(alerts)) == len(alerts)


def test_changing_config_updates_generated_threshold(tmp_path, monkeypatch):
    """Changing the configuration must update the generated rule."""
    config = yaml.safe_load(generator.CONFIG.read_text(encoding="utf-8"))

    config["monitoring"]["alerting"]["http_errors"]["max_5xx_rate"] = 0.07

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(generator, "CONFIG", config_path)

    rendered = generator.render_rules()

    assert ") > 0.07" in rendered
    assert "More than 7% of /classify requests" in rendered


def test_unknown_template_placeholder_is_rejected(tmp_path, monkeypatch):
    """Unexpected template parameters must cause a clear error."""
    template = generator.TEMPLATE.read_text(encoding="utf-8")
    template += "\n# @@UNKNOWN_PARAMETER@@\n"

    template_path = tmp_path / "alert_rules.yml.template"
    template_path.write_text(template, encoding="utf-8")

    monkeypatch.setattr(generator, "TEMPLATE", template_path)

    with pytest.raises(ValueError, match="Unknown placeholders"):
        generator.render_rules()


def test_check_detects_outdated_rules_without_modifying_them(
    tmp_path, monkeypatch, capsys
):
    """Check mode must reject stale output and leave it unchanged."""
    output = tmp_path / "alert_rules.yml"
    original = "groups: []\n"
    output.write_text(original, encoding="utf-8")

    monkeypatch.setattr(generator, "OUTPUT", output)
    monkeypatch.setattr(sys, "argv", ["generate_alert_rules.py", "--check"])

    result = generator.main()

    assert result == 1
    assert output.read_text(encoding="utf-8") == original
    assert "out of date" in capsys.readouterr().out
