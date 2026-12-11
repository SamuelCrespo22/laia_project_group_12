"""Generate Prometheus alert rules from configs/config.yaml.

Usage:
    python scripts/generate_alert_rules.py
    python scripts/generate_alert_rules.py --check

The template is version-controlled; alert_rules.yml is generated.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/config.yaml"
TEMPLATE = ROOT / "docker/monitoring/alert_rules.yml.template"
OUTPUT = ROOT / "docker/monitoring/alert_rules.yml"

PLACEHOLDER = re.compile(r"@@([A-Z0-9_]+)@@")


def minutes(value: str) -> int:
    """Convert an integer-minute Prometheus duration to minutes."""
    match = re.fullmatch(r"([1-9][0-9]*)m", str(value))
    if not match:
        raise ValueError(f"Expected a positive whole-minute duration, got {value!r}")
    return int(match.group(1))


def number(value: object, decimals: int | None = None) -> str:
    """Format numeric thresholds without changing their meaning."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric threshold: {value!r}")

    if decimals is not None:
        return f"{value:.{decimals}f}"

    return format(value, "g")


def parameters(config: dict) -> dict[str, str]:
    monitoring = config["monitoring"]
    alerting = monitoring["alerting"]

    latency = alerting["latency"]
    errors = alerting["http_errors"]
    fallback = alerting["fallback"]
    drift = alerting["drift"]
    performance = alerting["performance"]
    subgroups = alerting["subgroups"]
    reports = alerting["reports"]

    return {
        "API_DOWN_FOR": alerting["api_down_for"],
        "LATENCY_P95_SECONDS": number(latency["p95_seconds"]),
        "LATENCY_WINDOW": latency["window"],
        "LATENCY_WINDOW_MINUTES": str(minutes(latency["window"])),
        "LATENCY_MIN_REQUESTS": number(latency["min_requests"]),
        "LATENCY_FOR": latency["for"],
        "HTTP_ERRORS_MAX_RATE": number(errors["max_5xx_rate"], 2),
        "HTTP_ERRORS_MAX_PERCENT": number(errors["max_5xx_rate"] * 100),
        "HTTP_ERRORS_WINDOW": errors["window"],
        "HTTP_ERRORS_WINDOW_MINUTES": str(minutes(errors["window"])),
        "HTTP_ERRORS_MIN_REQUESTS": number(errors["min_requests"]),
        "HTTP_ERRORS_FOR": errors["for"],
        "FALLBACK_MAX_RATE": number(fallback["max_rate"], 2),
        "FALLBACK_MAX_PERCENT": number(fallback["max_rate"] * 100),
        "FALLBACK_WINDOW": fallback["window"],
        "FALLBACK_WINDOW_MINUTES": str(minutes(fallback["window"])),
        "FALLBACK_MIN_PREDICTIONS": number(fallback["min_predictions"]),
        "FALLBACK_FOR": fallback["for"],
        "DRIFT_MIN_FLIGHTS": number(monitoring["drift"]["min_flights"]),
        "DRIFT_FOR": drift["for"],
        "MACRO_F1_DROP": number(performance["macro_f1_drop"], 2),
        "MIN_LABELLED_FLIGHTS": number(performance["min_labelled_flights"]),
        "PERFORMANCE_FOR": performance["for"],
        "SUBGROUPS_FOR": subgroups["for"],
        "REPORT_MAX_AGE_SECONDS": str(int(reports["max_age"][:-1]) * 3600),
        "REPORTS_FOR": reports["for"],
        "REPORT_MAX_AGE": reports["max_age"],
    }


def render_rules() -> str:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    values = parameters(config)
    template = TEMPLATE.read_text(encoding="utf-8")

    placeholders = set(PLACEHOLDER.findall(template))
    unknown = placeholders - values.keys()
    unused = values.keys() - placeholders

    if unknown:
        raise ValueError(f"Unknown placeholders: {sorted(unknown)}")

    if unused:
        raise ValueError(f"Unused parameters: {sorted(unused)}")

    def replace(match: re.Match[str]) -> str:
        return str(values[match.group(1)])

    rendered = PLACEHOLDER.sub(replace, template)

    if PLACEHOLDER.search(rendered):
        raise ValueError("Unresolved placeholders in generated rules")

    rules = yaml.safe_load(rendered)

    if not isinstance(rules, dict) or "groups" not in rules:
        raise ValueError("Invalid generated Prometheus rule structure")

    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that generated rules match the committed file",
    )
    args = parser.parse_args()

    rendered = render_rules()

    if args.check:
        if not OUTPUT.is_file():
            print(f"Missing generated file: {OUTPUT}")
            return 1

        current = OUTPUT.read_text(encoding="utf-8")

        if current != rendered:
            print("Alert rules are out of date.")
            print("Run: python scripts/generate_alert_rules.py")
            return 1

        print("Alert rules match configs/config.yaml")
        return 0

    OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    rules = yaml.safe_load(rendered)
    count = sum(len(group["rules"]) for group in rules["groups"])
    print(f"Generated {count} alert rules from configs/config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
