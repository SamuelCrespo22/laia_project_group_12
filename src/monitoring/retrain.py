"""Decide whether input drift should start a retraining on VM 1.

The drift report gives a verdict per complete flight day. A retraining is due
when the latest complete day drifted and none was started for that day or a
later one, so one drifted day starts at most one training. ``--force`` starts
one without drift, to demonstrate the path. The decision is printed as one
line of JSON with the ``training.yml`` inputs of ``monitoring.retrain``;
``--record DAY`` stores the day once the training was dispatched.

Usage: python -m src.monitoring.retrain [--force] | --record DAY
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.data.preprocessor import DEFAULT_CONFIG_PATH


def decide(report, last_day=None, force=False):
    """(retrain, reason, day) for the latest complete flight day of a report."""
    days = report.get("days") or {}
    day = max(days) if days else None
    if force:
        return True, "forced by hand", day
    if day is None:
        return False, "no complete flight day yet", None
    drifted = days[day].get("drifted")
    if drifted is None:
        return False, f"too few flights on {day} for a verdict", day
    if not drifted:
        return False, f"no drift on {day}", day
    if last_day is not None and day <= last_day:
        return False, f"a retraining was already started for {last_day}", day
    return True, f"drift on {day}: {', '.join(drifted)}", day


def last_day(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))["day"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def record(path, day):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps({"day": day, "started_at": now}) + "\n")


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["retrain"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report", type=Path, default=Path("reports/drift/live/drift.json")
    )
    parser.add_argument("--state", type=Path, default=Path(settings["state_path"]))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--record", metavar="DAY")
    args = parser.parse_args(argv)

    if args.record:
        record(args.state, args.record)
        return None
    report = json.loads(args.report.read_text(encoding="utf-8"))
    retrain, reason, day = decide(report, last_day(args.state), args.force)
    decision = {
        "retrain": retrain,
        "reason": reason,
        "day": day,
        "inputs": settings["inputs"],
    }
    print(json.dumps(decision))
    return decision


if __name__ == "__main__":
    main()
