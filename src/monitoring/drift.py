"""Input drift of live traffic against the training split, at two levels.

A leaderboard round is one slice of departure times of one flight day
(``FL_DATE``), ~18 rounds per day. So drift is measured:

* per **flight day**, once complete (a later day has started): against the
  train flights of the same month and weekday, since the calendar drives the
  schedule;
* per **round**: against the train flights of the same departure-time blocks
  (``DEP_TIME_BLK``), weighted like the round.

Every feature the model can train on gets a PSI, except ``FL_DATE`` (a date,
always new). Features that differ from training by construction are reported
but left out of the verdict: ``calendar_features`` (compared with the whole
train split; a day has a single month and weekday) and, per round,
``round.by_construction`` (a round is a slice of departure times).

Both use the Population Stability Index: numeric features over the training
decile bins, categorical ones over the training categories (rare ones pooled
into ``<other>``, never seen ones into ``<unseen>``). A feature drifts when its
PSI reaches ``psi_drift`` or more than ``max_unseen_share`` of its values are
unseen; windows below their ``min_flights`` get no verdict. Only the input
columns of the served model count for the verdict: the bundle under
``PERIOD_MODEL_ROOT`` when ``PERIOD_CLASSIFY=1``, otherwise ``MODEL_PATH``.
The previous ``NODRIFT_*`` names are read as in the API.
The other features are reported as context. The share of each predicted
class per day is reported without a verdict. Only live traffic keeps its
inputs. Live flights go through the model's contract parsing and feature
step, and the reference comes from ``src.monitoring.reference``.

Usage: python -m src.monitoring.drift
"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.api.inference import parse_instance
from src.data.contract import records_to_frame
from src.data.preprocessor import DEFAULT_CONFIG_PATH, build_features
from src.monitoring.performance import read, write_report
from src.monitoring.psi import EPSILON, psi, shares  # noqa: F401

OTHER, UNSEEN = "<other>", "<unseen>"


def observed(name, counts, reference):
    """Shares of {value: count}: training decile bins or raw categories."""
    if name not in reference["numeric"]:
        return shares(counts)
    bins = np.searchsorted(
        reference["numeric"][name]["edges"], np.array(list(counts), dtype=float)
    )
    binned = Counter()
    for bucket, n in zip(bins, counts.values()):
        binned[int(bucket)] += n
    return shares(binned)


def feature_psi(name, counts, expected, reference, min_share):
    """(PSI, unseen share) of one feature against the ``expected`` shares."""
    actual = observed(name, counts, reference)
    if name not in reference["categorical"]:
        return psi(expected, actual), 0.0
    seen = reference["categorical"][name]
    # Calendar shares are stored already pooled, with their own OTHER bucket.
    kept = {
        value: share
        for value, share in expected.items()
        if share >= min_share and value != OTHER
    }
    pooled = Counter()
    for value, share in actual.items():
        pooled[value if value in kept else OTHER if value in seen else UNSEEN] += share
    expected = {**kept, OTHER: 1.0 - sum(kept.values())}
    return psi(expected, pooled), pooled.get(UNSEEN, 0.0)


def whole_train(name, frame, reference):
    if name in reference["numeric"]:
        return {str(i): s for i, s in enumerate(reference["numeric"][name]["shares"])}
    return reference["categorical"][name]


def calendar(frame):
    """``<MONTH>-<DAY_OF_WEEK>`` of each flight, e.g. ``2-4`` for a February Thursday."""
    return frame["MONTH"].astype("string") + "-" + frame["DAY_OF_WEEK"].astype("string")


def mixture(group, keys, name, reference):
    """Training shares of the window's ``group`` keys, weighted like the window."""
    mixed = Counter()
    for key, weight in keys.dropna().astype(str).value_counts(normalize=True).items():
        groups = reference.get(group, {})
        for bucket, share in groups.get(key, {}).get(name, {}).items():
            mixed[bucket] += weight * share
    return shares(mixed)


def same_hours(name, frame, reference):
    return mixture("blocks", frame["DEP_TIME_BLK"], name, reference)


def same_calendar(name, frame, reference):
    """Falls back to the whole train split for a month and weekday it lacks."""
    return mixture("calendar", calendar(frame), name, reference) or whole_train(
        name, frame, reference
    )


def window(frame, reference, settings, level, scored=None):
    """PSI and unseen share per feature, with the verdict of one window over the
    ``scored`` features (all of them when None)."""
    names = settings["numeric_features"] + settings["categorical_features"]
    fixed = set(settings["calendar_features"])
    if level == "round":
        expected_of, limits = same_hours, settings["round"]
        excluded = fixed | set(limits["by_construction"])
    else:
        expected_of, limits, excluded = same_calendar, settings, fixed
    min_share, min_flights = limits["min_category_share"], limits["min_flights"]
    result = {"flights": len(frame), "psi": {}, "unseen_share": {}}
    for name in names:
        counts = Counter(frame[name].dropna().tolist())
        compare = whole_train if name in fixed else expected_of
        expected = compare(name, frame, reference)
        value, unseen = feature_psi(name, counts, expected, reference, min_share)
        result["psi"][name] = value
        if name in reference["categorical"]:
            result["unseen_share"][name] = unseen
    counted = set(names) - excluded
    if scored is not None:
        counted &= set(scored)
    psis = {n: v for n, v in result["psi"].items() if n in counted}
    unseen = {n: v for n, v in result["unseen_share"].items() if n in counted}
    drifted = {n for n, v in psis.items() if v >= settings["psi_drift"]}
    drifted |= {n for n, s in unseen.items() if s > settings["max_unseen_share"]}
    warned = {n for n, v in psis.items() if v >= settings["psi_warning"]} - drifted
    enough = len(frame) >= min_flights
    result["drifted"] = sorted(drifted) if enough else None
    result["warnings"] = sorted(warned) if enough else None
    return result


def live_flights(directory, skipped):
    """One row per parseable live flight: features, prediction, round, time."""
    frames = []
    for request_id, entry in read(directory, "predictions", skipped).items():
        instances, predicted = entry.get("instances"), entry.get("classifications")
        if not isinstance(instances, list) or len(instances) != len(predicted or []):
            skipped["rounds_without_inputs"] += 1
            continue
        parsed = [(parse_instance(i)[0], p) for i, p in zip(instances, predicted)]
        records = [(record, p) for record, p in parsed if record is not None]
        skipped["unusable_flights"] += len(parsed) - len(records)
        if records:
            frame = build_features(records_to_frame([r for r, _ in records]))
            frame["prediction"] = [p for _, p in records]
            frame["request_id"] = str(request_id)
            frame["received_at"] = str(entry.get("received_at", ""))
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def model_features(path):
    """Input columns of a trained pipeline, or None when they cannot be read."""
    try:
        columns = joblib.load(path).named_steps["columns"].transformers_
        return sorted(
            {c for name, _, cols in columns if name != "remainder" for c in cols}
        )
    except Exception:
        return None


def bundle_features(root):
    """Input columns of the active bundle, or None when they cannot be read."""
    try:
        pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
        manifest = root / pointer["directory"] / "manifest.json"
        return sorted(json.loads(manifest.read_text(encoding="utf-8"))["features"])
    except Exception:
        return None


def build_report(traffic_dir, reference, settings, scored=None, now=None):
    skipped = Counter()
    frame = live_flights(Path(traffic_dir) / "live", skipped)
    rounds, days, in_progress = [], {}, None
    if frame is not None:
        for request_id, group in frame.groupby("request_id"):
            row = {
                "request_id": request_id,
                "received_at": group["received_at"].iloc[0],
            }
            rounds.append(
                {**row, **window(group, reference, settings, "round", scored)}
            )
        flight_day = frame["FL_DATE"].astype(str).str[:10]
        latest = flight_day.max()
        # Rounds arrive in flight-day order, so only the latest day can be partial.
        in_progress = {
            "flight_day": latest,
            "flights": int((flight_day == latest).sum()),
        }
        for day, group in frame[flight_day < latest].groupby(flight_day):
            days[day] = window(group, reference, settings, "day", scored)
            days[day]["predicted_share"] = shares(Counter(group["prediction"]))
    now = now or datetime.now(timezone.utc)
    return {
        "mode": "live",
        "generated_at": now.isoformat(timespec="seconds"),
        "reference": reference["source"],
        # Features counted for the verdicts; None counts every feature.
        "model_features": scored,
        "rounds": sorted(rounds, key=lambda row: row["received_at"]),
        "days": days,
        "in_progress": in_progress,
        "skipped": {key: n for key, n in sorted(skipped.items()) if n},
    }


def _verdict(result):
    if result["drifted"] is None:
        return "too few flights"
    return ", ".join(result["drifted"]) or "no drift"


def render_markdown(report):
    lines = ["# Drift report (live)", ""]
    if report["in_progress"] is None:
        return "\n".join(lines + ["No live flights with inputs yet.", ""])
    progress = report["in_progress"]
    lines += [
        f"Flight day {progress['flight_day']} in progress "
        f"({progress['flights']} flights so far).",
        "",
    ]
    if report["days"]:
        day = max(report["days"])
        latest = report["days"][day]
        lines += [
            f"## Latest complete flight day: {day} ({latest['flights']} flights)",
            "",
            f"Drifted: {_verdict(latest)}.",
            "",
            "| Feature | PSI | Unseen | Model input |",
            "| :--- | ---: | ---: | :--- |",
        ]
        scored = report["model_features"]
        for name, value in latest["psi"].items():
            unseen = latest["unseen_share"].get(name)
            unseen = "" if unseen is None else f"{unseen:.3f}"
            used = "yes" if scored is None or name in scored else "no"
            lines.append(f"| {name} | {value:.3f} | {unseen} | {used} |")
    lines += ["", "## Rounds (against the same departure hours)", ""]
    for row in report["rounds"][-20:]:
        lines.append(
            f"- {row['received_at'][:16]} {row['request_id']} "
            f"({row['flights']} flights): {_verdict(row)}"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["drift"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    traffic = os.environ.get("TRAFFIC_DIR") or config["serving"]["traffic_dir"]
    parser.add_argument("--traffic-dir", type=Path, default=Path(traffic))
    parser.add_argument(
        "--reference", type=Path, default=Path(settings["reference_path"])
    )
    parser.add_argument("--output", type=Path, default=Path("reports/drift"))
    model = os.environ.get("MODEL_PATH") or config["serving"]["model_path"]
    parser.add_argument("--model", type=Path, default=Path(model))
    aliases = config.get("compatibility", {}).get("environment", {})

    def environment(name):
        value = os.environ.get(name)
        if value is None and name in aliases:
            value = os.environ.get(aliases[name])
        return value

    bundle = environment("PERIOD_MODEL_ROOT")
    if environment("PERIOD_CLASSIFY") != "1" or not bundle:
        bundle = None
    parser.add_argument("--bundle", type=Path, default=Path(bundle) if bundle else None)
    args = parser.parse_args(argv)

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if args.bundle is not None:
        scored = bundle_features(args.bundle)
    else:
        scored = model_features(args.model)
    report = build_report(args.traffic_dir, reference, settings, scored)
    folder = args.output / "live"
    folder.mkdir(parents=True, exist_ok=True)
    write_report(folder / "drift.json", json.dumps(report, indent=2) + "\n")
    write_report(folder / "drift.md", render_markdown(report))
    return report


if __name__ == "__main__":
    main()
