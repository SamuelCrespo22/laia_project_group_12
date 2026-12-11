"""Delayed-label evaluation: joins /classify batches with /labels deliveries.

A round is one leaderboard request, with the same ``request_id`` in both logs.
The report gives Macro F1, one-vs-rest AUC and the confusion matrix per round,
per day of prediction and overall. Airlines and airports whose Macro F1 over the
last ``window_days`` is more than ``degradation_margin`` below the overall score
of that window are flagged. Subgroups need the inputs, which only live traffic
keeps; AUC needs the class probabilities the API logs.

Label shift: over the same window, the true class shares of all flights and of
each airline and airport with enough flights are compared (PSI) with the
training flights of the same group in the same months, from the drift
reference. It explains a change in Macro F1 (a group that became more or less
punctual) but is no alert on its own: the shares move with the weather, and
the limit comes from the calibration in ``src.monitoring.reference``.

Usage: python -m src.monitoring.performance --mode live
"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, roc_auc_score

from src.data.preprocessor import CLASSES, DEFAULT_CONFIG_PATH
from src.monitoring.psi import psi, shares
from src.monitoring.traffic import normalize_mode

GROUPS = ("OP_UNIQUE_CARRIER", "ORIGIN", "DEST")
PROBABILITIES = [f"p_{name}" for name in CLASSES]
COLUMNS = ["request_id", "predicted_at", "model_version", "label", "prediction"]
ALL = "all"  # the label-shift row of the whole window


def entries(directory, kind, skipped):
    """``(request_id, entry)`` for each readable line of every ``<kind>-*.jsonl``
    file, one line at a time."""
    for path in sorted(directory.glob(f"{kind}-*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            for chunk in lines:
                for line in chunk.splitlines():
                    try:
                        entry = json.loads(line)
                        yield str(entry["request_id"]), entry
                    except (ValueError, TypeError, KeyError):
                        skipped["unreadable_lines"] += 1


def read(directory, kind, skipped):
    """The last entry per request_id in every ``<kind>-*.jsonl`` file."""
    return dict(entries(directory, kind, skipped))


def write_report(path, text):
    """Replace ``path`` in one step, so /metrics never reads half a report."""
    path = Path(path)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _aligned(values, size):
    return values if isinstance(values, list) and len(values) == size else [None] * size


def _group(value):
    text = "" if value is None else str(value).strip().upper()
    return text or "<missing>"


def _month(value):
    """Month of an ISO flight date, or None."""
    text = "" if value is None else str(value)
    return int(text[5:7]) if text[4:5] == "-" and text[5:7].isdigit() else None


# Classes are coded in sorted order, the order scikit-learn gives the labels
# it finds, so the scores match those computed on the class names.
NAMES = np.array(sorted(CLASSES), dtype=object)
CODES = {name: code for code, name in enumerate(NAMES)}


def _codes(values):
    """Class code of each value, -1 for anything that is not a class."""
    return np.array(
        [CODES.get(value, -1) if isinstance(value, str) else -1 for value in values],
        dtype=np.int8,
    )


def _round(truth, prediction):
    """One labelled round as arrays, or None when the two logs do not align."""
    guess = prediction.get("classifications")
    if truth is None or not isinstance(guess, list) or len(truth) != len(guess):
        return None
    order = prediction.get("class_order")
    known = isinstance(order, list) and sorted(order) == sorted(CLASSES)
    size = len(truth)
    probabilities = np.full((size, len(CLASSES)), np.nan)
    values = _aligned(prediction.get("probabilities") if known else None, size)
    for index, row in enumerate(values):
        if isinstance(row, list) and len(row) == len(CLASSES):
            probabilities[index] = [row[order.index(name)] for name in CLASSES]
    groups, months, stored = None, None, np.zeros(size, dtype=bool)
    instances = _aligned(prediction.get("instances"), size)
    if any(isinstance(instance, dict) for instance in instances):
        groups = np.full((size, len(GROUPS)), None, dtype=object)
        months = np.full(size, np.nan)
        for index, instance in enumerate(instances):
            if isinstance(instance, dict):
                stored[index] = True
                groups[index] = [_group(instance.get(column)) for column in GROUPS]
                month = _month(instance.get("FL_DATE"))
                months[index] = np.nan if month is None else month
    return {
        "predicted_at": str(prediction.get("received_at", "")),
        "model_version": (prediction.get("model") or {}).get("version"),
        "label": truth,
        "prediction": _codes(guess),
        "probabilities": probabilities,
        "stored": stored,
        "groups": groups,
        "months": months,
    }


def rounds(directory, skipped):
    """Labelled rounds by request_id, in the order their labels first arrived,
    holding only their valid flights. Predictions that are still awaiting
    labels are counted without being kept."""
    labels = {}
    for request_id, delivery in entries(directory, "labels", skipped):
        truth = delivery.get("labels")
        labels[request_id] = _codes(truth) if isinstance(truth, list) else None
    joined, awaiting = {}, set()
    for request_id, prediction in entries(directory, "predictions", skipped):
        if request_id in labels:
            joined[request_id] = _round(labels[request_id], prediction)
        else:
            awaiting.add(request_id)
    skipped["awaiting_labels"] += len(awaiting)

    result = {}
    for request_id in labels:
        if request_id not in joined:
            skipped["labels_without_predictions"] += 1
            continue
        row = joined.pop(request_id)
        if row is None:
            skipped["misaligned_rounds"] += 1
            continue
        valid = (row["label"] >= 0) & (row["prediction"] >= 0)
        skipped["flights_with_unknown_classes"] += int((~valid).sum())
        if valid.any():
            result[request_id] = {
                key: value[valid] if isinstance(value, np.ndarray) else value
                for key, value in row.items()
            }
    return result


def _frame(selected):
    """The flights of some rounds that kept their inputs, as named columns."""
    parts = []
    for request_id, row in selected:
        stored = row["stored"]
        if not stored.any():
            continue
        part = pd.DataFrame(
            {
                "request_id": request_id,
                "predicted_at": row["predicted_at"],
                "model_version": row["model_version"],
                "label": NAMES[row["label"][stored]],
                "prediction": NAMES[row["prediction"][stored]],
                **dict(zip(PROBABILITIES, row["probabilities"][stored].T)),
                **dict(zip(GROUPS, row["groups"][stored].T)),
                "month": row["months"][stored],
            }
        )
        parts.append(part)
    columns = COLUMNS + PROBABILITIES + list(GROUPS) + ["month"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def _score(label, prediction, probabilities):
    """Macro F1 over the classes present, as ``f1_score(average="macro")``, so a
    small round is not penalised for a class it does not contain. AUC is the
    mean one-vs-rest AUC of the classes with both positives and negatives.

    Flights are first counted per pair of classes and per probability value,
    and scikit-learn scores those counts as sample weights: the result is the
    same, without the copies of every flight it would otherwise make."""
    size = len(CLASSES)
    pairs = np.bincount(
        label.astype(np.intp) * size + prediction, minlength=size * size
    )
    present = np.flatnonzero(pairs)
    order = [CODES[name] for name in CLASSES]
    scored = ~np.isnan(probabilities).any(axis=1)
    truth = label[scored]
    aucs = []
    for column, name in enumerate(CLASSES):
        positive = truth == CODES[name]
        if positive.all() or not positive.any():
            continue
        values, inverse = np.unique(probabilities[scored, column], return_inverse=True)
        counts = np.bincount(inverse * 2 + positive, minlength=2 * len(values))
        kept = np.flatnonzero(counts)
        aucs.append(
            roc_auc_score(kept % 2 == 1, values[kept // 2], sample_weight=counts[kept])
        )
    return {
        "support": len(label),
        "macro_f1": float(
            f1_score(
                present // size,
                present % size,
                sample_weight=pairs[present],
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(np.trace(pairs.reshape(size, size)) / len(label)),
        "auc_ovr_macro": float(np.mean(aucs)) if aucs else None,
        "auc_support": int(scored.sum()),
        "confusion_matrix": pairs.reshape(size, size)[np.ix_(order, order)].tolist(),
    }


def score(frame):
    """``_score`` of a frame with class names and probability columns."""
    return _score(
        _codes(frame["label"]),
        _codes(frame["prediction"]),
        frame[PROBABILITIES].to_numpy(dtype=float),
    )


def subgroups(frame, min_support, margin):
    """Macro F1 of each airline and airport with enough flights."""
    frame = frame.dropna(subset=list(GROUPS))
    overall = score(frame)["macro_f1"] if len(frame) else None
    groups = []
    for column in GROUPS:
        for value, group in frame.groupby(column):
            if len(group) >= min_support:
                f1 = score(group)["macro_f1"]
                groups.append(
                    {
                        "column": column,
                        "value": value,
                        "support": len(group),
                        "macro_f1": f1,
                        "degraded": f1 < overall - margin,
                    }
                )
    return {"support": len(frame), "macro_f1": overall, "groups": groups}


def expected_labels(reference, column, value, months):
    """Training class shares of one group, weighted by month like the window."""
    by_month = reference.get(column, {}).get(str(value), {})
    mixed = Counter()
    for month, weight in months.value_counts(normalize=True).items():
        for name, share in zip(CLASSES, by_month.get(str(int(month)), [])):
            mixed[name] += weight * share
    return shares(mixed)


def label_shift(frame, reference, settings):
    """Label PSI of the whole window and of each airline and airport with
    enough flights, against training in the same months; None without a
    reference."""
    if not reference:
        return None
    frame = frame.dropna(subset=["month", *GROUPS]).assign(**{ALL: ALL})
    groups = []
    for column in (ALL, *GROUPS):
        for value, group in frame.groupby(column):
            expected = expected_labels(reference, column, value, group["month"])
            if len(group) < settings["min_flights"] or not expected:
                continue
            actual = shares(Counter(group["label"]))
            value_psi = psi(expected, actual)
            groups.append(
                {
                    "column": column,
                    "value": value,
                    "support": len(group),
                    "psi": value_psi,
                    "shares": {name: actual.get(name, 0.0) for name in CLASSES},
                    "training": {name: expected.get(name, 0.0) for name in CLASSES},
                    "shifted": value_psi >= settings["psi_limit"],
                }
            )
    return {"settings": settings, "groups": groups}


def build_report(
    traffic_dir,
    mode,
    min_support,
    margin,
    window_days,
    now=None,
    label_reference=None,
    label_settings=None,
):
    mode = normalize_mode(mode)
    now = now or datetime.now(timezone.utc)
    skipped = Counter()
    directory = Path(traffic_dir) / mode
    labelled = rounds(directory, skipped)
    since = (now - timedelta(days=window_days)).isoformat()
    recent = _frame(
        (request_id, row)
        for request_id, row in labelled.items()
        if row["predicted_at"] >= since
    )
    per_round = [
        {
            "request_id": request_id,
            "predicted_at": row["predicted_at"],
            "model_version": row["model_version"],
            **_score(row["label"], row["prediction"], row["probabilities"]),
        }
        for request_id, row in sorted(labelled.items())
    ]

    def joined(selected):
        rows = list(selected)
        return _score(
            np.concatenate([row["label"] for row in rows]),
            np.concatenate([row["prediction"] for row in rows]),
            np.concatenate([row["probabilities"] for row in rows]),
        )

    days = sorted({row["predicted_at"][:10] for row in labelled.values()})
    return {
        "mode": mode,
        "generated_at": now.isoformat(timespec="seconds"),
        "settings": {
            "min_subgroup_support": min_support,
            "degradation_margin": margin,
            "window_days": window_days,
        },
        "overall": joined(labelled.values()) if labelled else None,
        "rounds": sorted(per_round, key=lambda row: row["predicted_at"]),
        "days": {
            day: joined(
                row for row in labelled.values() if row["predicted_at"][:10] == day
            )
            for day in days
        },
        "subgroups": subgroups(recent, min_support, margin),
        "label_shift": label_shift(recent, label_reference, label_settings),
        "skipped": {key: count for key, count in sorted(skipped.items()) if count},
    }


def _number(value):
    return "n/a" if value is None else f"{value:.4f}"


def render_markdown(report):
    overall, settings, groups = (
        report["overall"],
        report["settings"],
        report["subgroups"],
    )
    lines = [
        f"# Delayed-label evaluation ({report['mode']}), {report['generated_at']}",
        "",
    ]
    if overall is None:
        return "\n".join(lines + ["No labelled rounds yet."]) + "\n"
    lines += [
        f"{overall['support']} flights in {len(report['rounds'])} rounds: Macro F1 {_number(overall['macro_f1'])}, "
        f"AUC {_number(overall['auc_ovr_macro'])} ({overall['auc_support']} flights with probabilities).",
        "",
        "| Actual \\ predicted | " + " | ".join(CLASSES) + " |",
        "| :--- |" + " ---: |" * len(CLASSES),
        *(
            f"| {name} | " + " | ".join(map(str, row)) + " |"
            for name, row in zip(CLASSES, overall["confusion_matrix"])
        ),
        "",
        "| Day | Flights | Macro F1 | AUC |",
        "| :--- | ---: | ---: | ---: |",
        *(
            f"| {day} | {row['support']} | {_number(row['macro_f1'])} | {_number(row['auc_ovr_macro'])} |"
            for day, row in report["days"].items()
        ),
        "",
    ]
    flagged = [group for group in groups["groups"] if group["degraded"]]
    if not groups["support"]:
        lines.append(
            "Subgroups: no flights with stored inputs (only live traffic keeps them)."
        )
    else:
        lines.append(
            f"Subgroups, last {settings['window_days']} days ({groups['support']} flights, Macro F1 "
            f"{_number(groups['macro_f1'])}): {len(flagged)} airlines or airports more than "
            f"{settings['degradation_margin']:.2f} below."
        )
        lines += [
            f"- {g['column']} {g['value']}: Macro F1 {_number(g['macro_f1'])}, {g['support']} flights"
            for g in flagged
        ]
    shift = report["label_shift"]
    if shift and shift["groups"]:
        whole = [g for g in shift["groups"] if g["column"] == ALL]
        shifted = [g for g in shift["groups"] if g["shifted"] and g["column"] != ALL]
        lines += [
            "",
            "Label shift against training, same months"
            + (f" (whole window PSI {whole[0]['psi']:.3f})" if whole else "")
            + f": {len(shifted)} airlines or airports at PSI "
            f"{shift['settings']['psi_limit']:.2f} or more.",
        ]
        lines += [
            f"- {g['column']} {g['value']}: PSI {g['psi']:.3f}, on time "
            f"{g['shares']['on_time']:.3f} (training {g['training']['on_time']:.3f}), "
            f"{g['support']} flights"
            for g in sorted(shifted, key=lambda g: -g["psi"])
        ]
    if report["skipped"]:
        lines += [
            "",
            "Skipped: "
            + ", ".join(f"{key} {count}" for key, count in report["skipped"].items()),
        ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    config = yaml.safe_load(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    settings = config["monitoring"]["performance"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode", default="live", choices=["live", "sandbox", "unknown"]
    )
    default_traffic = os.environ.get("TRAFFIC_DIR") or config["serving"]["traffic_dir"]
    parser.add_argument("--traffic-dir", type=Path, default=Path(default_traffic))
    parser.add_argument("--output", type=Path, default=Path("reports/performance"))

    parser.add_argument(
        "--reference",
        type=Path,
        default=Path(config["monitoring"]["drift"]["reference_path"]),
    )
    args = parser.parse_args(argv)

    labels = None
    if args.reference.is_file():
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        labels = reference.get("labels")
    report = build_report(
        args.traffic_dir,
        args.mode,
        settings["min_subgroup_support"],
        settings["degradation_margin"],
        settings["window_days"],
        label_reference=labels,
        label_settings=settings["label_shift"],
    )
    folder = args.output / report["mode"]
    folder.mkdir(parents=True, exist_ok=True)
    write_report(folder / "performance.json", json.dumps(report, indent=2) + "\n")
    markdown = render_markdown(report)
    write_report(folder / "performance.md", markdown)
    print(markdown.splitlines()[2] if report["overall"] else "No labelled rounds yet.")
    return report


if __name__ == "__main__":
    main()
