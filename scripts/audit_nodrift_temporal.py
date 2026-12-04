"""Measure a separate aircraft-history counterfactual against the validated T reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from scripts.evaluate_nodrift_months import (
    atomic_json,
    classifier,
    digest,
    month_end,
    read_bundle,
    verified_sources,
)
from scripts.validate_nodrift_replay import macro_f1
from src.data.preprocessor import (
    CLASSES,
    filter_valid_flights,
    label_delay_severity,
    load_config,
)
from src.features.replay import FrozenTransform, Replay
from src.features.temporal_audit import (
    FEATURE_SEMANTICS,
    INTERVAL_SIGNALS,
    PREDECESSOR_SIGNALS,
    visible_aircraft_history,
    visible_operation_interval,
)


def audit_day(day, limited, replay, transform, model, fields, prediction_root=None):
    reference_replay, variant_replay = (
        (replay, limited) if prediction_root is None else (limited, replay)
    )
    left, positions = reference_replay.day(day)
    right, right_positions = variant_replay.day(
        day,
        select=lambda _: positions,
        aircraft_builder=visible_aircraft_history,
        interval_builder=visible_operation_interval,
    )
    np.testing.assert_array_equal(positions, right_positions)
    original = left[fields].to_numpy(dtype=np.float32)
    variant = right[fields].to_numpy(dtype=np.float32)
    changed = (original != variant) & ~(np.isnan(original) & np.isnan(variant))
    changed_rows = changed.any(axis=1)
    if changed_rows.any():
        if prediction_root is None:
            frame = left.loc[changed_rows]
            reference = model.predict_proba(transform.matrix(frame))
            revised = frame.assign(
                **{field: variant[changed_rows, i] for i, field in enumerate(fields)}
            )
        else:
            with np.load(
                prediction_root / f"{day.date()}.npz", allow_pickle=False
            ) as scores:
                np.testing.assert_array_equal(scores["position"], positions)
                reference = scores["probabilities"][changed_rows]
            revised = right.loc[changed_rows]
        corrected = model.predict_proba(transform.matrix(revised))

    raw_labels = replay.read(
        day, day + pd.Timedelta(days=1), ["ARR_DELAY", "CANCELLED", "DIVERTED"]
    )
    np.testing.assert_array_equal(positions, np.arange(len(raw_labels)))
    eligible = filter_valid_flights(raw_labels)
    eligible_mask = raw_labels.index.isin(eligible.index)
    evaluated = eligible_mask & changed_rows
    original, variant = original[eligible_mask], variant[eligible_mask]
    counts = changed[eligible_mask].sum(axis=0)
    metrics = {
        "eligible": len(eligible),
        "feature_rows_changed": int(evaluated.sum()),
        "all_target_rows": len(positions),
        "all_target_feature_rows_changed": int(changed_rows.sum()),
        "feature_counts": dict(zip(fields, counts.tolist())),
        "became_nan": dict(
            zip(
                fields, ((~np.isnan(original)) & np.isnan(variant)).sum(axis=0).tolist()
            )
        ),
        "became_finite": dict(
            zip(fields, (np.isnan(original) & ~np.isnan(variant)).sum(axis=0).tolist())
        ),
        "probability_rows_changed": 0,
        "prediction_rows_changed": 0,
        "max_probability_delta": 0.0,
        "sum_probability_delta": 0.0,
    }
    delta = np.zeros((3, 3), dtype=np.int64)
    if evaluated.any():
        reference_scores, variant_scores = (
            reference[eligible_mask[changed_rows]],
            corrected[eligible_mask[changed_rows]],
        )
        difference = np.abs(variant_scores.astype(np.float64) - reference_scores)
        types_before, types_after = reference_scores.argmax(
            axis=1
        ), variant_scores.argmax(axis=1)
        metrics.update(
            probability_rows_changed=int((difference != 0).any(axis=1).sum()),
            prediction_rows_changed=int((types_before != types_after).sum()),
            max_probability_delta=float(difference.max()),
            sum_probability_delta=float(difference.sum()),
        )
        actual = pd.Categorical(
            label_delay_severity(
                eligible.loc[
                    eligible.index.isin(np.flatnonzero(evaluated)), "ARR_DELAY"
                ],
                replay.preprocessing,
            ),
            categories=CLASSES,
        ).codes
        delta = confusion_matrix(
            actual, types_after, labels=[0, 1, 2]
        ) - confusion_matrix(actual, types_before, labels=[0, 1, 2])
    metrics["confusion_delta"] = delta.tolist()
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--monthly-root", type=Path)
    parser.add_argument("--month")
    parser.add_argument("--start", help="First date of this audit shard, inclusive")
    parser.add_argument("--end", help="Last date of this audit shard, inclusive")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    bundle = args.bundle
    manifest, package_digest = read_bundle(bundle)
    read = lambda name: json.loads((bundle / name).read_bytes())  # noqa: E731
    plan, catalog = read("prepared.json"), read("feature_catalog.json")
    if args.month:
        if not args.monthly_root or manifest["refit"] != "tr_v_t":
            parser.error("Monthly impact requires the Tr+V+T bundle and --monthly-root")
        month = pd.Period(args.month, "M")
        raw, identities = verified_sources(args.raw, month)
        metrics = json.loads(
            (args.monthly_root / str(month) / "evaluation.json").read_bytes()
        )
        if (metrics["bundle_sha256"], metrics["partitions"]) != (
            package_digest,
            identities,
        ):
            raise ValueError("Monthly evaluation and audit snapshots differ")
        dates = pd.date_range(month.start_time, month.end_time.normalize())
        prediction_root = args.monthly_root / str(month)
    else:
        if manifest["refit"] != "tr_v" or digest(args.raw) != plan["train"]:
            raise ValueError(
                "T audit requires Tr+V and the exact BTS training snapshot"
            )
        test = read("test.json")
        metrics = test["metrics"]
        raw = args.raw
        dates = pd.date_range(*test["test_window"])
        prediction_root = None
    baseline = np.asarray(metrics["confusion_matrix"])
    full = Replay.from_package(raw, bundle, future_block_end=month_end)
    signals = PREDECESSOR_SIGNALS | INTERVAL_SIGNALS
    fields = [
        name
        for name in manifest["features"]
        if catalog["engineered"].get(name, {}).get("signal") in signals
    ]
    if not fields:
        raise ValueError("Package does not contain aircraft predecessor signals")
    for name in full.selection:
        if catalog["engineered"].get(name, {}).get("family") == "relation":
            if signals.intersection(
                catalog["engineered"].get(operand, {}).get("signal")
                for operand in catalog["engineered"][name]["inputs"]
            ):
                raise ValueError(
                    "Audit must include the relational downstream features"
                )
    source = bundle / "training_source"
    limited = Replay(
        raw,
        plan,
        load_config(source / "configs/config.yaml"),
        source / "data/interim/feature-selection-airports.dat",
        fields,
        catalog,
        future_block_end=month_end,
    )
    transform, model = FrozenTransform.from_package(bundle), classifier(bundle)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = dates[dates >= pd.Timestamp(args.start)] if args.start else dates
    selected = selected[selected <= pd.Timestamp(args.end)] if args.end else selected
    if not len(selected):
        parser.error("Audit shard lies outside the evaluation period")
    for day in selected:
        path = args.output / f"{day.date()}.json"
        if path.exists():
            metrics = json.loads(path.read_bytes())
            if (metrics["bundle_sha256"], metrics.get("semantics")) != (
                package_digest,
                FEATURE_SEMANTICS,
            ):
                raise ValueError(f"Existing audit uses a different model: {path}")
        else:
            metrics = audit_day(
                day, limited, full, transform, model, fields, prediction_root
            )
            metrics["bundle_sha256"] = package_digest
            metrics["semantics"] = FEATURE_SEMANTICS
            atomic_json(path, metrics)
        print(
            f"{day.date()} {metrics['feature_rows_changed']} feature rows changed "
            f"{metrics['prediction_rows_changed']} classes changed",
            flush=True,
        )

    paths = [args.output / f"{day.date()}.json" for day in dates]
    if not all(path.exists() for path in paths):
        return
    reports = [json.loads(path.read_bytes()) for path in paths]
    if any(
        (row["bundle_sha256"], row.get("semantics"))
        != (package_digest, FEATURE_SEMANTICS)
        for row in reports
    ):
        raise ValueError("Audit reports do not share the expected provenance")
    original = baseline
    if sum(row["eligible"] for row in reports) != original.sum():
        raise ValueError("Audit coverage differs from the original T evaluation")
    revised = original + np.sum([row["confusion_delta"] for row in reports], axis=0)
    report = {
        name: sum(row[name] for row in reports)
        for name in (
            "eligible",
            "feature_rows_changed",
            "probability_rows_changed",
            "prediction_rows_changed",
            "sum_probability_delta",
            "all_target_rows",
            "all_target_feature_rows_changed",
        )
    }
    for name in ("feature_counts", "became_nan", "became_finite"):
        report[name] = {
            field: sum(row[name][field] for row in reports) for field in fields
        }

    def class_f1(matrix):
        return dict(
            zip(
                CLASSES,
                (2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))).tolist(),
            )
        )

    report.update(
        max_probability_delta=max(row["max_probability_delta"] for row in reports),
        original_macro_f1=float(macro_f1(original)),
        variant_macro_f1=float(macro_f1(revised)),
        original_confusion_matrix=original.tolist(),
        variant_confusion_matrix=revised.tolist(),
        original_f1_by_class=class_f1(original),
        variant_f1_by_class=class_f1(revised),
        bundle_sha256=package_digest,
        semantics=FEATURE_SEMANTICS,
    )
    atomic_json(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
