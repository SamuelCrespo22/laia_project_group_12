"""Assemble opt-in feature datasets while preserving existing rows and splits."""

import json
from pathlib import Path

import pandas as pd

from src.features.composition import CATEGORIES, METRICS
from src.features.history import ENTITIES, SIGNALS, enrich_history
from src.features.operations import individual_features
from src.features.relations import relational_features


def build_feature_dataset(flights, histories, *, individual=True, relations=None):
    """Apply independent streams of (observations, history settings).

    Pass already split and labelled flights to preserve the original target and
    split membership. Histories may span splits and are joined as of each row's
    cutoff. Returns the enriched frame and a provenance manifest.
    """
    enriched = flights.copy()
    if individual:
        derived = individual_features(flights)
        for name in derived.columns.difference(flights.columns):
            enriched[name] = derived[name].array
    features = {
        name: {"family": "individual", "availability": "scheduled inputs"}
        for name in enriched.columns.difference(flights.columns)
    }
    blocks = [enriched]
    for observations, settings in histories:
        history = enrich_history(flights, observations, **settings)
        added = history.columns.difference(flights.columns)
        if any(name in features for name in added):
            raise ValueError("History configurations produce duplicate feature names")
        blocks.append(history[added])
        for name in added:
            entity, signal, window, calculator = name.split("__", 3)
            definition = SIGNALS[signal]
            inputs = definition.columns
            if signal in METRICS:
                inputs = CATEGORIES[METRICS[signal][0]][0]
            if "actual_duration" in inputs and "actual_duration" not in observations:
                inputs = tuple(col for col in inputs if col != "actual_duration") + (
                    "CRS_ELAPSED_TIME",
                    "ARR_DELAY",
                    "DEP_DELAY",
                )
            features[name] = {
                "family": "history",
                "entity": entity,
                "keys": ENTITIES["A" if entity.startswith("A_") else entity],
                "signal": signal,
                "inputs": list(dict.fromkeys(inputs)),
                "window_and_resolution": window,
                "calculator": calculator,
                "availability": settings["available_column"],
                "cutoff": settings["cutoff_column"],
                "clock": (
                    "origin wall time" if settings.get("local_schedule") else "UTC"
                ),
            }
    enriched = pd.concat(blocks, axis=1)
    if relations:
        previous = enriched.columns
        enriched = relational_features(enriched, relations)
        for name in enriched.columns.difference(previous):
            relation, suffix = name.split("__", 1)
            rules = relations[relation]
            features[name] = {
                "family": "relation",
                "operator": rules.operator,
                "inputs": [
                    f"{rules.left}__{rules.signal}__{suffix}",
                    f"{rules.right}__{rules.right_signal or rules.signal}__{suffix}",
                ],
            }
    return enriched, {"rows": len(enriched), "features": features}


def write_feature_dataset(frame, manifest, output):
    """Write the enriched Parquet and its JSON feature manifest to new paths."""
    output = Path(output)
    if output.suffix != ".parquet":
        raise ValueError("Feature dataset output must end in .parquet")
    metadata = output.with_suffix(".manifest.json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Choose a new feature dataset output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
