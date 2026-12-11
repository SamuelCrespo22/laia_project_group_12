"""Pure helpers of the original experimental pipeline, on small synthetic inputs."""

import json

import numpy as np
import pandas as pd
import pytest

from src.models.experimental import rankings, study, temporal

ts = pd.Timestamp


def test_temporal_plan_keeps_validation_after_training_and_rejects_bad_fractions():
    days = pd.date_range("2022-01-01", periods=20)
    blocks = [
        ((ts("2022-01-01"), ts("2022-01-10")), (ts("2022-01-11"), ts("2022-01-12")))
    ]
    assert temporal.temporal_plan(days, blocks, 0.2) == [
        {
            "TrS": ["2022-01-01", "2022-01-08"],
            "V": ["2022-01-09", "2022-01-10"],
            "Te": ["2022-01-11", "2022-01-12"],
        }
    ]
    with pytest.raises(ValueError, match="between zero and one"):
        temporal.temporal_plan(days, blocks, 1)
    single = [((ts("2022-01-01"), ts("2022-01-01")), blocks[0][1])]
    with pytest.raises(ValueError, match="independent TrS and V"):
        temporal.temporal_plan(days, single, 0.5)


def test_training_window_supports_full_incremental_and_monthly_windows():
    span = ["2022-01-01", "2022-03-31"]
    assert temporal.training_window(span, None) == span
    assert temporal.training_window(span, "incremental", "2022-02-01") == [
        "2022-02-01",
        "2022-03-31",
    ]
    assert temporal.training_window(span, "incremental") == span
    assert temporal.training_window(span, "incremental", "2022-05-01") is None
    assert temporal.training_window(span, 1) == ["2022-03-01", "2022-03-31"]
    assert temporal.training_window(span, 12) is None


def test_quotas_keep_the_budget_while_balancing_classes():
    counts = np.array([80, 15, 5])
    original = temporal.quotas(counts, 0.1, 0.0)
    assert original.tolist() == [8, 1, 1]
    balanced = temporal.quotas(counts, 0.1, 1.0)
    assert balanced.sum() == 10 and balanced.tolist() == [4, 3, 3]
    # Rounding up to one row per class overshoots, and the largest class gives back.
    skewed = temporal.quotas(np.array([1, 1, 1, 97]), 0.05, 0.1)
    assert skewed.tolist() == [1, 1, 1, 2]


def test_worker_limits_and_serial_parallel_execution():
    config = {
        "worker_ram_gib": 0.01,
        "n_workers": 4,
        "max_xgboost_threads": 8,
        "device": "cpu",
        "parallel_axis": "candidates",
    }
    workers, threads = temporal.worker_limits(config, 100, 10, 3)
    assert 1 <= workers <= 3 and threads >= 1
    assert temporal.worker_limits({**config, "device": "cuda"}, 100, 10, 3)[0] == 1
    serial = {**config, "parallel_axis": "serial"}
    assert temporal.worker_limits(serial, 100, 10, 3)[0] == 1
    assert temporal.parallel([-1, 2], abs, 1, 1) == [1, 2]
    assert temporal.parallel([-1, 2, -3], abs, 2, 1) == [1, 2, 3]


def test_quality_prefers_macro_f1_then_fewer_features_then_fewer_rows():
    def result(f1, features, rows):
        return {"metrics": {"macro_f1": f1}, "features": features, "train_rows": rows}

    best = max(
        [result(0.5, ["a"], 10), result(0.6, ["a", "b"], 10), result(0.6, ["a"], 20)],
        key=temporal.quality,
    )
    assert best == result(0.6, ["a"], 20)


def test_selective_histories_collects_history_and_relation_inputs():
    relation = next(iter(temporal.RELATIONS))
    catalog = {
        "engineered": {
            "flight_hour": {"family": "individual"},
            "O__arr_delay__1h_15min__mean": {"family": "history"},
            f"{relation}__1h_15min": {
                "family": "relation",
                "inputs": ["O__arr__1h_15min__mean", "D__arr__6h_1h__mean"],
            },
            "C__arr__1h_15min__max": {"family": "history"},
        }
    }
    names = [
        "flight_hour",
        "unknown",
        "O__arr_delay__1h_15min__mean",
        f"{relation}__1h_15min",
    ]
    histories, relations = temporal.selective_histories(catalog, names)
    assert histories == {
        ("1h", "15min"): {("O", "arr_delay"), ("O", "arr")},
        ("6h", "1h"): {("D", "arr")},
    }
    assert relations == {relation: temporal.RELATIONS[relation]}
    with pytest.raises(ValueError, match="calculator: max"):
        temporal.selective_histories(catalog, ["C__arr__1h_15min__max"])


def test_partition_selects_the_prepared_days_of_a_window(tmp_path):
    plan = {"days": ["2022-01-01", "2022-01-02", "2022-01-05"]}
    assert temporal.partition(tmp_path, plan, ["2022-01-02", "2022-01-05"]) == [
        tmp_path / "datasets" / "2022-01-02.parquet",
        tmp_path / "datasets" / "2022-01-05.parquet",
    ]


def test_candidate_groups_split_histories_by_entity_and_window():
    catalog = {
        "original": ["DISTANCE"],
        "engineered": {
            "ind": {"family": "individual"},
            "o1": {
                "family": "history",
                "entity": "O",
                "window_and_resolution": "1h_15min",
            },
            "a6": {
                "family": "history",
                "entity": "A_dep",
                "window_and_resolution": "6h_1h",
            },
            "r1": {
                "family": "history",
                "entity": "R",
                "window_and_resolution": "1h_15min",
            },
        },
        "global_history": ["global_arr_delay_mean_last_6h"],
    }
    groups = temporal.candidate_groups(catalog)
    assert groups["original"] == ["DISTANCE"]
    assert "global_arr_delay_mean_last_6h" in groups["all"]
    assert groups["individual"][-1] == "ind"
    assert groups["airport/1h_15min"][-1] == "o1"
    assert groups["airport/6h_1h"][-1] == "a6"
    assert groups["airport"][-2:] == ["o1", "a6"]
    assert groups["route"][-1] == "r1"
    assert "aircraft" not in groups and "airline" not in groups


def test_preparation_resumes_with_the_compatible_previous_source(tmp_path, monkeypatch):
    compatible = tmp_path / "compatible.json"
    compatible.write_text(json.dumps({"previous_source": "old"}))
    monkeypatch.setattr(temporal, "COMPATIBLE_SOURCE", compatible)
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"source": "old", "seed": 1}))
    temporal.resume_preparation_compatible(inputs, {"source": "new", "seed": 1})
    assert json.loads(inputs.read_text()) == {"source": "old", "seed": 1}
    with pytest.raises(ValueError, match="Inputs changed"):
        temporal.resume_preparation_compatible(inputs, {"source": "new", "seed": 2})


def test_feature_windows_and_window_options():
    catalog = {
        "engineered": {
            "h6": {"family": "history", "window_and_resolution": "6h_1h"},
            "h1": {"family": "history", "window_and_resolution": "1h_15min"},
            "rel": {"family": "relation", "inputs": ["h6", "h1"]},
        },
        "global_history": [
            "global_arr_delay_mean_last_6h",
            "global_arr_delay_mean_previous_hour",
            "global_arr_delay_mean_unknown",
        ],
    }
    names = [
        "h6",
        "h1",
        "rel",
        "global_arr_delay_mean_last_6h",
        "global_arr_delay_mean_previous_hour",
        "DISTANCE",
    ]
    assert study.feature_windows(catalog, names) == {
        "h6": {"6h"},
        "h1": {"1h"},
        "rel": {"6h", "1h"},
        "global_arr_delay_mean_last_6h": {"6h"},
        "global_arr_delay_mean_previous_hour": {"previous_hour"},
        "DISTANCE": set(),
    }
    with pytest.raises(ValueError, match="Janela global desconhecida"):
        study.feature_windows(catalog, ["global_arr_delay_mean_unknown"])

    fold = study.FrozenFold.__new__(study.FrozenFold)
    fold.ranking = [f"plain{i}" for i in range(10)] + ["h1"] * 5 + ["h6"] * 3
    fold.windows = {
        **{f"plain{i}": set() for i in range(10)},
        "h1": {"1h"},
        "h6": {"6h"},
    }
    assert study.window_options([fold], ["1h", "6h"]) == {
        "1h": 15,
        "6h": 13,
        "1h+6h": 18,
    }


def _baseline(tmp_path, **changes):
    candidate = {
        "fraction": 0.05,
        "balance": 0.0,
        "group": "all",
        "ranking": None,
        "class_weight": "uniform",
        "half_life": None,
        **changes.pop("candidate", {}),
    }
    row = {
        "candidate": candidate,
        "features": [f"f{i}" for i in range(435)],
        "selection": {"sample_id": "s"},
        "fit_window": ["2022-01-01", "2022-01-10"],
        "score_window": ["2022-01-11", "2022-01-12"],
        "metrics": {"macro_f1": study.EXPECTED_BASELINE[1]},
        "train_rows": 1,
        **changes,
    }
    marker = tmp_path / "cache" / "exactness" / "fold-1" / "00-baseline" / "winner.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"winner": row}))
    return marker


def test_frozen_fold_refuses_a_baseline_that_is_not_the_original(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    folds = [{}, {"V": ["2022-01-11", "2022-01-12"]}]
    (prepared / "prepared.json").write_text(json.dumps({"folds": folds, "days": []}))
    source = tmp_path / "cache"

    marker = _baseline(tmp_path, candidate={"fraction": 0.1})
    with pytest.raises(ValueError, match="coreset original"):
        study.FrozenFold(1, source, prepared, marker=marker)
    marker = _baseline(tmp_path, candidate={"class_weight": "balanced"})
    with pytest.raises(ValueError, match="pesos diferentes"):
        study.FrozenFold(1, source, prepared, marker=marker)
    marker = _baseline(tmp_path, score_window=["2022-01-13", "2022-01-14"])
    with pytest.raises(ValueError, match="limites temporais"):
        study.FrozenFold(1, source, prepared, marker=marker)
    marker = _baseline(tmp_path)
    (prepared / "datasets").mkdir()
    (prepared / "datasets" / "catalog.json").write_text(json.dumps({"original": []}))
    with pytest.raises(FileNotFoundError, match="cache incompleta"):
        study.FrozenFold(1, source, prepared, marker=marker)


def test_existing_fold_reports_why_no_baseline_could_be_reused(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "prepared.json").write_text(json.dumps({"folds": [], "days": []}))
    with pytest.raises(FileNotFoundError, match="sem resultado de baseline"):
        study.existing_fold(1, tmp_path / "cache", prepared)
    # A baseline with another macro F1 is skipped; a broken one is reported.
    _baseline(tmp_path, metrics={"macro_f1": 0.1})
    with pytest.raises(FileNotFoundError, match="sem resultado de baseline"):
        study.existing_fold(1, tmp_path / "cache", prepared)
    _baseline(tmp_path, candidate={"group": "original"})
    with pytest.raises(FileNotFoundError, match="coreset original"):
        study.existing_fold(1, tmp_path / "cache", prepared)


def test_train_rankings_scores_separating_features_first():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 40)
    signal = y + rng.normal(0, 0.1, len(y))
    noise = rng.normal(0, 1, len(y))
    constant = np.zeros(len(y))
    category = rng.integers(0, 2, len(y)).astype(float)
    X = np.column_stack([noise, signal, constant, category]).astype(np.float32)
    X[0, 0] = np.nan
    names = ["noise", "signal", "constant", "category"]
    batches = [(X[:60], y[:60]), (X[60:], y[60:])]
    fisher = rankings.train_rankings(batches, names, ["category"], 3, None, 0)
    assert fisher["fisher"][0]["feature"] == "signal"
    assert fisher["unusable_features"] == ["constant"]
    assert "relieff" not in fisher
    relieff = {"references_per_class": 5, "candidates_per_class": 10, "neighbors": 3}
    result = rankings.train_rankings(
        batches, names, ["category"], 3, relieff, 0, fisher_ranking=fisher["fisher"]
    )
    assert result["fisher"] == fisher["fisher"]
    assert result["relieff"][0]["feature"] == "signal"
    assert result["relieff_sample"]["references_per_class"] == [5, 5, 5]
    with pytest.raises(ValueError, match="two training flights per class"):
        rankings.train_rankings([(X[:1], y[:1])], names, [], 3, relieff, 0)


def test_run_rankings_requires_the_original_completed_baseline(tmp_path):
    with pytest.raises(FileNotFoundError, match="Falta a baseline"):
        rankings.run_rankings(1, tmp_path, tmp_path / "cache", {})
    _baseline(tmp_path, candidate={"balance": 0.5})
    with pytest.raises(ValueError, match="baseline original de 5%"):
        rankings.run_rankings(1, tmp_path, tmp_path / "cache", {})
    _baseline(tmp_path)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "prepared.json").write_text(json.dumps({"days": ["2022-01-11"]}))
    config = {
        "worker_ram_gib": 0.01,
        "n_workers": 1,
        "max_xgboost_threads": 1,
        "device": "cpu",
        "parallel_axis": "serial",
        "seed": 42,
    }
    with pytest.raises(FileNotFoundError, match="cache incompleta"):
        rankings.run_rankings(1, prepared, tmp_path / "cache", config)
    assert (tmp_path / "cache" / "progressive5" / "fold-1" / "inputs.json").is_file()
