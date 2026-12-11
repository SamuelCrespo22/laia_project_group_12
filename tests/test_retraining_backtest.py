import json

import pandas as pd
import pytest

from src.models.experimental.retraining_backtest import (
    POLICIES,
    Backtest,
    choose_plan,
    decide,
    main,
    quotas,
    spread_days,
    week_bounds,
)

LIMITS = {"label_psi": 0.25, "degradation_margin": 0.10}
QUIET = {"global_drifted": [], "seasonal_drifted": [], "label_psi": 0.01}


def test_weeks_cover_validation_and_stop_before_test():
    weeks = week_bounds("2023-07-01", "2023-10-01")
    assert len(weeks) == 13
    assert weeks[0][0] == pd.Timestamp("2023-07-01")
    assert weeks[-1][1] == pd.Timestamp("2023-10-01")
    assert all(b == c for (_, b), (c, _) in zip(weeks, weeks[1:]))
    assert (weeks[-1][1] - weeks[-1][0]).days == 8


def test_spread_days_keeps_count_per_block_across_the_block():
    days = pd.date_range("2022-08-08", "2023-07-01", inclusive="left")
    bounds = list(
        map(pd.Timestamp, ["2022-08-08", "2022-11-25", "2023-02-15", "2023-07-01"])
    )
    kept = spread_days(days, bounds, 4)
    assert len(kept) == 12
    assert kept[0] == pd.Timestamp("2022-08-08")
    assert kept[3] == pd.Timestamp("2022-11-24")
    assert len(spread_days(days, bounds, None)) == len(days)


def test_quotas_sum_to_total():
    assert quotas(10000, 7) == [1429, 1429, 1429, 1429, 1428, 1428, 1428]
    assert sum(quotas(10000, 8)) == 10000


def test_policy_rules():
    assert not decide("static", 0, {**QUIET, "global_drifted": ["X"]}, 0.1, 0.9, LIMITS)
    assert decide("weekly", 0, QUIET, 0.6, 0.6, LIMITS)
    assert [decide("every_4_weeks", w, QUIET, 0.6, 0.6, LIMITS) for w in range(8)] == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    assert decide(
        "psi_global", 0, {**QUIET, "global_drifted": ["ORIGIN"]}, 0.6, 0.6, LIMITS
    )
    assert not decide(
        "psi_seasonal", 0, {**QUIET, "global_drifted": ["ORIGIN"]}, 0.6, 0.6, LIMITS
    )
    assert decide(
        "psi_seasonal", 0, {**QUIET, "seasonal_drifted": ["DEST"]}, 0.6, 0.6, LIMITS
    )
    assert decide("label_shift", 0, {**QUIET, "label_psi": 0.3}, 0.6, 0.6, LIMITS)
    assert not decide("label_shift", 0, {**QUIET, "label_psi": None}, 0.6, 0.6, LIMITS)
    assert decide("performance", 0, QUIET, 0.49, 0.6, LIMITS)
    assert not decide("performance", 0, QUIET, 0.51, 0.6, LIMITS)
    assert len(POLICIES) == 7
    with pytest.raises(ValueError):
        decide("other", 0, QUIET, 0.6, 0.6, LIMITS)


BENCH = {
    "seconds": 60,
    "training_day": 3.0,
    "enrich_day": 1.0,
    "week_flight": 0.001,
    "eligible_per_day": 17000,
    "fit_intercept": 5.0,
    "fit_per_row": 0.001,
}
SETTINGS = {
    "budget_minutes": 60,
    "fraction": 0.005,
    "flights_per_week": 10000,
    "days_per_block": "auto",
    "adjust_flights": True,
}


def test_plan_takes_the_most_training_days_within_budget():
    plan = choose_plan(BENCH, SETTINGS, 13, [109, 82, 136])
    assert plan["flights_per_week"] == 10000
    assert plan["estimated_seconds"] <= 60 * 60 * 0.8
    assert 3 <= plan["days_per_block"] <= 136
    assert "over_budget" not in plan


def test_plan_lowers_flights_only_when_days_cannot_fit():
    slow = {**BENCH, "training_day": 1000.0}
    plan = choose_plan(slow, SETTINGS, 13, [109, 82, 136])
    assert plan["days_per_block"] == 3
    assert plan["flights_per_week"] == 2000
    assert plan["over_budget"]


def test_fixed_days_are_kept():
    plan = choose_plan(BENCH, {**SETTINGS, "days_per_block": 5}, 13, [109, 82, 136])
    assert plan["days_per_block"] == 5


# The stages around the expensive ones, with fake models, scores and signals:
# no replay, no fit and no data are needed.
SIGNALS = {
    "global_psi_max": 0.1,
    "global_drifted": [],
    "seasonal_psi_max": 0.16,
    "seasonal_drifted": [],
    "label_psi": 0.01,
}


def fake_stages(monkeypatch):
    from src.data.preprocessor import CLASSES

    def model(self, index):
        key = "initial" if index == 0 else f"cutoff-{index}"
        if index:
            (self.root / "models" / key).mkdir(parents=True, exist_ok=True)
        return key, self.root / "models" / key / "bundle"

    def score(self, key, bundle, index):
        f1 = 0.6 - 0.01 * index + (0.02 if key != "initial" else 0.0)
        result = {
            "macro_f1": f1,
            "per_class": {c: {"f1": f1} for c in CLASSES},
            "support": 100,
            "seconds": 0.5,
        }
        path = self.root / "scores" / key / f"week-{index:02d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setattr(Backtest, "model", model)
    monkeypatch.setattr(Backtest, "score", score)
    monkeypatch.setattr(Backtest, "signals", lambda self, index: dict(SIGNALS))
    monkeypatch.setattr(Backtest, "fit_seconds", lambda self, key: 2.0)


def test_run_and_log_through_the_command_line(tmp_path, monkeypatch):
    import mlflow

    fake_stages(monkeypatch)
    workspace = tmp_path / "backtest"
    workspace.mkdir()
    plan = {"days_per_block": 3, "flights_per_week": 6000, "estimated_seconds": 1}
    (workspace / "benchmark.json").write_text(json.dumps({"plan": plan}))
    (workspace / "initial").mkdir()
    (workspace / "initial" / "initial.json").write_text(json.dumps({"rows": 700}))
    common = ["--workspace", str(workspace), "--max-weeks", "3"]

    main(["run", *common, "--flights-per-week", "500", "--days-per-block", "2"])

    results = json.loads((workspace / "results.json").read_text())
    policies = results["policies"]
    assert sorted(policies) == sorted(POLICIES)
    assert policies["static"]["retrains"] == 0
    assert policies["weekly"]["retrains"] == 2  # never after the last week
    assert [w["model"] for w in policies["weekly"]["weeks"]] == [
        "initial",
        "cutoff-1",
        "cutoff-2",
    ]
    assert policies["every_4_weeks"]["retrains"] == 0
    assert policies["weekly"]["mean_macro_f1"] > policies["static"]["mean_macro_f1"]
    assert results["plan"]["flights_per_week"] == 500
    assert results["checkpoints"] == ["cutoff-1", "cutoff-2"]
    for name in (
        "weekly_macro_f1",
        "weekly_f1_per_class",
        "policy_tradeoff",
        "weekly_signals",
    ):
        assert (workspace / "plots" / f"{name}.png").is_file()

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    main(["log", *common])
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["flight-delay/retraining-backtest"])
    assert len(runs) == 1 + len(POLICIES)
    weekly = runs[runs["tags.mlflow.runName"] == "weekly"].iloc[0]
    assert weekly["metrics.retrains"] == 2
    history = mlflow.MlflowClient().get_metric_history(weekly.run_id, "week_macro_f1")
    assert sorted(m.step for m in history) == [0, 1, 2]


def test_log_refuses_production_experiments(tmp_path, monkeypatch):
    backtest = Backtest(
        "configs/retraining_backtest.yaml",
        {"workspace": str(tmp_path), "experiment_name": "flight-delay"},
    )
    with pytest.raises(ValueError, match="production"):
        backtest.log()


def test_the_period_must_stay_before_test(tmp_path):
    with pytest.raises(ValueError, match="before test"):
        Backtest(
            "configs/retraining_backtest.yaml",
            {
                "workspace": str(tmp_path),
                "period": {"start": "2023-07-01", "end": "2023-11-01"},
            },
        )


def test_unknown_policies_are_refused(tmp_path, monkeypatch):
    fake_stages(monkeypatch)
    (tmp_path / "benchmark.json").write_text(json.dumps({"plan": {}}))
    backtest = Backtest(
        "configs/retraining_backtest.yaml",
        {"workspace": str(tmp_path), "max_weeks": 1, "policies": ["other"]},
    )
    with pytest.raises(ValueError, match="Unknown policy"):
        backtest.run()


def test_signals_of_a_week_drawn_like_training(tmp_path):
    import numpy as np

    backtest = Backtest(
        "configs/retraining_backtest.yaml", {"workspace": str(tmp_path), "max_weeks": 1}
    )
    drift = backtest.config["monitoring"]["drift"]
    reference = json.loads(open(drift["reference_path"], encoding="utf-8").read())
    rng = np.random.default_rng(0)
    rows = 3000
    frame = {}
    for name in drift["categorical_features"]:
        shares = reference["categorical"][name]
        values = [v for v in shares if not v.startswith("<")]
        weights = np.array([shares[v] for v in values])
        frame[name] = rng.choice(values, rows, p=weights / weights.sum())
    for name in drift["numeric_features"]:
        # The midpoint of a training decile bin, drawn with the bin's share.
        edges = reference["numeric"][name]["edges"]
        shares = np.array(reference["numeric"][name]["shares"])
        bounds = [edges[0] - 1, *edges, edges[-1] + 1]
        points = [(a + b) / 2 for a, b in zip(bounds, bounds[1:])]
        frame[name] = rng.choice(points[: len(shares)], rows, p=shares / shares.sum())
    frame["MONTH"], frame["DAY_OF_WEEK"] = "7", rng.choice(["1", "6"], rows)
    frame["delay_severity"] = rng.choice(3, rows, p=[0.75, 0.15, 0.10])
    week = tmp_path / "weeks" / "week-00"
    week.mkdir(parents=True)
    pd.DataFrame(frame).to_parquet(week / "2023-07-01.parquet", index=False)

    signals = backtest.signals(0)

    assert set(signals) == set(SIGNALS)
    assert 0 <= signals["global_psi_max"] < 0.25
    assert signals["global_drifted"] == []
    assert signals["seasonal_psi_max"] >= 0
    assert signals["label_psi"] is None or signals["label_psi"] >= 0
