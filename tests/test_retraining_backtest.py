import pandas as pd
import pytest

from src.models.experimental.retraining_backtest import (
    POLICIES,
    choose_plan,
    decide,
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
