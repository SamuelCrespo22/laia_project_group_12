import json

import pytest

from src.monitoring import retrain
from src.monitoring.retrain import decide, last_day, record


def report(**days):
    return {"days": {day: {"drifted": drifted} for day, drifted in days.items()}}


@pytest.mark.parametrize(
    "days, last, expected",
    [
        ({}, None, (False, None)),
        ({"2024-03-01": None}, None, (False, "2024-03-01")),
        ({"2024-03-01": []}, None, (False, "2024-03-01")),
        ({"2024-03-01": ["DISTANCE"]}, None, (True, "2024-03-01")),
        ({"2024-03-01": ["DISTANCE"]}, "2024-03-01", (False, "2024-03-01")),
        ({"2024-03-02": ["ORIGIN"]}, "2024-03-01", (True, "2024-03-02")),
    ],
)
def test_only_a_new_drifted_day_starts_a_retraining(days, last, expected):
    retrain_, reason, day = decide(report(**days), last)
    assert (retrain_, day) == expected
    assert reason


def test_the_latest_complete_day_decides():
    drifted_before = report(**{"2024-03-01": ["DISTANCE"], "2024-03-02": []})
    assert decide(drifted_before)[0] is False
    assert decide(report(**{"2024-03-01": [], "2024-03-02": ["DEST"]}))[0] is True


def test_force_starts_one_without_drift():
    assert decide(report(**{"2024-03-01": []}), "2024-03-01", force=True) == (
        True,
        "forced by hand",
        "2024-03-01",
    )
    assert decide({"days": {}}, force=True)[0] is True


def test_recorded_day_is_read_back(tmp_path):
    state = tmp_path / "retrain" / "last.json"
    assert last_day(state) is None
    record(state, "2024-03-01")
    assert last_day(state) == "2024-03-01"
    state.write_text("not json")
    assert last_day(state) is None


def test_cli_prints_the_decision_with_the_training_inputs(tmp_path, capsys):
    drift = tmp_path / "drift.json"
    drift.write_text(json.dumps(report(**{"2024-03-01": ["DISTANCE"]})))
    state = tmp_path / "last.json"
    args = ["--report", str(drift), "--state", str(state)]

    decision = retrain.main(args)
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed == decision
    assert decision["retrain"] is True
    assert decision["inputs"] == {
        "pipeline": "continuous",
        "profile": "smoke",
        "promotion": "dry-run",
    }

    retrain.main(["--state", str(state), "--record", "2024-03-01"])
    assert retrain.main(args)["retrain"] is False
    assert retrain.main([*args, "--force"])["retrain"] is True
