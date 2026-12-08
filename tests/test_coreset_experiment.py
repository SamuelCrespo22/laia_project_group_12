import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

upstream = pytest.importorskip("coretab.coreset_algorithms")

from src.data.preprocessor import CLASSES  # noqa: E402
from src.models import coreset_experiment as experiment  # noqa: E402
from src.models import dataset  # noqa: E402
from src.models.coretab import MulticlassCoreTab  # noqa: E402


@pytest.mark.parametrize("percentage", experiment.PERCENTAGES)
def test_binary_indices_match_official_coretab(percentage):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"])
    y = pd.Series(np.where(X.a.abs() < 0.15, X.b > 0, X.a > 0).astype(int))
    options = dict(trees_number=8, examples_to_keep=15, n_jobs=1)
    official = upstream.CoreTabXGB(
        **options, sample_percent=percentage, params={"objective": "binary:logistic"}
    )
    state = random.getstate()
    try:
        random.seed(42)
        expected, _ = official.create_coreset(X, y)
    finally:
        random.setstate(state)
    adapter = MulticlassCoreTab(2, **options).fit_groups(X, y)
    assert [(g.key, g.label, g.size) for g in adapter.hom_groups_candidates] == [
        (g.key, g.label, g.size) for g in official.hom_groups_candidates
    ]
    assert len(expected) < len(X)
    assert np.array_equal(adapter.select_indices(y, percentage, 42), expected.index)


def test_native_multiclass_uses_every_tree_and_keeps_classes():
    rng = np.random.default_rng(50)
    X = pd.DataFrame(rng.normal(size=(1200, 2)), columns=["a", "b"])
    y = pd.Series(np.digitize(X.a, [-0.4, 0.4]))
    y.iloc[::17] = (y.iloc[::17] + 1) % 3
    selector = MulticlassCoreTab(3, trees_number=8, examples_to_keep=20, n_jobs=1)
    selector.fit_groups(X, y)
    assert len(selector.model.get_dump()) == 8 * 3
    assert any(g.key.count("_") >= 8 for g in selector.hom_groups_candidates)
    for group in selector.hom_groups_candidates:
        assert all(y.loc[index] == group.label for index, _ in group.group)
    selected = selector.select_indices(y, 0.03, 42)
    assert len(np.unique(selected)) == len(selected) < len(X)
    assert (y.iloc[selected].value_counts().reindex(range(3)) >= 20).all()


def test_selection_and_fits_only_receive_training_rows(tmp_path, monkeypatch):
    X = pd.DataFrame({"DISTANCE": np.tile([1, 2, 3], 20)})
    y = pd.Series(np.tile(np.arange(len(CLASSES)), 20))
    validation = pd.DataFrame({"DISTANCE": [101, 102, 103, 101, 102]})
    validation_y = pd.Series([0, 1, 2, 0, 1])

    class FitSpy:
        def __init__(self, **params):
            assert params["objective"] == "multi:softprob"

        def fit(self, rows, labels):
            assert rows.DISTANCE.le(3).all()
            assert rows.index.equals(labels.index)

        def predict(self, rows):
            assert rows.DISTANCE.gt(100).all()
            return rows.DISTANCE.to_numpy() - 101

    class SelectorSpy:
        def __init__(self, classes, device):
            assert classes == 3

        def fit_groups(self, rows, labels):
            pd.testing.assert_frame_equal(rows, X)
            pd.testing.assert_series_equal(labels, y)
            return self

        def select_indices(self, labels, percent, seed):
            return np.arange(len(labels) // 2)

    monkeypatch.setattr(experiment.xgb, "XGBClassifier", FitSpy)
    monkeypatch.setattr(experiment, "MulticlassCoreTab", SelectorSpy)
    arguments = (
        tmp_path,
        (X, y),
        (validation, validation_y),
        list(experiment.trial_specs((0.03,))),
        {"seed": 42, "threads": 1, "evaluation_batch_size": 2},
        "cpu",
    )
    result = experiment.compare(*arguments)
    assert result["full"]["coreset_size"] == len(y)
    assert result["random-0.03"]["coreset_size"] == result["coretab-0.03"]["coreset_size"]
    for metrics in result.values():
        assert metrics["rows"] == len(validation_y)
        assert metrics["macro_f1"] == 1
    monkeypatch.setattr(experiment, "MulticlassCoreTab", pytest.fail)
    monkeypatch.setattr(experiment.xgb, "XGBClassifier", pytest.fail)
    assert experiment.compare(*arguments) == result


def test_test_data_is_opened_only_after_cv_and_validation(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("train", "validation", "test")}
    for name, path in paths.items():
        path.write_text(name, encoding="utf-8")
    monkeypatch.setattr(experiment, "load_published_splits", lambda _: paths)
    days = pd.date_range("2022-01-01", periods=4)
    blocks = [((days[0], days[0]), (days[1], days[1])),
              ((days[0], days[1]), (days[2], days[2])),
              ((days[0], days[2]), (days[3], days[3]))]
    monkeypatch.setattr(experiment, "temporal_blocks", lambda *args: iter(blocks))
    reads = []
    output = tmp_path / "results"

    def load_rows(path, *args):
        reads.append(path.name)
        if path.name == "test":
            assert (output / "summary.json").exists()
            assert (output / "validation/summary.json").exists()
            assert all((output / f"fold-{i}/summary.json").exists() for i in range(3))
        return path.name

    def compare(directory, train, evaluation, specs, settings, device):
        assert train == "train"
        metrics = {}
        for name, percent in specs:
            trial = directory / name
            trial.mkdir(exist_ok=True)
            if evaluation == "test":
                assert (trial / "indices.npy").read_bytes() == b"train indices"
            else:
                (trial / "indices.npy").write_bytes(b"train indices")
                (trial / "selection.json").write_text("{}", encoding="utf-8")
            metrics[name] = {"macro_f1": percent or 0.0}
        return metrics

    monkeypatch.setattr(experiment, "load_rows", load_rows)
    monkeypatch.setattr(experiment, "compare", compare)
    config = Path(__file__).resolve().parents[1] / "configs/config.yaml"
    result = experiment.run(config, None, output, smoke=False)
    assert reads == ["train"] * 7 + ["validation"]
    assert result["selected_percent"] == 0.20
    assert "test" not in result
    result = experiment.run(config, None, output, smoke=False, final_test=True)
    assert reads[-2:] == ["train", "test"]
    assert set(result["test"]) == {"full", "coretab-0.20", "random-0.20"}


def test_smoke_sample_is_independent_of_later_flights(monkeypatch):
    raw = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2022-01-01"] * 8 + ["2022-01-02"] * 4),
            "ARR_DELAY": np.arange(12),
            "CANCELLED": 0,
            "DIVERTED": 0,
            "OP_UNIQUE_CARRIER": "AA",
            "ORIGIN": "JFK",
        }
    )
    batches = [raw]
    monkeypatch.setattr(dataset, "raw_batches", lambda *args: iter(batches))
    monkeypatch.setattr(
        dataset,
        "training_frame",
        lambda rows, *args: rows.drop(columns=list(dataset.LABEL_SOURCE_COLUMNS)).assign(
            DISTANCE=rows.ARR_DELAY, **{dataset.TARGET_COLUMN: "on_time"}
        ),
    )
    window = (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-01-01"))
    before, _, _, counts = dataset.prepare_split(None, None, None, sample_size=4, window=window)
    later = raw.iloc[8:].assign(FL_DATE=pd.Timestamp("2022-02-01"), ARR_DELAY=90)
    batches.extend([later] * 5)
    after, _, _, changed_counts = dataset.prepare_split(
        None, None, None, sample_size=4, window=window
    )
    assert counts == changed_counts
    assert counts["eligible"] == 8
    assert len(after) == 4
    pd.testing.assert_frame_equal(before, after)
