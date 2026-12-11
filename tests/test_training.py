"""Synthetic-only training integration; no BTS, network, API server or MLflow."""

import copy
import json
import re
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from scripts.create_temporal_splits import assign_batch
from src.data.preprocessor import (
    CLASSES,
    build_features,
    build_training_frame,
    load_config,
)
from src.data.temporal_split import load_split_config
from src.models import tracking
from src.models import train as training
from src.models.artifacts import (
    load_model,
    save_model,
    training_diagnostics,
    verify_bundle,
)
from src.models.evaluation import evaluate
from src.models.experiments import expanding_folds, prepare_split
from src.models.factory import create_model
from src.models.train import main
from src.models.transformers import RouteIQR


@pytest.fixture
def environment(tmp_path):
    config = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
    config["training"]["cv_splits"] = 2
    config["training"]["tracking"] = {"enabled": False}
    rows = []
    for start in ("2023-06-01", "2023-07-01", "2023-10-01"):
        for day in pd.date_range(start, periods=12):
            for index, delay in enumerate([0, 14, 15, 59, 60, 120, 5, 5, None, 5, 5]):
                rows.append(
                    {
                        "FL_DATE": day,
                        "OP_UNIQUE_CARRIER": "AA" if start.endswith("06-01") else "ZZ",
                        "ORIGIN": "JFK" if index % 2 else "XXX",
                        "DEST": "LAX",
                        "CRS_DEP_TIME": 900 + index * 100,
                        "CRS_ARR_TIME": 2100,
                        "CRS_ELAPSED_TIME": 300.0 if index % 2 else None,
                        "DISTANCE": 1000.0 + index * 20,
                        "ARR_DELAY": delay,
                        "CANCELLED": 1 if index == 6 else None if index == 9 else 0,
                        "DIVERTED": 1 if index == 7 else None if index == 10 else 0,
                        "DEP_DELAY": 9999.0,
                        "TAXI_OUT": 9999.0,
                    }
                )
    raw = pd.DataFrame(rows)
    parts = assign_batch(pa.Table.from_pandas(raw).to_batches()[0], load_split_config())
    manifest = {"splits": {}}
    for name, table in parts.items():
        path = tmp_path / f"{name}.parquet"
        table.to_pandas().sample(frac=1, random_state=1).to_parquet(path, index=False)
        manifest["splits"][name] = {"path": str(path), "rows": table.num_rows}
    manifest_path = tmp_path / "temporal_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    config["training"]["manifest_path"] = str(manifest_path)
    for experiment in config["training"]["experiments"]:
        if experiment["model"] == "lightgbm":
            experiment["params"]["n_estimators"] = 3
            experiment["params"]["min_child_samples"] = 2
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, config, load_config(path), manifest


def prepared(environment, name="train"):
    path, config, preprocessing, manifest = environment
    return prepare_split(
        manifest["splits"][name]["path"], load_split_config(path)[name], preprocessing
    )


def test_end_to_end_five_baselines(environment, tmp_path):
    path, _, _, _ = environment
    output = tmp_path / "run"
    report = main(["--config", str(path), "--output-dir", str(output), "--final-test"])
    assert len(report["results"]) == 5
    assert report["test"]["support"] == 72
    for result in report["results"]:
        directory = output / result["name"]
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["serialization"] == "joblib"
        assert manifest["counts"]["train"] == {
            "raw": 132,
            "eligible": 72,
            "used": 72,
            "classes": {c: 24 for c in CLASSES},
        }
        assert result["validation"]["transformed_features"] == 7
        assert manifest["model_bytes"] == (directory / "pipeline.joblib").stat().st_size
        restored = load_model(directory / "pipeline.joblib")
        X, y, metadata, _ = prepared(environment, "validation")
        metrics = evaluate(
            y,
            restored.predict(X),
            restored.predict_proba(X),
            manifest["class_order"],
            metadata,
        )
        assert metrics["macro_f1"] == result["validation"]["macro_f1"]
        folds = json.loads((directory / "cv.json").read_text())
        assert len(folds) == 2
        assert all(f["train_end"] < f["validation_start"] for f in folds)


def test_temporal_filtering_and_alignment(environment):
    X, y, meta, counts = prepared(environment)
    assert X.FL_DATE.is_monotonic_increasing
    assert X.index.equals(y.index) and X.index.equals(meta.index)
    assert counts["eligible"] == 72
    assert not {"ARR_DELAY", "DEP_DELAY", "TAXI_OUT", "CANCELLED", "DIVERTED"} & set(X)
    previous = set()
    for a, b in expanding_folds(X, 2):
        train_days, validation_days = set(X.iloc[a].FL_DATE), set(X.iloc[b].FL_DATE)
        assert train_days.isdisjoint(validation_days)
        assert max(train_days) < min(validation_days)
        assert previous <= train_days
        previous = train_days


@pytest.mark.parametrize("scaling", ["standard", "robust", "minmax", "passthrough"])
def test_scaling_train_only_serialization_and_seed(environment, tmp_path, scaling):
    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][1])
    experiment["scaling"] = scaling
    X, y, _, _ = prepared(environment)
    model, order = create_model(experiment, preprocessing, 42, 1, CLASSES)
    model.fit(X, y)
    assert order == tuple(sorted(CLASSES))
    columns = model.named_steps["columns"]
    assert set(columns.transformers_[0][2]).isdisjoint(
        {"ORIGIN", "DEST", "OP_UNIQUE_CARRIER", "FL_DATE", "DEP_TIME_BLK"}
    )
    imputer = columns.named_transformers_["numeric"].named_steps["imputer"]
    before = imputer.statistics_.copy()
    changed = X.copy()
    changed["DISTANCE"] = 1e9
    changed["OP_UNIQUE_CARRIER"] = "UNSEEN"
    model.predict_proba(changed)
    np.testing.assert_array_equal(before, imputer.statistics_)
    np.testing.assert_allclose(before, X[columns.transformers_[0][2]].median())
    path = tmp_path / f"{scaling}.joblib"
    save_model(model, path)
    loaded = load_model(path)
    np.testing.assert_allclose(
        model.predict_proba(changed), loaded.predict_proba(changed)
    )
    other, _ = create_model(experiment, preprocessing, 42, 1, CLASSES)
    other.fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), other.predict_proba(X))
    # Actual classes, not target config order, define probability column mapping.
    np.testing.assert_array_equal(model.named_steps["model"].classes_, order)


def test_outlier_fallback_and_train_statistics():
    X = pd.DataFrame(
        {
            "ORIGIN": ["A"] * 4 + ["B"],
            "DEST": ["C"] * 5,
            "DISTANCE": [1.0, 2.0, 3.0, 4.0, 100.0],
        }
    )
    for action in ("flag", "deviation"):
        transformer = RouteIQR(
            columns=["DISTANCE"], min_group_size=3, action=action
        ).fit(X)
        stats = copy.deepcopy(transformer.global_)
        unseen = pd.DataFrame(
            {
                "ORIGIN": ["Z", "A", "B"],
                "DEST": ["C"] * 3,
                "DISTANCE": [1000.0, 1000.0, 1000.0],
            }
        )
        out = transformer.transform(unseen)
        assert len(out) == len(unseen)
        assert (out.iloc[:, -1] > 0).all()
        assert stats == transformer.global_
        assert ("B", "C") not in transformer.routes_["DISTANCE"]
        if action == "deviation":
            assert out.iloc[0, -1] == 1000 - transformer.global_["DISTANCE"][1]


def test_optional_engineering(environment):
    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][1])
    experiment["features"]["engineering"] = {"cyclic": True, "interactions": True}
    experiment["features"]["outliers"]["enabled"] = True
    experiment["features"]["selection"] = {"enabled": True, "k": 5}
    X, y, _, _ = prepared(environment)
    model, _ = create_model(experiment, preprocessing, 42, 1, CLASSES)
    model.fit(X, y)
    assert training_diagnostics(model, X)["transformed_features"] == 5
    assert np.isfinite(model.predict_proba(X)).all()


def test_metrics_and_subgroups():
    classes = ["b", "a", "c"]
    y = np.array(["a", "a", "b", "b", "c", "c"])
    pred = np.array(["a", "b", "b", "b", "a", "c"])
    p = np.full((6, 3), 0.1)
    for i, label in enumerate(pred):
        p[i, classes.index(label)] = 0.8
    metadata = pd.DataFrame(
        {"OP_UNIQUE_CARRIER": ["AA"] * 3 + ["BB"] * 3, "ORIGIN": ["X"] * 6}
    )
    result = evaluate(y, pred, p, classes, metadata)
    assert result["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert result["accuracy"] == accuracy_score(y, pred)
    assert result["balanced_accuracy"] == balanced_accuracy_score(y, pred)
    assert result["log_loss"] == pytest.approx(
        log_loss(y, p[:, [1, 0, 2]], labels=sorted(classes))
    )
    assert result["per_class"]["a"]["support"] == 2
    assert result["subgroups"]["OP_UNIQUE_CARRIER"]["AA"]["support"] == 3
    assert (
        result["subgroups"]["ORIGIN"]["X"]["confusion_matrix"]
        == result["confusion_matrix"]
    )


def test_no_test_read_without_opt_in(environment, tmp_path):
    path, config, _, manifest = environment
    # Existing but invalid test file must not be opened during model selection.
    from pathlib import Path

    Path(manifest["splits"]["test"]["path"]).write_bytes(b"not parquet")
    config["training"]["experiments"] = config["training"]["experiments"][:1]
    path.write_text(yaml.safe_dump(config))
    report = main(
        ["--config", str(path), "--output-dir", str(tmp_path / "without_test")]
    )
    assert "test" not in report


@pytest.mark.parametrize("column", ["DEP_DELAY", "ORIGIN", "FL_DATE"])
def test_forbidden_numeric_selection(environment, column):
    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][0])
    experiment["features"]["columns"] = [column]
    with pytest.raises(ValueError, match="numeric"):
        create_model(experiment, preprocessing, 42, 1, CLASSES)


def test_schema_date_validation_and_feature_leakage(environment):
    _, _, preprocessing, manifest = environment
    path = manifest["splits"]["train"]["path"]
    raw = pd.read_parquet(path)
    changed = raw.copy()
    changed["ARR_DELAY"] = 9999.0
    changed["DEP_DELAY"] = -9999.0
    pd.testing.assert_frame_equal(
        build_features(raw, preprocessing), build_features(changed, preprocessing)
    )
    bad_period = {"start": "2023-07-01", "end": "2023-10-01"}
    with pytest.raises(ValueError, match="dates"):
        prepare_split(path, bad_period, preprocessing)
    raw.drop(columns="ARR_DELAY").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Missing raw"):
        prepare_split(path, bad_period, preprocessing)


def test_seeded_sampling(environment):
    path, _, preprocessing, manifest = environment
    period = load_split_config(path)["train"]
    args = (manifest["splits"]["train"]["path"], period, preprocessing)
    first = prepare_split(*args, sample_size=40, seed=7)
    second = prepare_split(*args, sample_size=40, seed=7)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_series_equal(first[1], second[1])


def test_runner_uses_model_contract(environment, tmp_path, monkeypatch):
    """Runner calls fit/predict/predict_proba without framework dispatch."""
    from src.models import artifacts, experiments

    instances = []

    from sklearn.base import BaseEstimator, ClassifierMixin

    class TestModel(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.train_days = set(X.FL_DATE)
            self.classes_ = np.array(CLASSES)
            self.priors = np.array([np.mean(y == c) for c in CLASSES])
            instances.append(self)
            return self

        def predict(self, X):
            assert self.train_days.isdisjoint(set(X.FL_DATE))
            return np.repeat(CLASSES[int(self.priors.argmax())], len(X))

        def predict_proba(self, X):
            return np.tile(self.priors, (len(X), 1))

    monkeypatch.setattr(
        experiments, "create_model", lambda *args: (TestModel(), CLASSES)
    )
    monkeypatch.setattr(artifacts, "training_diagnostics", lambda *args: {})
    monkeypatch.setattr(artifacts, "describe_pipeline", lambda *args: {})

    def test_persistence(model, path, format="joblib"):
        path.write_bytes(b"test-only-serializer")
        return path.stat().st_size

    monkeypatch.setattr(artifacts, "save_model", test_persistence)
    path, config, _, _ = environment
    config["training"]["experiments"] = [{"name": "contract", "model": "test"}]
    path.write_text(yaml.safe_dump(config))
    main(["--config", str(path), "--output-dir", str(tmp_path / "contract_run")])
    assert len(instances) == 3
    assert len({id(model) for model in instances}) == 3


def test_missing_lightgbm_fails_explicitly(environment, monkeypatch):
    import sys

    _, config, preprocessing, _ = environment
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(RuntimeError, match="LightGBM required"):
        create_model(
            config["training"]["experiments"][3], preprocessing, 42, 1, CLASSES
        )


def test_outlier_artifact_serialization(environment, tmp_path):
    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][1])
    experiment["features"]["outliers"]["enabled"] = True
    experiment["features"]["outliers"]["action"] = "deviation"
    X, y, _, _ = prepared(environment)
    model, _ = create_model(experiment, preprocessing, 42, 1, CLASSES)
    model.fit(X, y)
    path = tmp_path / "route.joblib"
    save_model(model, path)
    unknown = X.copy()
    unknown["ORIGIN"] = "NEW"
    unknown["DISTANCE"] = 1e6
    np.testing.assert_allclose(
        model.predict_proba(unknown), load_model(path).predict_proba(unknown)
    )


def test_invalid_probability_contract():
    with pytest.raises(ValueError, match="probabilities"):
        evaluate(["a"], ["a"], [[0.5, 0.8]], ["a", "b"])
    with pytest.raises(ValueError, match="Metadata"):
        evaluate(["a"], ["a"], [[1.0, 0.0]], ["a", "b"], pd.DataFrame())


def test_frozen_features_and_minimal_request(environment, tmp_path):
    from src.data.contract import FlightRecord, records_to_frame

    path, config, preprocessing, _ = environment
    model, _ = create_model(
        config["training"]["experiments"][1], preprocessing, 42, 1, CLASSES
    )
    X, y, _, _ = prepared(environment)
    model.fit(X, y)
    request = records_to_frame(
        [
            FlightRecord(
                FL_DATE="2023-07-01",
                OP_UNIQUE_CARRIER="NEW",
                ORIGIN="ZZZ",
                DEST="XXX",
                CRS_DEP_TIME=900,
            )
        ]
    )
    expected = model.predict_proba(request)
    artifact = tmp_path / "frozen.joblib"
    save_model(model, artifact)
    config["preprocessing"]["feature_allowlist"] = ["DEP_DELAY"]
    path.write_text(yaml.safe_dump(config))
    np.testing.assert_allclose(expected, load_model(artifact).predict_proba(request))


def test_sample_before_features_projected_batches(environment, monkeypatch):
    from src.models import dataset

    _, _, preprocessing, manifest = environment
    path = manifest["splits"]["train"]["path"]
    original = dataset.pq.ParquetFile
    original_builder = dataset.build_training_frame
    batches, materialized = [], []

    class Reader:
        def __init__(self, path):
            self.reader = original(path)
            self.schema_arrow = self.reader.schema_arrow

        def iter_batches(self, batch_size, columns, use_threads):
            assert "DEP_DELAY" not in columns
            assert use_threads is False
            for batch in self.reader.iter_batches(
                batch_size=batch_size, columns=columns, use_threads=use_threads
            ):
                batches.append(batch.num_rows)
                yield batch

    def build(raw, config):
        materialized.append(len(raw))
        return original_builder(raw, config)

    monkeypatch.setattr(dataset.pq, "ParquetFile", Reader)
    monkeypatch.setattr(dataset, "build_training_frame", build)
    monkeypatch.setattr(
        pd, "read_parquet", lambda *a, **k: pytest.fail("Full read forbidden")
    )
    period = {"start": "2023-06-01", "end": "2023-07-01"}
    first = prepare_split(path, period, preprocessing, 40, 7, batch_size=7)
    second = prepare_split(path, period, preprocessing, 40, 7, batch_size=11)
    assert materialized == [40, 40]
    assert max(batches) <= 11
    pd.testing.assert_frame_equal(first[0], second[0])
    counts = first[0].FL_DATE.dt.normalize().value_counts()
    assert len(counts) == 12 and counts.max() - counts.min() <= 1
    with pytest.raises(ValueError, match="every eligible training day"):
        prepare_split(path, period, preprocessing, 3, batch_size=7)
    with pytest.raises(MemoryError, match="memory budget"):
        prepare_split(
            path, period, preprocessing, 40, batch_size=7, memory_budget_mb=0.00001
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("CRS_DEP_TIME", 1260),
        ("CRS_DEP_TIME", 2401),
        ("CRS_DEP_TIME", -1),
        ("CRS_DEP_TIME", 900.5),
        ("CRS_DEP_TIME", None),
        ("CRS_ARR_TIME", 1260),
        ("DISTANCE", -1),
        ("DISTANCE", np.inf),
        ("CRS_ELAPSED_TIME", np.inf),
        ("CRS_DEP_TIME", -np.inf),
    ],
)
def test_schedule_invalid_values(column, value):
    from src.models.transformers import validate_scheduled_features

    frame = pd.DataFrame(
        {
            "CRS_DEP_TIME": [900],
            "CRS_ARR_TIME": [2400],
            "DISTANCE": [100.0],
            "CRS_ELAPSED_TIME": [60.0],
        }
    )
    frame[column] = value
    with pytest.raises(ValueError):
        validate_scheduled_features(frame)


def test_schedule_missing_duration_extremes_and_severe_labels(environment):
    from src.models.transformers import validate_scheduled_features

    frame = pd.DataFrame(
        {
            "CRS_DEP_TIME": [0, 2400, 2359, 900],
            "CRS_ARR_TIME": [None] * 4,
            "DISTANCE": [0, 1e9, None, 10],
            "CRS_ELAPSED_TIME": [0, -1, None, 1e9],
        },
        index=[8, 3, 3, 9],
    )
    result = validate_scheduled_features(frame)
    assert result.index.equals(frame.index)
    assert result.CRS_ELAPSED_TIME.iloc[:3].isna().all()
    assert result.CRS_ELAPSED_TIME.iloc[3] == 1e9
    _, _, preprocessing, manifest = environment
    raw = pd.read_parquet(manifest["splits"]["train"]["path"])
    valid = raw[raw.CANCELLED.eq(0) & raw.DIVERTED.eq(0) & raw.ARR_DELAY.notna()].copy()
    valid["ARR_DELAY"] = 1e9
    assert (
        build_training_frame(valid, preprocessing)
        .delay_severity.eq("severe_delay")
        .all()
    )


def test_zero_iqr_unknown_routes_duplicate_indices():
    train = pd.DataFrame(
        {"ORIGIN": ["A"] * 4, "DEST": ["B"] * 4, "DISTANCE": [10.0] * 4},
        index=[8, 3, 3, 9],
    )
    probe = pd.DataFrame(
        {
            "ORIGIN": ["A", "Z", None, "A"],
            "DEST": ["B"] * 4,
            "DISTANCE": [10.0, 11.0, np.nan, 11.0],
        },
        index=[9, 2, 2, 7],
    )
    for action in ("flag", "deviation"):
        transformer = RouteIQR(
            columns=["DISTANCE"], min_group_size=3, action=action
        ).fit(train)
        out = transformer.transform(probe)
        pd.testing.assert_index_equal(out.index, probe.index)
        assert out.iloc[:, -1].tolist() == [0.0, 1.0, 0.0, 1.0]
        assert len(out) == len(probe)


def test_fold_statistics_and_native_threads(environment, monkeypatch):
    from sklearn.pipeline import Pipeline
    from threadpoolctl import threadpool_info

    from src.models import experiments

    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][1])
    experiment["features"]["outliers"]["enabled"] = True
    experiment["features"]["outliers"]["min_group_size"] = 2
    experiment["features"]["selection"] = {"enabled": True, "k": 4}
    X, y, metadata, _ = prepared(environment)
    original = Pipeline.fit
    fitted = []

    def check_fit(self, rows, labels):
        assert all(p["num_threads"] <= 1 for p in threadpool_info())
        fitted.append(self)
        return original(self, rows, labels)

    monkeypatch.setattr(Pipeline, "fit", check_fit)
    for a, b in expanding_folds(X, 2):
        model, order, _, pools = experiments._fit(
            experiment, preprocessing, 42, 1, X.iloc[a], y.iloc[a]
        )
        assert all(p["num_threads"] <= 1 for p in pools)
        pipeline = model
        engineered = pipeline[:3].transform(X.iloc[a])
        columns = pipeline["columns"].transformers_[0][2]
        numeric = pipeline["columns"].named_transformers_["numeric"]
        np.testing.assert_allclose(
            numeric["imputer"].statistics_,
            engineered[columns].astype(float).median().fillna(0),
        )
        imputed = numeric["imputer"].transform(engineered[columns])
        np.testing.assert_allclose(numeric["scaler"].mean_, imputed.mean(axis=0))
        from sklearn.feature_selection import f_classif

        scores, _ = f_classif(pipeline["columns"].transform(engineered), y.iloc[a])
        np.testing.assert_allclose(
            pipeline["selection"].scores_, scores, equal_nan=True
        )
        scaler_state = numeric["scaler"].mean_.copy()
        selection_state = pipeline["selection"].scores_.copy()
        expected = RouteIQR(columns=pipeline["outliers"].columns, min_group_size=2).fit(
            pipeline["features"].transform(X.iloc[a])
        )
        assert pipeline["outliers"].global_ == expected.global_
        assert pipeline["outliers"].routes_ == expected.routes_
        state = copy.deepcopy(pipeline["outliers"].global_)
        future = X.iloc[b].copy()
        future["DISTANCE"] = 1e9
        experiments._evaluate(model, order, future, y.iloc[b], metadata.iloc[b], 1)
        assert pipeline["outliers"].global_ == state
        np.testing.assert_array_equal(numeric["scaler"].mean_, scaler_state)
        np.testing.assert_allclose(
            pipeline["selection"].scores_, selection_state, equal_nan=True
        )
        np.testing.assert_allclose(
            numeric["imputer"].statistics_,
            engineered[columns].astype(float).median().fillna(0),
        )
    assert fitted[0] is not fitted[1]
    assert fitted[0]["selection"] is not fitted[1]["selection"]


def test_streaming_evaluation_equals_integral():
    from src.models.evaluation import EvaluationAccumulator

    y = np.array(["a", "b", "c", "a", "c"])
    pred = np.array(["b", "b", "c", "a", "a"])
    proba = np.full((5, 3), 0.1)
    for i, c in enumerate(pred):
        proba[i, ["a", "b", "c"].index(c)] = 0.8
    meta = pd.DataFrame(
        {
            "ORIGIN": ["X", "Y", "X", "Z", "X"],
            "OP_UNIQUE_CARRIER": ["A", "A", "B", "B", "A"],
        }
    )
    accumulator = EvaluationAccumulator(["a", "b", "c"])
    for a, b in [(0, 2), (2, 3), (3, 5)]:
        accumulator.update(y[a:b], pred[a:b], proba[a:b], meta.iloc[a:b])
    expected, result = (
        evaluate(y, pred, proba, ["a", "b", "c"], meta),
        accumulator.result(),
    )
    assert result["confusion_matrix"] == expected["confusion_matrix"]
    assert result["macro_f1"] == expected["macro_f1"]
    assert result["log_loss"] == pytest.approx(expected["log_loss"])
    assert result["subgroups"]["ORIGIN"]["X"]["support"] == 3


def test_day_folds_match_sklearn_with_uneven_flight_counts():
    from sklearn.model_selection import TimeSeriesSplit

    days = pd.date_range("2023-01-01", periods=11)
    X = pd.DataFrame({"FL_DATE": np.repeat(days, np.arange(1, 12))})
    for (a, b), (train, validation) in zip(
        expanding_folds(X, 3), TimeSeriesSplit(n_splits=3).split(days)
    ):
        assert set(X.iloc[a].FL_DATE) == set(days[train])
        assert set(X.iloc[b].FL_DATE) == set(days[validation])
        assert X.iloc[a].FL_DATE.max() < X.iloc[b].FL_DATE.min()


def test_metrics_preserve_probability_order_and_missing_batch_classes():
    from sklearn.metrics import log_loss

    from src.models.evaluation import EvaluationAccumulator

    classes = ["c", "a", "b"]
    y = np.array(["a", "c", "a", "b"])
    probabilities = np.array(
        [[0.1, 0.8, 0.1], [0.6, 0.2, 0.2], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]]
    )
    pred = np.asarray(classes)[probabilities.argmax(axis=1)]
    accumulator = EvaluationAccumulator(classes)
    for index in range(len(y)):
        accumulator.update(
            y[index : index + 1],
            pred[index : index + 1],
            probabilities[index : index + 1],
        )
    report = accumulator.result()
    assert report["log_loss"] == pytest.approx(
        log_loss(y, probabilities[:, [1, 2, 0]], labels=["a", "b", "c"])
    )
    assert (
        report["confusion_matrix"]
        == evaluate(y, pred, probabilities, classes)["confusion_matrix"]
    )


def test_effective_config_hash_once_and_status(environment, tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline

    from src.models import artifacts

    path, config, _, _ = environment
    config["training"]["experiments"] = config["training"]["experiments"][1:2]
    config["training"]["experiments"][0]["params"].update(random_state=999, n_jobs=8)
    config["training"]["evaluation_batch_size"] = 7
    path.write_text(yaml.safe_dump(config))
    hashes = []
    identity = artifacts.file_identity
    original_fit = Pipeline.fit

    def fingerprint(p):
        # The training image's lock file is hashed once for the provenance.
        if Path(p).name != "requirements-training.lock":
            hashes.append(str(p))
        return identity(p)

    def fit(self, X, y):
        assert len(hashes) == 3  # train, validation, split manifest before any fit
        return original_fit(self, X, y)

    monkeypatch.setattr(artifacts, "file_identity", fingerprint)
    monkeypatch.setattr(Pipeline, "fit", fit)
    output = tmp_path / "resolved"
    main(["--config", str(path), "--output-dir", str(output)])
    assert len(hashes) == len(set(hashes)) == 3
    effective = json.loads((output / "logistic/config.json").read_text())
    params = effective["training"]["experiments"][0]["params"]
    assert params["random_state"] == 42 and params["n_jobs"] == 1
    assert params["solver"] == "lbfgs"
    assert effective["resolved_model"]["imputation"]["strategy"] == "median"
    assert json.loads((output / "status.json").read_text())["state"] == "completed"
    manifest = json.loads((output / "logistic/manifest.json").read_text())
    assert len(manifest["source_fingerprint"]["sha256"]) == 64
    assert manifest["native_thread_limit"] == 1
    assert manifest["counts"]["validation"]["used"] == 72


def test_source_fingerprint_includes_untracked_changes(tmp_path):
    from src.models.artifacts import source_fingerprint

    (tmp_path / "src").mkdir()
    source = tmp_path / "src/new.py"
    source.write_text("answer = 1\n")
    before = source_fingerprint(tmp_path)
    assert before == source_fingerprint(tmp_path)
    source.write_text("answer = 2\n")
    assert before["sha256"] != source_fingerprint(tmp_path)["sha256"]
    source.unlink()
    assert before["sha256"] != source_fingerprint(tmp_path)["sha256"]


def test_failed_run_and_atomic_export(environment, tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline

    from src.models import artifacts

    path, _, _, _ = environment
    output = tmp_path / "failed"

    def fail(self, X, y):
        assert json.loads((output / "status.json").read_text())["state"] == "running"
        assert (
            json.loads((output / "dummy_prior/status.json").read_text())["state"]
            == "running"
        )
        raise RuntimeError("intentional training failure")

    monkeypatch.setattr(Pipeline, "fit", fail)
    with pytest.raises(RuntimeError, match="intentional"):
        main(["--config", str(path), "--output-dir", str(output)])
    assert json.loads((output / "status.json").read_text())["state"] == "failed"
    assert (
        json.loads((output / "dummy_prior/status.json").read_text())["state"]
        == "failed"
    )
    assert not (output / "summary.json").exists()
    target = tmp_path / "atomic.json"
    artifacts.write_json(target, {"old": True})
    with pytest.raises(ValueError):
        artifacts.write_json(target, {"invalid": np.nan})
    assert json.loads(target.read_text()) == {"old": True}
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"previous-complete-model")

    def broken_writer(model, temporary):
        from pathlib import Path

        Path(temporary).write_bytes(b"partial")
        raise RuntimeError("serialization interrupted")

    monkeypatch.setitem(artifacts.SERIALIZERS, "broken", (broken_writer, None))
    with pytest.raises(RuntimeError, match="interrupted"):
        artifacts.save_model(None, model_path, "broken")
    assert model_path.read_bytes() == b"previous-complete-model"
    assert not list(tmp_path.glob(".*.tmp"))


def test_lightgbm_seeded_sampling_and_roundtrip(environment, tmp_path):
    _, config, preprocessing, _ = environment
    experiment = copy.deepcopy(config["training"]["experiments"][3])
    experiment["params"].update(subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
    X, y, _, _ = prepared(environment)
    first, order = create_model(experiment, preprocessing, 91, 1, CLASSES)
    second, _ = create_model(experiment, preprocessing, 91, 1, CLASSES)
    first.fit(X, y)
    second.fit(X, y)
    np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X))
    artifact = tmp_path / "lgbm.joblib"
    save_model(first, artifact)
    np.testing.assert_allclose(
        first.predict_proba(X), load_model(artifact).predict_proba(X)
    )
    assert order == tuple(sorted(CLASSES))


def test_cv_selection_invariant_to_fixed_validation(environment, tmp_path):
    path, config, _, manifest = environment
    config["training"]["experiments"] = config["training"]["experiments"][:2]
    path.write_text(yaml.safe_dump(config))
    first = main(["--config", str(path), "--output-dir", str(tmp_path / "first")])
    validation_path = manifest["splits"]["validation"]["path"]
    raw = pd.read_parquet(validation_path)
    raw["ARR_DELAY"] = 1e6
    raw["DISTANCE"] = 1e6
    raw.to_parquet(validation_path, index=False)
    second = main(["--config", str(path), "--output-dir", str(tmp_path / "second")])
    assert first["selected"] == second["selected"]
    assert [(r["cv_macro_f1"], r["cv_log_loss"]) for r in first["results"]] == [
        (r["cv_macro_f1"], r["cv_log_loss"]) for r in second["results"]
    ]


@pytest.fixture
def training_config(tmp_path):
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for day in ("2022-08-08", "2022-11-25", "2023-02-15", "2023-07-01"):
        for i in range(180):
            rows.append(
                {
                    "FL_DATE": pd.Timestamp(day),
                    "ARR_DELAY": float((0, 30, 90)[i % 3]),
                    "DEP_DELAY": 0.0,
                    "CANCELLED": 0.0,
                    "DIVERTED": 0.0,
                    "OP_UNIQUE_CARRIER": "AA",
                    "OP_CARRIER_FL_NUM": str(i + 1),
                    "ORIGIN": "JFK",
                    "DEST": "LAX",
                    "TAIL_NUM": f"N{i}",
                    "ORIGIN_STATE_ABR": "NY",
                    "DEST_STATE_ABR": "CA",
                    "CRS_DEP_TIME": 900.0,
                    "CRS_ARR_TIME": 1200.0,
                    "CRS_ELAPSED_TIME": 360.0,
                    "DISTANCE": 2475.0,
                    "TAXI_IN": 5.0,
                    "TAXI_OUT": 10.0,
                    "TOTAL_ADD_GTIME": 0.0,
                }
            )
    pd.DataFrame(rows).to_parquet(raw / "flights_fixture.parquet", index=False)
    processed = tmp_path / "processed"
    config["data"]["raw_dir"] = str(raw)
    config["temporal_split"]["output_dir"] = str(processed)
    config["temporal_split"]["batch_size"] = 100
    config["training"]["manifest_path"] = str(
        processed / "temporal_split_manifest.json"
    )
    config["training"]["fixed"]["batch_size"] = 32
    config["training"]["fixed"]["memory_reserve_mb"] = 0
    config["training"]["fixed"]["serving_sklearn_version"] = version("scikit-learn")
    frozen = yaml.safe_load(
        Path(config["training"]["fixed"]["winner_config"]).read_text()
    )["fixed_model"]
    frozen["parameters"]["xgb"].update(n_estimators=2, max_depth=2)
    frozen_path = tmp_path / "feature_selection.yaml"
    frozen_path.write_text(yaml.safe_dump({"fixed_model": frozen}))
    config["training"]["fixed"]["winner_config"] = str(frozen_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_full_entrypoint_single_fit_reproducible_incremental_sample(
    training_config, tmp_path, monkeypatch
):
    calls = []
    original = training.fit_precomputed

    def fit(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(training, "fit_precomputed", fit)
    reports = []
    for name in ("first", "second"):
        output = tmp_path / name
        reports.append(
            training.main(
                [
                    "--config",
                    str(training_config),
                    "--mode",
                    "fixed",
                    "--output-dir",
                    str(output),
                    "--no-tracking",
                ]
            )
        )
        verify_bundle(output / "bundle", reports[-1]["bundle_sha256"])
        wrapped = tracking.FrozenFeatureModel()
        wrapped.load_context(
            SimpleNamespace(artifacts={"bundle": str(output / "bundle")})
        )
        features = training.read_json(output / "bundle/manifest.json")["features"]
        prediction = wrapped.predict(
            None, pd.DataFrame(np.nan, index=[0], columns=features)
        )
        assert prediction.filter(like="p_").shape == (1, 3)
        assert reports[-1]["train_rows"] == 27
        assert reports[-1]["validation"]["support"] == 180
        assert training.read_json(output / "status.json")["state"] == "completed"
        assert (
            len(training.read_json(output / "bundle/manifest.json")["features"]) == 217
        )
    assert len(calls) == 2  # One real CPU XGBoost fit in each independent execution.
    for block in range(3):
        path = Path("samples") / f"sample-{block}" / "indices.npy"
        np.testing.assert_array_equal(
            np.load(tmp_path / "first" / path), np.load(tmp_path / "second" / path)
        )
    assert reports[0]["validation"] == reports[1]["validation"]
    with pytest.raises(FileExistsError):
        training.run_fixed(training_config, tmp_path / "first", tracking=False)


def test_cli_promotion_defaults(training_config, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        training, "run_fixed", lambda *a, **kw: seen.append(kw) or {"registry": None}
    )
    base = ["--config", str(training_config), "--mode", "fixed", "--no-tracking"]
    for extra, expected in (
        (["--profile", "smoke"], "dry-run"),
        # The champion alias only moves with an explicit apply (#84).
        ([], "dry-run"),
        (["--promotion", "apply"], "apply"),
        (["--no-promote"], "disabled"),
        (["--promotion", "dry-run"], "dry-run"),
    ):
        training.main([*base, *extra, "--output-dir", str(tmp_path / str(len(seen)))])
        assert seen[-1]["promotion"] == expected, extra


def test_tracked_runs_register_and_dry_run_keeps_champion(
    training_config, tmp_path, monkeypatch
):
    """Real fixed executions against a local SQLite registry, never VM1."""
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    config = yaml.safe_load(training_config.read_text())
    config["training"]["tracking"] = {"enabled": True}
    training_config.write_text(yaml.safe_dump(config))
    client = MlflowClient(uri)
    base = config["training"]["fixed"]["experiment_name"]
    for name in (base, f"{base}/smoke"):
        client.create_experiment(
            name, artifact_location=(tmp_path / "artifacts").as_uri()
        )
    name = config["mlflow"]["registered_model_name"]

    first = training.run_fixed(training_config, tmp_path / "full", promotion="apply")
    # Synthetic labels ignore the features, so the rule keeps Dummy's tie out.
    assert first["registry"]["promoted"] is False
    assert "does not beat Dummy" in first["registry"]["reason"]
    assert "champion" not in client.get_registered_model(name).aliases
    client.set_registered_model_alias(name, "champion", first["registry"]["version"])
    assert first["registry"]["verification"]["rows"] > 0
    run = client.get_run(first["registry"]["run_id"])
    assert run.data.params["features"] == "217"
    assert run.data.params["sampling_features"] == "25"
    assert run.data.tags["coreset_sha256"] == run.data.tags["coreset_sha256"].lower()
    for key in (
        "val_macro_f1",
        "val_accuracy",
        "dummy_macro_f1",
        "stage.sampling.seconds",
        "stage.fitting.rss_peak_bytes",
        "stage.evaluation.seconds",
        "total.rss_peak_bytes",
    ):
        assert key in run.data.metrics, key
    logged = {a.path for a in client.list_artifacts(run.info.run_id, "evaluation")}
    assert "evaluation/confusion_matrix.csv" in logged
    features = client.list_artifacts(run.info.run_id, "features")
    assert {a.path for a in features} == {
        "features/selected_features.json",
        "features/sampling_features.json",
    }

    second = training.run_fixed(
        training_config,
        tmp_path / "smoke",
        promotion="dry-run",
        profile="smoke",
        smoke_days=1,
    )
    registry = second["registry"]
    aliases = {k: str(v) for k, v in client.get_registered_model(name).aliases.items()}
    assert aliases["champion"] == first["registry"]["version"]
    assert aliases["staging"] == first["registry"]["version"]
    assert aliases["smoke-test"] == registry["version"]
    assert registry["promoted"] is False and registry["reason"].startswith("Dry-run")
    comparison = registry["comparison"]
    assert comparison["champion_version"] == first["registry"]["version"]
    assert comparison["population_sha256"] == second["validation"]["population_sha256"]
    assert {"candidate_macro_f1", "dummy_macro_f1", "champion_macro_f1"} <= set(
        comparison
    )
    assert client.get_experiment_by_name(f"{base}/smoke") is not None


def test_invalid_selection_rejected_before_io(training_config):
    config = yaml.safe_load(training_config.read_text())
    frozen = yaml.safe_load(
        Path(config["training"]["fixed"]["winner_config"]).read_text()
    )["fixed_model"]
    broken = copy.deepcopy(frozen)
    broken["features"][0] = broken["features"][1]
    with pytest.raises(ValueError, match="217 distinct"):
        training.validate_fixed(config, broken)
    config["training"]["fixed"]["sampling_boundaries"][-1] = "2023-08-01"
    with pytest.raises(ValueError, match="boundaries"):
        training.validate_fixed(config, frozen)


def test_incompatible_runtime_and_manifest_fail_before_training(
    training_config, tmp_path
):
    config = yaml.safe_load(training_config.read_text())
    config["training"]["fixed"]["serving_sklearn_version"] = "0.0.0"
    training_config.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="scikit-learn must match serving"):
        training.run_fixed(training_config, tmp_path / "not-created", tracking=False)
    assert not (tmp_path / "not-created").exists()
    config["training"]["fixed"]["serving_sklearn_version"] = version("scikit-learn")
    config["training"]["manifest_path"] = str(tmp_path / "stale.json")
    training_config.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="official splitter output"):
        training.run_fixed(training_config, tmp_path / "not-created", tracking=False)


def test_official_workflow_uses_vm1_and_real_entrypoint():
    workflow = yaml.safe_load(Path(".github/workflows/training.yml").read_text())
    job = workflow["jobs"]["train"]
    assert job["runs-on"] == ["self-hosted", "linux", "vm1"]
    assert job["steps"][0]["with"]["lfs"] is True
    steps = "\n".join(step.get("run", "") for step in job["steps"])
    assert "-m src.models.train --mode fixed" in steps
    assert "EXPERIMENT_NAME" not in steps
    assert '--promotion "$PROMOTION"' in steps and '--profile "$PROFILE"' in steps
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert inputs["promotion"]["default"] == "dry-run"
    assert inputs["profile"]["default"] == "smoke"
    # Only an applied promotion on main reaches VM2; dry-run never deploys.
    deploy = workflow["jobs"]["deploy"]["if"]
    assert "inputs.promotion == 'apply'" in deploy
    assert "github.ref == 'refs/heads/main'" in deploy
    assert "needs.train.outputs.promoted == 'true'" in deploy
    assert "inputs.promotion != 'apply'" in job["if"]
    assert "deploy_model.sh" not in steps
    unchanged = next(
        s for s in job["steps"] if s.get("name", "").startswith("Confirm champion")
    )
    assert unchanged["if"] == "inputs.promotion != 'apply'"
    # The smoke profile reads its own, smaller RAM limit; the host check stays.
    limits = next(
        s for s in job["steps"] if s.get("name") == "Read configured resource limits"
    )
    assert limits["env"]["PROFILE"] == "${{ inputs.profile }}"
    assert '"smoke_container_memory_mb"' in limits["run"]
    assert "CONTAINER_MEMORY_MB + HOST_RESERVE_MB" in steps
    fixed = yaml.safe_load(Path("configs/config.yaml").read_text())["training"]["fixed"]
    assert 0 < fixed["smoke_container_memory_mb"] <= fixed["container_memory_mb"]
    # DVC needs a user name, and the runner's uid has no passwd entry in the image.
    dvc = next(s for s in job["steps"] if "dvc repro" in s.get("run", ""))
    assert '--user "$(id -u):$(id -g)"' in dvc["run"]
    assert '-e USER="$(id -un)"' in dvc["run"]
    # Every run pushes its exact image to GHCR, on any branch, and names it on
    # the MLflow run; only then does the job remove the local copies.
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    login = next(s for s in job["steps"] if "docker/login-action" in s.get("uses", ""))
    assert login["with"]["registry"] == "ghcr.io"
    build = next(
        s
        for s in job["steps"]
        if s.get("name") == "Build training image and keep it in GHCR"
    )
    assert job["steps"].index(login) < job["steps"].index(build)
    assert 'docker push "$ref"' in build["run"]
    assert "org.opencontainers.image.ref.name=$GITHUB_REF_NAME" in build["run"]
    assert steps.count('-e GIT_BRANCH="$GITHUB_REF_NAME"') == 2
    assert "$GITHUB_SHA-$GITHUB_RUN_ID" in build["run"]
    names = (
        "TRAINING_IMAGE",
        "TRAINING_IMAGE_DIGEST",
        "TRAINING_IMAGE_ID",
        "TRAINING_BASE_IMAGE",
        "TRAINING_LOCK_SHA256",
    )
    for name in names:
        assert f"{name}=" in build["run"]
        assert len(re.findall(rf"-e {name}\b", steps)) == 2
    cleanup = next(
        s for s in job["steps"] if s.get("name") == "Remove the training image"
    )
    assert cleanup["if"] == "always()" and "docker image rm" in cleanup["run"]
    assert "docker push" not in cleanup["run"]
    assert job["steps"][-1] is cleanup


def test_smoke_profile_limits_days_and_never_promotes(training_config, tmp_path):
    days = pd.date_range("2022-08-01", "2023-06-30")
    bounds = list(
        map(pd.Timestamp, ["2022-08-08", "2022-11-25", "2023-02-15", "2023-07-01"])
    )
    kept = training.limit_days(days, bounds, 2)
    assert list(kept.strftime("%Y-%m-%d")) == [
        "2022-08-08",
        "2022-08-09",
        "2022-11-25",
        "2022-11-26",
        "2023-02-15",
        "2023-02-16",
    ]
    with pytest.raises(ValueError, match="smoke run cannot apply"):
        training.run_fixed(
            training_config,
            tmp_path / "x",
            tracking=False,
            profile="smoke",
            promotion="apply",
        )
    assert not (tmp_path / "x").exists()
    with pytest.raises(SystemExit):
        training.main(
            [
                "--config",
                str(training_config),
                "--mode",
                "fixed",
                "--profile",
                "smoke",
                "--promotion",
                "apply",
                "--no-tracking",
            ]
        )
    with pytest.raises(SystemExit):
        training.main(
            [
                "--config",
                str(training_config),
                "--mode",
                "fixed",
                "--no-promote",
                "--promotion",
                "apply",
                "--no-tracking",
            ]
        )


@pytest.mark.parametrize(
    "promotion,incumbent_score,expected,would",
    [
        ("disabled", 0.4, False, None),
        ("dry-run", 0.4, False, True),
        ("dry-run", 0.5, False, False),
        ("apply", 0.5, False, False),
        ("apply", 0.4, True, True),
    ],
)
def test_registration_can_stage_without_touching_champion(
    tmp_path,
    monkeypatch,
    promotion,
    incumbent_score,
    expected,
    would,
):
    """Use a fake registry only. No test can contact the VM1 Registry."""
    aliases = []
    state = {"champion": "4"}

    def alias(name, label, value):
        aliases.append((name, label, value))
        state[label] = value

    fake = SimpleNamespace(
        get_registered_model=lambda name: SimpleNamespace(aliases=dict(state)),
        log_artifacts=lambda *args: None,
        create_model_version=lambda *args, **kwargs: SimpleNamespace(
            status="READY", version="5"
        ),
        set_registered_model_alias=alias,
        get_model_version=lambda *args: SimpleNamespace(
            run_id="incumbent",
            tags={"training_strategy": "fixed", "bundle_sha256": "synthetic"},
        ),
        download_artifacts=lambda *args: str(tmp_path),
        get_model_version_by_alias=lambda name, label: SimpleNamespace(
            version=state[label]
        ),
        set_model_version_tag=lambda *args: None,
    )
    evaluated = []
    monkeypatch.setattr(tracking.artifacts, "verify_bundle", lambda *a: None)
    monkeypatch.setattr(tracking, "MlflowClient", lambda: fake)
    monkeypatch.setattr(tracking.mlflow, "set_experiment", lambda *a: None)
    for name in (
        "set_tags",
        "log_params",
        "log_metrics",
        "log_artifact",
        "log_artifacts",
        "log_text",
        "log_dict",
        "log_metric",
        "set_tag",
    ):
        monkeypatch.setattr(tracking.mlflow, name, lambda *a: None)

    class Run:
        info = SimpleNamespace(
            run_id="synthetic", artifact_uri="mlflow-artifacts:/synthetic"
        )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(tracking.mlflow, "start_run", lambda **kw: Run())
    saved = []
    monkeypatch.setattr(
        tracking.mlflow.pyfunc,
        "save_model",
        lambda *a, **kw: saved.append(
            [p.is_symlink() for p in Path(kw["artifacts"]["bundle"]).rglob("*")]
        ),
    )
    # DVC's symlink cache: the bundle's files link to a cache outside it.
    bundle, cache = tmp_path / "bundle", tmp_path / "dvc-cache"
    bundle.mkdir()
    cache.mkdir()
    (bundle / "frozen.json").symlink_to(cache / "frozen")
    (cache / "frozen").write_text(
        json.dumps(
            {
                "features": ["a"],
                "sampling_features": ["a"],
                "trial": 66,
                "parameters": {"xgb": {}, "class_weight": "balanced"},
            }
        )
    )
    config = {
        "mlflow": {"registered_model_name": "synthetic-only"},
        "training": {
            "seed": 42,
            "fixed": {
                "experiment_name": "synthetic",
                "threads": 1,
                "sampling_boundaries": ["2022-08-08", "2023-07-01"],
                "winner_config": "synthetic.yaml",
            },
        },
    }
    (tmp_path / "samples").mkdir()
    report = {
        "validation_sha256": "synthetic",
        "train_sha256": "synthetic",
        "frozen_sha256": "synthetic",
        "train_rows": 10,
        "eligible": 200,
        "provenance": {"git_commit": None},
        "feature_semantics": "synthetic",
        "fit": {"seconds": 1.0},
        "stages": {"fitting": {"seconds": 1.0, "rss_peak_bytes": 1}},
        "validation": {
            "macro_f1": 0.45,
            "dummy_macro_f1": 0.2,
            "accuracy": 0.5,
            "balanced_accuracy": 0.5,
            "log_loss": 1.0,
            "support": 3,
            "class_order": ["on_time"],
            "per_class": {
                "on_time": {"precision": 1, "recall": 1, "f1": 1, "support": 3}
            },
            "confusion_matrix": [[3]],
            "population_sha256": "same",
        },
    }
    result = tracking.register_fixed_candidate(
        config,
        tmp_path,
        bundle,
        "synthetic",
        report,
        lambda path: evaluated.append(path)
        or {"macro_f1": incumbent_score, "population_sha256": "same"},
        promotion=promotion,
    )
    assert result["promoted"] is expected
    assert saved == [[False]]
    assert aliases[0] == ("synthetic-only", "staging", "5")
    assert state["champion"] == ("5" if expected else "4")
    if promotion == "disabled":
        assert not evaluated and "comparison" not in result
    else:
        # The champion was scored on the candidate's population.
        assert evaluated and result["comparison"]["would_promote"] is would
        assert result["comparison"]["champion_version"] == "4"
    if promotion == "dry-run":
        assert [a for a in aliases if a[1] == "champion"] == []
        assert result["reason"].startswith("Dry-run")


def test_experimental_entrypoint_delegates_the_original_pipeline(tmp_path, monkeypatch):
    from src.models import experimental

    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(config))
    events = []

    def experiment(parameters, prepared, cache, manifest, airports):
        def run(stop, folds, step_only):
            events.append(("baseline", stop, folds, step_only))
            cache.mkdir(parents=True)
            (cache / "run.json").write_text(json.dumps({"configuration": {"seed": 42}}))

        return SimpleNamespace(run=run)

    modules = {
        "optuna": SimpleNamespace(),
        "src.models.experimental.temporal": SimpleNamespace(
            configuration=lambda path: {"seed": 42},
            prepare=lambda *a: events.append(("prepare",)),
            TemporalExperiment=experiment,
        ),
        "src.models.experimental.rankings": SimpleNamespace(
            run_rankings=lambda fold, *a: events.append(("ranking", fold)),
        ),
        "src.models.experimental.study": SimpleNamespace(
            run_joint_search=lambda args: events.append(("optimize", args.trials)),
            run_refit=lambda args: events.append(("refit", args.study.name)),
        ),
    }
    monkeypatch.setattr(experimental, "import_module", modules.__getitem__)
    monkeypatch.setattr("src.data.temporal_split.build_splits", lambda *a: None)
    result = training.main(
        [
            "--config",
            str(path),
            "--mode",
            "experimental",
            "--output-dir",
            str(tmp_path / "workspace"),
            "--no-tracking",
        ]
    )
    assert result["stages"] == ["prepare", "baseline", "ranking", "optimize", "refit"]
    assert events == [
        ("prepare",),
        ("baseline", 0, [0, 1, 2], True),
        ("ranking", 1),
        ("ranking", 2),
        ("optimize", 100),
        ("refit", "study"),
    ]
    with pytest.raises(ValueError, match="must follow"):
        experimental.run_experimental(config, path, ["refit", "prepare"])


def test_original_colab_algorithms_preserved():
    import ast
    import zipfile

    def normalized_function(source, name):
        node = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )

        class WithoutImports(ast.NodeTransformer):
            def visit_Import(self, node):
                return None

            def visit_ImportFrom(self, node):
                return None

        node = WithoutImports().visit(node)
        node.name = "function"
        for call in ast.walk(node):
            if isinstance(call, ast.Call):
                call.keywords = [k for k in call.keywords if k.arg != "study_name"]
        node.body = [
            n for n in node.body if not isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        return ast.dump(node, include_attributes=False)

    historical = yaml.safe_load(Path("configs/config.yaml").read_text())["mlflow"][
        "historical_import"
    ]
    sources = historical["archive_sources"]
    base = Path(historical["base_archive"])
    overlay = Path(historical["overlay_archive"])
    if not base.exists() or not overlay.exists():
        pytest.skip("Original Colab archives are local audit evidence")
    with zipfile.ZipFile(base) as archive:
        # The original module now lives, function by function, in coreset.py.
        original = ast.parse(archive.read("src/models/leverage_sampling.py"))
        for node in original.body:
            if isinstance(node, ast.FunctionDef):
                assert normalized_function(
                    ast.unparse(node), node.name
                ) == normalized_function(
                    Path("src/models/coreset.py").read_text(), node.name
                )
        for function in ("ranked", "train_rankings"):
            assert normalized_function(
                archive.read("src/models/feature_rankings.py"), function
            ) == normalized_function(
                Path("src/models/experimental/rankings.py").read_text(),
                function,
            )
        assert normalized_function(
            archive.read(sources["temporal"]), "temporal_plan"
        ) == normalized_function(
            Path("src/models/experimental/temporal.py").read_text(),
            "temporal_plan",
        )
    with zipfile.ZipFile(overlay) as archive:
        # The joint search now runs through src.models.experiments.optimize; its
        # space is YAML and is checked by
        # test_yaml_search_spaces_reproduce_original_optuna_sampling.
        assert normalized_function(
            archive.read(sources["refit"]), "run"
        ) == normalized_function(
            Path("src/models/experimental/study.py").read_text(), "run_refit"
        )
        assert normalized_function(
            archive.read(sources["progressive"]), "fit"
        ) == normalized_function(
            Path("src/models/factory.py").read_text(),
            "fit_precomputed",
        )


def test_incremental_supplement_matches_original_colab(tmp_path):
    import ast
    import zipfile

    import pyarrow.parquet as pq

    from src.features.flightsense import RATE_KEYS
    from src.features.selection_dataset import RATES_INPUT
    from src.models import artifacts, coreset

    historical = yaml.safe_load(Path("configs/config.yaml").read_text())["mlflow"][
        "historical_import"
    ]
    archive_path = Path(historical["overlay_archive"])
    if not archive_path.exists():
        pytest.skip("Original Colab archive is local audit evidence")
    with zipfile.ZipFile(archive_path) as archive:
        original = ast.parse(archive.read(historical["archive_sources"]["refit"]))
    functions = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"mature", "take_rows", "supplement"}
    ]
    names = [f"f{i}" for i in range(25)]
    namespace = {
        "np": np,
        "pq": pq,
        "Path": Path,
        "CLASSES": CLASSES,
        "RATE_KEYS": RATE_KEYS,
        "RATES_INPUT": RATES_INPUT,
        "artifacts": artifacts,
        "FoldData": coreset.FoldData,
        "class_quotas": coreset.class_quotas,
        "leverage_bases": coreset.leverage_bases,
        "sampled_positions": coreset.sampled_positions,
        "TOP25": "synthetic",
        "read_json": lambda path: {"features": names},
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), "original_colab", "exec"),
        namespace,
    )
    frame = pd.DataFrame(
        np.random.default_rng(42).normal(size=(180, 25)), columns=names
    )
    frame["delay_severity"] = np.tile([0, 1, 2], 60)
    frame["prediction_at"] = pd.Timestamp("2022-01-03T08:00Z")
    frame["outcome_available"] = pd.Timestamp("2022-01-03T12:00Z")
    frame["ORIGIN"], frame["DEST"], frame["OP_UNIQUE_CARRIER"] = "JFK", "LAX", "AA"
    source, initial = tmp_path / "2022-01-03.parquet", tmp_path / "initial.parquet"
    frame.to_parquet(source, index=False)
    frame.iloc[:9].to_parquet(initial, index=False)
    args = ([source], [initial], [], pd.Timestamp("2022-02-01", tz="UTC"), 180)
    reference, reference_total = namespace["supplement"](
        *args,
        tmp_path / "reference",
        {"seed": 42, "batch_size": 32},
    )
    actual, actual_total = coreset.supplement(
        *args,
        tmp_path / "current",
        {"seed": 42, "batch_size": 32},
        sampling_features=names,
    )
    assert actual_total == reference_total == 360
    np.testing.assert_array_equal(
        np.load(tmp_path / "reference/indices.npy"),
        np.load(tmp_path / "current/indices.npy"),
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(actual[-1]), pd.read_parquet(reference[-1])
    )


def test_historical_serialized_model_imports_resolve():
    import importlib

    historical = yaml.safe_load(Path("configs/config.yaml").read_text())[
        "compatibility"
    ]["script_modules"]
    for name, entry in historical.items():
        if not entry["symbols"]:
            continue
        old_symbol, current_symbol = next(iter(entry["symbols"].items()))
        assert getattr(importlib.import_module(name), old_symbol) is getattr(
            importlib.import_module(entry["module"]),
            current_symbol,
        )


def test_fixed_training_does_not_load_experimental_or_script_code():
    """Operational retraining imports neither the Colab research code nor scripts."""
    import subprocess
    import sys

    probe = (
        "import sys, src.models.train; "
        "bad = sorted(m for m in sys.modules if m.startswith("
        "('src.models.experimental', 'optuna', 'scripts'))); "
        "print(bad); sys.exit(bool(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _original_joint_search(trial, options):
    """Hard-coded Colab space, kept here only to prove the YAML reproduces it."""
    window_set = trial.suggest_categorical("windows", list(options))
    return {
        "k": trial.suggest_int("k", 5, options[window_set]),
        "windows": window_set,
        "class_weight": trial.suggest_categorical(
            "class_weight", ["uniform", "balanced"]
        ),
        "xgb": {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30),
            "subsample": trial.suggest_float("subsample", 0.6, 1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-05, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-05, 10, log=True),
        },
    }


def _original_hyperparameters(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 75, 400, step=25),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 16, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
    }


def _score(candidate):
    xgb = candidate["xgb"]
    return xgb["max_depth"] / 10 + xgb["subsample"] + candidate.get("k", 0) / 1000


def test_yaml_search_spaces_reproduce_original_optuna_sampling():
    optuna = pytest.importorskip("optuna")
    from src.models.experiments import optimize

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spaces = yaml.safe_load(Path("configs/experimental_optimization.yaml").read_text())[
        "search_spaces"
    ]
    options = {"1h": 30, "1h+6h": 60, "6h": 12}
    reference = {
        "k": 200,
        "windows": "1h+6h",
        "class_weight": "uniform",
        "xgb": {"max_depth": 6, "subsample": 1.0, "extra": 1},
    }

    def sampler():
        return optuna.samplers.TPESampler(seed=42)

    # Joint search: the original enqueued reference trial, then TPE trials.
    original = optuna.create_study(direction="maximize", sampler=sampler())
    original.enqueue_trial({}, user_attrs={"reference": True})
    expected = []

    def objective(trial):
        if trial.user_attrs.get("reference"):
            candidate = reference
        else:
            candidate = _original_joint_search(trial, options)
        expected.append(candidate)
        return _score(candidate)

    original.optimize(objective, n_trials=14)
    actual = []

    def evaluate(trials, candidates):
        actual.extend(candidates)
        return [_score(c) for c in candidates]

    study = optimize(
        optuna.create_study(direction="maximize", sampler=sampler()),
        spaces["joint"],
        reference,
        evaluate,
        14,
        context={
            "window_sets": list(options),
            "window_limit": lambda candidate: options[candidate["windows"]],
        },
        enqueue_base=True,
    )
    assert actual == expected
    assert [list(c) for c in actual] == [list(c) for c in expected]
    assert study.trials[0].user_attrs["configuration"] == reference
    assert "extra" not in actual[1]["xgb"]

    # Temporal step 8: batches asked together, xgb replaced on the winner.
    original = optuna.create_study(direction="maximize", sampler=sampler())
    best = {"k": 25, "class_weight": "balanced", "xgb": {"max_depth": 4}}
    expected = []
    while len(original.trials) < 11:
        asked = [original.ask() for _ in range(min(4, 11 - len(original.trials)))]
        batch = [{**best, "xgb": _original_hyperparameters(t)} for t in asked]
        expected.extend(batch)
        for trial, candidate in zip(asked, batch):
            original.tell(trial, _score(candidate))
    actual = []
    optimize(
        optuna.create_study(direction="maximize", sampler=sampler()),
        spaces["hyperparameters"],
        best,
        evaluate,
        11,
        batch=4,
    )
    assert actual == expected


def test_optimize_resumes_a_stored_study_and_fails_broken_trials(tmp_path):
    optuna = pytest.importorskip("optuna")
    from src.models.experiments import optimize

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = {"xgb.max_depth": {"type": "int", "low": 2, "high": 4}}
    base = {"k": 3, "xgb": {"max_depth": 6}}
    storage = f"sqlite:///{(tmp_path / 'study.sqlite3').as_posix()}"

    def study():
        return optuna.create_study(
            study_name="s",
            storage=storage,
            direction="maximize",
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=1),
        )

    def evaluate(trials, candidates):
        return [c["xgb"]["max_depth"] for c in candidates]

    def broken(trials, candidates):
        raise RuntimeError("fold failed")

    optimize(study(), space, base, evaluate, 2, enqueue_base=True)
    with pytest.raises(RuntimeError, match="fold failed"):
        optimize(study(), space, base, broken, 4, enqueue_base=True)
    resumed = optimize(study(), space, base, evaluate, 4, enqueue_base=True)
    states = optuna.trial.TrialState
    complete = resumed.get_trials(states=(states.COMPLETE,))
    assert len(complete) == 4
    assert len(resumed.get_trials(states=(states.FAIL,))) == 1
    assert [t.user_attrs.get("reference", False) for t in complete] == [
        True,
        False,
        False,
        False,
    ]
    assert complete[0].value == 6
    assert all(2 <= t.params["max_depth"] <= 4 for t in complete[1:])
