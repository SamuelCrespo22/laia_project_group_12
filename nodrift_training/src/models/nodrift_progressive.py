"""Progressive Total Gain on a completed No-Drift baseline cache."""

import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

from scripts.evaluate_top25_cvtt import read_json, resume_json
from src.data.preprocessor import CLASSES
from src.models import artifacts
from src.models.evaluation import EvaluationAccumulator
from src.models.factory import build_pipeline
from src.models.feature_rankings import ranked, train_rankings
from src.models.feature_selection import FoldData
from src.models.nodrift import configuration, key, worker_limits
from src.models.resources import measure
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer

METHODS = ("fisher", "relieff", "mutual_information", "total_gain")


def evaluate(model, fold, names, device):
    accumulator = EvaluationAccumulator(CLASSES)
    order = np.asarray(CLASSES)
    scores, labels = [], []
    with measure(device) as resources:
        for X, y in fold.stream(names, training=False):
            probabilities = model.predict_proba(X).astype(np.float64)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            accumulator.update(order[y], order[probabilities.argmax(axis=1)], probabilities)
            scores.append(probabilities.astype(np.float32))
            labels.append(y)
        p, y = np.concatenate(scores), np.concatenate(labels)
        metrics = accumulator.result()
        metrics["macro_roc_auc_ovr"] = (
            float(roc_auc_score(y, p, labels=np.arange(len(CLASSES)), multi_class="ovr"))
            if len(np.unique(y)) == len(CLASSES) else None
        )
    return metrics, resources


def fit(fold, names, candidate, config, threads):
    matrix, labels = fold.resident[True]
    if names != fold.resident_names:
        matrix = np.ascontiguousarray(matrix[:, [fold.column_positions[n] for n in names]])
    model = build_pipeline(
        xgb.XGBClassifier(
            **candidate["xgb"], objective="multi:softprob", num_class=len(CLASSES),
            random_state=config["seed"], device=config["device"], n_jobs=threads, tree_method="hist",
        ),
        {"features": {"mode": "precomputed", "columns": list(range(len(names)))}}, None,
    )
    with measure(config["device"]) as resources:
        if candidate.get("class_weight") == "balanced":
            counts = np.bincount(labels, minlength=len(CLASSES))
            weights = (len(labels) / (len(CLASSES) * counts))[labels]
            model.fit(matrix, labels, model__sample_weight=weights)
        else:
            model.fit(matrix, labels)
    return model, resources


def run_fold(index, prepared, cache, config):
    folder = cache / "exactness" / f"fold-{index}"
    marker = folder / "00-baseline" / "winner.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Falta a baseline concluída: {marker}")
    baseline = read_json(marker)["winner"]
    candidate = baseline["candidate"]
    if (candidate["fraction"], candidate["balance"], candidate["class_weight"],
        candidate["half_life"], candidate["group"], candidate["ranking"]) != (
            0.05, 0.0, "uniform", None, "all", None
    ):
        raise ValueError(f"Fold {index}: esperava a baseline original de 5%.")
    _, threads = worker_limits(config, baseline["train_rows"], len(baseline["features"]), 1)
    out = cache / "progressive5" / f"fold-{index}"
    out.mkdir(parents=True, exist_ok=True)
    resume_json(out / "inputs.json", {
        "baseline": artifacts.file_identity(marker)["sha256"], "seed": config["seed"],
        "device": config["device"], "xgboost": xgb.__version__,
    })
    names = baseline["features"]
    sample_id = baseline["selection"]["sample_id"]
    train_dir = cache / "features" / sample_id
    boundary, end = baseline["score_window"]
    plan = read_json(prepared / "prepared.json")
    train = sorted(train_dir.glob("????-??-??.parquet"))
    validation = [cache / "features" / "validation" / f"{day}.parquet"
                  for day in plan["days"] if boundary <= day <= end]
    transform = cache / "transforms" / key([sample_id, boundary])
    required = [transform / "transform.json", *(p for path in train + validation
                for p in (path, path.with_suffix(".json")))]
    missing = [str(path) for path in required if not path.is_file()]
    if not train or not validation or missing:
        raise FileNotFoundError(f"Fold {index}: cache incompleta. {missing[:3]}")
    original = read_json(prepared / "datasets" / "catalog.json")["original"]
    paths = {method: out / f"{method}.json" for method in METHODS}
    sizes = list(range(50, min(500, len(names)) + 1, 50)) or [min(500, len(names))]
    with threadpool_limits(limits=threads):
        fold = FoldData(train, validation, original, transform, config["batch_size"], freeze_at=boundary)
        if fold.train_rows != baseline["train_rows"]:
            raise ValueError(f"Fold {index}: o número de voos difere da baseline.")
        if any(not path.exists() for path in paths.values()):
            print(f"fold-{index} · a carregar cache 5% e calcular rankings pendentes", flush=True)
            fold.load_into_ram(names, training_only=True)
        if not paths["fisher"].exists() or not paths["relieff"].exists():
            relief = configuration(Path("configs/feature_selection.yaml"))["relieff"]
            with measure("cpu") as cost:
                rankings = train_rankings(fold.stream(names, True), names, fold.categorical,
                                          len(CLASSES), relief, config["seed"])
            for method in ("fisher", "relieff"):
                if not paths[method].exists():
                    artifacts.write_json(paths[method], {"ranking": rankings[method], "fit": cost})
        if not paths["mutual_information"].exists():
            with measure("cpu") as cost:
                X, y = fold.resident[True]
                rng = np.random.default_rng(config["seed"])
                rows = rng.choice(len(y), min(len(y), config["mi_rows"]), replace=False)
                encoded = SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit_transform(X[rows])
                scores = mutual_info_classif(
                    encoded, y[rows], discrete_features=[n in fold.categorical for n in names],
                    random_state=config["seed"], n_jobs=1,
                )
                del X, y, encoded
            artifacts.write_json(paths["mutual_information"], {"ranking": ranked(names, scores), "fit": cost})
        if not paths["total_gain"].exists():
            model, cost = fit(fold, names, candidate, config, threads)
            gains = model.named_steps["model"].get_booster().get_score(importance_type="total_gain")
            artifacts.write_json(paths["total_gain"], {
                "ranking": ranked(names, [gains.get(f"f{i}", 0) for i in range(len(names))]),
                "fit": cost,
            })
            del model
        jobs = {}
        for method, path in paths.items():
            ranking = [entry["feature"] for entry in read_json(path)["ranking"]]
            for k in sorted({min(k, len(ranking)) for k in sizes} - {0}):
                jobs[method, k] = ranking[:k]
        def result_path(method, k):
            return out / (f"top-{k:03}.json" if method == "total_gain" else f"{method}-{k:03}.json")
        pending = {job: selected for job, selected in jobs.items() if not result_path(*job).exists()}
        if pending:
            columns = list(dict.fromkeys(n for selected in pending.values() for n in selected))
            fold.resident = None
            fold.load_into_ram(columns)
            for (method, k), selected in pending.items():
                model, cost = fit(fold, selected, candidate, config, threads)
                metrics, resources = evaluate(model, fold, selected, config["device"])
                artifacts.write_json(result_path(method, k), {
                    "k": k, "features": selected, "metrics": metrics,
                    "fit": cost, "evaluation": resources,
                })
                print(f"fold-{index} · {method} · top-{k} · Macro-F1 {metrics['macro_f1']:.6f}", flush=True)
                del model
    trials = [dict(k=len(names), method="baseline", reference=True, metrics=baseline["metrics"], fit=baseline["fit"])]
    trials += [dict(read_json(result_path(method, k)), method=method) for method, k in jobs]
    best = max(trials, key=lambda row: (row["metrics"]["macro_f1"], -row["k"]))
    artifacts.write_json(out / "summary.json", {"fold": index, "trials": trials, "best": best})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "prepared", "cache"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--fold", type=int, action="append", required=True)
    args = parser.parse_args()
    config = configuration(args.config)
    config["seed"] = read_json(args.cache / "run.json")["configuration"]["seed"]
    for index in args.fold:
        run_fold(index, args.prepared, args.cache, config)


if __name__ == "__main__":
    main()
