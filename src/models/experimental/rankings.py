"""Train-only multiclass rankings and a bounded-memory ReliefF approximation."""

import numpy as np
from scipy.spatial.distance import cdist


def ranked(names, scores):
    return [
        {"feature": str(names[i]), "score": float(scores[i])}
        for i in sorted(range(len(names)), key=lambda i: (-scores[i], i))
    ]


def train_rankings(
    batches, names, categorical, classes, relieff, seed, *, fisher_ranking=None
):
    """Use all rows for Fisher. Sample only the ReliefF reference and neighbor sets."""
    width = len(names)
    shape = (classes, width)
    count, total, square = (np.zeros(shape) for _ in range(3))
    minima, maxima = np.full(width, np.inf), np.full(width, -np.inf)
    class_rows = np.zeros(classes, dtype=np.int64)
    reservoirs = [np.empty((0, width), dtype=np.float32) for _ in range(classes)]
    priority = [np.empty(0) for _ in range(classes)]
    rng = np.random.default_rng(seed)
    capacity = (
        relieff["references_per_class"] + relieff["candidates_per_class"]
        if relieff
        else 0
    )
    for X, y in batches:
        for cls in range(classes):
            block = X[y == cls]
            if not len(block):
                continue
            class_rows[cls] += len(block)
            count[cls] += np.isfinite(block).sum(axis=0)
            total[cls] += np.nansum(block, axis=0, dtype=np.float64)
            square[cls] += np.einsum(
                "ij,ij->j", np.nan_to_num(block), np.nan_to_num(block), dtype=np.float64
            )
            minima = np.minimum(minima, np.fmin.reduce(block, axis=0, initial=np.inf))
            maxima = np.maximum(maxima, np.fmax.reduce(block, axis=0, initial=-np.inf))
            if not capacity:
                continue
            random_keys = rng.random(len(block))
            keep = np.argpartition(random_keys, min(capacity, len(block)) - 1)[
                :capacity
            ]
            keys = np.concatenate((priority[cls], random_keys[keep]))
            data = np.concatenate((reservoirs[cls], block[keep]))
            order = np.argsort(keys, kind="stable")[:capacity]
            reservoirs[cls], priority[cls] = data[order], keys[order]
    if relieff and (class_rows < 2).any():
        raise ValueError("ReliefF needs at least two training flights per class")
    centroids = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    all_count = count.sum(axis=0)
    usable = (all_count > 0) & ((minima < maxima) | (all_count < class_rows.sum()))
    means = np.divide(
        total.sum(axis=0), all_count, out=np.zeros(width), where=all_count > 0
    )
    candidates_names = np.asarray(names)[usable]
    if fisher_ranking is None:
        between = (count * (centroids - means) ** 2).sum(axis=0)
        within = np.maximum(0, (square - total * centroids).sum(axis=0))
        fisher = np.divide(between, np.maximum(within, 1e-12))
        fisher_ranking = ranked(candidates_names, fisher[usable])
    result = {
        "fisher": fisher_ranking,
        "unusable_features": np.asarray(names)[~usable].tolist(),
    }
    if not relieff:
        return result
    nominal = np.array([name in categorical for name in names])
    span = maxima - minima
    scale = np.where(np.isfinite(span) & (span > 0), span, 1)
    origin = np.where(np.isfinite(minima), minima, 0)

    def normalize(values):
        result = (np.where(np.isfinite(values), values, means) - origin) / scale
        result[:, nominal] = np.nan_to_num(values[:, nominal], nan=-1)
        return result

    references, candidates = [], []
    for reservoir in reservoirs:
        split = min(relieff["references_per_class"], max(1, len(reservoir) // 2))
        references.append(normalize(reservoir[:split]))
        candidates.append(normalize(reservoir[split:]))
    relief = np.zeros(width)
    priors = class_rows / class_rows.sum()
    for cls, refs in enumerate(references):
        for other, pool in enumerate(candidates):
            distance = cdist(refs[:, ~nominal], pool[:, ~nominal], metric="cityblock")
            if nominal.any():
                distance += (
                    cdist(refs[:, nominal], pool[:, nominal], metric="hamming")
                    * nominal.sum()
                )
            k = min(relieff["neighbors"], len(pool))
            neighbors = np.argpartition(distance, k - 1, axis=1)[:, :k]
            weight = -1 if other == cls else priors[other] / (1 - priors[cls])
            for row, near in zip(refs, neighbors):
                diffs = np.abs(pool[near] - row)
                diffs[:, nominal] = pool[near][:, nominal] != row[nominal]
                relief += priors[cls] * weight * diffs.mean(axis=0) / len(refs)
    return {
        **result,
        "relieff": ranked(candidates_names, relief[usable]),
        "relieff_sample": {
            "references_per_class": [len(values) for values in references],
            "candidates_per_class": [len(values) for values in candidates],
        },
    }


METHODS = ("fisher", "relieff", "mutual_information", "total_gain")


def run_rankings(index, prepared, cache, config):
    from pathlib import Path

    import xgboost as xgb
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.impute import SimpleImputer
    from threadpoolctl import threadpool_limits

    from src.data.preprocessor import CLASSES
    from src.models import artifacts
    from src.models.artifacts import configuration, key, read_json, resume_json
    from src.models.coreset import FoldData
    from src.models.evaluation import evaluate_precomputed as evaluate
    from src.models.evaluation import measure
    from src.models.experimental.temporal import worker_limits
    from src.models.factory import fit_precomputed as fit

    folder = cache / "exactness" / f"fold-{index}"
    marker = folder / "00-baseline" / "winner.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Falta a baseline concluída: {marker}")
    baseline = read_json(marker)["winner"]
    candidate = baseline["candidate"]
    if (
        candidate["fraction"],
        candidate["balance"],
        candidate["class_weight"],
        candidate["half_life"],
        candidate["group"],
        candidate["ranking"],
    ) != (0.05, 0.0, "uniform", None, "all", None):
        raise ValueError(f"Fold {index}: esperava a baseline original de 5%.")
    _, threads = worker_limits(
        config, baseline["train_rows"], len(baseline["features"]), 1
    )
    out = cache / "progressive5" / f"fold-{index}"
    out.mkdir(parents=True, exist_ok=True)
    resume_json(
        out / "inputs.json",
        {
            "baseline": artifacts.file_identity(marker)["sha256"],
            "seed": config["seed"],
            "device": config["device"],
            "xgboost": xgb.__version__,
        },
    )
    names = baseline["features"]
    sample_id = baseline["selection"]["sample_id"]
    train_dir = cache / "features" / sample_id
    boundary, end = baseline["score_window"]
    plan = read_json(prepared / "prepared.json")
    train = sorted(train_dir.glob("????-??-??.parquet"))
    validation = [
        cache / "features" / "validation" / f"{day}.parquet"
        for day in plan["days"]
        if boundary <= day <= end
    ]
    transform = cache / "transforms" / key([sample_id, boundary])
    required = [
        transform / "transform.json",
        *(p for path in train + validation for p in (path, path.with_suffix(".json"))),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if not train or not validation or missing:
        raise FileNotFoundError(f"Fold {index}: cache incompleta. {missing[:3]}")
    original = read_json(prepared / "datasets" / "catalog.json")["original"]
    paths = {method: out / f"{method}.json" for method in METHODS}
    sizes = list(range(50, min(500, len(names)) + 1, 50)) or [min(500, len(names))]
    with threadpool_limits(limits=threads):
        fold = FoldData(
            train,
            validation,
            original,
            transform,
            config["batch_size"],
            freeze_at=boundary,
        )
        if fold.train_rows != baseline["train_rows"]:
            raise ValueError(f"Fold {index}: o número de voos difere da baseline.")
        if any((not path.exists() for path in paths.values())):
            print(
                f"fold-{index} · a carregar cache 5% e calcular rankings pendentes",
                flush=True,
            )
            fold.load_into_ram(names, training_only=True)
        if not paths["fisher"].exists() or not paths["relieff"].exists():
            relief = configuration(Path("configs/feature_selection.yaml"))["relieff"]
            with measure("cpu") as cost:
                rankings = train_rankings(
                    fold.stream(names, True),
                    names,
                    fold.categorical,
                    len(CLASSES),
                    relief,
                    config["seed"],
                )
            for method in ("fisher", "relieff"):
                if not paths[method].exists():
                    artifacts.write_json(
                        paths[method], {"ranking": rankings[method], "fit": cost}
                    )
        if not paths["mutual_information"].exists():
            with measure("cpu") as cost:
                X, y = fold.resident[True]
                rng = np.random.default_rng(config["seed"])
                rows = rng.choice(len(y), min(len(y), config["mi_rows"]), replace=False)
                encoded = SimpleImputer(
                    strategy="most_frequent", keep_empty_features=True
                ).fit_transform(X[rows])
                scores = mutual_info_classif(
                    encoded,
                    y[rows],
                    discrete_features=[n in fold.categorical for n in names],
                    random_state=config["seed"],
                    n_jobs=1,
                )
                del X, y, encoded
            artifacts.write_json(
                paths["mutual_information"],
                {"ranking": ranked(names, scores), "fit": cost},
            )
        if not paths["total_gain"].exists():
            model, cost = fit(fold, names, candidate, config, threads)
            gains = (
                model.named_steps["model"]
                .get_booster()
                .get_score(importance_type="total_gain")
            )
            artifacts.write_json(
                paths["total_gain"],
                {
                    "ranking": ranked(
                        names, [gains.get(f"f{i}", 0) for i in range(len(names))]
                    ),
                    "fit": cost,
                },
            )
            del model
        jobs = {}
        for method, path in paths.items():
            ranking = [entry["feature"] for entry in read_json(path)["ranking"]]
            for k in sorted({min(k, len(ranking)) for k in sizes} - {0}):
                jobs[method, k] = ranking[:k]

        def result_path(method, k):
            return out / (
                f"top-{k:03}.json"
                if method == "total_gain"
                else f"{method}-{k:03}.json"
            )

        pending = {
            job: selected
            for job, selected in jobs.items()
            if not result_path(*job).exists()
        }
        if pending:
            columns = list(
                dict.fromkeys((n for selected in pending.values() for n in selected))
            )
            fold.resident = None
            fold.load_into_ram(columns)
            for (method, k), selected in pending.items():
                model, cost = fit(fold, selected, candidate, config, threads)
                metrics, resources = evaluate(model, fold, selected, config["device"])
                artifacts.write_json(
                    result_path(method, k),
                    {
                        "k": k,
                        "features": selected,
                        "metrics": metrics,
                        "fit": cost,
                        "evaluation": resources,
                    },
                )
                print(
                    f"fold-{index} · {method} · top-{k} · Macro-F1 {metrics['macro_f1']:.6f}",
                    flush=True,
                )
                del model
    trials = [
        dict(
            k=len(names),
            method="baseline",
            reference=True,
            metrics=baseline["metrics"],
            fit=baseline["fit"],
        )
    ]
    trials += [
        dict(read_json(result_path(method, k)), method=method) for method, k in jobs
    ]
    best = max(trials, key=lambda row: (row["metrics"]["macro_f1"], -row["k"]))
    artifacts.write_json(
        out / "summary.json", {"fold": index, "trials": trials, "best": best}
    )
