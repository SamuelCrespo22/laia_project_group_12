"""YAML search spaces and staged native GridSearchCV on training folds."""

import copy
from collections import OrderedDict
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, ParameterSampler
from threadpoolctl import threadpool_limits

from src.data.preprocessor import CLASSES, load_config
from src.data.temporal_split import load_published_splits
from src.features.global_history import WINDOWS as GLOBAL_WINDOWS
from src.features.selection_dataset import prepare_days, prepare_months
from src.models import artifacts
from src.models.artifacts import read_json, resume_json
from src.models.factory import create_model
from src.models.feature_rankings import ranked


def apply_option(reference, family, value):
    result = copy.deepcopy(reference)
    if family == "normalization":
        result["scaling"] = value
    elif family == "imbalance":
        sampling = dict(value)
        method = sampling.pop("method")
        result.setdefault("params", {})["class_weight"] = sampling.pop(
            "class_weight", None
        )
        result["sampling"] = dict(
            sampling, method="passthrough" if method == "weights" else method
        )
    elif family.startswith("params."):
        result.setdefault("params", {})[family.removeprefix("params.")] = value
    elif family in (
        "outliers",
        "missing",
        "binning",
        "encoding",
        "engineering",
        "tsfresh",
        "selection",
    ):
        result.setdefault("features", {})[family] = copy.deepcopy(value)
    else:
        raise ValueError(f"Unknown experiment family: {family}")
    return result


def ablations(settings):
    reference = copy.deepcopy(settings["reference"])
    if not settings.get("families"):
        raise ValueError("Ablations need explicit families and a reference")
    experiments = [reference]
    for family, variants in settings["families"].items():
        for index, value in enumerate(variants):
            candidate = apply_option(reference, family, value)
            candidate["name"] = (
                f"{reference['name']}_{family.replace('.', '_')}_{index + 1}"
            )
            candidate["ablation_family"] = family
            experiments.append(candidate)
    return experiments


def rank(score):
    return (-score["cv_macro_f1"], score["cv_log_loss"])


def _default_spaces(model):
    return {
        "A": {
            "outliers": [
                {"method": "passthrough"},
                {"method": "zscore", "threshold": 3.0},
            ],
            "missing": [
                {"method": "simple", "strategy": "median"},
                {"method": "knn", "n_neighbors": 3},
            ],
            "normalization": ["standard", "robust", "minmax", "passthrough"],
            "binning": [
                {"enabled": False},
                {
                    "enabled": True,
                    "columns": ["DISTANCE"],
                    "n_bins": 5,
                    "encode": "onehot",
                },
            ],
            "encoding": ["passthrough", "onehot"],
            "engineering": [
                {"cyclic": False, "interactions": False},
                {"cyclic": True, "interactions": True},
            ],
        },
        "B": {
            "selection": [
                {"method": "passthrough"},
                {"method": "kbest", "k": 5},
                {"method": "percentile", "percentile": 50},
            ]
        },
        "C": {
            **(
                {"params.C": [0.1, 1.0, 10.0]}
                if model == "logistic"
                else {
                    "params.n_estimators": [50, 100],
                    "params.num_leaves": [15, 31],
                    "params.learning_rate": [0.05, 0.1],
                }
            ),
            "imbalance": [
                {"method": "weights", "class_weight": None},
                {"method": "weights", "class_weight": "balanced"},
                {"method": "over", "strategy": "auto"},
                {"method": "under", "strategy": "auto"},
            ],
        },
    }


def sequential(reference, settings, preprocessing, X, y, folds, seed, threads, record):
    """Native random candidates per stage; propagate configurations, never models."""
    current = copy.deepcopy(reference)
    stages = settings.get("stages", ["A", "B", "C"])
    if (
        not stages
        or len(set(stages)) != len(stages)
        or stages != sorted(stages)
        or set(stages) - {"A", "B", "C"}
    ):
        raise ValueError("Stages must be an ordered subset of A, B, C")
    allowed = {
        "A": {
            "outliers",
            "missing",
            "normalization",
            "binning",
            "encoding",
            "engineering",
            "tsfresh",
        },
        "B": {"selection"},
    }
    model = reference["model"]
    spaces = _default_spaces(model)
    chosen_score = None
    for stage in stages:
        space = settings.get("spaces", {}).get(stage, spaces[stage])
        if (
            not space
            or any(not isinstance(v, list) or not v for v in space.values())
            or (stage in allowed and set(space) - allowed[stage])
            or (
                stage == "C"
                and any(k != "imbalance" and not k.startswith("params.") for k in space)
            )
        ):
            raise ValueError(f"Invalid search space for stage {stage}")
        budget = settings.get("budget", 10)
        budget = budget.get(stage, 10) if isinstance(budget, dict) else budget
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("Search budget must be a positive integer")
        # Translate the YAML alternatives once. SearchCV receives native pipeline
        # step parameters; correlated options (e.g. engineering + column routing)
        # stay together in each parameter dictionary.
        candidates = [copy.deepcopy(current)]
        count = min(budget, len(ParameterGrid(space)))
        for parameters in ParameterSampler(space, n_iter=count, random_state=seed):
            candidate = copy.deepcopy(current)
            for family, value in parameters.items():
                candidate = apply_option(candidate, family, value)
            candidates.append(candidate)
        distributions = []
        base_pipeline = None
        for candidate in candidates:
            pipeline, _ = create_model(candidate, preprocessing, seed, threads, CLASSES)
            parameters = {name: [step] for name, step in pipeline.steps}
            distributions.append(parameters)
            # An imbalanced-learn pipeline also accepts passthrough sampling;
            # a sklearn pipeline cannot host a fit_resample-only step.
            if (
                base_pipeline is None
                or pipeline.named_steps["sampling"] != "passthrough"
            ):
                base_pipeline = pipeline
        # Include the incoming reference, so at least one valid candidate remains
        # even if every random alternative fails. sklearn handles cloning and CV.
        search = GridSearchCV(
            base_pipeline,
            distributions,
            scoring={
                "macro_f1": make_scorer(
                    f1_score,
                    labels=sorted(CLASSES),
                    average="macro",
                    zero_division=0,
                    pos_label=None,
                ),
                "neg_log_loss": "neg_log_loss",
            },
            cv=folds,
            refit=False,
            n_jobs=1,
            error_score=np.nan,
        )
        with threadpool_limits(limits=threads):
            search.fit(X, y)
        cv = search.cv_results_
        evaluations = []
        for index, params in enumerate(cv["params"]):
            candidate = candidates[index]
            f1 = float(cv["mean_test_macro_f1"][index])
            loss = float(-cv["mean_test_neg_log_loss"][index])
            entry = {
                "model": model,
                "stage": stage,
                "candidate": "reference" if index == 0 else index - 1,
                "config": copy.deepcopy(candidate),
            }
            if not np.isfinite([f1, loss]).all():
                record(
                    {
                        **entry,
                        "state": "failed",
                        "error": "Nonfinite SearchCV scores; see sklearn fit warnings",
                    }
                )
                continue
            result = {
                "cv_macro_f1": f1,
                "cv_log_loss": loss,
                "mean_fit_seconds": float(cv["mean_fit_time"][index]),
                "folds": [
                    {
                        "fold": fold,
                        "train_rows": len(a),
                        "validation_rows": len(b),
                        "train_end": str(X.iloc[a].FL_DATE.max()),
                        "validation_start": str(X.iloc[b].FL_DATE.min()),
                        "metrics": {
                            "macro_f1": float(cv[f"split{fold}_test_macro_f1"][index]),
                            "log_loss": float(
                                -cv[f"split{fold}_test_neg_log_loss"][index]
                            ),
                        },
                    }
                    for fold, (a, b) in enumerate(folds)
                ],
            }
            record({**entry, "state": "completed", **result})
            evaluations.append((candidate, result))
        if not evaluations:
            raise ValueError(f"No valid search candidates for stage {stage}")
        current, chosen_score = min(evaluations, key=lambda item: rank(item[1]))
    return current, chosen_score


EXPECTED = {1: 0.577839, 2: 0.554438}
EXPECTED_BASELINE = {1: 0.57691, 2: 0.554538}


class FrozenFold:

    def __init__(
        self,
        number,
        source,
        prepared,
        marker=None,
        train=None,
        transform=None,
        validation=None,
    ):
        from src.models.experiments import key

        self.number = number
        self.source = source
        self.marker = (
            marker
            or source / "exactness" / f"fold-{number}" / "00-baseline" / "winner.json"
        )
        report = read_json(self.marker)
        self.baseline = report.get("winner", report)
        row = self.baseline
        candidate = row["candidate"]
        self.names = row["features"]
        if (
            candidate["fraction"],
            candidate["balance"],
            candidate["group"],
            candidate["ranking"],
        ) != (0.05, 0.0, "all", None) or len(set(self.names)) != 435:
            raise ValueError(
                f"fold-{number}: esperava o coreset original de 5% e 435 features."
            )
        if candidate["class_weight"] != "uniform" or candidate["half_life"] is not None:
            raise ValueError(f"fold-{number}: a baseline tem pesos diferentes.")
        self.sample = row["selection"]["sample_id"]
        self.span = row["fit_window"]
        self.boundary, end = row["score_window"]
        plan = read_json(prepared / "prepared.json")
        if (
            plan["folds"][number]["V"] != row["score_window"]
            or self.span[1] >= self.boundary
        ):
            raise ValueError(f"fold-{number}: limites temporais incompatíveis.")
        self.train = (
            sorted((source / "features" / self.sample).glob("????-??-??.parquet"))
            if train is None
            else train
        )
        self.validation = (
            validation
            if validation is not None
            else [
                source / "features" / "validation" / f"{d}.parquet"
                for d in plan["days"]
                if self.boundary <= d <= end
            ]
        )
        self.original = read_json(prepared / "datasets" / "catalog.json")["original"]
        self.transform = (
            transform
            if transform is not None
            else source / "transforms" / key([self.sample, self.boundary])
        )
        required = [
            p for f in self.train + self.validation for p in (f, f.with_suffix(".json"))
        ]
        if transform is None:
            required.append(self.transform / "transform.json")
        if (
            not self.train
            or not self.validation
            or any((not p.is_file() for p in required))
        ):
            raise FileNotFoundError(f"fold-{number}: cache incompleta em {source}.")
        if (
            not all((self.span[0] <= p.stem <= self.span[1] for p in self.train))
            or sum((pq.ParquetFile(p).metadata.num_rows for p in self.train))
            != row["train_rows"]
        ):
            raise ValueError(
                f"fold-{number}: Parquet de treino não corresponde à baseline."
            )
        catalog = read_json(source / "feature_catalog.json")
        self.windows = feature_windows(catalog, self.names)

    def prepare(self, output, config, threads):
        from src.models.factory import fit_precomputed as fit
        from src.models.feature_selection import FoldData

        directory = output / f"fold-{self.number}"
        directory.mkdir(parents=True, exist_ok=True)
        self.data = FoldData(
            self.train,
            self.validation,
            self.original,
            self.transform,
            config["batch_size"],
            freeze_at=self.boundary,
        )
        path = directory / "total_gain.json"
        if not path.exists():
            previous = self.source / "progressive5" / f"fold-{self.number}"
            provenance = previous / "inputs.json"
            cached = previous / "total_gain.json"
            matching = provenance.exists() and read_json(provenance) == {
                "baseline": artifacts.file_identity(self.marker)["sha256"],
                "seed": config["seed"],
                "device": config["device"],
                "xgboost": xgb.__version__,
            }
            if (
                cached.exists()
                and self.baseline.get("provenance")
                and (previous / "top-200.json").exists()
            ):
                top200 = read_json(previous / "top-200.json")
                cached_top200 = [
                    row["feature"] for row in read_json(cached)["ranking"][:200]
                ]
                matching = matching or (
                    top200["features"] == cached_top200
                    and abs(top200["metrics"]["macro_f1"] - EXPECTED[2]) < 1e-05
                )
            if cached.exists() and matching:
                record = read_json(cached)
            else:
                with threadpool_limits(limits=threads):
                    self.data.load_into_ram(self.names, training_only=True)
                    model, cost = fit(
                        self.data,
                        self.names,
                        self.baseline["candidate"],
                        config,
                        threads,
                    )
                    gain = (
                        model.named_steps["model"]
                        .get_booster()
                        .get_score(importance_type="total_gain")
                    )
                self.data.resident = None
                record = {
                    "ranking": ranked(
                        self.names,
                        [gain.get(f"f{i}", 0.0) for i in range(len(self.names))],
                    ),
                    "fit": cost,
                }
            artifacts.write_json(path, record)
        self.ranking = [row["feature"] for row in read_json(path)["ranking"]]
        if len(self.ranking) != len(self.names) or set(self.ranking) != set(self.names):
            raise ValueError(f"fold-{self.number}: ranking Total Gain inválido.")

    def eligible(self, windows):
        return [name for name in self.ranking if self.windows[name] <= windows]


def feature_windows(catalog, names):
    engineered = catalog["engineered"]
    global_history = set(catalog.get("global_history", ()))

    def windows(name):
        definition = engineered.get(name)
        if definition and definition["family"] == "history":
            duration = pd.Timedelta(
                definition["window_and_resolution"].split("_", 1)[0]
            )
            return {f"{duration / pd.Timedelta(hours=1):g}h"}
        if definition and definition["family"] == "relation":
            return set().union(*(windows(item) for item in definition["inputs"]))
        if name in global_history:
            for window in GLOBAL_WINDOWS:
                if name.endswith("_" + window):
                    return {"6h" if window == "last_6h" else window}
            raise ValueError(f"Janela global desconhecida: {name}")
        return set()

    return {name: windows(name) for name in names}


def window_options(folds, available):
    return {
        "+".join(group): min(300, *(len(fold.eligible(set(group))) for fold in folds))
        for size in range(1, len(available) + 1)
        for group in combinations(available, size)
        if all((len(fold.eligible(set(group))) >= 5 for fold in folds))
    }


def search(trial, options):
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


def existing_fold(number, preferred, prepared):
    marker = Path("exactness") / f"fold-{number}" / "00-baseline" / "winner.json"
    trials = Path("exactness") / f"fold-{number}" / "trials"
    folders = [
        preferred,
        *(
            p.parents[2]
            for p in preferred.parent.rglob(trials.as_posix())
            if p.is_dir()
        ),
        *(p.parents[3] for p in preferred.parent.rglob(marker.as_posix())),
    ]
    errors = []
    for source in dict.fromkeys(folders):
        for path in [source / marker, *sorted((source / trials).glob("*.json"))]:
            if not path.is_file():
                continue
            try:
                report = read_json(path)
                row = report.get("winner", report)
                expected = EXPECTED_BASELINE.get(number)
                if (
                    expected is not None
                    and abs(row["metrics"]["macro_f1"] - expected) > 1e-05
                ):
                    continue
                fold = FrozenFold(number, source, prepared, marker=path)
                print(f"fold-{number} · baseline reutilizada: {path}", flush=True)
                return fold
            except (FileNotFoundError, ValueError, KeyError) as error:
                errors.append(f"{path}: {error}")
    detail = (
        " | ".join(errors[:4]) or f"sem resultado de baseline em {preferred.parent}"
    )
    raise FileNotFoundError(
        f"fold-{number}: não encontrei a baseline e cache já concluídas. {detail}"
    )


def recover_fold_two(
    preferred, prepared, output, reference_candidate, manifest, airports
):
    from src.models.experiments import BASE, candidate_groups, key

    "Reconnect the incremental coreset using its original daily row indices."
    plan = read_json(prepared / "prepared.json")
    start, end = plan["folds"][2]["TrS"]
    after_previous = (
        (pd.Timestamp(plan["folds"][1]["TrS"][1]) + pd.Timedelta(days=1))
        .date()
        .isoformat()
    )
    span = [max(start, after_previous), end]
    sample = key([span, 0.05, 0.0])
    index_name = f"{sample}.npy"
    sources = [
        preferred,
        *(
            p.parents[1]
            for p in preferred.parent.rglob(index_name)
            if p.parent.name == "samples"
        ),
    ]
    errors = []
    for source in dict.fromkeys(sources):
        indices = source / "samples" / index_name
        metadata = indices.with_suffix(".json")
        catalog = source / "feature_catalog.json"
        features = source / "features" / sample
        if not (
            indices.is_file()
            and metadata.is_file()
            and catalog.is_file()
            and features.is_dir()
        ):
            continue
        positions = np.load(indices, allow_pickle=False)
        if (
            positions.ndim != 1
            or positions.dtype.kind not in "iu"
            or (not len(positions))
            or (positions[0] < 0 or np.any(positions[1:] <= positions[:-1]))
        ):
            raise ValueError(f"Índices inválidos: {indices}")
        day_positions = {}
        offset = 0
        for day in plan["days"]:
            if span[0] <= day <= span[1]:
                base = prepared / "datasets" / f"{day}.parquet"
                end_offset = offset + pq.ParquetFile(base).metadata.num_rows
                a, b = positions.searchsorted([offset, end_offset])
                if b > a:
                    day_positions[day] = positions[a:b] - offset
                offset = end_offset
        selection = read_json(metadata)
        if (
            positions[-1] >= offset
            or sum(selection["counts"]) != len(positions)
            or round(offset * 0.05) != len(positions)
        ):
            errors.append(
                f"{sample}: total de índices incompatível com o treino guardado"
            )
            continue
        val_start, val_end = plan["folds"][2]["V"]
        validation = source / "features" / "validation"
        val_days = [day for day in plan["days"] if val_start <= day <= val_end]
        missing_validation = [
            day
            for day in val_days
            if not all(
                ((validation / f"{day}.{ext}").is_file() for ext in ("json", "parquet"))
            )
        ]
        recovered = output / "recovered" / sample
        recovered.mkdir(parents=True, exist_ok=True)
        train = {}
        missing = []
        for day, selected in day_positions.items():
            path = features / f"{day}.parquet"
            if not (
                path.is_file()
                and path.with_suffix(".json").is_file()
                and (pq.ParquetFile(path).metadata.num_rows == len(selected))
            ):
                whole = source / "features" / "validation" / f"{day}.parquet"
                base = prepared / "datasets" / f"{day}.parquet"
                if (
                    not whole.is_file()
                    or not whole.with_suffix(".json").is_file()
                    or pq.ParquetFile(whole).metadata.num_rows
                    != pq.ParquetFile(base).metadata.num_rows
                ):
                    missing.append(day)
                    continue
                path = recovered / f"{day}.parquet"
                if not (path.is_file() and path.with_suffix(".json").is_file()):
                    table = pq.read_table(whole).take(selected)
                    artifacts._atomic(
                        path, lambda temporary: pq.write_table(table, temporary)
                    )
                    artifacts.write_json(
                        path.with_suffix(".json"),
                        {"rows": len(selected), "source": str(whole)},
                    )
            train[day] = path
        validation_files = {day: validation / f"{day}.parquet" for day in val_days}
        if missing or missing_validation:
            if manifest is None or airports is None:
                errors.append(
                    f"{sample}: faltam {len(missing)} dias e as entradas BTS da recuperação"
                )
                continue
            raw = load_published_splits(manifest, names=("train",))["train"]
            if (
                artifacts.file_identity(raw)["sha256"] != plan["train"]
                or artifacts.file_identity(airports)["sha256"] != plan["airports"]
            ):
                raise ValueError(
                    "O BTS ou a tabela de aeroportos difere da preparação original."
                )
            endpoints = tuple(
                (
                    pd.Timestamp(day)
                    for day in sorted(
                        {block[1] for fold in plan["folds"] for block in fold.values()}
                    )
                )
            )
            prepare = partial(
                prepare_days,
                raw,
                period=plan["period"],
                preprocessing=load_config(BASE),
                settings=plan["feature_options"],
                airports=airports,
                global_history_ends=endpoints,
                compact=True,
            )
            expected_catalog = key(read_json(catalog))
            for label, days, targets, files in (
                ("treino", missing, day_positions, train),
                ("validação integral", missing_validation, None, validation_files),
            ):
                if not days:
                    continue
                print(f"fold-2 · a completar {len(days)} dias · {label}", flush=True)
                build = partial(
                    prepare,
                    output=recovered
                    / ("engineered" if targets is not None else "validation"),
                    target_positions=targets,
                )
                for paths, new_catalog in prepare_months(
                    pd.DatetimeIndex(days), build, 2
                ):
                    if key(new_catalog) != expected_catalog:
                        raise ValueError("O catálogo recalculado difere do original.")
                    for day, path in paths.items():
                        stamp = day.date().isoformat()
                        expected_rows = (
                            len(targets[stamp])
                            if targets is not None
                            else pq.ParquetFile(
                                prepared / "datasets" / path.name
                            ).metadata.num_rows
                        )
                        if pq.ParquetFile(path).metadata.num_rows != expected_rows:
                            raise ValueError(
                                f"Número de voos incorreto no dia recuperado {stamp}."
                            )
                        files[stamp] = path
        marker = output / f"fold-2-recovered-{sample}.json"
        report = {
            "candidate": {**reference_candidate, "months": "incremental"},
            "features": candidate_groups(read_json(catalog))["all"],
            "train_rows": len(positions),
            "selection": {**selection, "sample_id": sample},
            "fit_window": span,
            "score_window": plan["folds"][2]["V"],
            "metrics": {
                "macro_f1": EXPECTED_BASELINE[2],
                "macro_roc_auc_ovr": 0.802581,
                "per_class": {},
            },
            "fit": {"seconds": 27.130547},
            "evaluation": {"seconds": None},
            "provenance": "Cache verificada; métricas de referência da tabela anterior.",
        }
        resume_json(marker, report)
        transform = source / "transforms" / key([sample, report["score_window"][0]])
        if not (transform / "transform.json").is_file():
            transform = recovered / "transform"
            transform.mkdir(exist_ok=True)
        fold = FrozenFold(
            2,
            source,
            prepared,
            marker=marker,
            train=[train[day] for day in sorted(train)],
            transform=transform,
            validation=[validation_files[day] for day in val_days],
        )
        print(f"fold-2 · {len(positions):,} voos recuperados de {features}", flush=True)
        return fold
    raise FileNotFoundError(
        f"Cache incompleta para o coreset {sample} do fold 2. {' | '.join(errors)}"
    )


def run_joint_search(args):
    import optuna

    from src.models.experiments import configuration

    config = configuration(args.config)
    run_seed = config["seed"]
    study = optuna.create_study(
        study_name=config.get("study_name", "flight-delay-joint-search"),
        storage=f"sqlite:///{(args.output / 'study.sqlite3').as_posix()}",
        sampler=optuna.samplers.TPESampler(seed=run_seed),
        direction="maximize",
        load_if_exists=True,
    )
    print(f"Estudo Optuna na Drive: {args.output / 'study.sqlite3'}", flush=True)
    first = existing_fold(1, args.cache, args.prepared)
    try:
        second = existing_fold(2, args.cache, args.prepared)
    except FileNotFoundError:
        second = recover_fold_two(
            args.cache,
            args.prepared,
            args.output,
            first.baseline["candidate"],
            args.manifest,
            args.airports,
        )
    folds = [first, second]
    remaining = existing_fold(0, args.remaining_cache, args.prepared)
    if any(
        (
            read_json(f.source / "run.json")["configuration"]["seed"] != run_seed
            for f in folds
        )
    ):
        raise ValueError(
            "A seed configurada difere da utilizada nas baselines guardadas."
        )
    reference_xgb = folds[0].baseline["candidate"]["xgb"]
    if any((f.baseline["candidate"]["xgb"] != reference_xgb for f in folds)):
        raise ValueError("As baselines usaram hiperparâmetros diferentes.")
    available = sorted(set().union(*folds[0].windows.values()))
    if not available or any(
        (f.windows != folds[0].windows for f in [*folds[1:], remaining])
    ):
        raise ValueError("Os catálogos de janelas das features diferem entre folds.")
    reference = {
        "k": 200,
        "windows": "+".join(available),
        "class_weight": "uniform",
        "xgb": reference_xgb,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    resume_json(
        args.output / "inputs.json",
        {
            "baselines": [artifacts.file_identity(f.marker)["sha256"] for f in folds],
            "remaining_baseline": artifacts.file_identity(remaining.marker)["sha256"],
            "feature_windows": {n: sorted(w) for n, w in folds[0].windows.items()},
            "seed": run_seed,
            "device": config["device"],
            "xgboost": xgb.__version__,
            "ranking": "total_gain",
        },
    )
    threads = max(1, min(config["max_xgboost_threads"], psutil.cpu_count() or 1))
    resident = OrderedDict()
    memory_budget = psutil.virtual_memory().available // 2
    for fold in folds:
        print(
            f"fold-{fold.number} · preparar Total Gain sobre os 5% completos",
            flush=True,
        )
        fold.prepare(args.output, config, threads)
    options = window_options(folds, available)
    print(f"Janelas disponíveis: {available} · {len(options)} combinações", flush=True)

    def assess(fold, params):
        from src.models.evaluation import evaluate_precomputed as evaluate
        from src.models.factory import fit_precomputed as fit

        data = fold.data
        names = fold.eligible(set(params["windows"].split("+")))[: params["k"]]
        if len(names) != params["k"]:
            raise ValueError(
                f"fold-{fold.number}: colunas insuficientes para o K fixado."
            )
        identity = fold.number
        if identity not in resident:
            rows = data.train_rows + sum(
                (pq.ParquetFile(p).metadata.num_rows for p in data.validation)
            )
            estimate = rows * (4 * len(fold.ranking) + 1)
            while (
                resident
                and sum((size for _, size in resident.values())) + estimate
                > memory_budget
            ):
                _, (old, _) = resident.popitem(last=False)
                old.resident = None
            data.load_into_ram(fold.ranking)
            resident[identity] = (data, estimate)
        resident.move_to_end(identity)
        with threadpool_limits(limits=threads):
            model, cost = fit(data, names, params, config, threads)
            metrics, timing = evaluate(model, data, names, config["device"])
        gain = (
            model.named_steps["model"]
            .get_booster()
            .get_score(importance_type="total_gain")
        )
        return {
            "fold": fold.number,
            "train_rows": data.train_rows,
            "features": names,
            "total_gain": {
                name: gain.get(f"f{i}", 0.0) for i, name in enumerate(names)
            },
            "config": params,
            "metrics": metrics,
            "fit": cost,
            "evaluation": timing,
        }

    states = optuna.trial.TrialState
    for trial in study.get_trials(states=(states.RUNNING,)):
        study.tell(trial.number, state=states.FAIL)
    if not any(
        (
            t.user_attrs.get("reference")
            and t.state in (states.COMPLETE, states.WAITING)
            for t in study.trials
        )
    ):
        study.enqueue_trial(
            {
                "k": 200,
                "windows": reference["windows"],
                "class_weight": "uniform",
                **reference_xgb,
            },
            user_attrs={"reference": True},
        )

    def objective(trial):
        is_reference = trial.user_attrs.get("reference", False)
        params = reference if is_reference else search(trial, options)
        trial.set_user_attr("configuration", params)
        results = []
        for fold in folds:
            result = assess(fold, params)
            results.append(result)
            trial.set_user_attr("fold_results", results)
            print(
                f"trial {trial.number} · fold-{fold.number} · Macro-F1 {result['metrics']['macro_f1']:.6f}",
                flush=True,
            )
        value = float(np.mean([row["metrics"]["macro_f1"] for row in results]))
        if is_reference and any(
            (
                abs(row["metrics"]["macro_f1"] - EXPECTED[row["fold"]]) > 0.001
                for row in results
            )
        ):
            raise ValueError(
                f"Total Gain Top 200 não reproduz as referências {EXPECTED}. Média obtida: {value:.6f}."
            )
        return value

    if not any(
        (
            t.user_attrs.get("reference")
            for t in study.get_trials(states=(states.COMPLETE,))
        )
    ):
        study.optimize(objective, n_trials=1)
    completed = len(study.get_trials(states=(states.COMPLETE,)))
    if completed < args.trials:
        study.optimize(objective, n_trials=args.trials - completed)
    best = study.best_trial
    initial = next(
        (
            t
            for t in study.get_trials(states=(states.COMPLETE,))
            if t.user_attrs.get("reference")
        )
    )
    report = {
        "best_trial": best.number,
        "mean_macro_f1": best.value,
        "configuration": best.user_attrs["configuration"],
        "folds": best.user_attrs["fold_results"],
        "total_gain200_reference": initial.user_attrs["fold_results"],
        "all_features_baseline": [fold.baseline for fold in folds],
    }
    summary = args.output / "summary.json"
    if summary.exists():
        old = read_json(summary)
        if old.get("best_trial") == best.number and "remaining_validation" in old:
            return
    artifacts.write_json(summary, report)
    remaining.prepare(args.output, config, threads)
    report["remaining_validation"] = assess(remaining, report["configuration"])
    report["remaining_baseline"] = remaining.baseline
    artifacts.write_json(summary, report)
