"""Backtest of retraining policies on the validation weeks (July-September 2023).

Stages (``--config`` defaults to ``configs/retraining_backtest.yaml``)::

    python -m src.models.experimental.retraining_backtest benchmark
    python -m src.models.experimental.retraining_backtest initial
    python -m src.models.experimental.retraining_backtest weeks
    python -m src.models.experimental.retraining_backtest run
    python -m src.models.experimental.retraining_backtest all    # the four above
    python -m src.models.experimental.retraining_backtest log    # MLflow, apart

Everything comes from the fixed pipeline, unchanged:

* ``initial``: the production sampling of ``train.run_fixed`` (blocks, cutoffs,
  ``coreset.supplement``, ``enrich_sample``, ``fit_bundle``) with the Leverage
  share ``fraction`` per block, on the training days the benchmark allows.
* ``weeks``: ``flights_per_week`` eligible flights per validation week, drawn
  at random before any feature and replayed once with every column any step
  needs (the production replay is point-in-time: a flight only sees what was
  known at its prediction time).
* ``run``: every policy scores the week with its current model (the
  ``FrozenTransform`` and ``EvaluationAccumulator`` of ``evaluate_bundle``, on
  the replayed frames), then decides with the week's drift
  (``monitoring.drift``) and labels (``monitoring.performance``). A retraining
  at a cutoff fits the initial coreset plus ``supplement``'s Leverage additions
  of every earlier week, so its data depend on the cutoff only: each cutoff is
  fitted once, keyed by its data, cutoff, seed and configuration, and shared.

Nothing is registered. The test split is never read.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from src.data.preprocessor import CLASSES, filter_valid_flights, load_config
from src.data.temporal_split import build_splits, load_published_splits
from src.features.replay import FrozenTransform, Replay, labelled_day
from src.features.temporal_audit import (
    month_end,
    visible_aircraft_history,
    visible_operation_interval,
)
from src.models import artifacts
from src.models.coreset import enrich_sample, feature_plan, mature, supplement
from src.models.dataset import eligible_training_days
from src.models.evaluation import EvaluationAccumulator, measure
from src.models.train import fit_bundle
from src.monitoring.drift import feature_psi, whole_train, window
from src.monitoring.performance import ALL, label_shift

PROTECTED_EXPERIMENTS = (
    "flight-delay",
    "flight-delay/baseline",
    "flight-delay/nodrift-retraining",
    "flight-delay/continuous-training",
)
POLICIES = (
    "static",
    "weekly",
    "every_4_weeks",
    "psi_global",
    "psi_seasonal",
    "label_shift",
    "performance",
)
MIN_FLIGHTS_PER_WEEK = 2000
MIN_DAYS_PER_BLOCK = 3
STARTED = time.perf_counter()


def progress(message):
    """One progress line with the minutes since the process started."""
    print(f"[{(time.perf_counter() - STARTED) / 60:5.1f} min] {message}", flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def week_bounds(start, end):
    """7-day weeks from ``start``; the remainder joins the last week."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    starts = list(pd.date_range(start, end, freq="7D", inclusive="left"))
    if len(starts) > 1 and end - starts[-1] < pd.Timedelta(days=7):
        starts.pop()
    return list(zip(starts, [*starts[1:], end]))


def spread_days(days, boundaries, count):
    """``count`` evenly spread days of every block delimited by ``boundaries``."""
    kept = []
    for start, end in zip(boundaries, boundaries[1:]):
        block = days[(days >= start) & (days < end)]
        if count is None or count >= len(block):
            kept.extend(block)
        else:
            kept.extend(
                block[
                    np.unique(np.linspace(0, len(block) - 1, count).round().astype(int))
                ]
            )
    return pd.DatetimeIndex(kept)


def quotas(total, parts):
    base, extra = divmod(total, parts)
    return [base + (i < extra) for i in range(parts)]


def sampled_day(replay, day, count, seed):
    """``labelled_day`` for ``count`` eligible flights drawn before any feature.
    Returns the frame and the day's number of eligible flights."""
    eligible = {}

    def select(raw):
        valid = filter_valid_flights(raw).index.to_numpy()
        eligible["flights"] = len(valid)
        rng = np.random.default_rng([seed, day.toordinal()])
        return np.sort(rng.choice(valid, min(count, len(valid)), replace=False))

    frame, selected = replay.day(
        day,
        select=select,
        aircraft_builder=visible_aircraft_history,
        interval_builder=visible_operation_interval,
        training_metadata=True,
    )
    frame["raw_position"] = selected
    return frame, eligible["flights"]


def decide(policy, week, signals, macro_f1, reference_f1, limits):
    """Whether ``policy`` retrains at the end of ``week``."""
    if policy == "static":
        return False
    if policy == "weekly":
        return True
    if policy == "every_4_weeks":
        return (week + 1) % 4 == 0
    if policy == "psi_global":
        return bool(signals["global_drifted"])
    if policy == "psi_seasonal":
        return bool(signals["seasonal_drifted"])
    if policy == "label_shift":
        return (
            signals["label_psi"] is not None
            and signals["label_psi"] >= limits["label_psi"]
        )
    if policy == "performance":
        return macro_f1 < reference_f1 - limits["degradation_margin"]
    raise ValueError(f"Unknown policy {policy}")


def choose_plan(bench, settings, weeks, block_days):
    """Training days per block and flights per week that fit the budget."""
    budget = settings["budget_minutes"] * 60 * 0.8 - bench["seconds"]
    fraction = settings["fraction"]
    flights = settings["flights_per_week"]

    def cost(days, flights):
        replayed = sum(min(days, n) for n in block_days)
        rows = fraction * replayed * bench["eligible_per_day"]
        final = rows + (weeks - 1) * fraction * 7 * bench["eligible_per_day"]
        fit = bench["fit_intercept"] + bench["fit_per_row"] * final
        return (
            replayed * (bench["training_day"] + bench["enrich_day"])
            + weeks * flights * bench["week_flight"]
            + weeks * fit  # the initial fit and at most weeks - 1 retrainings
        )

    candidates = [settings["days_per_block"]]
    if settings["days_per_block"] == "auto":
        candidates = list(range(max(block_days), MIN_DAYS_PER_BLOCK - 1, -1))
    while True:
        for days in candidates:
            days = max(block_days) if days is None else days
            if cost(days, flights) <= budget or settings["days_per_block"] != "auto":
                return {
                    "days_per_block": days,
                    "flights_per_week": flights,
                    "estimated_seconds": cost(days, flights) + bench["seconds"],
                }
        if not settings["adjust_flights"] or flights <= MIN_FLIGHTS_PER_WEEK:
            days = candidates[-1]
            return {
                "days_per_block": days,
                "flights_per_week": flights,
                "estimated_seconds": cost(days, flights) + bench["seconds"],
                "over_budget": True,
            }
        flights = max(MIN_FLIGHTS_PER_WEEK, flights - 1000)


class Backtest:
    def __init__(self, config_path, overrides=None):
        self.config_file = Path(config_path)
        self.s = {
            **yaml.safe_load(self.config_file.read_text(encoding="utf-8"))[
                "retraining_backtest"
            ],
            **(overrides or {}),
        }
        self.config_path = self.s["pipeline_config"]
        self.config = yaml.safe_load(Path(self.config_path).read_text(encoding="utf-8"))
        fixed = self.config["training"]["fixed"]
        self.frozen = yaml.safe_load(
            Path(fixed["winner_config"]).read_text(encoding="utf-8")
        )["fixed_model"]
        self.threads = os.cpu_count() or 1
        self.settings = {**fixed, "seed": self.s["seed"], "threads": self.threads}
        self.preprocessing = load_config(self.config_path)
        self.airports = Path(fixed["airports_path"])
        split = self.config["temporal_split"]
        self.train_period = dict(split["train"])
        self.plan = feature_plan(self.train_period, self.frozen)
        self.boundaries = list(map(pd.Timestamp, fixed["sampling_boundaries"]))
        self.root = Path(self.s["workspace"])
        self.root.mkdir(parents=True, exist_ok=True)
        start, end = self.s["period"]["start"], self.s["period"]["end"]
        if pd.Timestamp(start) < pd.Timestamp(
            split["validation"]["start"]
        ) or pd.Timestamp(end) > pd.Timestamp(split["test"]["start"]):
            raise ValueError("The backtest must stay inside validation, before test")
        self.weeks = week_bounds(start, end)
        if self.s.get("max_weeks"):
            self.weeks = self.weeks[: self.s["max_weeks"]]
        original = self.frozen["catalog"]["original"]
        self.sampling_names = list(
            dict.fromkeys([*self.frozen["sampling_features"], *original])
        )
        self.all_names = list(
            dict.fromkeys(
                [*self.frozen["features"], *self.frozen["sampling_features"], *original]
            )
        )
        self.loaded = {}

    # Shared inputs ------------------------------------------------------
    def splits(self):
        path = self.root / "splits.json"
        if not path.is_file():
            build_splits(self.config_path)
            found = load_published_splits(
                self.config["training"]["manifest_path"], names=("train", "validation")
            )
            artifacts.write_json(path, {k: str(v) for k, v in found.items()})
        return {k: Path(v) for k, v in read_json(path).items()}

    def replay(self, names, with_validation):
        splits = self.splits()
        source = [str(splits["train"])]
        if with_validation:
            source.append(str(splits["validation"]))
        return Replay(
            source if with_validation else source[0],
            self.plan,
            self.preprocessing,
            self.airports,
            names,
            self.frozen["catalog"],
            future_block_end=month_end,
        )

    def training_days(self):
        days = eligible_training_days(
            self.splits()["train"], self.settings["batch_size"]
        )
        blocks = [
            int(((days >= a) & (days < b)).sum())
            for a, b in zip(self.boundaries, self.boundaries[1:])
        ]
        return days, blocks

    def run_plan(self):
        plan = read_json(self.root / "benchmark.json")["plan"]
        if self.s.get("flights_per_week_override"):
            plan["flights_per_week"] = self.s["flights_per_week_override"]
        if self.s.get("days_per_block_override"):
            plan["days_per_block"] = self.s["days_per_block_override"]
        return plan

    # Stages -------------------------------------------------------------
    def benchmark(self):
        path = self.root / "benchmark.json"
        if path.is_file():
            return read_json(path)
        started = time.perf_counter()
        days, blocks = self.training_days()
        day = days[(days >= self.boundaries[1]) & (days < self.boundaries[2])][0]
        progress("benchmark: measuring replay and fit on this machine")
        tick = time.perf_counter()
        frame = labelled_day(self.replay(self.sampling_names, False), day)
        training_day = time.perf_counter() - tick
        replay = self.replay(self.all_names, True)
        probe = 1000
        tick = time.perf_counter()
        sampled_day(replay, day, max(1, round(self.s["fraction"] * len(frame))), 0)
        enrich_day = time.perf_counter() - tick
        tick = time.perf_counter()
        _, eligible = sampled_day(replay, self.weeks[0][0], probe, self.s["seed"])
        week_flight = (time.perf_counter() - tick) / probe
        fit = {n: self._fit_probe(n) for n in (2000, 8000)}
        per_row = max(0.0, (fit[8000] - fit[2000]) / 6000)
        bench = {
            "threads": self.threads,
            "training_day": training_day,
            "enrich_day": enrich_day,
            "week_flight": week_flight,
            "eligible_per_day": (len(frame) + eligible) / 2,
            "fit_seconds": fit,
            "fit_per_row": per_row,
            "fit_intercept": max(0.0, fit[2000] - 2000 * per_row),
            "block_days": blocks,
        }
        bench["seconds"] = time.perf_counter() - started
        bench["plan"] = choose_plan(bench, self.s, len(self.weeks), blocks)
        artifacts.write_json(path, bench)
        print(json.dumps(self.run_plan()))
        return bench

    def _fit_probe(self, rows):
        """Seconds of one frozen-parameter fit on ``rows`` x 217 random values."""
        import xgboost as xgb

        rng = np.random.default_rng(0)
        X = rng.normal(size=(rows, len(self.frozen["features"]))).astype("float32")
        y = rng.integers(0, len(CLASSES), rows)
        model = xgb.XGBClassifier(
            **self.frozen["parameters"]["xgb"],
            objective="multi:softprob",
            num_class=len(CLASSES),
            random_state=0,
            n_jobs=self.threads,
            tree_method="hist",
        )
        tick = time.perf_counter()
        model.fit(X, y)
        return time.perf_counter() - tick

    def initial(self):
        out = self.root / "initial"
        if (out / "initial.json").is_file():
            return read_json(out / "initial.json")
        shutil.rmtree(out, ignore_errors=True)
        plan = self.run_plan()
        splits = self.splits()
        days, _ = self.training_days()
        days = spread_days(days, self.boundaries, plan["days_per_block"])
        replay = self.replay(self.sampling_names, False)
        original = self.frozen["catalog"]["original"]
        stages, train, previous = {}, [], []
        with measure("cpu") as stages["sampling"]:
            for index, (start, end) in enumerate(
                zip(self.boundaries, self.boundaries[1:])
            ):
                directory = out / "samples" / f"block-{index}"
                directory.mkdir(parents=True)
                paths = []
                block = days[(days >= start) & (days < end)]
                for number, day in enumerate(block, 1):
                    path = directory / f"{day.date()}.parquet"
                    labelled_day(replay, day).to_parquet(path, index=False)
                    paths.append(path)
                    progress(
                        f"initial: block {index + 1}/3, day {number}/{len(block)} ({day.date()})"
                    )
                # The production cutoffs (train.run_fixed / prepare_sample).
                cutoff = self.boundaries[max(2, index + 1)].tz_localize("UTC")
                previous_total = sum(len(mature(p, cutoff)) for p in previous)
                train, _ = supplement(
                    paths,
                    train,
                    original,
                    cutoff,
                    previous_total,
                    out / "samples" / f"sample-{index}",
                    self.settings,
                    sampling_features=self.frozen["sampling_features"],
                    fraction=self.s["fraction"],
                )
                previous.extend(paths)
        progress("initial: engineering the 217 features of the coreset")
        with measure("cpu") as stages["engineering"]:
            features = enrich_sample(
                str(splits["train"]),
                train,
                self.frozen,
                self.plan,
                self.preprocessing,
                self.airports,
                out / "features",
            )
        progress("initial: fitting the initial model")
        model = out / "model"
        model.mkdir()
        _, digest, rows, _ = fit_bundle(
            features,
            self.frozen,
            self.plan,
            self.settings,
            self.config_path,
            self.airports,
            model,
            stages,
        )
        summary = {
            "days_per_block": plan["days_per_block"],
            "training_days": len(days),
            "rows": rows,
            "bundle_sha256": digest,
            "features": [str(p) for p in features],
            "stages": stages,
        }
        artifacts.write_json(out / "initial.json", summary)
        return summary

    def build_weeks(self):
        plan = self.run_plan()
        replay = None
        for index, (start, end) in enumerate(self.weeks):
            directory = self.root / "weeks" / f"week-{index:02d}"
            if (directory / "week.json").is_file():
                continue
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)
            replay = replay or self.replay(self.all_names, True)
            days = pd.date_range(start, end, inclusive="left")
            eligible = rows = 0
            with measure("cpu") as cost:
                for day, count in zip(
                    days, quotas(plan["flights_per_week"], len(days))
                ):
                    frame, flights = sampled_day(replay, day, count, self.s["seed"])
                    frame.to_parquet(directory / f"{day.date()}.parquet", index=False)
                    progress(
                        f"weeks: week {index + 1}/{len(self.weeks)}, {day.date()} ({len(frame)} flights)"
                    )
                    eligible += flights
                    rows += len(frame)
            artifacts.write_json(
                directory / "week.json",
                {
                    "start": str(start.date()),
                    "end": str(end.date()),
                    "eligible": eligible,
                    "rows": rows,
                    "replay": cost,
                },
            )

    def week_files(self, index):
        return sorted((self.root / "weeks" / f"week-{index:02d}").glob("*.parquet"))

    def week_frame(self, index, columns=None):
        return pd.concat(
            [pd.read_parquet(p, columns=columns) for p in self.week_files(index)],
            ignore_index=True,
        )

    # Retraining ---------------------------------------------------------
    def addition(self, index):
        """Leverage share ``fraction`` of the week's eligible flights, drawn from
        its replayed sample, with outcomes known by the end of the week."""
        directory = self.root / "additions" / f"week-{index:02d}"
        if not (directory / "sampling.json").is_file():
            shutil.rmtree(directory, ignore_errors=True)
            week = read_json(self.root / "weeks" / f"week-{index:02d}" / "week.json")
            share = min(1.0, self.s["fraction"] * week["eligible"] / week["rows"])
            supplement(
                self.week_files(index),
                [],
                self.frozen["catalog"]["original"],
                pd.Timestamp(week["end"], tz="UTC"),
                0,
                directory,
                self.settings,
                sampling_features=self.frozen["sampling_features"],
                fraction=share,
            )
        return sorted(directory.glob("*.parquet"))

    def model(self, index):
        """(key, bundle) of the model serving from week ``index``."""
        if index == 0:
            return "initial", self.root / "initial" / "model" / "bundle"
        initial = [
            Path(p)
            for p in read_json(self.root / "initial" / "initial.json")["features"]
        ]
        files = sorted(
            [*initial, *(p for week in range(index) for p in self.addition(week))],
            key=lambda path: path.name,
        )
        cutoff = str(self.weeks[index][0].date())
        identity = {
            "cutoff": cutoff,
            "seed": self.s["seed"],
            "parameters": self.frozen["parameters"],
            "features": self.frozen["features"],
            "data": [artifacts.file_identity(p)["sha256"] for p in files],
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
            :12
        ]
        directory = self.root / "models" / f"{cutoff}-{key}"
        if not (directory / "checkpoint.json").is_file():
            progress(f"run: fitting the retraining at cutoff {cutoff}")
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)
            plan = feature_plan({**self.train_period, "end": cutoff}, self.frozen)
            stages = {}
            _, digest, rows, _ = fit_bundle(
                files,
                self.frozen,
                plan,
                self.settings,
                self.config_path,
                self.airports,
                directory,
                stages,
            )
            artifacts.write_json(
                directory / "checkpoint.json",
                {
                    "key": key,
                    "cutoff": cutoff,
                    "rows": rows,
                    "bundle_sha256": digest,
                    "fit_seconds": stages["fitting"]["seconds"],
                },
            )
        return f"{cutoff}-{key}", directory / "bundle"

    def fit_seconds(self, key):
        if key == "initial":
            stages = read_json(self.root / "initial" / "initial.json")["stages"]
        else:
            return read_json(self.root / "models" / key / "checkpoint.json")[
                "fit_seconds"
            ]
        return stages["fitting"]["seconds"]

    def score(self, key, bundle, index):
        path = self.root / "scores" / key / f"week-{index:02d}.json"
        if path.is_file():
            return read_json(path)
        manifest = read_json(bundle / "manifest.json")
        if (
            pd.Timestamp(manifest["rate_freeze_at"]).tz_convert(None)
            > self.weeks[index][0]
        ):
            raise ValueError("A model cannot score a week before its cutoff")
        if key not in self.loaded:
            model = joblib.load(bundle / "model.joblib")
            model.named_steps["model"].set_params(device="cpu", n_jobs=self.threads)
            self.loaded = {key: (FrozenTransform.from_package(bundle), model)}
        transform, model = self.loaded[key]
        accumulator = EvaluationAccumulator(CLASSES)
        order = np.asarray(CLASSES)
        tick = time.perf_counter()
        for file in self.week_files(index):
            frame = pd.read_parquet(file)
            proba = model.predict_proba(transform.matrix(frame)).astype(np.float64)
            proba /= proba.sum(axis=1, keepdims=True)
            accumulator.update(
                order[frame.delay_severity.to_numpy()],
                order[proba.argmax(axis=1)],
                proba,
            )
        result = accumulator.result()
        result["seconds"] = time.perf_counter() - tick
        path.parent.mkdir(parents=True, exist_ok=True)
        artifacts.write_json(path, result)
        return result

    # Signals ------------------------------------------------------------
    def signals(self, index):
        drift = self.config["monitoring"]["drift"]
        reference = read_json(drift["reference_path"])
        names = drift["numeric_features"] + drift["categorical_features"]
        frame = self.week_frame(index, [*names, "delay_severity"])
        for name in drift["categorical_features"]:
            values = frame[name]
            if pd.api.types.is_numeric_dtype(values):
                frame[name] = values.astype("Int64").astype("string")
        seasonal = window(frame, reference, drift, "day")
        checked = [n for n in names if n not in drift["calendar_features"]]
        global_psi, drifted = {}, []
        for name in checked:
            counts = Counter(frame[name].dropna().tolist())
            value, unseen = feature_psi(
                name,
                counts,
                whole_train(name, frame, reference),
                reference,
                drift["min_category_share"],
            )
            global_psi[name] = value
            if value >= drift["psi_drift"] or unseen > drift["max_unseen_share"]:
                drifted.append(name)
        labels = frame.assign(
            month=frame["MONTH"].astype(int),
            label=np.asarray(CLASSES)[frame["delay_severity"].to_numpy()],
            ORIGIN="all",
            DEST="all",
            OP_UNIQUE_CARRIER="all",
        )
        shift = label_shift(
            labels,
            reference.get("labels"),
            self.config["monitoring"]["performance"]["label_shift"],
        )
        whole = next(
            (g for g in (shift or {}).get("groups", []) if g["column"] == ALL), None
        )
        return {
            "global_psi_max": max(global_psi.values()),
            "global_drifted": drifted,
            "seasonal_psi_max": max(
                v for n, v in seasonal["psi"].items() if n in checked
            ),
            "seasonal_drifted": [
                n for n in (seasonal["drifted"] or []) if n in checked
            ],
            "label_psi": None if whole is None else whole["psi"],
        }

    # Policies -----------------------------------------------------------
    def run(self):
        performance = self.config["monitoring"]["performance"]
        limits = {
            "label_psi": performance["label_shift"]["psi_limit"],
            "degradation_margin": performance["degradation_margin"],
        }
        signals = [self.signals(i) for i in range(len(self.weeks))]
        results = {}
        for policy in self.s["policies"]:
            if policy not in POLICIES:
                raise ValueError(f"Unknown policy {policy}")
            progress(f"run: policy {policy}")
            serving, since, weeks, used = 0, 0, [], {"initial"}
            for index in range(len(self.weeks)):
                key, bundle = self.model(serving)
                used.add(key)
                score = self.score(key, bundle, index)
                reference = self.score(key, bundle, since)["macro_f1"]
                trigger = decide(
                    policy, index, signals[index], score["macro_f1"], reference, limits
                )
                retrain = trigger and index + 1 < len(self.weeks)
                weeks.append(
                    {
                        "week": index,
                        "start": str(self.weeks[index][0].date()),
                        "model": key,
                        "macro_f1": score["macro_f1"],
                        "f1": {c: score["per_class"][c]["f1"] for c in CLASSES},
                        "support": score["support"],
                        "trigger": trigger,
                        "retrain": retrain,
                        **signals[index],
                    }
                )
                if retrain:
                    serving = since = index + 1
            fits = sorted(used - {"initial"})
            results[policy] = {
                "weeks": weeks,
                "mean_macro_f1": float(np.mean([w["macro_f1"] for w in weeks])),
                "retrains": len(fits),
                "fit_seconds": sum(self.fit_seconds(k) for k in fits),
                "score_seconds": sum(
                    read_json(
                        self.root / "scores" / w["model"] / f"week-{w['week']:02d}.json"
                    )["seconds"]
                    for w in weeks
                ),
            }
        checkpoints = sorted(
            p.name for p in (self.root / "models").glob("*") if p.is_dir()
        )
        summary = {
            "policies": results,
            "limits": limits,
            "checkpoints": checkpoints,
            "fit_seconds_total": self.fit_seconds("initial")
            + sum(self.fit_seconds(k) for k in checkpoints),
            "plan": self.run_plan(),
            "weeks": [[str(a.date()), str(b.date())] for a, b in self.weeks],
        }
        artifacts.write_json(self.root / "results.json", summary)
        plots(summary, self.root / "plots")
        return summary

    def all(self):
        started = time.perf_counter()
        timings = {}
        with threadpool_limits(limits=self.threads):
            for name, stage in (
                ("benchmark", self.benchmark),
                ("initial", self.initial),
                ("weeks", self.build_weeks),
                ("run", self.run),
            ):
                tick = time.perf_counter()
                stage()
                timings[name] = time.perf_counter() - tick
                progress(f"{name} done in {timings[name] / 60:.1f} min")
        timings["total"] = time.perf_counter() - started
        artifacts.write_json(self.root / "timings.json", timings)
        return timings

    # MLflow -------------------------------------------------------------
    def log(self):
        import mlflow

        name = self.s["experiment_name"]
        if name in PROTECTED_EXPERIMENTS:
            raise ValueError(f"{name} belongs to a production pipeline")
        summary = read_json(self.root / "results.json")
        mlflow.set_tracking_uri(
            os.environ.get("MLFLOW_TRACKING_URI")
            or self.config["mlflow"]["tracking_uri"]
        )
        mlflow.set_experiment(name)
        provenance = artifacts.provenance(self.config_path)
        timings_path = self.root / "timings.json"
        timings = read_json(timings_path) if timings_path.is_file() else {}
        initial = read_json(self.root / "initial" / "initial.json")
        with mlflow.start_run(run_name="retraining-backtest") as parent:
            mlflow.set_tags(
                {
                    "git.commit": str(
                        provenance.get("git_commit") or provenance.get("commit")
                    ),
                    "config_sha256": artifacts.file_identity(self.config_file)[
                        "sha256"
                    ],
                    "frozen_sha256": artifacts.file_identity(
                        self.config["training"]["fixed"]["winner_config"]
                    )["sha256"],
                    "purpose": "exploratory; no model registered",
                }
            )
            mlflow.log_params(
                {
                    "fraction": self.s["fraction"],
                    "days_per_block": summary["plan"]["days_per_block"],
                    "flights_per_week": summary["plan"]["flights_per_week"],
                    "weeks": len(summary["weeks"]),
                    "period": f"{summary['weeks'][0][0]}..{summary['weeks'][-1][1]}",
                    "policies": ",".join(summary["policies"]),
                    "seed": self.s["seed"],
                    "initial_rows": initial["rows"],
                    "budget_minutes": self.s["budget_minutes"],
                }
            )
            mlflow.log_metrics(
                {
                    "checkpoints": len(summary["checkpoints"]),
                    "fit_seconds_total": summary["fit_seconds_total"],
                    **{f"time.{k}_seconds": v for k, v in timings.items()},
                }
            )
            for path in (
                "results.json",
                "benchmark.json",
                "timings.json",
                "initial/initial.json",
            ):
                if (self.root / path).is_file():
                    mlflow.log_artifact(str(self.root / path))
            mlflow.log_artifacts(str(self.root / "plots"), "plots")
            for policy, result in summary["policies"].items():
                with mlflow.start_run(run_name=policy, nested=True):
                    mlflow.set_tag("policy", policy)
                    mlflow.log_metrics(
                        {
                            "mean_macro_f1": result["mean_macro_f1"],
                            "retrains": result["retrains"],
                            "fit_seconds": result["fit_seconds"],
                            "score_seconds": result["score_seconds"],
                        }
                    )
                    for week in result["weeks"]:
                        step = week["week"]
                        metrics = {
                            "week_macro_f1": week["macro_f1"],
                            "trigger": int(week["trigger"]),
                            "retrain": int(week["retrain"]),
                            "psi_global_max": week["global_psi_max"],
                            "psi_seasonal_max": week["seasonal_psi_max"],
                            **{f"week_f1_{c}": v for c, v in week["f1"].items()},
                        }
                        if week["label_psi"] is not None:
                            metrics["label_psi"] = week["label_psi"]
                        mlflow.log_metrics(metrics, step=step)
            print(f"MLflow run {parent.info.run_id} in {name}")


def plots(summary, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    policies = summary["policies"]
    weeks = [pd.Timestamp(a) for a, _ in summary["weeks"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    for policy, result in policies.items():
        f1 = [w["macro_f1"] for w in result["weeks"]]
        (line,) = ax.plot(weeks, f1, marker="o", markersize=3, label=policy)
        retrained = [i for i, w in enumerate(result["weeks"]) if w["retrain"]]
        ax.scatter(
            [weeks[i] for i in retrained],
            [f1[i] for i in retrained],
            marker="^",
            s=60,
            color=line.get_color(),
        )
    ax.set_ylabel("Macro-F1 of the week")
    ax.set_title("Weekly Macro-F1 per policy (triangle: retraining after that week)")
    ax.legend(fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(directory / "weekly_macro_f1.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 4), sharey=True)
    for ax, name in zip(axes, CLASSES):
        for policy, result in policies.items():
            ax.plot(weeks, [w["f1"][name] for w in result["weeks"]], label=policy)
        ax.set_title(f"F1 {name}")
        ax.tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "weekly_f1_per_class.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for policy, result in policies.items():
        ax.scatter(
            result["retrains"],
            result["mean_macro_f1"],
            s=40 + result["fit_seconds"] / 5,
        )
        ax.annotate(
            policy,
            (result["retrains"], result["mean_macro_f1"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.set_xlabel("Retrainings")
    ax.set_ylabel("Mean weekly Macro-F1")
    ax.set_title("Quality against cost (marker size: fit seconds)")
    fig.tight_layout()
    fig.savefig(directory / "policy_tradeoff.png", dpi=120)
    plt.close(fig)

    first = next(iter(policies.values()))["weeks"]
    limits = summary["limits"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(weeks, [w["global_psi_max"] for w in first], label="max PSI, whole train")
    ax.plot(
        weeks,
        [w["seasonal_psi_max"] for w in first],
        label="max PSI, same month and weekday",
    )
    ax.plot(
        weeks,
        [w["label_psi"] if w["label_psi"] is not None else math.nan for w in first],
        label="label PSI",
    )
    ax.axhline(
        0.25, color="grey", linestyle="--", linewidth=1, label="drift limit 0.25"
    )
    ax.axhline(
        limits["label_psi"],
        color="black",
        linestyle=":",
        linewidth=1,
        label="label limit",
    )
    ax.set_title("Weekly drift signals (same for every policy)")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(directory / "weekly_signals.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage", choices=["benchmark", "initial", "weeks", "run", "all", "log"]
    )
    parser.add_argument("--config", default="configs/retraining_backtest.yaml")
    parser.add_argument("--workspace", help="Override the workspace (smoke runs)")
    parser.add_argument(
        "--days-per-block", type=int, help="Fix the training days per block"
    )
    parser.add_argument("--flights-per-week", type=int, help="Fix the flights per week")
    parser.add_argument(
        "--max-weeks", type=int, help="Only the first weeks (smoke runs)"
    )
    args = parser.parse_args(argv)
    overrides = {}
    if args.workspace:
        overrides["workspace"] = args.workspace
    if args.days_per_block:
        overrides["days_per_block_override"] = args.days_per_block
    if args.flights_per_week:
        overrides["flights_per_week_override"] = args.flights_per_week
    if args.max_weeks:
        overrides["max_weeks"] = args.max_weeks
    backtest = Backtest(args.config, overrides)
    stage = {"weeks": backtest.build_weeks}.get(args.stage) or getattr(
        backtest, args.stage
    )
    with threadpool_limits(limits=backtest.threads):
        result = stage()
    if isinstance(result, dict) and args.stage != "run":
        print(json.dumps(result, default=str)[:2000])


if __name__ == "__main__":
    main()
