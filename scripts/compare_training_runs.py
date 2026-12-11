"""Check that two training runs in MLflow are equivalent (Issue #84).

    python -m scripts.compare_training_runs <run id A> <run id B>

Typically a Docker run and a Colab run of ``python -m src.models.train --mode
fixed`` with the same settings. Each check is exact unless a tolerance is
documented below; the command exits with 1 when any check fails.

Tolerances (docs/training.md, "Equivalence between Docker and Colab"):

* ``PROBABILITY_ATOL`` = 1e-6 on the class probabilities of the registry
  verification rows. XGBoost predicts in float32; 1e-6 is about eight float32
  steps at 1.0, room for a different instruction order on another CPU, and far
  below any difference that could come from a different model.
* ``LOSS_ATOL`` = 1e-6 on log losses, which average those probabilities.
* Count-based metrics (F1, precision, recall, accuracy, supports) must be
  equal up to float formatting (1e-12): they come from confusion matrices, so
  equal predicted classes give equal values.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from tempfile import TemporaryDirectory

PROBABILITY_ATOL = 1e-6
LOSS_ATOL = 1e-6
COUNT_ATOL = 1e-12
# Identify the inputs and the environment; they must be identical. The split
# manifest's hash is not one of them: the manifest names a random run id.
IDENTITY_TAGS = (
    "git.commit",
    "env.python",
    "env.lock_sha256",
    "data.train_sha256",
    "data.validation_sha256",
    "data.population_sha256",
    "config.frozen_sha256",
    "coreset_sha256",
    "hyperparameters.source",
    "resources.threads",
)
# Measurements and run bookkeeping, which legitimately differ.
VARIABLE_METRICS = ("stage.", "total.", "fit.", "registry.")
VARIABLE_TRIAL_METRICS = ("fit_seconds", "fit_rss_peak_bytes", "scoring_seconds")


class Comparison:
    def __init__(self):
        self.rows = []

    def check(self, name, passed, detail=""):
        self.rows.append((name, bool(passed), detail))

    def equal(self, name, a, b):
        self.check(name, a == b, "" if a == b else f"{a!r} != {b!r}")

    def close(self, name, a, b, atol):
        if a is None or b is None:
            self.check(name, a is None and b is None, f"{a!r} vs {b!r}")
            return
        difference = abs(float(a) - float(b))
        self.check(name, difference <= atol, f"|diff|={difference:.3g} (atol {atol:g})")

    @property
    def failed(self):
        return [row for row in self.rows if not row[1]]

    def print(self, a, b):
        print(f"A = {a}\nB = {b}\n")
        width = max(len(name) for name, _, _ in self.rows)
        for name, passed, detail in self.rows:
            print(f"{'ok  ' if passed else 'FAIL'} {name:<{width}}  {detail}")
        print(f"\n{len(self.rows) - len(self.failed)}/{len(self.rows)} checks passed")


def metric_tolerance(name):
    return LOSS_ATOL if "log_loss" in name or "roc_auc" in name else COUNT_ATOL


def _text(client, run_id, path):
    with TemporaryDirectory() as directory:
        local = client.download_artifacts(run_id, path, directory)
        with open(local, encoding="utf-8") as source:
            return source.read()


def _artifact(client, run_id, path):
    try:
        return _text(client, run_id, path)
    except Exception:  # A run of an older pipeline lacks the newer artifacts.
        return None


def _float(value):
    try:
        return float(value)
    except ValueError:
        return value


def compare_predictions(result, a, b):
    if a is None or b is None:
        result.check("verification predictions logged", False, "missing in a run")
        return
    rows_a = list(csv.DictReader(io.StringIO(a)))
    rows_b = list(csv.DictReader(io.StringIO(b)))
    result.equal("verification rows", len(rows_a), len(rows_b))
    result.equal(
        "verification predicted classes",
        [row["prediction"] for row in rows_a],
        [row["prediction"] for row in rows_b],
    )
    columns = [name for name in rows_a[0] if name.startswith("p_")] if rows_a else []
    worst = max(
        (
            abs(float(x[c]) - float(y[c]))
            for x, y in zip(rows_a, rows_b)
            for c in columns
        ),
        default=0.0,
    )
    result.close("verification probabilities", worst, 0.0, PROBABILITY_ATOL)


def trials(client, run):
    """{trial number: run} for the trials of the run's Optuna study, if any."""
    study = run.data.tags.get("optuna.study_run_id")
    if not study:
        return None
    found = client.search_runs(
        [run.info.experiment_id],
        f"tags.mlflow.parentRunId = '{study}' and tags.`optuna.role` = 'trial' "
        "and attributes.status = 'FINISHED'",
        max_results=5000,
    )
    return {int(item.data.tags["optuna.trial_number"]): item for item in found}


def compare_trials(result, client, run_a, run_b):
    trials_a, trials_b = trials(client, run_a), trials(client, run_b)
    if trials_a is None and trials_b is None:
        return
    if trials_a is None or trials_b is None:
        result.check("both runs come from an Optuna study", False)
        return
    result.equal("completed trials", sorted(trials_a), sorted(trials_b))
    result.equal(
        "best trial",
        run_a.data.tags.get("optuna.best_trial"),
        run_b.data.tags.get("optuna.best_trial"),
    )
    for number in sorted(set(trials_a) & set(trials_b)):
        a, b = trials_a[number], trials_b[number]
        params_a = {k: _float(v) for k, v in a.data.params.items()}
        params_b = {k: _float(v) for k, v in b.data.params.items()}
        result.equal(f"trial {number} parameters", params_a, params_b)
        for name in sorted(set(a.data.metrics) | set(b.data.metrics)):
            if name in VARIABLE_TRIAL_METRICS:
                continue
            result.close(
                f"trial {number} {name}",
                a.data.metrics.get(name),
                b.data.metrics.get(name),
                metric_tolerance(name),
            )


def compare(client, id_a, id_b):
    result = Comparison()
    run_a, run_b = client.get_run(id_a), client.get_run(id_b)
    result.check(
        "platforms",
        True,
        f"{run_a.data.tags.get('training.platform')} vs "
        f"{run_b.data.tags.get('training.platform')}",
    )
    for tag in IDENTITY_TAGS:
        result.equal(f"tag {tag}", run_a.data.tags.get(tag), run_b.data.tags.get(tag))
    result.equal("parameters", run_a.data.params, run_b.data.params)
    for name in ("features/selected_features.json", "features/sampling_features.json"):
        result.equal(name, _artifact(client, id_a, name), _artifact(client, id_b, name))
    report_a = json.loads(_artifact(client, id_a, "report.json") or "{}")
    report_b = json.loads(_artifact(client, id_b, "report.json") or "{}")
    for key in ("train_rows", "eligible", "training_days"):
        result.equal(f"report {key}", report_a.get(key), report_b.get(key))
    result.equal(
        "hyperparameters",
        report_a.get("hyperparameters", {}).get("parameters"),
        report_b.get("hyperparameters", {}).get("parameters"),
    )
    validation_a = report_a.get("validation", {})
    validation_b = report_b.get("validation", {})
    for key in ("population_sha256", "predictions_sha256", "confusion_matrix"):
        result.equal(f"validation {key}", validation_a.get(key), validation_b.get(key))
    names = sorted(
        name
        for name in set(run_a.data.metrics) | set(run_b.data.metrics)
        if not name.startswith(VARIABLE_METRICS)
    )
    for name in names:
        result.close(
            f"metric {name}",
            run_a.data.metrics.get(name),
            run_b.data.metrics.get(name),
            metric_tolerance(name),
        )
    compare_predictions(
        result,
        _artifact(client, id_a, "registry/verification_predictions.csv"),
        _artifact(client, id_b, "registry/verification_predictions.csv"),
    )
    compare_trials(result, client, run_a, run_b)
    return result


def main(argv=None):
    from mlflow.tracking import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_a", help="MLflow run id of a registered candidate")
    parser.add_argument("run_b", help="MLflow run id of a registered candidate")
    parser.add_argument("--json", help="Also write the checks to this file")
    args = parser.parse_args(argv)
    result = compare(MlflowClient(), args.run_a, args.run_b)
    result.print(args.run_a, args.run_b)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as target:
            json.dump(
                [
                    {"check": name, "passed": passed, "detail": detail}
                    for name, passed, detail in result.rows
                ],
                target,
                indent=2,
            )
    return 1 if result.failed else 0


if __name__ == "__main__":
    sys.exit(main())
