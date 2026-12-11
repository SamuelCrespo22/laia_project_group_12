# Architecture

```text
Developer -> GitHub -> GitHub Actions (tests, image builds, GHCR)
                             |
             +---------------+---------------+
             v                               v
         DEI VM 1                        DEI VM 2
  MLflow tracking and registry -model-> FastAPI (/classify, /predict-period, /labels)
  DVC remote (bonus)                    Prometheus and Grafana
```

The VMs are inside DEI's network and are not reachable from outside it, so
automated deployment needs self-hosted GitHub Actions runners on them.

## Components

| Component | Implementation | State |
| :--- | :--- | :--- |
| Ingestion | `scripts/ingest_bts.py` | Done |
| Data contract | `src/data/contract.py` | Done |
| Preprocessing | `src/data/preprocessor.py`, `make_dataset.py` | Done |
| Temporal splits | `src/data/temporal_split.py`, `scripts/create_temporal_splits.py` | Done |
| Encoders | `src/models/factory.py`, inside the saved pipeline | Done: one-hot that ignores unseen categories (`modular` mode) |
| CI and image publishing | `.github/workflows/` | Done |
| Containers | `docker/` | Done: serving and training images, Compose stacks for local use, VM 1 and VM 2 |
| Training | `src/models/train.py` | Done: baseline, ablations and A/B/C search (`configs/modular.yaml`) |
| Retraining on VM 1 | `.github/workflows/training.yml`, `dvc.yaml`, `src/models/continuous.py`, `src/data/rounds.py` | Done, started by hand or by input drift: the chosen configuration retrained on 2022–2023 (`fixed`) or with the labelled rounds (`continuous`, bonus), with DVC on VM 1 and the promotion rule (#43, #48) |
| No-Drift model | `src/features/`, `src/api/period.py`, `src/api/day_cache.py`, `scripts/*nodrift*` | Done: XGBoost on history visible before departure, trained outside the pipeline and imported into MLflow; `champion` version 4 since 7 December |
| Experiment tracking | `src/models/tracking.py` | Done: runs, registry and aliases |
| Inference | `src/api/app.py`, `src/api/inference.py` | Done: leaderboard `/classify` and `/labels`, one class per instance; `/predict-period` for published BTS days |
| Traffic log | `src/monitoring/traffic.py` | Done: predictions (with class probabilities) and labels by mode, input for monitoring |
| Delayed-label evaluation | `src/monitoring/performance.py` | Done: Macro F1, AUC and confusion matrix per round and day; degraded airlines and airports flagged (4.3) |
| VM deployment | `docker/compose.vm1.yml`, `docker/compose.vm2.yml`, `scripts/deploy_vm2.sh`, `scripts/deploy_model.sh`, `scripts/backup_mlflow.sh` | Done: MLflow on VM 1 with nightly backups (#41), API on VM 2 port 8080, image deployed from GitHub Actions on every merge to `main` (PR #40), keeping the current and previous images; champion installed from GitHub Actions after a promotion, by hand or by the hourly check (#14) |
| Endpoint registration | `scripts/smoke_test.py` | Done: `http://10.17.0.176:8080/classify`, smoke test passed (#10); each new champion is smoke-tested before it is activated |
| System monitoring | `src/monitoring/metrics.py`, `docker/monitoring/` | Done: `/metrics`, Prometheus and Grafana dashboard on VM 2 (#22) |
| Input drift | `src/monitoring/drift.py`, `src/monitoring/psi.py` | Done: PSI per round and day against the train split, label shift in the performance report (#46) |
| Alerts | `docker/monitoring/alert_rules.yml`, `alertmanager.yml` | Done: nine Prometheus rules, tested in CI; Alertmanager posts critical and warning alerts to Discord (#47) |
| Scheduled jobs | `monitoring-reports.yml`, `deploy-model.yml`, `backup-mlflow.yml` | Done: GitHub Actions workflows on the VM runners, in place of the crontabs (PR #83) |

## Design rules

- **No leakage:** the training pipeline only reads columns allowlisted in
  `configs/config.yaml` and marked pre-departure in the data contract. The
  No-Drift champion also reads the aircraft (`TAIL_NUM`), the flight number and
  the outcomes of earlier flights, taken only from flights whose outcome was
  available before the prediction time. The known exception, the choice of the
  aircraft's previous flight, is described in `docs/feature_availability.md`.
- **No train/serve skew:** training and `/classify` use the same
  `build_features`, and encoders are saved with the classifier as one pipeline.
  The No-Drift model is served with the feature code frozen in its bundle.
- **Evaluation:** chronological splits. Pipeline candidates are ranked by mean
  Macro F1 over time-ordered CV folds of the train split, then by multiclass
  log loss; the fixed validation split checks the winner and decides its
  promotion to `champion`. The No-Drift hyperparameters were chosen by Optuna
  on mean validation Macro F1 across its folds.
- **Model promotion:** MLflow registry aliases `staging` and `champion`, which
  replace the deprecated stages. The rule is in `docs/training.md`.
- **Monitoring:** the API exposes request, latency, error and prediction
  metrics on `/metrics`, scraped by Prometheus on VM 2 over the Compose network
  and shown in Grafana. Metric labels take only fixed values (mode, class,
  contract field), so requests cannot create new series. Delayed labels are
  joined with the stored predictions by `request_id` in periodic reports (Macro
  F1, AUC, confusion matrix, and airlines or airports far below the overall
  score). Input drift and label shift are measured with PSI (see
  `docs/data_decisions.md`).
