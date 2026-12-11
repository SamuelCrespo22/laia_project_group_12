# Roadmap

Status as of 11 December 2026, the submission date, checked against
[essay.pdf](../essay.pdf) and the code on `main`. Full acceptance criteria are
in the GitHub issues; work without an issue is described here.

| Milestone | Due | Goal | Status |
| :--- | :--- | :--- | :--- |
| 1. Data pipeline | 25 Oct | Ingestion, EDA, leakage prevention, splits | Done (DVC bonus in 5.1) |
| 2. Checkpoint (5% of the grade) | 10 Nov | Baseline model, code and experiment versioning, CI/CD, containerized training and serving, endpoint registration | Done |
| 3. Production serving | 24 Nov | Self-hosted runners, persistent MLflow, automated deployment | Done late: VM 1 retraining (3.4) merged on 11 Dec (PR #79) |
| 4. Monitoring | 5 Dec | System metrics, drift, subgroup performance, alerts | Done; alerts were late (11 Dec) |
| 5. Final submission (95% of the grade) | **11 Dec** | Complete system and technical report | System submitted from `main`, with DVC and continuous training (5.1, 5.2) |

**Definition of done:** a dedicated branch and a reviewed pull request with
`Closes #N`, passing CI, unit tests on synthetic fixtures, parameters in
`configs/config.yaml`, and data decisions recorded in `docs/data_decisions.md`.
Column names follow the TranStats form everywhere.

## Coverage of the essay requirements

| Requirement (essay section) | State | Evidence or gap |
| :--- | :--- | :--- |
| Reproducible preprocessing (3A) | Done | `src/data/`, `docs/data_decisions.md` |
| Experiment tracking and registry with promotion (3A, 6A) | Done | MLflow 3.18 on VM 1, aliases `staging` and `champion`, nightly backups (`scripts/backup_mlflow.sh`, #41; `backup-mlflow.yml` since PR #83) |
| Git and GitHub (3A, 6A) | Done | Feature branches, PRs, required `lint-and-test` check |
| DVC (3A, bonus) | Done | `dvc.yaml` with the continuous-training stages, a DVC remote on VM 1, DVC tests in CI (`tests/test_dvc_pipeline.py`) and recovery of any registered training (`src/models/restore.py`) (#48, PR #79) |
| Automated testing in GitHub Actions (3B) | Done | `ci.yml`: jobs `lint-and-test` and `docker-integration` on every pull request and push to `main` |
| Automated **training** in GitHub Actions (3B, 6A) | Done | Experiments ran in Colab; the automated path is the VM 1 retraining (3.4), `training.yml` (*Training on VM1*), started by hand and merged on 11 Dec (PR #79). Before the merge the fixed retraining passed on VM 1 on 8 Dec ([run](https://github.com/SamuelCrespo22/laia_project_group_12/actions/runs/48119587669)) and 9 Dec ([run](https://github.com/SamuelCrespo22/laia_project_group_12/actions/runs/48200466683)), and the continuous one on 11 Dec ([run](https://github.com/SamuelCrespo22/laia_project_group_12/actions/runs/48834692715)) |
| Inference service in Docker (3B) | Done | `docker/Dockerfile`, image on GHCR per commit |
| Automated deployment of the service **and its model** via CI/CD (3B, 6A) | Done | Image: `cd.yml` (`publish-image` → `deploy-vm2`) on every merge to `main`, only after `ci.yml` passes (PR #58, split in PR #71); old images are removed after each deployment (PR #88). Model: `deploy_model.sh` on the VM 2 runner, from the `deploy` job of `training.yml` after an applied promotion, from `deploy-champion.yml` by hand, and every hour from `deploy-model.yml` (PRs #79, #83) |
| `/classify` batch contract, validation, unseen categories (3B) | Done | `src/api/`, leaderboard contract with `/labels` |
| Endpoint registration (3B) | Done | #10 (PR #51): smoke test passed against model version 3; URL and version in `docs/docker_packaging.md` |
| Overall performance monitoring (3C) | Done | `src/monitoring/performance.py` (Macro F1, AUC, confusion matrix), every hour from `monitoring-reports.yml` (PR #83) |
| Subgroup performance, airlines and origin airports (3C) | Done | Degraded subgroups flagged over the last 7 days |
| Input feature drift detection (3C) | Done | `src/monitoring/drift.py`: PSI per round and day against train flights of the same calendar slice, limits calibrated on Jul–Dec 2023 (`docs/data_decisions.md`); label shift per airline and airport in the performance report (PR #56) |
| Alerting strategy, defined and demonstrated (3C) | Done | Nine Prometheus rules in `docker/monitoring/alert_rules.yml`, unit-tested with `promtool` in CI; Alertmanager posts to Discord from VM 2 (#47, PR #76); `FlightDelayAPIDown` demonstrated firing and resolving |
| System monitoring dashboard (4, 6A) | Done | Prometheus and Grafana on VM 2 (#22) |
| Continuous training (bonus) | Done | 5.2: `training.yml` with `pipeline=continuous`, started by hand or dispatched by `monitoring-reports.yml` when a new flight day drifted (`src/monitoring/retrain.py`), with a `dry-run` promotion |
| Technical report (6A) | Outside the repository | 5.3 |

By grading dimension (20% each): model training, code versioning, experiment
versioning, and deployment and monitoring are covered on `main`. **CI/CD
automation** covers tests, image publishing, deployment of the image and the
model, training on VM 1 and the scheduled jobs of the VMs, all from GitHub
Actions.

## Milestone 1

| Id | Work | GitHub | Status |
| :--- | :--- | :--- | :--- |
| 1.1 | Ingestion and raw storage | #1 | Done |
| 1.2 | EDA | #2 | Done |
| 1.3 | Leakage prevention and preprocessing | #3 | Done |
| 1.4 | Encoders for unseen categories | #4 | Done; the encoding lives in the training pipeline, and the unused standalone module was removed (1 Dec) |
| 1.5 | Temporal splits | #11 | Done |
| 1.6 | Data contract | #12 | Done |
| 1.7 | DVC stages (bonus) | #48 | Not started; moved to 5.1 |

## Milestone 2

| Id | Work | GitHub | Status |
| :--- | :--- | :--- | :--- |
| 2.1 | Baseline model and training pipeline | #5 | Done |
| 2.2 | MLflow tracking and registry | #6 | Done |
| 2.3 | `/classify` with the real model | #7 | Done |
| 2.4 | Docker images | #8 | Done |
| 2.5 | CI/CD workflows | #9 | Done; chained and split into `ci.yml` and `cd.yml` in 3.6, training workflow in 3.4 |
| 2.6 | Endpoint registration | #10 | Registered at `http://10.17.0.176:8080/classify` and scored; smoke test passed against model version 3. Done (PR #51) |
| 2.7 | VM provisioning and first deployment | #14 | Done |

## Milestone 3

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 3.1 | Production MLflow on VM 1 | #41 | Done (PR #57, merged 9 Dec): `scripts/backup_mlflow.sh` with tests runs on VM 1 since 7 Dec, from the `MLflow Backup` workflow since 11 Dec (PR #83), and a real backup was restored and checked on 7 Dec | Server on VM 1 with persistent volume and nightly backups; VM 2 installs the `champion`. The backup script is in the repository, the same file runs on VM 1, and a real backup has been restored once (`docs/docker_packaging.md`) |
| 3.2 | Self-hosted runner and image deployment on VM 2 | #42 (PR #40) | Done | A merge to `main` deploys the new image to VM 2, with rollback. First automatic deployment on 3 Dec (`bb89758`); a later merge correctly skipped an outdated run |
| 3.3 | Security of self-hosted runners | None | Done | The repository is public, so *Settings → Actions → Require approval for all external contributors* is on |
| 3.4 | Retraining workflow on VM 1 | #43 | Done (PR #79, merged 11 Dec): the VM 1 runner is registered (`vm1` label, PR #59) and a fixed retraining passed on VM 1 on 8 and 9 Dec | Experiments and model selection run in Colab and are logged to MLflow. VM 1 only retrains the chosen configuration (fixed hyperparameters, no search): `training.yml` runs on a VM 1 runner, pulls the data (Git LFS), trains against the VM 1 MLflow and registers `staging`/`champion`; VM 2 then installs the new champion |
| 3.5 | Import Colab runs into MLflow | #44 | Issue closed on 7 Dec without code: `src.models.register_run` does not exist, so Colab runs are not imported. The No-Drift bundle reached MLflow through `scripts/import_nodrift_mlflow.py` (3.7), removed in PR #79 after the import | Colab cannot reach VM 1. Colab runs `python -m src.models.train --no-tracking` from a commit of this repository; the run directory (summary, metrics, CV, `pipeline.joblib`, provenance) is downloaded, and `python -m src.models.register_run <dir>` from a machine on the VPN logs it exactly like an online run (same tags, commit and split hashes) and applies the promotion rule |
| 3.6 | Chained CI/CD pipeline | #45 | Done (PR #58, merged 9 Dec): the three independent workflows became one chain, which deployed `b65cef8` to VM 2. PR #71 splits it into `ci.yml` and `cd.yml`, keeping the chain with `workflow_run` | `ci.yml` (`lint-and-test` → `docker-integration`) runs on pull requests and pushes to `main`; `cd.yml` (`publish-image` → `deploy-vm2`) starts only when `ci.yml` succeeds on a push to `main`, so only a commit that passed every test is published and deployed. `training.yml` stays separate. The job name `lint-and-test` must not change (required check) |
| 3.7 | No-Drift model in serving | None (PR #55) | Done: `champion` version 4 (No-Drift bundle), promoted on 7 Dec, is served on VM 2 with `NODRIFT_CLASSIFY=1`. `NODRIFT_SMOKE_REQUEST` was set in VM 2's `.env` on 9 Dec, so `deploy_model.sh` can install and roll back bundles; every image deployment since then passed the bundle smoke test | The bundle is imported into the VM 1 MLflow, compared with the champion and promoted; `deploy_model.sh` installs it and passes a known BTS smoke request on VM 2 (`docs/model_deployment.md`) |

## Milestone 4

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 4.1 | Prometheus and Grafana | #22 | Done | |
| 4.2 | Input drift detection | #46 (PRs #53, #54, #56) | Done | Per round, live inputs are compared with the training reference (`data/reference/`), e.g. PSI for numeric features and share shifts for carrier, origin and destination, including unseen categories. Results go to a report and to Prometheus gauges |
| 4.3 | Delayed-label evaluation | #39 (PR) | Done; since PR #87 the report streams the traffic log, as the sandbox history no longer fit in VM 2's memory | Macro F1, AUC and confusion matrix per round; degraded airlines and airports flagged |
| 4.4 | Alerting | #47 | Done (PR #76): deployed to VM 2 on 11 Dec; `FlightDelayAPIDown` demonstrated firing and resolving in Discord | Prometheus rules (or Grafana alerts) for latency, 5xx rate, fallback rate, drift and Macro F1 drops, overall and per subgroup; one alert demonstrated firing, with screenshots for the report |

The performance and drift reports reach Prometheus as gauges on the API's
`/metrics` (#53, #54), listed in `docs/docker_packaging.md` and shown in
Grafana; the alert rules of 4.4 are written on them
([data decisions](data_decisions.md#alerting-47)).

## Milestone 5

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 5.1 | DVC (bonus), together with 5.2 | #48 | Done (PR #79, merged 11 Dec): `dvc.yaml` has ten stages, from the official splits to the candidate's held-out evaluation; the labelled rounds are a DVC-tracked dataset (`data/rounds`) with cache and remote on VM 1. The MLflow run and the registered version record the data version, the `dvc.lock` hash, the Git commit and the training image (id, pinned base image, lock-file hash), and `deploy_model.sh` records each deployment on the version. `python -m src.models.restore` recovers a training's code, configuration and data from MLflow; CI tests `dvc repro`, `dvc push` and that recovery with an empty cache | `dvc.yaml` stages over the existing scripts (`data/raw` stays in Git LFS as a dependency); the labelled evaluation rounds are added to a DVC-tracked dataset with its remote on VM 1; the retraining workflow runs `dvc repro` and `dvc push`, and the MLflow run records the data version |
| 5.2 | Continuous training (bonus) | #48 | Done (PR #79, merged 11 Dec); drift on a new flight day dispatches it since 11 Dec. A smoke run passed on 11 Dec ([run](https://github.com/SamuelCrespo22/laia_project_group_12/actions/runs/48791907697)): 457 labelled rounds exported on VM 2, `dvc repro` and `dvc push` on VM 1, candidate registered as version 7 (alias `smoke-test`); the same run after merging `main` into the branch registered version 8 ([run](https://github.com/SamuelCrespo22/laia_project_group_12/actions/runs/48834692715)). On the same 60,581 held-out flights the candidate reached Macro F1 0.595 and the champion 0.625, so the dry-run would not promote, and `champion` stayed version 4 | A drift or degradation alert triggers `training.yml` on VM 1, which retrains the chosen configuration on 2022–2023 plus the labelled rounds; the new model is promoted only if it beats the champion (rule in `docs/training.md`) |
| 5.3 | Technical report | #49 | Outside the repository | PDF with the five essay sections: dataset and preprocessing, model and training, MLOps pipeline, monitoring and drift, results and challenges |

PR #79 brought 3.4, 5.1 and 5.2 to `main` on 11 Dec. Before the merge, `main`
was merged into the branch and the drift report was made to read both the old
`NODRIFT_*` and the new `PERIOD_*` names of the VM 2 settings, so the served
model and the leaderboard rounds were not affected.

## Risks

- **Retraining never promotes on its own:** drift dispatches `training.yml`
  with a `dry-run` promotion, so a candidate is registered and compared but
  `champion` changes only by hand; no `apply` promotion has run yet. A drop in
  Macro F1 does not start it, since labels arrive late.
- **Scheduled workflows:** GitHub can start them late, which the 2-hour stale
  report alert allows for, and disables them after 60 days without activity in
  a public repository.
- **Self-hosted runners on a public repository:** a pull request from a fork
  could run code on the VMs. Approval for external contributors is on (3.3);
  never approve a fork run without reading its workflow changes.
- **MLflow backups stay on VM 1:** they protect against a broken database or
  a bad upgrade, not against losing the VM.
- **Evaluation rounds keep arriving:** a deployment that breaks `/classify`
  costs leaderboard rounds, so deployments need the health check and rollback
  of `deploy_vm2.sh` and `deploy_model.sh`.
