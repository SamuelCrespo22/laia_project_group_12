# Roadmap

Status as of 9 December 2026, checked against [essay.pdf](../essay.pdf) and the
code on `main`. Full acceptance criteria are in the GitHub issues; work without
an issue yet is described here.

| Milestone | Due | Goal | Status |
| :--- | :--- | :--- | :--- |
| 1. Data pipeline | 25 Oct | Ingestion, EDA, leakage prevention, splits | Done (DVC bonus open) |
| 2. Checkpoint (5% of the grade) | 10 Nov | Baseline model, code and experiment versioning, CI/CD, containerized training and serving, endpoint registration | Done |
| 3. Production serving | 24 Nov | Self-hosted runners, persistent MLflow, automated deployment | Late: everything done except VM 1 retraining (3.4), which works on its branch and has no pull request yet |
| 4. Monitoring | 5 Dec | System metrics, drift, subgroup performance, alerts | Late: metrics, label evaluation, input drift and label shift done; alerts missing |
| 5. Final submission (95% of the grade) | **11 Dec** | Complete system, report, assessments, individual defenses | Report not started |

**Definition of done:** a dedicated branch and a reviewed pull request with
`Closes #N`, passing CI, unit tests on synthetic fixtures, parameters in
`configs/config.yaml`, and data decisions recorded in `docs/data_decisions.md`.

Every member must demonstrate their own contribution and, at the individual
defense, understand the **whole** project. Column names follow the TranStats
form everywhere.

## Coverage of the essay requirements

| Requirement (essay section) | State | Evidence or gap |
| :--- | :--- | :--- |
| Reproducible preprocessing (3A) | Done | `src/data/`, `docs/data_decisions.md` |
| Experiment tracking and registry with promotion (3A, 6A) | Done | MLflow 3.18 on VM 1, aliases `staging` and `champion`, nightly backups (`scripts/backup_mlflow.sh`, #41) |
| Git and GitHub (3A, 6A) | Done | Feature branches, PRs, required `lint-and-test` check |
| DVC (3A, bonus) | In progress | #48, together with continuous training: `dvc.yaml` and the VM 1 remote on `feature/5.2-dvc-continuous-training`, not yet run on the VMs |
| Automated testing in GitHub Actions (3B) | Done | `ci_cd.yml`: jobs `lint-and-test` and `docker-integration` on every push and pull request |
| Automated **training** in GitHub Actions (3B, 6A) | **Not on `main` yet** | Experiments run in Colab; the automated path is the VM 1 retraining (3.4). The VM 1 runner exists and `training.yml` on `main` targets it (`vm1` label, PR #59), but that version still has no data in the image and `src.models.train` ignores `EXPERIMENT_NAME`/`DATA_PATH`. The working retraining, which passed on VM 1 on 8 and 9 Dec, is on `feature/3.4-vm1-retraining` |
| Inference service in Docker (3B) | Done | `docker/Dockerfile`, image on GHCR per commit |
| Automated deployment of the service **and its model** via CI/CD (3B, 6A) | Partial | Image: `deploy-vm2` job in `ci_cd.yml` on every merge to `main`, only after tests, Docker integration and image publication pass (PR #58). Model: `deploy_model.sh` cron on VM 2, outside GitHub Actions |
| `/classify` batch contract, validation, unseen categories (3B) | Done | `src/api/`, leaderboard contract with `/labels` |
| Endpoint registration (3B) | Done | #10 (PR #51): smoke test passed against model version 3; URL and version in `docs/docker_packaging.md` |
| Overall performance monitoring (3C) | Done | `src/monitoring/performance.py` (Macro F1, AUC, confusion matrix) |
| Subgroup performance, airlines and origin airports (3C) | Done | Degraded subgroups flagged over the last 7 days |
| Input feature drift detection (3C) | Done | `src/monitoring/drift.py`: PSI per round and day against train flights of the same calendar slice, limits calibrated on Jul–Dec 2023 (`docs/data_decisions.md`); label shift per airline and airport in the performance report (PR #56) |
| Alerting strategy, defined and demonstrated (3C) | **Missing** | 4.4; `prometheus.yml` has no rules |
| System monitoring dashboard (4, 6A) | Done | Prometheus and Grafana on VM 2 (#22) |
| Continuous training (bonus) | In progress | 5.2: pipeline and tests on `feature/5.2-dvc-continuous-training`; end-to-end run on the VMs pending |
| Technical report (6A) | **Missing** | 5.3 |
| Self- and peer-assessment (6A) | **Missing** | 5.4 |

By grading dimension (20% each): model training and code versioning are
strong; experiment versioning is strong; **CI/CD automation** is weak until
training runs from GitHub Actions; **deployment and monitoring** is weak until
alerts exist.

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
| 2.5 | CI/CD workflows | #9 | Done; merged into one workflow in 3.6, training workflow in 3.4 |
| 2.6 | Endpoint registration | #10 | Registered at `http://10.17.0.176:8080/classify` and scored; smoke test passed against model version 3. Done (PR #51) |
| 2.7 | VM provisioning and first deployment | #14 | Done |

## Milestone 3

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 3.1 | Production MLflow on VM 1 | #41 | Done (PR #57, merged 9 Dec): `scripts/backup_mlflow.sh` with tests runs on VM 1 since 7 Dec, and a real backup was restored and checked that day | Server on VM 1 with persistent volume and nightly backups; VM 2 installs the `champion`. The backup script is in the repository, the same file runs on VM 1, and a real backup has been restored once (`docs/docker_packaging.md`) |
| 3.2 | Self-hosted runner and image deployment on VM 2 | #42 (PR #40) | Done | A merge to `main` deploys the new image to VM 2, with rollback. First automatic deployment on 3 Dec (`bb89758`); a later merge correctly skipped an outdated run |
| 3.3 | Security of self-hosted runners | None | Done | The repository is public, so *Settings → Actions → Require approval for all external contributors* is on |
| 3.4 | Retraining workflow on VM 1 | #43 | In progress: the VM 1 runner is registered (`vm1` label, PR #59) and a fixed retraining passed on VM 1 on 8 and 9 Dec from `feature/3.4-vm1-retraining`. That branch has no pull request yet, conflicts with `main` in `training.yml`, `requirements.txt` and `docker/requirements-training.txt`, and fails actionlint (SC2086 in `training.yml`) | Experiments and model selection run in Colab and are logged to MLflow. VM 1 only retrains the chosen configuration (fixed hyperparameters, no search): `training.yml` runs on a VM 1 runner, pulls the data (Git LFS), trains against the VM 1 MLflow and registers `staging`/`champion`; VM 2 then installs the new champion |
| 3.5 | Import Colab runs into MLflow | #44 | Issue closed on 7 Dec without code: `src.models.register_run` does not exist, so Colab runs are not imported. The No-Drift bundle reached MLflow through `scripts/import_nodrift_mlflow.py` (3.7) | Colab cannot reach VM 1. Colab runs `python -m src.models.train --no-tracking` from a commit of this repository; the run directory (summary, metrics, CV, `pipeline.joblib`, provenance) is downloaded, and `python -m src.models.register_run <dir>` from a machine on the VPN logs it exactly like an online run (same tags, commit and split hashes) and applies the promotion rule |
| 3.6 | One CI/CD workflow | #45 | Done (PR #58, merged 9 Dec): `ci.yml`, `cd.yml` and `docker-ci.yml` became `ci_cd.yml`; its first run on `main` passed all four jobs and deployed `b65cef8` to VM 2 | `lint-and-test` → `docker-integration` → `publish-image` → `deploy-vm2`, the last two only on `main`, so only a commit that passed every test is published and deployed. `training.yml` stays separate. The job name `lint-and-test` must not change (required check) |
| 3.7 | No-Drift model in serving | None (PR #55) | Done: `champion` version 4 (No-Drift bundle), promoted on 7 Dec, is served on VM 2 with `NODRIFT_CLASSIFY=1`. `NODRIFT_SMOKE_REQUEST` was set in VM 2's `.env` on 9 Dec, so the cron can install and roll back bundles; every image deployment since then passed the bundle smoke test | The bundle is imported into the VM 1 MLflow, compared with the champion and promoted; `deploy_model.sh` installs it and passes a known BTS smoke request on VM 2 (`docs/nodrift-deployment.md`) |

## Milestone 4

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 4.1 | Prometheus and Grafana | #22 | Done | |
| 4.2 | Input drift detection | #46 (PRs #53, #54, #56) | Done | Per round, live inputs are compared with the training reference (`data/reference/`), e.g. PSI for numeric features and share shifts for carrier, origin and destination, including unseen categories. Results go to a report and to Prometheus gauges |
| 4.3 | Delayed-label evaluation | #39 (PR) | Done | Macro F1, AUC and confusion matrix per round; degraded airlines and airports flagged |
| 4.4 | Alerting | #47 | Not started | Prometheus rules (or Grafana alerts) for latency, 5xx rate, fallback rate, drift and Macro F1 drops, overall and per subgroup; one alert demonstrated firing, with screenshots for the report |

The performance and drift reports reach Prometheus as gauges on the API's
`/metrics` (#53, #54), listed in `docs/docker_packaging.md` and shown in
Grafana; 4.4 writes its alert rules on them.

## Milestone 5

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 5.1 | DVC (bonus), together with 5.2 | #48 | In progress on `feature/5.2-dvc-continuous-training`: `dvc.yaml`, the `vm1` remote and the run's data-version tags are in place and tested; not yet run on the VMs | `dvc.yaml` stages over the existing scripts (`data/raw` stays in Git LFS as a dependency); the labelled evaluation rounds are added to a DVC-tracked dataset with its remote on VM 1; the retraining workflow runs `dvc repro` and `dvc push`, and the MLflow run records the data version |
| 5.2 | Continuous training (bonus) | #48 | In progress on the same branch: manual `training.yml` dispatch (`pipeline: continuous`) and promotion on the held-out rounds, tested; the alert trigger waits for #47; no end-to-end run on the VMs yet | A drift or degradation alert triggers `training.yml` on VM 1, which retrains the chosen configuration on 2022–2023 plus the labelled rounds; the new model is promoted only if it beats the champion (rule in `docs/training.md`) |
| 5.3 | Technical report | #49 | Not started | PDF with the five essay sections: dataset and preprocessing, model and training, MLOps pipeline, monitoring and drift, results and challenges |
| 5.4 | Assessments and defenses | #50 | Not started | Self-assessment and peer assessment written; every member can explain every component |

## Plan for 9–11 December

The feature freeze of 8 December has passed. Only 4.4 and 3.4 may still add
features, because without them two grading dimensions stay weak; everything
else is fixes and documentation. Bonuses (5.1, 5.2) are out of reach.

| Days | Work | Ids |
| :--- | :--- | :--- |
| 9 Dec | Alert rules and one alert demonstrated firing, with screenshots | 4.4 |
| 9 Dec | Resolve the conflicts and the actionlint error of `feature/3.4-vm1-retraining`, open its pull request and merge it | 3.4 |
| 9–10 Dec | Technical report (sections 1 and 2 are already documented), screenshots of MLflow, Grafana and alerts | 5.3 |
| 9–10 Dec | Self- and peer-assessment; each member presents a component they did not build | 5.4 |
| 11 Dec | Submission | |

Each work item needs an owner, and the owners should be spread across the four
members so that everyone has recent work to show at the defense. 5.3 and 5.4
have no owner yet.

## Risks

- **CI/CD dimension:** without 3.4 the pipeline does not train from GitHub
  Actions, which is part of the core of that 20%.
- **Self-hosted runners on a public repository:** a pull request from a fork
  could run code on the VMs. Approval for external contributors is on (3.3);
  never approve a fork run without reading its workflow changes.
- **MLflow backups stay on VM 1:** they protect against a broken database or
  a bad upgrade, not against losing the VM.
- **Evaluation rounds keep arriving:** a deployment that breaks `/classify`
  costs leaderboard rounds, so deployments need the health check and rollback
  of `deploy_vm2.sh` and `deploy_model.sh`.
- **Defenses:** a member who cannot explain the work of others gets zero, so
  the report and the walkthroughs in 5.4 are not optional.
