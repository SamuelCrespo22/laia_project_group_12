# Roadmap

Status as of 1 December 2026, checked against [essay.pdf](../essay.pdf) and the
code on `main`. Full acceptance criteria are in the GitHub issues; work without
an issue yet is described here.

| Milestone | Due | Goal | Status |
| :--- | :--- | :--- | :--- |
| 1. Data pipeline | 25 Oct | Ingestion, EDA, leakage prevention, splits | Done (DVC bonus open) |
| 2. Checkpoint (5% of the grade) | 10 Nov | Baseline model, code and experiment versioning, CI/CD, containerized training and serving, endpoint registration | Done, except the #10 evidence |
| 3. Production serving | 24 Nov | Self-hosted runners, persistent MLflow, automated deployment | Late: no runner yet, PR #40 in draft |
| 4. Monitoring | 5 Dec | System metrics, drift, subgroup performance, alerts | Half: metrics and label evaluation done; drift and alerts missing |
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
| Experiment tracking and registry with promotion (3A, 6A) | Done | MLflow 3.18 on VM 1, aliases `staging` and `champion` |
| Git and GitHub (3A, 6A) | Done | Feature branches, PRs, required `lint-and-test` check |
| DVC (3A, bonus) | Missing | #13 |
| Automated testing in GitHub Actions (3B) | Done | `ci.yml`, `docker-ci.yml` |
| Automated **training** in GitHub Actions (3B, 6A) | **Broken** | Experiments run in Colab; the automated path is the VM 1 retraining (3.4). `training.yml` targets a runner that does not exist, the image has no data, and `EXPERIMENT_NAME`/`DATA_PATH` are ignored by `src.models.train` |
| Inference service in Docker (3B) | Done | `docker/Dockerfile`, image on GHCR per commit |
| Automated deployment of the service **and its model** via CI/CD (3B, 6A) | Partial | Image: manual (`IMAGE_TAG` in `.env`), PR #40 pending. Model: `deploy_model.sh` cron on VM 2, outside GitHub Actions |
| `/classify` batch contract, validation, unseen categories (3B) | Done | `src/api/`, leaderboard contract with `/labels` |
| Endpoint registration (3B) | Done, PR pending | #10: smoke test passed against model version 3; URL and version in `docs/docker_packaging.md` |
| Overall performance monitoring (3C) | Done | `src/monitoring/performance.py` (Macro F1, AUC, confusion matrix) |
| Subgroup performance, airlines and origin airports (3C) | Done | Degraded subgroups flagged over the last 7 days |
| Input feature drift detection (3C) | **Missing** | 4.2 |
| Alerting strategy, defined and demonstrated (3C) | **Missing** | 4.4; `prometheus.yml` has no rules |
| System monitoring dashboard (4, 6A) | Done | Prometheus and Grafana on VM 2 (#22) |
| Continuous training (bonus) | Missing | 5.2 |
| Technical report (6A) | **Missing** | 5.3 |
| Self- and peer-assessment (6A) | **Missing** | 5.4 |

By grading dimension (20% each): model training and code versioning are
strong; experiment versioning is strong; **CI/CD automation** is weak until
training and deployment run from GitHub Actions; **deployment and monitoring**
is weak until drift and alerts exist.

## Milestone 1

| Id | Work | GitHub | Status |
| :--- | :--- | :--- | :--- |
| 1.1 | Ingestion and raw storage | #1 | Done |
| 1.2 | EDA | #2 | Done |
| 1.3 | Leakage prevention and preprocessing | #3 | Done |
| 1.4 | Encoders for unseen categories | #4 | Done; the encoding lives in the training pipeline, and the unused standalone module was removed (1 Dec) |
| 1.5 | Temporal splits | #11 | Done |
| 1.6 | Data contract | #12 | Done |
| 1.7 | DVC stages (bonus) | #13 | Open, not started |

## Milestone 2

| Id | Work | GitHub | Status |
| :--- | :--- | :--- | :--- |
| 2.1 | Baseline model and training pipeline | #5 | Done |
| 2.2 | MLflow tracking and registry | #6 | Done |
| 2.3 | `/classify` with the real model | #7 | Done |
| 2.4 | Docker images | #8 | Done |
| 2.5 | CI/CD workflows | #9 | Done (training workflow broken, see 3.4) |
| 2.6 | Endpoint registration | #10 | Registered at `http://10.17.0.176:8080/classify` and scored; smoke test passed against model version 3. To close: merge the PR |
| 2.7 | VM provisioning and first deployment | #14 | Done |

## Milestone 3

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 3.1 | Production MLflow on VM 1 | #41 | Done except the backup script | Server on VM 1 with persistent volume and nightly backups; VM 2 installs the `champion`. `backup_mlflow.sh` lives only on VM 1 and must be committed |
| 3.2 | Self-hosted runner and image deployment on VM 2 | #42 (PR #40, draft) | In progress | A merge to `main` deploys the new image to VM 2, with rollback |
| 3.3 | Security of self-hosted runners | None | Done | The repository is public, so *Settings → Actions → Require approval for all external contributors* is on |
| 3.4 | Retraining workflow on VM 1 | #43 | Broken | Experiments and model selection run in Colab and are logged to MLflow. VM 1 only retrains the chosen configuration (fixed hyperparameters, no search): `training.yml` runs on a VM 1 runner, pulls the data (Git LFS), trains against the VM 1 MLflow and registers `staging`/`champion`; VM 2 then installs the new champion |

| 3.5 | Import Colab runs into MLflow | #44 | Not started | Colab cannot reach VM 1. Colab runs `python -m src.models.train --no-tracking` from a commit of this repository; the run directory (summary, metrics, CV, `pipeline.joblib`, provenance) is downloaded, and `python -m src.models.register_run <dir>` from a machine on the VPN logs it exactly like an online run (same tags, commit and split hashes) and applies the promotion rule |
| 3.6 | One CI/CD workflow | #45 | After PR #40 | `lint-and-test` → `docker-integration` → `publish-image` → `deploy-vm2`, the last two only on `main`, so only a commit that passed every test is published and deployed. `training.yml` stays separate. The job name `lint-and-test` must not change (required check) |

Review of PR #40 (to fix before merging): an older commit can be deployed after
a newer one when two CD runs overlap; the first line of `deploy_vm2.sh` is
blank, so the shebang is ignored; the tests need `flock` and fail on macOS;
debug `print`s are left in the tests; `scripts/validate_cd.py` and
`.github/actionlint.yaml` are not used by CI; the deploy directory is hard-coded
to `/home/mlops/flight-delay`; the docs and `Closes #42` are missing.

## Milestone 4

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 4.1 | Prometheus and Grafana | #22 | Done | |
| 4.2 | Input drift detection | #46 | Not started | Per round, live inputs are compared with the training reference (`data/reference/`), e.g. PSI for numeric features and share shifts for carrier, origin and destination, including unseen categories. Results go to a report and to Prometheus gauges |
| 4.3 | Delayed-label evaluation | #39 (PR) | Done | Macro F1, AUC and confusion matrix per round; degraded airlines and airports flagged |
| 4.4 | Alerting | #47 | Not started | Prometheus rules (or Grafana alerts) for latency, 5xx rate, fallback rate, drift and Macro F1 drops, overall and per subgroup; one alert demonstrated firing, with screenshots for the report |

4.2 and 4.4 share one piece: the periodic jobs on VM 2 (performance and drift)
must publish their results where Prometheus can read them, for example a
gauge file served by the API or a Pushgateway.

## Milestone 5

| Id | Work | GitHub | Status | Done when |
| :--- | :--- | :--- | :--- | :--- |
| 5.1 | DVC (bonus), together with 5.2 | #13 | Not started | `dvc.yaml` stages over the existing scripts (`data/raw` stays in Git LFS as a dependency); the labelled evaluation rounds are added to a DVC-tracked dataset with its remote on VM 1; the retraining workflow runs `dvc repro` and `dvc push`, and the MLflow run records the data version |
| 5.2 | Continuous training (bonus) | #48 | Not started | A drift or degradation alert triggers `training.yml` on VM 1, which retrains the chosen configuration on 2022–2023 plus the labelled rounds; the new model is promoted only if it beats the champion (rule in `docs/training.md`) |
| 5.3 | Technical report | #49 | Not started | PDF with the five essay sections: dataset and preprocessing, model and training, MLOps pipeline, monitoring and drift, results and challenges |
| 5.4 | Assessments and defenses | #50 | Not started | Self-assessment and peer assessment written; every member can explain every component |

## Plan for 1–11 December

Required work comes first; bonuses only once 4.2 and 4.4 are merged.

| Days | Work | Ids |
| :--- | :--- | :--- |
| 1–2 Dec | Close #10: run the smoke test over the VPN, fill in the model version, merge | 2.6 |
| 1–2 Dec | Register the VM 2 runner, fix and merge PR #40 | 3.2 |
| 2–3 Dec | Script that imports a Colab run into MLflow | 3.5 |
| 2–4 Dec | VM 1 runner and a working `training.yml` (retraining only); commit `backup_mlflow.sh` | 3.4, 3.1 |
| 3–4 Dec | One CI/CD workflow, once PR #40 is merged | 3.6 |
| 2–5 Dec | Drift detection with its report and Prometheus gauges | 4.2 |
| 4–6 Dec | Alert rules and a demonstrated alert | 4.4 |
| 6–8 Dec | Bonus, only if 4.2 and 4.4 are merged: CT with DVC | 5.2, 5.1 |
| **8 Dec** | **Feature freeze**: only fixes and documentation afterwards | |
| 6–10 Dec | Technical report (start sections 1 and 2 now, they are already documented), screenshots of MLflow, Grafana and alerts | 5.3 |
| 9–10 Dec | Self- and peer-assessment; each member presents a component they did not build | 5.4 |
| 11 Dec | Submission | |

Each work item needs an owner, and the owners should be spread across the four
members so that everyone has recent work to show at the defense.

## Risks

- **CI/CD dimension:** without 3.2 and 3.4 the pipeline does not train or
  deploy from GitHub Actions, which is the core of that 20%.
- **Self-hosted runners on a public repository:** a pull request from a fork
  could run code on the VMs. Approval for external contributors is on (3.3);
  never approve a fork run without reading its workflow changes.
- **Evaluation rounds keep arriving:** a deployment that breaks `/classify`
  costs leaderboard rounds, so deployments need the health check and rollback
  of PR #40 and `deploy_model.sh`.
- **Defenses:** a member who cannot explain the work of others gets zero, so
  the report and the walkthroughs in 5.4 are not optional.
