# MLOps Pipeline for Flight Delay Severity Prediction

LAIA 2026/2027, DEI, University of Coimbra. Group 12.

Predicts the arrival delay severity of US domestic flights from BTS On-Time
Performance data (2022 and 2023), using only information known before the
scheduled departure. The official specification is [essay.pdf](essay.pdf).

| Class | Definition |
| :--- | :--- |
| `on_time` | `ARR_DELAY < 15` |
| `moderate_delay` | `15 <= ARR_DELAY < 60` |
| `severe_delay` | `ARR_DELAY >= 60` |

## Status

Working: ingestion, data contract, preprocessing, temporal splits, encoders,
baseline training, MLflow tracking and registry on VM 1 with nightly backups,
inference in `/classify` and `/labels` on VM 2 (registered on the evaluation
leaderboard), Docker images, CI and image publishing to GHCR, automated image
deployment to VM 2 from GitHub Actions, champion model deployment to VM 2,
Prometheus and Grafana, delayed-label evaluation per round and subgroup,
input drift and label shift detection, and alerts to Discord through
Alertmanager. Since 7 December VM 2 serves the No-Drift model (`champion`
version 4).

Training runs from GitHub Actions on the VM 1 runner, with DVC and continuous
training on the labelled live rounds (bonus), started by hand or by input
drift on a new flight day. The scheduled
jobs of the VMs (monitoring reports, model check, MLflow backup) are GitHub
Actions workflows on their runners. See
[docs/milestones_and_issues.md](docs/milestones_and_issues.md).

## Documentation

| File | Content |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Components and their state |
| [docs/data_decisions.md](docs/data_decisions.md) | Data decisions and justifications |
| [docs/docker_packaging.md](docs/docker_packaging.md) | Images, Compose stack, VM operations and MLflow backups |
| [docs/training.md](docs/training.md) | Training decisions and validation, No-Drift champion and ablations |
| [nodrift_training/README.md](nodrift_training/README.md) | Frozen code that trained the No-Drift champion |
| [docs/model_deployment.md](docs/model_deployment.md) | No-Drift model serving and deployment (Portuguese) |
| [docs/feature_replay.md](docs/feature_replay.md) | No-Drift replay validation (Portuguese) |
| [docs/feature_availability.md](docs/feature_availability.md) | No-Drift temporal audit and monthly evaluation (Portuguese) |
| [docs/milestones_and_issues.md](docs/milestones_and_issues.md) | Roadmap |

## Repository

```text
.github/workflows/  CI, CD, training on VM 1 and the scheduled VM jobs
configs/            All project parameters, the modular overlay and the No-Drift MLflow requirements
data/               raw (Git LFS), processed (ignored), reference statistics
docker/             Serving and training images, Compose stack
nodrift_training/   Frozen Colab code that trained the No-Drift champion (not linted or tested)
notebooks/          EDA and live drift analysis
scripts/            BTS ingestion, temporal splits, VM 2 deployment, VM 1 MLflow backup, smoke test, evidence collection, No-Drift validation and audit
src/api/            FastAPI service
src/data/           Data contract, preprocessing, dataset build, splits
src/features/       No-Drift features, replay and temporal audit
src/models/         Training, experiments and MLflow tracking
src/monitoring/     Prometheus metrics, traffic log, delayed-label evaluation
tests/              pytest suite on synthetic fixtures
```

## Setup

Requires Python 3.12, Git LFS and Docker. Run every command from the repository
root.

```bash
python -m venv venv && source venv/bin/activate
pip install --require-hashes -r requirements.lock
git lfs install && git lfs pull
```

The `requirements*.txt` files list the allowed versions; each `.lock` next to
them pins every package, with hashes, and is what CI and the images install.
After changing a `.txt`, run `bash scripts/lock_requirements.sh` (add
`--upgrade` to move the pins to the newest allowed versions) and commit both.

## Commands

```bash
python -m scripts.ingest_bts                # Download BTS data into data/raw
python -m src.data.make_dataset             # Build data/processed/dataset.parquet
python -m scripts.create_temporal_splits    # Publish the train/validation/test files
pytest tests/                               # Run the tests
flake8 . && black --check . && isort --check-only .
uvicorn src.api.app:app --reload            # API on http://localhost:8000/docs
docker compose -f docker/docker-compose.yml up --build   # API and MLflow
python3 scripts/smoke_test.py http://10.17.0.176:8080/classify   # Deployed API (VPN)
```

## API

`POST /classify` receives flights with the BTS column names and returns one
class per flight, in input order. This is the contract of the evaluation
leaderboard:

```json
{"request_id": "abc", "mode": "live", "instances": [{"FL_DATE": "2024-02-01", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX", "CRS_DEP_TIME": 900}]}
```

```json
{"classifications": ["on_time"]}
```

Each instance is validated on its own, so one bad record never fails the batch.
Unknown fields are ignored, an invalid value is treated as missing, and a flight
without a usable `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` or
`CRS_DEP_TIME` gets `serving.fallback_class` (`on_time`). If the model fails on
the batch, it predicts flight by flight.

`POST /labels` receives the true outcomes of a scored batch (`request_id`,
`mode`, `labels`, `outcomes`) and answers `{"status": "received"}`.

Both endpoints append each request to `logs/traffic/<mode>/` (`TRAFFIC_DIR`), as
`predictions-<date>.jsonl` and `labels-<date>.jsonl`. `mode` is `live`,
`sandbox` or `unknown`, so sandbox and manual traffic stay out of live
monitoring. Inputs are stored only for live traffic.

| Status | Meaning |
| :--- | :--- |
| `200` | Predictions returned, or labels stored |
| `400` | Malformed JSON, missing or empty `instances`, or a body that is not an object |
| `500` | `/labels` could not store the delivery |

`GET /health` reports the service status and the loaded model. The service does
not start without a model. `MODEL_PATH` selects the file, by default
`models/model.joblib`; `MODEL_NAME` and `MODEL_VERSION`, set by the deployment,
name it.

`GET /metrics` serves Prometheus metrics: request rate, latency and errors per
endpoint, and per mode the classes returned, fallbacks, discarded values, batch
sizes and label deliveries. Prometheus scrapes it every 15 s, and Grafana shows
it in the provisioned *Flight delay API* dashboard (port 3000). See
[docs/docker_packaging.md](docs/docker_packaging.md#monitoring).

## CI/CD

| Workflow | Trigger | What it does |
| :--- | :--- | :--- |
| `ci.yml` | Pull requests and pushes to `main` | `lint-and-test` (lock files in sync with the requirements, actionlint, shell syntax, `flake8`, `black`, `isort`, `mypy`, `pip-audit`, `pytest` with at least 80% coverage of `src/`), then `docker-integration` (builds both images, scans them with Trivy and tests the Compose stack) |
| `cd.yml` | `ci.yml` succeeded on a push to `main` | `publish-image` publishes the serving and training images of the tested commit to GHCR, tagged with its SHA, then `deploy-vm2` deploys the serving image to VM 2 |
| `training.yml` | Manual | *Training on VM1*: the `fixed` pipeline retrains the chosen configuration on 2022–2023, `continuous` adds the labelled rounds exported from VM 2 (`dvc repro`, `dvc push`); registers the candidate and, with `promotion: apply` on `main`, may move `champion` and install it on VM 2 (#43, #48). The fixed pipeline also runs in Google Colab (`notebooks/colab_training.ipynb`, #84) |
| `deploy-champion.yml` | Manual | *Ativar champion na VM2*: installs the current `champion` on VM 2 and checks its version on `/health` |
| `deploy-model.yml` | Every hour at :40 UTC | Runs `deploy_model.sh` on VM 2 in case a promotion was not followed by a deployment; does nothing when the version is installed |
| `monitoring-reports.yml` | Every hour at :15 UTC, and manual | Performance report per mode and drift report on VM 2; when a new flight day drifted, starts `training.yml` (continuous, dry-run) |
| `backup-mlflow.yml` | Every day at 03:10 UTC, and manual | Backs up the MLflow database and artifacts on VM 1 |

Merging into `main` requires the `lint-and-test` check to pass. Dependabot
(`.github/dependabot.yml`) proposes weekly updates for the actions and new
digests of the Python 3.12 base image. Python dependencies are updated with
`scripts/lock_requirements.sh`, and `pip-audit` fails CI on a known vulnerability.
