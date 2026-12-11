# Docker packaging

| Service | Definition | Runs as | Purpose |
| :--- | :--- | :--- | :--- |
| `api` | `docker/Dockerfile` | `appuser` (UID 10001) | FastAPI on port 8000 |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0` | Image default | Tracking server on port 5000 |
| `training` | `docker/Dockerfile.train` | `trainer` (UID 10001) | Runs `python -m src.models.train` |
| `prometheus` | `prom/prometheus:v3.1.0` | Image default | Scrapes `api:8000/metrics` every 15 s, port 9090 |
| `grafana` | `grafana/grafana:11.4.0` | Image default | Dashboards, port 3000 |

Serving and training have separate dependency files, so the serving image has
no MLflow client or data tooling. `.dockerignore` keeps data, models, secrets
and Git metadata out of the images.

Image sizes in CI: serving 497 MB, training 924 MB.

## Usage

```bash
docker compose -f docker/docker-compose.yml up -d --build   # API, MLflow and monitoring
docker compose -f docker/docker-compose.yml run --rm training
docker compose -f docker/docker-compose.yml down
```

`down -v` also deletes the `mlflow-data` volume, which holds the SQLite database
and the artifacts. Training is in a separate Compose profile, so it never starts
with the API. It reaches MLflow at `http://mlflow:5000` and mounts `data/`
read-only.

## Monitoring

Prometheus reads `/metrics` from the API over the Compose network, so no port
between machines has to be opened for it. It keeps 90 days of data, capped at
2 GB, in the `prometheus-data` volume. Grafana gets its Prometheus data source
and the *Flight delay API* dashboard from `docker/monitoring/grafana/`, and
keeps its own state in `grafana-data`. The dashboard is read-only in the UI:
change the JSON file and restart Grafana.

| Dashboard row | Panels |
| :--- | :--- |
| Service | Loaded model, `/classify` requests per second, 5xx rate, p95 latency |
| Traffic and errors | Requests per second by endpoint, 4xx and 5xx rate |
| Latency | `/classify` p50, p95, p99; inference time by mode |
| Predictions | Class share (filter by mode), instances per second, fallback share, discarded values by field, batch size, label deliveries |

Locally, Grafana is at `http://localhost:3000` (user `admin`, password `admin`
unless `GRAFANA_ADMIN_PASSWORD` is set) and Prometheus at
`http://localhost:9090`.

On VM 2, `compose.vm2.yml` refuses to start without `GRAFANA_ADMIN_PASSWORD`.
Add it to `.env` **before** copying a new `compose.vm2.yml`, otherwise the next
automatic model deployment fails:

```bash
cd /home/mlops/flight-delay
openssl rand -base64 18                     # copy the generated password
echo 'GRAFANA_ADMIN_PASSWORD=<generated password>' >> .env
chmod 600 .env
```

Then copy `docker/compose.vm2.yml` and the `docker/monitoring/` folder to
`/home/mlops/flight-delay/`, set `IMAGE_TAG` to the merge commit, and run
`docker compose -f compose.vm2.yml pull` and `up -d`. Over the VPN, the API is
at `http://<VM 2 address>:8080`, Grafana at `http://<VM 2 address>:3000` and
Prometheus at `http://<VM 2 address>:9090`.

Port 8000 is blocked on the DEI VMs, so VM 2 publishes the API on 8080. Inside
the container, and for Prometheus over the Compose network, the API stays on
8000.

## Endpoint registration

| | |
| :--- | :--- |
| Registered URL | `http://10.17.0.176:8080/classify` (VM 2, reachable only inside the DEI network) |
| Model version at registration | `flight-delay-severity` version 3 (smoke test passed on 1 December 2026) |
| Model version now | Reported by `GET /health` and printed by the smoke test |

`scripts/smoke_test.py` checks the deployed API end to end: `/health`, a batch
with the leaderboard's published example, unseen airline and airports and an
invalid field (one valid class per flight, in order), and a 400 for malformed
requests. It needs only Python 3, so it runs on VM 2 or from any machine on the
VPN, and its requests stay out of live monitoring:

```bash
python3 scripts/smoke_test.py http://10.17.0.176:8080/classify
python3 scripts/smoke_test.py http://localhost:8080 --model-version 7   # on VM 2
```

## Model updates on VM 2

Everything on VM 2 runs as the `mlops` user from `/home/mlops/flight-delay/`.
`scripts/deploy_model.sh` installs the MLflow `champion`. Keep it in that
folder with `compose.vm2.yml` and a `.env` file:

```bash
IMAGE_TAG=<commit SHA on main>
MLFLOW_URL=http://<VM 1 address>:5000
```

The VM needs `jq` and write access to `/opt/flight-delay/models`. The API
stores `/classify` and `/labels` traffic in `/opt/flight-delay/traffic`, which
must be writable by the container user:

```bash
sudo mkdir -p /opt/flight-delay/traffic
sudo chown 10001:10001 /opt/flight-delay/traffic
```

```bash
bash deploy_model.sh                 # Check once
bash deploy_model.sh --install-cron  # Check every 5 minutes
```

The script does nothing when the version is already installed. It recreates
only the `api` container, so Prometheus and Grafana keep running. A new version
must pass the `/health` check, otherwise the previous model is restored and that
version is not retried. Output is in `deploy_model.log`.

## Image updates on VM 2

Every push to `main` builds the serving image, tags it with the commit SHA and
pushes it to GHCR (`cd.yml`). The `deploy-vm2` job then runs
`scripts/deploy_vm2.sh <sha>` on a self-hosted runner on VM 2:

- The runner is `laia-g12-vm2`, with the labels `self-hosted, linux, vm2`. It
  runs as a service of the `mlops` user, who must be in the `docker` group.
  It was set up as `mlops` from *Settings → Actions → Runners → New
  self-hosted runner*: the download and `./config.sh` commands from that page
  in `~/actions-runner` (the token is in the command; `vm2` was added later as
  a label in the runner's page), then `sudo ./svc.sh install mlops` and
  `sudo ./svc.sh start`, so it survives logouts and reboots. Check it with
  `sudo ./svc.sh status`.
- The job deploys only if its commit is still the head of `main`, so an older
  run that finishes late does not replace a newer image. The script checks
  this again under the lock (`VERIFY_MAIN_HEAD=true`, set only by `cd.yml`).
- CI checks `cd.yml` with `scripts/validate_cd.py` and actionlint
  (`.github/actionlint.yaml` declares the `vm2` label).
- The script waits for `.deploy.lock`, shared with `deploy_model.sh`, pulls the
  image, writes `IMAGE_TAG` to `.env` and recreates only `api`. The new
  container must run the requested image and report `status: ok` and the
  `MODEL_VERSION` of `.env` on `/health`.
- If any of that fails, or the job is cancelled, the previous `IMAGE_TAG` is
  restored. While a deployment runs, `.deploy-image.previous` holds the last
  good tag; if it is still there after a crash, the next run starts from it.

Logs are in the job output on GitHub. To deploy or roll back by hand, run the
script as `mlops` from any checkout, with a full commit SHA whose image is in
GHCR. It always works in `/home/mlops/flight-delay`:

```bash
bash scripts/deploy_vm2.sh <commit SHA>
```

## Delayed-label evaluation on VM 2

`python -m src.monitoring.performance` joins the stored `/classify` batches
with the `/labels` deliveries by `request_id`. For each round (one leaderboard
request), each day and the whole history, it reports Macro F1, one-vs-rest AUC
and the confusion matrix. Over the last 7 days, airlines and
airports with at least 100 labelled flights are flagged when their Macro F1 is
more than 0.10 below the overall score (`monitoring.performance` in
`configs/config.yaml`).

- AUC uses the class probabilities that the API writes to the traffic log
  (never to the response), so batches scored by an older image have none.
- Subgroups need the inputs, which only live traffic keeps.

It runs in the serving image, so VM 2 needs nothing else installed:

```bash
sudo mkdir -p /opt/flight-delay/reports
sudo chown 10001:10001 /opt/flight-delay/reports
```

```cron
15 * * * * cd $HOME/flight-delay && docker compose -f compose.vm2.yml run --rm --no-deps -v /opt/flight-delay/reports:/app/reports api python -m src.monitoring.performance --mode live >> performance.log 2>&1
20 * * * * cd $HOME/flight-delay && docker compose -f compose.vm2.yml run --rm --no-deps -v /opt/flight-delay/reports:/app/reports api python -m src.monitoring.drift >> drift.log 2>&1
30 * * * * /home/mlops/performance-test/run-sandbox.sh >> /home/mlops/performance-test/sandbox.log 2>&1
```

### Incremental sandbox reporting on VM2

Sandbox reporting is scheduled separately from live reporting because the
sandbox traffic history is significantly larger. The standard non-incremental
sandbox execution previously exhausted the available VM2 memory.

The repository script `scripts/run_sandbox_incremental_vm2.sh` runs the
incremental performance processor in an isolated Docker container.

Operational safeguards:

- A 1 GiB container memory limit and a 1.5 GiB memory-plus-swap limit.
- A 10-minute execution timeout.
- A file lock to prevent overlapping sandbox runs.
- Read-only traffic input and a read-only performance Python module.
- Temporary report generation followed by JSON validation.
- Publication using `os.replace` only after successful processing.

The script uses `src/monitoring/performance.py` from the repository by
default. Set `PERFORMANCE_FILE` to an absolute path when the Python module
is deployed separately.

For the current VM2 installation, the cron invokes
`/home/mlops/performance-test/run-sandbox.sh`, and the incremental module
is installed at `/home/mlops/performance-test/performance.py`.
This installation is VM-specific and must not be confused with the
repository script's default layout.

For a new deployment, install the repository script and the matching
performance module on VM2, configure their paths, validate the script
with `bash -n`, and only then register the hourly cron entry.
The deployment workflow does not yet provision these files automatically.

The incremental implementation was tested against 3,455,000 sandbox
flights in an isolated container. Its first automatic scheduled execution
and production publication remain to be confirmed.

Reports: `/opt/flight-delay/reports/performance/<mode>/performance.{json,md}`
and `/opt/flight-delay/reports/drift/live/drift.{json,md}` (drift needs the
inputs, which only live traffic keeps; method and limits in
`docs/data_decisions.md`).

The API mounts that folder read-only at `/reports` (`REPORTS_DIR`) and, on
every scrape of `/metrics`, turns the latest report of each mode into gauges
for Prometheus and the alerts (`src/monitoring/report_metrics.py`):

| Gauge | Labels | Value |
| :--- | :--- | :--- |
| `flight_delay_macro_f1` | `mode`, `window` | Macro F1 `overall`, of the `last_day` and of the `last_round` |
| `flight_delay_class_recall` | `mode`, `window`, `class` | Recall of each class; a drop in `severe_delay` can hide behind a stable Macro F1 |
| `flight_delay_accuracy` | `mode`, `window` | Context for the dashboard only: always `on_time` already scores about 0.79 |
| `flight_delay_auc_ovr` | `mode`, `window` | Mean one-vs-rest AUC, when probabilities were logged |
| `flight_delay_labelled_flights` | `mode`, `window` | Labelled flights behind each score |
| `flight_delay_degraded_subgroups` | `mode`, `column` | Degraded airlines (`OP_UNIQUE_CARRIER`) or airports (`ORIGIN`, `DEST`) |
| `flight_delay_worst_subgroup_macro_f1` | `mode`, `column` | Lowest Macro F1 among the airlines or airports with enough flights |
| `flight_delay_report_skipped` | `report`, `mode`, `reason` | Entries the report could not use (unreadable lines, labels without predictions, rounds awaiting labels, ...) |
| `flight_delay_drift_psi` | `mode`, `window`, `feature` | PSI of each feature against the train split, for the `last_day` and `last_round` |
| `flight_delay_unseen_share` | `mode`, `window`, `feature` | Share of carriers or airports never seen in training |
| `flight_delay_drifted_features` | `mode`, `window` | Features past the drift limits; absent when the window has under 2,000 flights |
| `flight_delay_predicted_share` | `mode`, `window`, `class` | Share of each predicted class |
| `flight_delay_drift_flights` | `mode`, `window` | Live flights behind the drift window |
| `flight_delay_report_timestamp_seconds` | `report`, `mode` | When the report was generated; stale or absent means the job stopped |

A missing or malformed report gives no series and never breaks `/metrics`.
The CD workflow does not copy `compose.vm2.yml`, so after this change copy it
to `/home/mlops/flight-delay/` and recreate the API once.

## MLflow upgrades on VM 1

MLflow migrates its database schema in one direction only, so upgrade a
**copy** first. The nightly backups in `/opt/mlflow-backups/` hold
`artifacts/` and the database as `mlflow-backup.db`; rename it to `mlflow.db`
when restoring.

1. Extract a backup to `~/mlflow-test` (database renamed to `mlflow.db`), run
   the new image on port 5001 with `mlflow db upgrade` before `mlflow server`,
   and from VM 2 fetch the `champion` alias and its `pipeline.joblib` from
   port 5001. The file must match `/opt/flight-delay/models/model.joblib`.
2. On VM 1, with the new `compose.vm1.yml`:

   ```bash
   bash ~/flight-delay/backup_mlflow.sh            # fresh backup first
   docker compose -f compose.vm1.yml down          # never -v
   docker compose -f compose.vm1.yml pull
   docker compose -f compose.vm1.yml run --rm mlflow mlflow db upgrade sqlite:////mlflow/mlflow.db
   docker compose -f compose.vm1.yml up -d
   ```

3. On VM 2, run `bash deploy_model.sh` and check `deploy_model.log`.

The API on VM 2 serves its local model, so it keeps answering while MLflow is
down. Clients must use the same MLflow major version as the server.

## Verification

`docker-ci.yml` validates both Compose files and the Prometheus configuration,
builds both images, checks the non-root users, starts the stack, checks
`/health`, that Prometheus has scraped the API metrics, that Grafana has the
data source and the dashboard, and MLflow, and logs a test metric from the
training container. Metadata and artifact persistence across
container recreation was verified manually.

## Current limits

- The serving image contains no model, and the API does not start without one.
  Place it at `models/model.joblib`, or `/opt/flight-delay/models/` on VM 2.
- The training image has no Git, so pass the commit in through `GIT_COMMIT`.
- On Linux hosts, the mounted `models/` and `reports/` folders must be writable
  by UID 10001.
