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
cd ~/flight-delay
openssl rand -base64 18                     # copy the generated password
echo 'GRAFANA_ADMIN_PASSWORD=<generated password>' >> .env
chmod 600 .env
```

Then copy `docker/compose.vm2.yml` and the `docker/monitoring/` folder to
`~/flight-delay/`, set `IMAGE_TAG` to the merge commit, and run
`docker compose -f compose.vm2.yml pull` and `up -d`. Over the VPN, the API is
at `http://<VM 2 address>:8080`, Grafana at `http://<VM 2 address>:3000` and
Prometheus at `http://<VM 2 address>:9090`.

Port 8000 is blocked on the DEI VMs, so VM 2 publishes the API on 8080, and the
leaderboard registration is `http://<VM 2 address>:8080/classify`. Inside the
container, and for Prometheus over the Compose network, the API stays on 8000.

## Model updates on VM 2

`scripts/deploy_model.sh` installs the MLflow `champion`. Keep it in
`~/flight-delay/` with `compose.vm2.yml` and a `.env` file:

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

Code deployments to VM 2 are managed by the GitHub Actions CD
(Continuous Deployment) workflow described below. Once the self-hosted
runner is configured and the workflow is enabled, manual changes to
IMAGE_TAG are not required for normal code updates.

Manual deployment and rollback procedures are retained for recovery
and maintenance purposes.

## Automated serving image deployment on VM 2

The serving API is deployed to VM 2 using GitHub Actions and a
self-hosted runner.

The workflow is defined in `.github/workflows/cd.yml`, and the
deployment implementation is in `scripts/deploy_vm2.sh`.

### Deployment environment

| Setting | Value |
| :--- | :--- |
| Target machine | DEI VM 2 (`laia-g12-vm2`) |
| Deployment user | `mlops` |
| Deployment directory | `/home/mlops/flight-delay` |
| Docker Compose file | `compose.vm2.yml` |
| Docker Compose service | `api` |
| Runner labels | `self-hosted`, `linux`, `vm2` |
| API health endpoint | `http://localhost:8080/health` |
| Deployment lock | `/home/mlops/flight-delay/.deploy.lock` |
| Container registry | GitHub Container Registry (GHCR) |

The self-hosted runner must be registered with the GitHub repository
before automatic deployment is enabled. Its installation directory
and service configuration must be documented after registration.

The runner requires access to Docker and the deployment directory.
Because the repository is public, runner permissions and workflow
approval policies must be reviewed before production activation.

### Deployment workflow

The deployment process follows these steps:

1. A commit is pushed to the `main` branch.
2. GitHub Actions builds the serving Docker image.
3. The image is published to GHCR using the full commit SHA as its tag.
4. The deployment job runs on the VM 2 self-hosted runner.
5. The workflow checks whether the commit is still the latest
   commit on `main`. Older commits are skipped.
6. `deploy_vm2.sh` downloads the requested image.
7. The script updates `IMAGE_TAG` in the deployment `.env` file.
8. Docker Compose recreates only the `api` service using `--no-deps`.
9. The script checks the running container image and the `/health`
   response, including the expected model version.

Prometheus and Grafana are not recreated by the deployment command.

### Deployment locking

`deploy_vm2.sh` and `deploy_model.sh` use the same lock file:

`/home/mlops/flight-delay/.deploy.lock`

This coordinates serving-image deployment with model updates and
prevents the scripts from modifying the deployment concurrently.

Both scripts must operate from the same directory for locking
to work correctly.

### Automatic rollback and recovery

Before changing the image, the deployment script records the
previous image tag in `.deploy-image.previous`.

If deployment or health verification fails, the script attempts
to restore the previous image and verifies API health again.

The script also handles deployment interruptions and can recover
state recorded by a previous interrupted execution.

The recovery state is removed only after successful deployment
or successful recovery.

### Manual deployment and rollback

Use the following commands only for authorized maintenance or
recovery operations.

Connect to VM 2 and enter the deployment directory:

```bash
cd /home/mlops/flight-delay
```

Inspect the configured image tag:

```bash
grep '^IMAGE_TAG=' .env
```

Inspect the running API container:

```bash
docker compose -f compose.vm2.yml ps api
```

Check the API health endpoint:

```bash
curl -fsS http://localhost:8080/health
```

For an authorized image deployment, run the deployment script
with the full 40-character commit SHA:

```bash
bash /path/to/deploy_vm2.sh <40-character-commit-sha>
```

The deployment script manages image replacement, health checks,
locking and automatic rollback.

To restore a specific previously published image, invoke the
same script with that image's commit SHA. Confirm that the
previous image is still available in GHCR.

Do not modify `.env` or recreate containers manually while
`deploy_model.sh` or another deployment is running.

### Verification

After deployment, verify:

- The API responds successfully on port 8080.
- The running container uses the expected image tag.
- The reported model version matches the expected version.
- Prometheus and Grafana remain available.
- No unresolved deployment recovery state remains.

A successful CI run verifies the code and automated tests, but
does not by itself prove that deployment and rollback work on
the actual VM 2 environment.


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
