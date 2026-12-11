# Docker packaging

| Service | Definition | Runs as | Purpose |
| :--- | :--- | :--- | :--- |
| `api` | `docker/Dockerfile` | `appuser` (UID 10001) | FastAPI on port 8000 |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0` | Image default | Tracking server on port 5000 |
| `training` | `docker/Dockerfile.train` | `trainer` (UID 10001) | Runs `python -m src.models.train` |
| `prometheus` | `prom/prometheus:v3.1.0` | Image default | Scrapes `api:8000/metrics` every 15 s, port 9090 |
| `alertmanager` | `prom/alertmanager:v0.28.1` | Image default | Sends alerts to Discord, port 9093 (VM 2 only) |
| `grafana` | `grafana/grafana:11.4.0` | Image default | Dashboards, port 3000 |

Serving and training have separate dependency files, so the serving image has
no MLflow client or data tooling. Both images start from `python:3.12-slim`
pinned by digest (Dependabot proposes new digests) and install their `.lock`
file with `--require-hashes`, so a rebuild of the same commit gets the same
Python packages; only the Debian security fixes from `apt-get upgrade` can
differ. `.dockerignore` keeps data, models, secrets and Git metadata out of
the images.

Compressed image sizes in CI (job summary): serving 233 MB, training 308 MB;
unpacked, about 0.7 GB and 1 GB.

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
change the JSON file; Grafana reloads it within 10 seconds.

| Dashboard row | Panels |
| :--- | :--- |
| Infrastructure and alerts | API up or down and uptime, CPU and resident memory of the API process, firing alerts and a table of pending and firing alerts |
| Service | Loaded model, and over the last hour: `/classify` requests, 5xx rate of `/classify` and `/labels`, `/classify` p95 latency |
| Traffic and errors | Requests per second by endpoint, 4xx and 5xx rate |
| Latency | `/classify` p50, p95, p99; inference time by mode |
| Predictions | Class share (filter by mode), instances per second, fallback share, discarded values by field, batch size, label deliveries |
| Model performance (delayed labels) | Macro F1 by window, recall by class, worst subgroup, AUC and accuracy, degraded subgroups, label shift |
| Input drift | PSI by feature per day and per round, drifted features, unseen categories, predicted class share, report age |

The CPU and memory panels cover the API process only, from the process
metrics of its Prometheus client; VM 2 itself has no exporter.

Locally, Grafana is at `http://localhost:3000` (user `admin`, password `admin`
unless `GRAFANA_ADMIN_PASSWORD` is set) and Prometheus at
`http://localhost:9090`.

On VM 2, `compose.vm2.yml` refuses to start without `GRAFANA_ADMIN_PASSWORD`
in `.env`, and so does every deployment:

```bash
cd /home/mlops/flight-delay
openssl rand -base64 18                     # copy the generated password
echo 'GRAFANA_ADMIN_PASSWORD=<generated password>' >> .env
chmod 600 .env
```

Grafana stores the admin password in `grafana-data` on its first start; a new
value in `.env` later does not change it (use `grafana cli admin
reset-admin-password` inside the container).

The deployment installs `compose.vm2.yml`, but not `docker/monitoring/`: copy
that folder to `/home/mlops/flight-delay/` when it changes, then recreate
Prometheus and Alertmanager (`docker compose -f compose.vm2.yml up -d
--force-recreate prometheus alertmanager`); Grafana picks up the dashboard by
itself. Every container keeps at most three 10 MB log files. Over the VPN, the
API is at `http://<VM 2 address>:8080` (port 8000 is blocked on the DEI VMs;
inside the Compose network it stays 8000), Grafana at `:3000`, Prometheus at
`:9090` and Alertmanager at `:9093`.

### Alerts

The rules and their limits are in [data decisions](data_decisions.md#alerting-47).
Alertmanager posts to Discord through a channel webhook. The webhook URL is a
secret: it lives only on VM 2, in a file that Git ignores and that only the
Alertmanager user (`nobody`, UID 65534) can read:

```bash
cd /home/mlops/flight-delay
mkdir -p monitoring/secrets
printf '%s' '<webhook URL>' > monitoring/secrets/discord_webhook
sudo chown 65534:65534 monitoring/secrets/discord_webhook
sudo chmod 400 monitoring/secrets/discord_webhook
```

After copying `docker/monitoring/` and once `compose.vm2.yml` of the same
commit is installed, start Alertmanager and reload Prometheus:

```bash
chmod 644 monitoring/*.yml
chmod 755 monitoring/secrets
docker compose -f compose.vm2.yml up -d alertmanager
docker compose -f compose.vm2.yml up -d --force-recreate prometheus
```

Prometheus and Alertmanager also run as `nobody`, hence the `chmod`: a copy
that keeps mode 600 fails with `permission denied` on its configuration. A
data volume left by an Alertmanager that ran under another user fails the same
way on `/alertmanager/nflog`; remove `flight-delay_alertmanager-data` and start
Alertmanager again.

`http://<VM 2 address>:9090/alerts` lists every rule and its state, and
`:9093` shows what Alertmanager received. To demonstrate an alert, stop the
API for three minutes outside a leaderboard round:
`FlightDelayAPIDown` goes from pending to firing and reaches Discord, and a
resolved message follows once the API is back.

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

## Evidence for the report

`scripts/collect_evidence.sh` writes one Markdown file with the state of a VM,
each command shown with its output. It only reads, and of `.env` it prints only
`IMAGE_TAG`, `MODEL_VERSION` and `NODRIFT_CLASSIFY`. Copy it next to the VM's
compose file and run it as `mlops`:

```bash
scp scripts/collect_evidence.sh scripts/smoke_test.py mlops@<VM address>:flight-delay/
bash collect_evidence.sh           # VM 1 or VM 2, from the compose file present
bash collect_evidence.sh --smoke   # VM 2: also run the smoke test
```

- **VM 2:** image and model, `/health`, containers, Prometheus targets, active alerts, model deployments, the performance and drift reports.
- **VM 1:** the MLflow container and its `champion`, and the backups.
- **Both:** the crontab (empty: the scheduled jobs are GitHub Actions workflows), the Actions runner and disk use.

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
```

On the VM 2 runner it runs from three workflows: the `deploy` job of
`training.yml` after a promotion applied on `main`; `Ativar champion na VM2`
(`deploy-champion.yml`), started by hand after promoting a `champion` outside
training, which also checks the version on `/health`; and `Deploy Model`
(`deploy-model.yml`) every hour at :40 UTC, in case a promotion was not
followed by either. The script does nothing when the
version is already installed. It recreates only the `api` container, so
Prometheus and Grafana keep running. A new version must pass the `/health`
check, otherwise the previous model is restored and that version is not
retried. Output is in the job log on GitHub.

## Image updates on VM 2

When `ci.yml` passes on a push to `main`, `cd.yml` builds the serving and
training images of that commit, tags them with its SHA and pushes them to GHCR
(`publish-image`). The
published serving image is scanned with Trivy again, with the CI limits, because
it is a new build and `apt-get upgrade` may differ from the one CI tested. The
`deploy-vm2` job then runs `scripts/deploy_vm2.sh <sha>` on a self-hosted
runner on VM 2:

- The runner is `laia-g12-vm2` (labels `self-hosted, linux, vm2`), installed
  in `~/actions-runner` from *Settings → Actions → Runners* and running as a
  service of the `mlops` user, who must be in the `docker` group
  (`sudo ./svc.sh status`).
- The job deploys only if its commit is still the head of `main`, so an older
  run that finishes late does not replace a newer image. The script checks
  this again under the lock (`VERIFY_MAIN_HEAD=true`, set only by `cd.yml`).
- The script waits for `.deploy.lock`, shared with `deploy_model.sh`, installs
  `compose.vm2.yml` and `deploy_model.sh`, pulls the image, writes `IMAGE_TAG`
  to `.env` and recreates only `api`. The new
  container must run the requested image and report `status: ok` and the
  `MODEL_VERSION` of `.env` on `/health`.
- If any of that fails, or the job is cancelled, the previous files and
  `IMAGE_TAG` are restored. While a deployment runs, `.deploy-image.previous` holds the last
  good tag; if it is still there after a crash, the next run starts from it.
- After a successful deployment the script removes the older serving images
  from VM 2 and keeps the running one and the one before it, for a manual
  rollback; GHCR keeps every image. A failed removal is logged and does not
  fail the deployment.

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

The `Monitoring Reports` workflow (`monitoring-reports.yml`) runs both on the
VM 2 runner every hour at :15 UTC, the performance report once per mode, and
on demand from *Run workflow*. GitHub can start scheduled runs late, which the
2-hour `FlightDelayReportStale` alert allows for.

After the drift report, the `retrain on drift` job runs
`python -m src.monitoring.retrain`. When the latest complete flight day has
drifted features of the served model, and no retraining was started for that
day or a later one, it dispatches `training.yml` on `main` with the inputs of
`monitoring.retrain` in `configs/config.yaml` (`continuous`, `smoke`,
`dry-run`), unless a training run is still active. The day is stored in
`/opt/flight-delay/reports/retrain/last.json`, so one drifted day starts one
training. *Run workflow* with `force_retrain` starts one without drift. The
job's `GITHUB_TOKEN` has only `actions: write`; a dispatch made with it does
start the workflow.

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
| `flight_delay_label_psi` | `mode`, `column` | Label shift over the 7-day window, against training in the same months: all flights (`column="all"`) or the most shifted airline or airport |
| `flight_delay_label_shifted_groups` | `mode`, `column` | Airlines or airports whose true class shares reached the 0.25 label-shift limit |
| `flight_delay_drift_psi` | `mode`, `window`, `feature` | PSI of each feature: `last_day` is the latest complete flight day against the same month and weekday in training, `last_round` the latest round against the same departure hours. The dashboard hides the features that differ by construction (month, weekday; per round, departure and arrival times) |
| `flight_delay_unseen_share` | `mode`, `window`, `feature` | Share of values of a categorical feature never seen in training |
| `flight_delay_drifted_features` | `mode`, `window` | Input features of the served model past the drift limits; absent under 2,000 flights (day) or 500 (round) |
| `flight_delay_predicted_share` | `mode`, `window`, `class` | Share of each predicted class, per flight day |
| `flight_delay_drift_flights` | `mode`, `window` | Live flights behind the drift window |
| `flight_delay_report_timestamp_seconds` | `report`, `mode` | When the report was generated; stale or absent means the job stopped |

A missing or malformed report gives no series and never breaks `/metrics`.

## MLflow backups on VM 1

`scripts/backup_mlflow.sh` backs up the MLflow database and artifacts every
night. On VM 1 it runs as the `mlops` user from `/home/mlops/flight-delay/`,
next to `compose.vm1.yml`. The `MLflow Backup` workflow (`backup-mlflow.yml`)
installs the version on `main` there and runs it on the VM 1 runner every day
at 03:10 UTC, and on demand from *Run workflow*. To back up by hand on VM 1:

```bash
bash backup_mlflow.sh
```

Each run:

1. Copies `mlflow.db` to `mlflow-backup.db` inside the volume with SQLite's
   backup API, which stays consistent while MLflow writes, and stops if
   `PRAGMA integrity_check` fails on the copy.
2. Archives `mlflow-backup.db` and `artifacts/` from the running container's
   volume (`--volumes-from`, read-only) into
   `/opt/mlflow-backups/mlflow-<UTC time>.tar.gz`. The archive is written as a
   hidden `.partial` file, read back, and only then renamed, so an
   interrupted run never leaves a file that looks like a backup.
3. Keeps the 7 newest archives (`KEEP`). A failed run deletes nothing, and
   other files in the folder are never touched.

The job log gets `backup ok: <archive> (<size>)`, or `backup FAILED: <step>`. The
backups live on VM 1 itself, so they protect against a broken database or a
bad upgrade, not against losing the VM.

### Restore

Restore into a separate folder first, check it, and only then replace the live
volume. On VM 1, from `~/flight-delay`:

```bash
backup=$(ls -1 /opt/mlflow-backups/mlflow-*.tar.gz | tail -n 1)
mkdir ~/mlflow-restore && tar xzf "$backup" -C ~/mlflow-restore
mv ~/mlflow-restore/mlflow-backup.db ~/mlflow-restore/mlflow.db
```

The restored copy must give the same `champion` as the live server: the same
version, run and `bundle_sha256` tag, and the same digest over every artifact
file of its run, so it works for the joblib model and the No-Drift bundle alike
(unless the champion changed after the backup). The check reads the copy with
MLflow's own client, without a second server: an MLflow 3.18 server takes about
2 GB of memory (1.8 GB with `--workers 1`, measured locally), more than VM 1
has available next to the live server.

```bash
CHAMPION='
import hashlib, os, sys, tempfile
from mlflow import MlflowClient

client = MlflowClient(sys.argv[1])
version = client.get_model_version_by_alias("flight-delay-severity", "champion")
if sys.argv[1].startswith("http"):
    root = client.download_artifacts(version.run_id, "", tempfile.mkdtemp())
else:
    uri = client.get_run(version.run_id).info.artifact_uri
    root = uri.replace("mlflow-artifacts:", "/mlflow/artifacts", 1)
digest, files = hashlib.sha256(), 0
for folder, _, names in sorted(os.walk(root)):
    for name in sorted(names):
        path = os.path.join(folder, name)
        with open(path, "rb") as artifact:
            digest.update(os.path.relpath(path, root).encode() + b"\0")
            digest.update(hashlib.file_digest(artifact, "sha256").digest())
        files += 1
bundle = version.tags.get("bundle_sha256", "-")
print(f"champion version {version.version}, run {version.run_id}, "
      f"bundle_sha256 {bundle}, {files} artifact files, sha256 {digest.hexdigest()}")
'
docker compose -f compose.vm1.yml exec -T -e GIT_PYTHON_REFRESH=quiet mlflow \
  python -c "$CHAMPION" http://127.0.0.1:5000
docker run --rm -e GIT_PYTHON_REFRESH=quiet -v ~/mlflow-restore:/mlflow \
  ghcr.io/mlflow/mlflow:v3.18.0 python -c "$CHAMPION" sqlite:////mlflow/mlflow.db
```

Only if the live data is lost or broken, copy the checked restore into the
live volume (`stop`, not `down`, keeps the container whose volume is mounted):

```bash
docker compose -f compose.vm1.yml stop mlflow
docker run --rm --volumes-from "$(docker compose -f compose.vm1.yml ps -aq mlflow)" \
  -v ~/mlflow-restore:/from:ro alpine:3.20 \
  sh -c 'cp /from/mlflow.db /mlflow/mlflow.db && rm -rf /mlflow/artifacts && cp -a /from/artifacts /mlflow/'
docker compose -f compose.vm1.yml start mlflow
```

Finally remove `~/mlflow-restore`.

Tested on 7 December 2026, locally and on VM 1 (`champion` version 4, the
No-Drift bundle, 62 artifact files): the restored copy gave the same line as
the live server, and one changed artifact byte changed the digest (#41). The
copy into the live volume was not tested.

## MLflow upgrades on VM 1

MLflow migrates its database schema in one direction only, so upgrade a
**copy** first, from a backup restored as in [Restore](#restore).

1. Extract a backup to `~/mlflow-test` (database renamed to `mlflow.db`) and,
   with the new image on port 5001, run `mlflow db upgrade` and then
   `mlflow server --workers 1`. Check `free -h` first: that server takes about
   1.8 GB, and VM 1 (4.8 GB) had only 1.8 GB available on 7 December, so it
   may need to run elsewhere. From VM 2 fetch the `champion` alias and its `pipeline.joblib` from
   port 5001. The file must match `/opt/flight-delay/models/model.joblib`.
2. On VM 1, with the new `compose.vm1.yml`:

   ```bash
   bash ~/flight-delay/backup_mlflow.sh            # fresh backup first
   docker compose -f compose.vm1.yml down          # never -v
   docker compose -f compose.vm1.yml pull
   docker compose -f compose.vm1.yml run --rm mlflow mlflow db upgrade sqlite:////mlflow/mlflow.db
   docker compose -f compose.vm1.yml up -d
   ```

3. Run the `Ativar champion na VM2` workflow and check its log.

The API on VM 2 serves its local model, so it keeps answering while MLflow is
down. Clients must use the same MLflow major version as the server.

## Verification

The `docker-integration` job of `ci.yml` validates the Compose files and the
Prometheus configuration, builds both images, scans them with Trivy (a fixable
HIGH or CRITICAL vulnerability fails the serving image and is only reported for
the training image), checks the non-root users, starts the stack, and checks
`/health`, the Prometheus scrape, the Grafana data source and dashboard, MLflow,
and a test metric logged from the training container. Persistence across
container recreation was verified manually.

## Current limits

- The serving image contains no model, and the API does not start without one.
  Place it at `models/model.joblib`, or `/opt/flight-delay/models/` on VM 2.
- The training image has no Git, so pass the commit in through `GIT_COMMIT`.
- The training image runs the baseline mode. It has no `imbalanced-learn` or
  `tsfresh`, which ablation and search candidates with resampling or tsfresh
  need: run those in the project environment (`requirements.txt`).
- On Linux hosts, the mounted `models/` and `reports/` folders must be writable
  by UID 10001.
