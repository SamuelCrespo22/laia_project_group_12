# Data decisions

The reasoning behind the data pipeline. Parameters are in `configs/config.yaml`
and column rules are in `src/data/contract.py`.

## Ingestion (#1)

- **Source:** monthly BTS PREZIP archives for 2022 and 2023. Headings are mapped
  to the TranStats names that the evaluation endpoint receives, and `FL_DATE` is
  derived from the calendar columns.
- **No sampling or filtering:** small airline and airport subgroups must survive.
  Sampling is a training parameter, and filtering belongs to preprocessing.
- **Storage:** one Zstandard Parquet per month, because it keeps types and allows
  reading selected columns. Files are in Git LFS.
- **Integrity:** `data/raw/manifest.json` stores each month's SHA-256 and row
  count. Valid months are reused, and missing or corrupt ones are rebuilt.
- **Kept columns:** `COLUMN_MAP` in the contract is the list. Keeping a raw column
  does not approve it as a feature.
- **Anomalies:** invalid flags, negative distances, invalid HHMM times and
  inconsistent dates fail the month. The six negative `CRS_ELAPSED_TIME` values
  in the source are logged and kept.

## Data contract (#12)

`COLUMNS` is the single definition of every column. Ingestion, the API schema and
the leakage checks derive from it, so training and serving agree on what a valid
flight is. It is a Python module because Pydantic models are generated from it.

Required fields are `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` and
`CRS_DEP_TIME`. They identify a scheduled flight and include the monitoring
subgroups. `FlightRecord` rejects a record without them.

`/classify` validates each instance on its own (`src/api/inference.py`), because
the leaderboard scores a batch as a whole and needs one class per instance:

| Situation | Result |
| :--- | :--- |
| Required field missing, null, wrong type or out of range | `serving.fallback_class` for that flight |
| Instance that is not a JSON object | `serving.fallback_class` for that instance |
| Optional field missing | Null |
| Optional field of the wrong type or out of range | Null; one warning per batch |
| Unknown or post-departure field | Ignored |
| Unseen airline or airport | Accepted; the one-hot encoder inside the model ignores it (see Encoders) |
| Model fails on the batch | Predicted flight by flight; failures get the fallback |

`on_time` is the fallback because it is the majority class (79%). Non-finite
numbers count as missing. Only a malformed request (broken JSON, no `instances`
list) returns 400.

`TAIL_NUM` counts as post-departure because aircraft swaps happen up to departure.
`CANCELLED` and `DIVERTED` are outcomes, used only for filtering.

## Preprocessing (#3)

Re-runs on the same raw data produce byte-identical output.

| Step (2022-2023) | Rows |
| :--- | ---: |
| Raw flights | 13,577,024 |
| Cancelled | -269,229 |
| Diverted | -32,378 |
| Missing `ARR_DELAY` | -2 |
| Model dataset | 13,275,415 |

Cancelled and diverted flights have no arrival delay to predict. Class imbalance
is handled at training time, not by resampling.

An allowlist decides which columns reach the features, so a new raw column cannot
leak by default. Configuration loading fails if a listed column is not
pre-departure in the contract.

| Kept column | Reason |
| :--- | :--- |
| `FL_DATE` | Used for splits and calendar features |
| `MONTH`, `DAY_OF_WEEK` | Seasonal and weekly patterns |
| `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` | Airline and airport effects; monitoring subgroups |
| `CRS_DEP_TIME`, `DEP_TIME_BLK` | Delays accumulate during the day |
| `CRS_ARR_TIME`, `ARR_TIME_BLK` | Scheduled arrival period |
| `CRS_ELAPSED_TIME`, `DISTANCE`, `DISTANCE_GROUP` | Duration and route length |

Not kept: `YEAR` (future years are unseen), `QUARTER` and `DAY_OF_MONTH`
(redundant), numeric airport identifiers and city or state names (redundant with
airport codes), `OP_CARRIER_FL_NUM` (high cardinality), `FLIGHTS` (always 1).

`build_features` is the only feature function and uses one record at a time.
`MONTH` and `DAY_OF_WEEK` come from `FL_DATE`, time blocks from the scheduled
times, and `DISTANCE_GROUP` from `DISTANCE`. On the 2022-2023 data, the derived
calendar and distance values match the BTS values.

## EDA findings (#2)

- **Target:** 79.18% `on_time`, 13.89% `moderate_delay`, 6.93% `severe_delay`. The
  thresholds come from the essay.
- **Missing values:** `ARR_DELAY` is absent for all cancelled and diverted flights
  and for only two others, which supports excluding rather than imputing.
- **Time:** delay rates vary by hour, weekday and month, so calendar and time
  features are kept. The share of severe delays was 11.39% in July 2023 and 3.55%
  in November 2023. `CRS_DEP_TIME` is local HHMM, not a continuous quantity.
- **Categories:** 17 airlines, 373 airports and 7,163 routes. No airline or airport
  first appears in 2023, but the route mix changes.
- **Drift 2022 to 2023:** median distance rises from 666 to 679 miles, and median
  scheduled time from 126 to 129 minutes. `WN` grows from 19.43% to 21.01% of
  flights. This supports chronological evaluation.
- **Arrival traffic:** the delay rate is 20.26% below 0.75x usual destination volume
  and 23.19% at 1.5x or more. It is not a feature: the calculation approximates
  arrival dates and uses both years as its reference, and it does not show causality.
- **Scheduled duration:** no overall year-on-year change in the observed duration
  buffer (mean -0.05 minutes), so `CRS_ELAPSED_TIME` and `DISTANCE` are kept as they are.

## Temporal splits (#11)

| Split | Period | All flights | Eligible | `severe_delay` |
| :--- | :--- | ---: | ---: | ---: |
| Train | 2022-01 to 2023-06 | 10,069,694 | 9,811,971 | 7.15% |
| Validation | 2023-07 to 2023-09 | 1,774,191 | 1,738,087 | 8.47% |
| Test | 2023-10 to 2023-12 | 1,733,139 | 1,725,357 | 4.12% |

Random splits would mix past and future, unlike the evaluation on later months.
Periods are contiguous and flights outside them are rejected. Validation covers the
high-delay summer and test the final quarter, so their metrics are not directly
comparable. Two years cannot establish a stable seasonal pattern.

Train is for fitting and validation for model selection. Test is only for the final
evaluation. Any cross-validation must be time-ordered within the training period.

`data/processed/temporal_split_manifest.json` identifies the published files. They
keep the raw columns, including cancelled flights and post-departure columns, so
they must not go directly to a model. `temporal_split` applied to `dataset.parquet`
gives the same periods on eligible flights and allowlisted columns only.

## Encoders (#4)

Encoding is part of the training pipeline built by `src/models/factory.py`, so
it is fitted on the training split only and saved with the classifier in
`pipeline.joblib`. The API applies exactly the same transformation.

| Feature mode | Categorical (`OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`) | Numeric |
| :--- | :--- | :--- |
| `minimal_numeric` | Not used | Imputation from the training split |
| `modular` | Null filled with `__MISSING__`, then one-hot with `handle_unknown="ignore"` | Configurable imputation and scaling |

| Input | `modular` |
| :--- | :--- |
| Category seen in training, however rare | Its own column |
| Unseen category | All zeros, no error |
| Null category | The `__MISSING__` column |

Target encoding is not used because it needs cross-fitting to avoid leakage.
`FL_DATE` is excluded from the features because evaluation uses future years.

A standalone module for Issue #4 (`src/features/encoders.py`) grouped rare
categories below `min_frequency = 0.0001` of the training rows (79 of 372
origin airports, 0.44% of flights; `0.001` would have grouped 256 airports and
6.66% of flights). It was never wired into training once the pipeline moved to
native scikit-learn components in `factory.py`, and it was removed on
1 December 2026 so that this document describes the model that is deployed.

## Drift detection (#46)

`python -m src.monitoring.reference` builds `data/reference/drift_reference.json`
from the published train split (2022-01-01 to 2023-07-01, 9,811,971 flights),
through the same feature step as training. `src.monitoring.drift` compares
each round and each day of live traffic with it (`monitoring.drift` in the
config).

- **Measure:** Population Stability Index, `sum((a - e) * ln(a / e))` over
  buckets, with empty buckets floored at 0.0001. Numeric features use the
  training deciles; categorical features use their training categories, with
  those below 0.5% pooled into `<other>` (49 airports remain, all 17 carriers)
  and values never seen in training in `<unseen>`.
- **Features:** `CRS_DEP_TIME`, `CRS_ARR_TIME`, `CRS_ELAPSED_TIME`, `DISTANCE`,
  `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`. Calendar fields are left out: live
  dates are always outside the training months.
- **Limits:** PSI 0.10 is a warning and 0.25 is drift, the usual convention,
  checked against the data. The reference script computes the PSI of every day
  of the validation and test splits (the six months after training) against
  train. Daily median / 95th percentile / maximum:

  | Feature | Validation (Jul–Sep 2023) | Test (Oct–Dec 2023) |
  | :--- | :--- | :--- |
  | Numeric features | 0.002 / 0.012 / 0.023 | 0.002 / 0.021 / 0.314 |
  | `ORIGIN`, `DEST` | 0.005 / 0.021 / 0.062 | 0.005 / 0.018 / 0.024 |
  | `OP_UNIQUE_CARRIER` | 0.103 / 0.134 / 0.145 | 0.103 / 0.130 / 0.163 |
  | True classes (context) | 0.021 / 0.093 / 0.191 | 0.041 / 0.138 / 0.290 |

  Normal days stay well below 0.10, and 0.25 was crossed on one day out of
  184. The carrier mix sits at warning level throughout: a real change in
  airline shares after June 2023, which retraining on newer data would absorb.
- **Unseen values:** more than 5% unseen values in a categorical feature is
  drift on its own, since the model maps them to an unknown category.
- **Sample size:** without any drift, PSI is about `(buckets - 1) / flights`,
  so ORIGIN's ~50 buckets give ~0.1 at 500 flights. Windows below 2,000
  flights (~0.025 noise) are reported without a verdict.
- **Predictions:** the share of each predicted class is reported, without a
  verdict: the true class mix already moves from day to day with the weather
  (table above), and a class-weighted model does not predict the training
  shares.

## Alerting rules and notifications (#47)

Prometheus evaluates nine alert rules defined in `docker/monitoring/alert_rules.yml`. The rules are generated from `docker/monitoring/alert_rules.yml.template`, using the parameters in `configs/config.yaml` through `scripts/generate_alert_rules.py`.

The thresholds below are initial operational values. They are intended to identify service failures, unusual prediction behaviour and monitoring problems. They must be reviewed using real traffic and operational evidence from VM2.

### Alert thresholds and rationale

| Alert | Threshold | Duration | Rationale |
| :--- | :--- | :--- | :--- |
| `FlightDelayAPIDown` | API unavailable | 2 minutes | Avoids alerts for very short interruptions while identifying sustained service unavailability. |
| `FlightDelayHighP95Latency` | 95th-percentile latency above 2 seconds, with at least 20 requests in 5 minutes | 5 minutes | Detects sustained slow predictions while avoiding decisions based on very few requests. |
| `FlightDelayHigh5xxRate` | More than 5% of requests return HTTP 5xx errors, with at least 20 requests in 5 minutes | 5 minutes | Identifies significant server-side failures without triggering on an isolated error. |
| `FlightDelayHighFallbackRate` | More than 10% of predictions use fallback, with at least 20 predictions in 5 minutes | 5 minutes | Detects excessive reliance on fallback predictions, which may indicate missing inputs or processing problems. |
| `FlightDelayDataDrift` | At least one drifted feature in the last-day window, with at least 2,000 flights | 5 minutes | Uses the drift verdict and minimum sample size already defined in the monitoring configuration. |
| `FlightDelayMacroF1Drop` | Last-day Macro F1 more than 0.10 below the overall score, with at least 100 labelled flights | 5 minutes | Identifies a meaningful decline in predictive performance while requiring a minimum amount of labelled data. |
| `FlightDelayDegradedSubgroup` | At least one airline or airport subgroup reported as degraded | 5 minutes | Highlights potential performance problems affecting particular groups that may be hidden in aggregate metrics. |
| `FlightDelayMonitoringReportStale` | Drift or performance report older than 2 hours | 5 minutes | The documented monitoring jobs run hourly. The two-hour limit tolerates a delayed run while detecting prolonged failures to update reports. |
| `FlightDelayDriftReportMissing` | No drift report metric for live mode | 2 hours | Detects an expected drift report that is unavailable for a sustained period, avoiding immediate alerts during startup. |

The five-minute persistence period reduces alerts caused by short-lived fluctuations. The two-minute API-down threshold is shorter because service availability is more urgent.

The request and prediction minimums prevent alert decisions based on very small samples. These values are starting points, not statistically established production service-level objectives.

### Monitoring report freshness

The monitoring jobs are documented in `docs/docker_packaging.md` as hourly tasks:

- Live performance report: minute 15 of each hour.
- Live drift report: minute 20 of each hour.
- Incremental sandbox performance report: minute 30 of each hour.

The updated crontab was installed and reloaded on VM2 on
11 December 2026. The incremental sandbox processor was also tested
successfully with 3,455,000 flights in an isolated Docker container.
The first automatic cron execution and publication of the sandbox
report have not yet been confirmed.

The sandbox job is isolated and memory-limited because processing its
full history with the previous non-incremental approach exhausted
VM2 memory. Implementation and operational details are documented
in `docs/docker_packaging.md`.

The metric `flight_delay_report_timestamp_seconds` records the generation time of each available monitoring report. Prometheus compares this timestamp with the current time to identify reports older than two hours.

Data drift, Macro F1 and degraded-subgroup alerts require a recent report of the corresponding type. When a report becomes outdated, its quality metrics are no longer treated as current evidence. The report-freshness alert identifies the monitoring problem instead.

The missing-report rule currently covers drift reports in live mode only. Coverage of additional modes and performance reports requires confirmation of which reports are always expected. Performance reporting may depend on the availability of real flight outcomes.

### Notifications and verification

Prometheus forwards firing and resolved alerts to Alertmanager, which is configured to send email notifications through Gmail SMTP.

- SMTP credentials are kept outside version control.
- The repository contains `alertmanager.yml.example`, with placeholder addresses.
- Local credentials and the actual Alertmanager configuration are excluded by `.gitignore`.
- Alertmanager uses `send_resolved: true` to notify the team when an alert clears.

The alert rules are checked with `promtool check rules` and tested using `promtool test rules`. The GitHub Actions workflow `.github/workflows/alerting-ci.yml` also checks the generated rules, Python generator tests, Prometheus configuration, Alertmanager example configuration and Docker Compose structure.

The rule tests cover firing and recovery scenarios, including stale reports preventing quality alerts from remaining active.

The alert rules and their simulated firing/recovery scenarios have
been tested. Alertmanager has also been tested on VM2 with synthetic
firing and resolved notifications delivered through Gmail SMTP.

These tests do not, by themselves, establish that a real Prometheus
rule notification has successfully travelled through the complete
Prometheus -> Alertmanager -> email chain. That end-to-end verification
and supporting evidence are still required.

### Remaining operational verification

Before considering alerting operationally complete, confirm the
first automatic incremental sandbox report publication, demonstrate
an end-to-end Prometheus -> Alertmanager -> email alert and recovery,
and review initial thresholds against observed request volume,
latency, error rates and monitoring report availability.

## Known gaps

- `data/reference/train_feature_statistics.json` (EDA) covers 2022 only
  (6,532,012 eligible flights); drift uses `drift_reference.json`, which covers
  the whole train split.
- The notebook's export cell writes a different format and includes cancelled
  flights, so re-running it would replace the current reference file.
- The reference file covers fewer columns than `eda.reference_features`.
- The `0.0001` threshold has not been compared with `0.001` on model performance.

## Training

See [training decisions and validation](training.md) for the controlled baseline,
temporal CV, experiment search, historical metrics and sklearn refactor.
