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

`TAIL_NUM` is accepted as a pre-departure field: the leaderboard sends the
assigned aircraft with each flight, so it is known when the prediction is made.
Aircraft swaps can still happen up to departure. The training pipeline does
not use it (it is not in `feature_allowlist`); the No-Drift champion uses it to
follow each aircraft's previous flights (see [training](training.md)).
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
pre-departure in the contract. The allowlist covers the project's training
pipeline; the No-Drift champion adds features from earlier flights, described
under Encoders and in [training](training.md).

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
  thresholds come from the essay. The notebook reads its own copy
  (`eda.arrival_delay_thresholds_minutes`); `tests/test_config.py` keeps it
  equal to `target.thresholds`.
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

The training pipeline uses no target encoding, because it needs cross-fitting
to avoid leakage. The No-Drift champion has two target-derived features,
`route_delay_rate` and `airline_delay_rate`: the share of delayed flights per
route and per airline, built from each fold's training flights only,
accumulated by the day each outcome was released and looked up strictly before
the prediction day (`FoldDelayRates` in `src/features/flightsense.py`). A
flight never sees its own label or a later one; this time ordering replaces
cross-fitting. The tables are frozen in the bundle at the refit cutoff.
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
through the same feature step as training. `src.monitoring.drift` compares live
traffic with it (`monitoring.drift` in the config).

- **How the leaderboard sends flights:** every 30 minutes, a round of 1,000
  flights of one flight day (`FL_DATE`, February 2024 so far), in departure
  order: ~18 rounds cover one day. A round is therefore one slice of the day,
  and compared with the whole train split its departure times always look
  shifted (PSI ~7). Drift is measured at two levels:
  - **Flight day**, once complete (a later day has started): against the
    train flights of the same month and weekday (February Thursdays for
    2024-02-01), since the calendar shapes the schedule.
  - **Round:** against the train flights of the same departure-time blocks
    (`DEP_TIME_BLK`), weighted like the round.
- **Features:** every feature the model can train on (`feature_allowlist`)
  except `FL_DATE`, which is always a new date: the four scheduled times and
  distances (training deciles) and carrier, airports, time blocks, distance
  group, month and weekday (categories). Features that differ by construction
  are reported but never count for a verdict: `MONTH` and `DAY_OF_WEEK`
  (PSI ~8–9 every day, against the whole split), and per round the departure
  and arrival times and blocks. Of the rest, only the input columns of the
  served model count: the No-Drift bundle's manifest when `NODRIFT_CLASSIFY=1`,
  otherwise `MODEL_PATH`. The others are context.
- **Measure:** Population Stability Index, `sum((a - e) * ln(a / e))` over
  buckets, with empty buckets floored at 0.0001. Categories below 0.5% of a
  day (2% of a round) are pooled into `<other>`, and values never seen in
  training go to `<unseen>`.
- **Limits:** PSI 0.10 is a warning and 0.25 is drift, the usual convention,
  checked against the data: the reference script compares every day of the
  validation and test splits (the six months after training) with train,
  whole and cut into 1,000-flight rounds in departure order
  (`round.calibration_size`). Median / 95th percentile / maximum:

  | Feature | Day, Jul–Dec 2023 (184) | Round, Jul–Dec 2023 (3,377) |
  | :--- | :--- | :--- |
  | Times, blocks, duration, distance | 0.001–0.006 / 0.002–0.014 / 0.25 | 0.01 / 0.03 / 0.06–0.08 (duration, distance) |
  | `ORIGIN`, `DEST` | 0.005 / 0.02 / 0.05 | 0.02–0.03 / 0.06–0.09 / 0.38 |
  | `OP_UNIQUE_CARRIER` | 0.13–0.16 / 0.15–0.18 / 0.20 | 0.04 / 0.12–0.13 / 0.70 |

  A day crossed 0.25 once in 184 (departure blocks, 0.252, a holiday
  schedule). A round crossed it in 0.1% (validation) and 0.65% (test) of
  rounds, under one false alarm every three days at 48 rounds a day, and never
  on the same feature in three consecutive rounds, so round-level drift is
  shown on the dashboard and only the day level raises an alert (see
  Alerting). The carrier mix sits at warning level
  throughout: a real change in airline shares after June 2023 (for these
  months the same-calendar reference is only 2022, hence higher than against
  the whole split), which retraining on newer data would absorb.
- **Unseen values:** more than 5% unseen values in a categorical feature is
  drift on its own, since the model maps them to an unknown category.
- **Sample size:** without any drift, PSI is about `(buckets - 1) / flights`,
  ~0.025 for the ~50 buckets of `ORIGIN` at 2,000 flights. Days below 2,000
  flights and rounds below 500 get no verdict.
- **Predictions:** the share of each predicted class per day is reported,
  without a verdict: the true class mix moves from day to day with the
  weather (table above), and a class-weighted model does not predict the
  training shares.
- **First live days (1–10 February 2024):** no day drifts (features at
  0.000–0.009, carriers at 0.08–0.09, almost all of it `YV` and `QX`, absent
  from the live traffic); 11 of 181 rounds drift, all on the carrier mix, 9
  of them the last round of a flight day, a leftover batch spread over
  several hour blocks. Macro F1 per day ranges from 0.26 to 0.39 with no
  input drift behind it: the model over-predicts delays on Thursdays and
  Fridays. Analysis in `notebooks/02_live_drift_analysis.ipynb`.

## Label shift per airline and airport

Input drift only sees the flights sent (`P(X)`); a group can keep the same
flights and change its outcomes (`P(y | group)`), e.g. an airline that became
more punctual. The performance job (`src.monitoring.performance`) compares,
over its 7-day window, the true class shares of all flights and of every
airline and airport with at least 1,000 labelled flights with the training
flights of the same group in the same months (`labels` in the drift
reference), by PSI.

- **Limit:** 0.25, from the validation and test splits cut into 7-day windows
  against training (median / 95th percentile / maximum, share at 0.25):

  | Group | Jul–Sep 2023 | Oct–Dec 2023 |
  | :--- | :--- | :--- |
  | All flights | 0.008 / 0.02 / 0.03, 0% | 0.02 / 0.13 / 0.16, 0% |
  | Airlines | 0.01 / 0.14 / 0.35, 0.5% | 0.04 / 0.25 / 0.45, 5.5% |
  | Airports | 0.01–0.02 / 0.09–0.14 / 0.31, 0.2% | 0.02–0.03 / 0.22 / 0.43, 3% |

  In a quiet quarter, 0 or 1 group per week reaches it; in a bad-weather week
  of the winter quarter, up to 16 at once, with the whole window moving too.
- **Reading:** many groups shifting together with the whole window is weather
  or season, and passes; one group shifting alone, in the same direction week
  after week, is a change of that airline or airport, which the training data
  does not show. Neither is an alert on its own: the alert is a Macro F1 drop
  (degraded subgroups), and label shift explains it.
- **Response:** a lasting change of one group calls for retraining with the
  labelled leaderboard rounds, which carry the new behaviour; the model only
  learns it if it uses that column (the `minimal_numeric` candidates do not).
  A shift of the whole class mix, with stable groups, can be corrected without
  retraining by recalibrating the decision thresholds to the new class shares.
- **First live week:** whole window 0.010; only `ORIGIN` BOS reaches 0.25
  (92% on time against 74% in training Februaries), with the other
  north-eastern airports close behind (EWR, JFK, LGA at 0.21–0.24) and SFO
  the other way (14% severe against 6%): regional weather. Republic (`YX`,
  96% vs 82% on time, 0.23) is the most shifted airline and was already more
  punctual in the second half of 2023 (88% vs 83%): a lasting change.

## Alerting (#47)

Prometheus evaluates `docker/monitoring/alert_rules.yml` and sends firing and
resolved alerts to Alertmanager, which posts `critical` and `warning` alerts to
the team's Discord channel. `info` alerts are only shown in Prometheus
(`/alerts`) and Grafana. `promtool test rules` checks every rule in CI
(`alert_rules_test.yml`).

The leaderboard sends about two live requests an hour, so rate-based rules use
one-hour windows and need no minimum number of requests. The limits below were
checked against VM 2's Prometheus history from 4 to 11 December 2026.

| Alert | Fires when | Severity | Why this limit |
| :--- | :--- | :--- | :--- |
| `FlightDelayAPIDown` | Prometheus cannot scrape the API for 2 minutes | critical | Every round sent while the API is down is lost |
| `FlightDelayServerErrors` | `/classify` or `/labels` returned a 5xx in the last hour, the first one included | critical | No 5xx in the last day; a failed `/classify` costs a round |
| `FlightDelaySlowInference` | p95 of live batch inference above 10 s over one hour | warning | A third of the leaderboard's 30 s limit. Live p95 is under 1 s, but reached 19–30 s in 7 of 139 hours |
| `FlightDelayHighFallbackRate` | More than 10% of a mode's flights got the fallback class in one hour, with at least 100 flights | warning | Live is at 0.03%. Judged per mode, because sandbox rounds test malformed input on purpose |
| `FlightDelayInputDrift` | An input feature of the served model passed PSI 0.25 on the last complete day, with at least 2,000 flights | warning | The day level crossed 0.25 once in 184 calibration days; round-level drift (0.1–0.65% of rounds) stays on the dashboard |
| `FlightDelayMacroF1Drop` | Macro F1 of the last labelled day is more than 0.10 below the overall score, with at least 100 labelled flights | warning | Live daily Macro F1 ranged from 0.26 to 0.39 in the first week of February |
| `FlightDelayDegradedSubgroup` | At least one airline or origin airport is degraded (see Label shift) | info | 4–7 airports are flagged in every hour of the week, so a notification would always be on |
| `FlightDelayReportStale` | A drift or performance report is more than 2 hours old | warning | The jobs run hourly; one late run is tolerated |
| `FlightDelayReportMissing` | No live drift or performance report for 2 hours | warning | Without reports, the model alerts above are silent |

Drift, Macro F1 and subgroup alerts require a report less than 2 hours old,
so a stopped job raises only the stale-report alert.

## Known gaps

- `data/reference/train_feature_statistics.json` (EDA) covers 2022 only
  (6,532,012 eligible flights); drift uses `drift_reference.json`, which covers
  the whole train split.
- The notebook's export cell writes a different format and includes cancelled
  flights, so re-running it would replace the current reference file.
- The reference file covers fewer columns than `preprocessing.feature_allowlist`.
- The `0.0001` threshold has not been compared with `0.001` on model performance.

## Training

See [training decisions and validation](training.md) for the controlled baseline,
temporal CV, experiment search, historical metrics and sklearn refactor.
