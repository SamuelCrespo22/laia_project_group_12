# Training decisions and validation

How the No-Drift champion was trained, how the project's own training pipeline
is built, and the evidence behind each model that was promoted.

## Current champion

Since 7 December the `champion` (version 4 of `flight-delay-severity`) is the
No-Drift model: an XGBoost classifier on features built from flight history
visible before the scheduled departure. It was trained in Google Colab on a
GPU, outside this pipeline. Its code is frozen in
[nodrift_training/](../nodrift_training/README.md), and its study, folds,
refits and code are in the VM 1 MLflow (experiments `laia/nodrift/optuna-joint`
and `laia/nodrift/final-refit`).

### Validation design

Training and selection use only the published train split (2022-01-01 to
2023-06-30, 546 days). The project's validation split (July to September 2023)
only compares the deployed model with the previous champion. No MLflow run
uses the test split (October to December 2023).

The 546 days form three nested time folds. Each fold has a training part
(TrS), an inner validation window (V, the last 20% of the days before the
fold's test window) and a test window (Te). The Te boundaries are those of the
pipeline's `TimeSeriesSplit`.

| Fold | TrS | V | Role |
| --- | --- | --- | --- |
| 0 | 2022-01-01 to 2022-04-20 | 2022-04-21 to 2022-05-18 | Checks the winner once after the study |
| 1 | 2022-01-01 to 2022-08-07 | 2022-08-08 to 2022-10-01 (1,008,467 flights) | Optuna score |
| 2 | 2022-01-01 to 2022-11-24 | 2022-11-25 to 2023-02-14 (1,404,918 flights) | Optuna score |

The Te window of fold 2, **T = 2023-02-15 to 2023-06-30**, is the holdout. No
choice is made on it.

Each fit uses a 5% class-stratified leverage-score sample (coreset) of the
fold's eligible training rows, about 100,000 flights per Optuna fold. Scoring
uses every eligible flight of V or T, at the natural class mix.

### Features

The catalogue has 435 candidate features, all computed at the prediction time
from events whose outcome was already available (see
[data decisions](data_decisions.md) for the delay rates):

- **Aircraft rotation**: delay of the aircraft's previous flight, turnaround,
  delays accumulated by the aircraft that day, cumulative distance and
  airtime.
- **Entity histories**: mean delays, taxi times, durations and delay
  recovery per origin, destination, airline, route and airline-airport pair,
  over 6-hour and 24-hour windows.
- **Network state**: global arrival-delay statistics over the previous hour,
  the last 6 hours, the previous day and the day so far.
- **Relations**: differences between those histories, e.g. route against
  network or airline against airport.
- **Schedule**: cyclic departure and arrival times, day of year, scheduled
  speed, destination.

XGBoost total gain ranks the candidates on each fold's coreset, using training
rows only. A trial keeps the top `k` features among its chosen windows. The
deployed model has **217 features**, taken from fold 2's ranking. The
highest-ranked are the previous flight's arrival delay, the turnaround, the
airline delay rate, the airline's delay on the route over the last 24 hours
and the number of flights that have arrived across the network so far that
day.

### Search

The Optuna study `laia-nodrift-joint-feature-windows-gain` uses TPE with seed
42 and maximizes the mean Macro F1 over V of folds 1 and 2. It has 75 complete
trials; a 76th was interrupted.

| Parameter | Range | Trial 66 |
| --- | --- | --- |
| History windows | Combinations of 6h, 24h, previous hour, previous day, day to date | 24h + 6h + day to date + previous day |
| `k` | 5 to 300 | 217 |
| `class_weight` | uniform, balanced | balanced |
| `n_estimators` | 200 to 1500 | 876 |
| `max_depth` | 3 to 10 | 10 |
| `learning_rate` | 0.01 to 0.3, log | 0.0113 |
| `min_child_weight` | 1 to 30 | 27.9 |
| `subsample`, `colsample_bytree` | 0.6 to 1 | 0.70, 0.73 |
| `gamma` | 0 to 5 | 2.43 |
| `reg_alpha`, `reg_lambda` | 1e-5 to 10, log | 0.0028, 0.00013 |

Trial 0 is a fixed reference: the top 200 features, all windows, uniform
weights and the XGBoost hyperparameters of the fold baselines. It reached a
mean Macro F1 of 0.5661 (0.5778 and 0.5544). Trial 66 reached **0.6198**
(0.6192 and 0.6205; severe-delay F1 0.541 and 0.568). The six best trials lie between 0.6194 and 0.6198. Trial 66 is the maximum, but
the differences between them are noise.

### Refits and results

`nodrift_final.py` fits trial 66's configuration twice. Each refit keeps the
previous sample and tops it up to 5% of the eligible rows.

| Refit | Trained on | Rows | Evaluated on | Macro F1 |
| --- | --- | ---: | --- | ---: |
| `tr_v` | 2022-01-01 to 2023-02-14 (TrS and V of fold 2) | 169,369 | T, 2,508,989 flights | **0.6311** |
| `tr_v_t` (deployed, version 4) | The whole train split, delay rates frozen at 2023-07-01 | 294,736 | Project validation, 1,738,087 flights | **0.6277** |

On T, `tr_v` reaches accuracy 0.795, balanced accuracy 0.617, log loss 0.618
and ROC AUC 0.817 (one-vs-rest macro). Per class:

| Class | Precision | Recall | F1 | Flights |
| --- | ---: | ---: | ---: | ---: |
| on_time | 0.884 | 0.892 | 0.888 | 1,933,265 |
| moderate_delay | 0.423 | 0.447 | 0.435 | 383,066 |
| severe_delay | 0.643 | 0.512 | 0.570 | 192,658 |

The study score (0.620), T (0.631) and the project validation (0.628) agree,
so the selection did not overfit V. Version 4 replaced version 3 (0.4081 on
the same validation file, see [Ablation results](#ablation-results)) under the
promotion rule below. The comparison is not like for like: version 3 uses
only scheduled fields and the airline and airport codes, so the gain comes from
the history features.

### Limits

- The delay rates are frozen at the refit cutoff, so they do not learn from
  flights after June 2023.
- The replay uses BTS's final `TAIL_NUM` as the aircraft known at prediction
  time. The rule that picks the aircraft's previous flight is audited in
  [feature_availability.md](feature_availability.md).
- The test split (October to December 2023) is still available for a final
  estimate.
- The refit's directory in `summary.json` is named `nodrift_final_trial70`,
  but the refit is trial 66's, as `frozen.json` and the MLflow tags show.
- Version 6 is a retraining of the same configuration on VM 1
  (`flight-delay/nodrift-retraining`). It holds the `staging` alias, with a
  validation Macro F1 of 0.6287, and has not been promoted.

The rest of this document describes the project's own training pipeline,
which still produces the new candidates.

| Topic | Document (Portuguese) |
| --- | --- |
| Serving, `/predict-period` and VM 2 deployment | [model_deployment.md](model_deployment.md) |
| Replay validation | [feature_replay.md](feature_replay.md) |
| Temporal audit and monthly evaluation | [feature_availability.md](feature_availability.md) |

## Configuration and scope

`python -m src.models.train` runs the five baselines in `configs/config.yaml`
from the published split manifest. Paths, target thresholds, temporal
intervals, feature columns, models and their hyperparameters, sample size,
seed, threads and batch sizes are all in that YAML. Each candidate exports its
effective configuration, with fitted defaults, as `config.json`; `random_state`
and `n_jobs` come from the global `seed` and `threads`.

The default is the **controlled** profile: 100,000 training flights, seed 42,
one thread, 10,000-row read/evaluation batches and three CV folds.
`memory_budget_mb` guards the retained data with 8x DataFrame headroom; it is
not an OS-enforced RAM cap. Full-data fitting is `sample_size: null` with an
adequate budget; the controlled run is not evidence of full-data training or
final-test performance.

The optional `configs/modular.yaml` overlay (ablations and A/B/C search) is
separate from this baseline and was not used to justify the selection below.

## Inputs, eligibility and missing values

The reader resolves `data/processed/temporal_split_manifest.json` through
`load_published_splits()`, projects only the required columns and scans in
bounded PyArrow batches. The split files hold raw rows; training applies the
same filtering, features and target as ingestion.

Only `CANCELLED == 0`, `DIVERTED == 0` and observed `ARR_DELAY` are kept;
unknown flags are excluded too. These rows have no completed-flight label, so
the filter defines the prediction population. No flight is dropped for a large
finite delay. Impossible or fractional HHMM, negative distance and nonfinite
schedule/outcome values fail validation. Missing optional schedule fields stay
missing, and a nonpositive scheduled duration becomes missing, so the row and
its label are kept.

Median imputation is learned on each fold's training rows only; it is a simple
reference robust to skewed duration/distance and valid extremes, not a tuned
imputer. Logistic Regression gets a StandardScaler after imputation because
HHMM, miles and minutes have different scales under L2 regularization. Dummy
and LightGBM use passthrough: the first ignores features, and tree splits do
not need standard units.

## Features and encoding

The 13-column allowlist (`preprocessing.feature_allowlist`) is the safety
boundary. The baseline's ColumnTransformer uses seven numeric columns:

| Feature | Origin | Reason |
| --- | --- | --- |
| `MONTH` | From `FL_DATE` | Seasonality without a year identifier |
| `DAY_OF_WEEK` | From `FL_DATE`, Monday=1 | Weekly patterns |
| `CRS_DEP_TIME` | Scheduled HHMM | Time of day known before departure |
| `CRS_ARR_TIME` | Scheduled HHMM | Complements route and schedule |
| `CRS_ELAPSED_TIME` | Scheduled minutes | Planned duration, never actual |
| `DISTANCE` | Route miles | Known before departure |
| `DISTANCE_GROUP` | `floor(DISTANCE/250)+1`, capped at 11 | Coarse BTS distance bands |

`FL_DATE` is used for ordering, calendar features and folds, never as an input.
`OP_UNIQUE_CARRIER` and `ORIGIN` are kept as subgroup metadata. `DEST`, the
carrier/origin codes and time-block strings are left out of `minimal_numeric`
to keep it a numeric reference; this is not evidence that they are unhelpful.
Year, identifiers and post-departure variables are excluded (see
[data decisions](data_decisions.md)). `ARR_DELAY` builds y and never enters X.

The `modular` mode adds a categorical SimpleImputer (`__MISSING__`) and
OneHotEncoder with `handle_unknown='ignore'`, both inside the serialized
pipeline. A rare code seen in training keeps its column; an unseen code becomes
all zeros. There is no target or frequency encoding and no rare-category
grouping.

Binning, feature selection, outliers and tsfresh are disabled in the baseline.
The inactive IQR settings (factor 1.5, minimum group 20), selector `k: all` and
the overlay's z-score threshold 3 are conventions, not cutoffs selected on BTS
data. BTS has no per-record history for causal tsfresh features, so none are
fabricated, and no future-flight aggregate is used.

## Target thresholds

`target.thresholds.on_time_max=15` and `moderate_delay_max=60`: on_time is
`<15`, moderate is `15 <= delay < 60`, severe is `>=60` minutes. These are fixed
operational definitions shared by EDA, training and serving, not cutoffs tuned
on validation or test. Tests cover both boundaries. Classifiers return their
ordinary predicted class; there is no tuned decision threshold.

## Temporal sampling and cross-validation

Intervals: train `[2022-01-01, 2023-07-01)`, fixed validation
`[2023-07-01, 2023-10-01)`, reserved test `[2023-10-01, 2024-01-01)`. Input
dates must respect them.

The 100,000-flight sample gives each eligible training day a roughly
proportional quota (at least one row) with seeded random priority inside the
day. It covers all 546 days and 18 months; it is neither class balancing nor a
random split. It holds 78,551 on_time, 14,221 moderate and 7,228 severe flights,
and every candidate gets the same sample and folds. The size bounds memory
(about 396 MiB peak in the run) while keeping minority examples in every fold;
it was not tuned on validation.

`TimeSeriesSplit` runs over sorted unique flight days and maps back to rows, so
no day is split between train and CV validation, and `cv_splits` must be at
least two. `cross_validate` clones a fresh pipeline per fold, so no fitted
statistic crosses fold boundaries. The folds of the recorded run:

| Fold | Train dates | Train rows | CV dates | CV rows |
| --- | --- | ---: | --- | ---: |
| 1 | 2022-01-01 to 2022-05-17 | 24,318 | 2022-05-18 to 2022-10-01 | 25,795 |
| 2 | 2022-01-01 to 2022-10-01 | 50,113 | 2022-10-02 to 2023-02-14 | 24,321 |
| 3 | 2022-01-01 to 2023-02-14 | 74,434 | 2023-02-15 to 2023-06-30 | 25,566 |

The run used the earlier `numpy.array_split` folds. On the same 546 days the
current `TimeSeriesSplit` gives the same folds 2 and 3 and moves 2022-05-18
from fold 1's CV part to its training part (train to 2022-05-18, CV from
2022-05-19), so a rerun changes fold 1 by one day of rows.

Candidates are ranked by mean CV Macro F1, then lowest mean CV log loss, then
name. Each is then refitted on the whole sample and evaluated on the 1,738,087
eligible fixed-validation flights; that confirms generalization and does not
enter the ranking. The test split was not evaluated or hashed in this run, and
nothing was refitted on train plus validation.

## Class imbalance and results

The sample keeps the natural imbalance (78.551% / 14.221% / 7.228%). Dummy
prior is compared with unweighted and balanced Logistic and LightGBM.
`class_weight='balanced'` uses `w_c = N / (3*n_c)` from each fit's y; for the
final sample about 0.42435, 2.34395 and 4.61170. Preprocessing statistics are
unweighted, validation uses the observed distribution, and the baseline does no
over- or under-sampling.

Run `models/runs/20261109T232325685039Z`, split version
`40e5ff79a3824d949e1e78e9cf34e410`. The table is versioned documentation; the
model and data files stay local and are not needed by tests or CI.

| Candidate | Mean CV Macro F1 | Mean CV log loss | Fixed-val Macro F1 | Fixed-val log loss | Severe F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy prior | 0.293052 | 0.659053 | 0.289963 | 0.692257 | 0 |
| Logistic | 0.293052 | 0.645517 | 0.289967 | 0.669883 | 0.000014 |
| Logistic balanced | 0.339880 | 1.075136 | 0.366728 | 1.055070 | 0.212883 |
| LightGBM | 0.295262 | 0.655351 | 0.290105 | 0.662470 | 0.000014 |
| LightGBM balanced | **0.363473** | 0.954210 | **0.382187** | 0.999798 | **0.219839** |

LightGBM balanced is selected because it wins CV Macro F1, not because of fixed
validation. Unweighted classifiers almost always predict on_time; weighting
makes the minority classes detectable. The cost is a worse fixed-val log loss
than unweighted LightGBM. Severe recall/precision are 0.449518/0.145498;
Logistic balanced has higher severe recall (0.514798) but lower precision
(0.134186) and lower Macro F1. No calibrated probabilities or optimal cost rule
are claimed.

## Metrics, efficiency and the inference artifact

Each fixed-validation report has Macro F1, log loss, accuracy, balanced
accuracy, per-class precision/recall/F1/support, the confusion matrix, and the
same metrics per `OP_UNIQUE_CARRIER` and `ORIGIN` (15 carriers, 342 origins in
the run). Metrics use `sklearn.metrics` on confusion matrices and unnormalized
log losses summed across batches, so no predictions are stored and batch F1s
are never averaged. Class order is moderate_delay, on_time, severe_delay.

| Candidate | Final fit s | Fixed-val predict + predict_proba s | Pipeline bytes |
| --- | ---: | ---: | ---: |
| Dummy prior | 0.749 | 46.023 | 3,404 |
| Logistic | 1.836 | 50.435 | 4,444 |
| Logistic balanced | 1.692 | 51.133 | 4,460 |
| LightGBM | 3.583 | 144.822 | 1,030,357 |
| LightGBM balanced | 4.433 | 144.074 | 1,030,594 |

Times include the pipeline's transformations but not I/O or metric assembly;
they are measurements, not reproducibility claims. Seeds, input hashes, library
versions, Git commit and dirty state, and source fingerprints identify each run.
JSON files and the joblib object are written atomically with
running/completed/failed states.

`pipeline.joblib` holds the native sklearn (or imbalanced-learn) pipeline with
its frozen preprocessing. Row filtering and target creation stay outside it.
It accepts DataFrames from the `FlightRecord` / `records_to_frame` request
contract, including missing optional values, and returns class labels.
`/classify` loads it.

## Pipeline composition

`factory.create_estimator()` builds the named YAML model with the seed and
thread overrides. `factory.build_pipeline(estimator, config, preprocessing,
seed)` wraps it in a native pipeline, without inspecting the estimator:

```text
FlightFeatures -> outliers -> engineering -> tsfresh -> ColumnTransformer
              -> selection -> sampling -> estimator
```

Disabled stages are `passthrough`. With resampling the object is an
imbalanced-learn Pipeline, sampling only during fit; otherwise a sklearn
Pipeline. Nested parameters such as `model__C` and
`columns__numeric__imputer__n_neighbors` work directly. `create_model()` only
connects the YAML to these two functions. Diagnostics and the effective
configuration live in `artifacts.py`.

## Modular modes

All modes share the factory, day-based CV, evaluation and artifact export.
`configs/modular.yaml` changes only training settings and uses a 5,000-row
sample for the exploratory KNN/encoding candidates. `tests/test_config.py`
builds every candidate it defines, so a typo fails CI.

```bash
python -m src.models.train --mode baseline
python -m src.models.train --mode ablations --experiment-config configs/modular.yaml
python -m src.models.train --mode sequential --experiment-config configs/modular.yaml --stages A B C
```

Ablations change one family relative to an explicit reference. Sequential
search uses `ParameterSampler`, without Optuna: A selects preprocessing and
engineering, B selection, C model parameters and imbalance. Each stage's
candidates and the incoming reference go through `GridSearchCV` with the same
day-level folds, Macro F1 and negative log loss, so the reference survives if
the alternatives fail or lose. Only configurations pass between stages, and a
fresh `cross_validate` collects the winner's fold and subgroup reports. Search
timings are mean fit times from `cv_results_`. Fixed validation evaluates the
final winners; the automatic modes reject final-test evaluation.

The modular pipeline supports train-fitted z-score treatment, Simple/KNN
imputation, Standard/MinMax/Robust scaling, per-column KBinsDiscretizer,
OneHotEncoder, OperationalFeatures, SelectKBest/SelectPercentile, and random
over/under-sampling. tsfresh needs explicit per-record history strictly before
scheduled departure on the schedule's local clock; ordinary BTS inputs have
none, so it is off by default. `search.json` records stage candidates and
failures; `summary.json` the selection and ablation differences.

## Ablation results

Run `20261124 - Ablations` (experiment `flight-delay/ablations` in the VM 1
MLflow) produced version 3. It used 300,000 training flights, three day-level
CV folds, seed 42 and the fixed validation split. The reference
`lgbm_cat` is the balanced LightGBM (300 trees, 63 leaves, 100 minimum samples
per leaf) on the seven numeric columns plus a one-hot `OP_UNIQUE_CARRIER`,
`ORIGIN` and `DEST`. Each ablation changes one family:

| Candidate | Change | CV Macro F1 | Val Macro F1 | Val severe F1 |
| --- | --- | ---: | ---: | ---: |
| `lgbm_cat` | Reference | 0.3802 | 0.4060 | 0.2360 |
| `lgbm_cat_encoding_1` | No categorical columns | 0.3608 | 0.3865 | 0.2177 |
| `lgbm_cat_engineering_1` | Cyclic times and interactions | **0.3832** | **0.4081** | 0.2371 |
| `lgbm_cat_params_num_leaves_1` | 127 leaves | 0.3829 | 0.4058 | 0.2247 |
| `lgbm_cat_imbalance_1` | No class weights | 0.3060 | 0.3008 | 0.0025 |

- **Class weights** matter most: without them the model almost never predicts
  a severe delay (−0.105 validation Macro F1).
- **Airline and airport codes** add about 0.02 on CV and on validation.
- **Engineering and more leaves** stay within 0.003 of the reference.
  `lgbm_cat_engineering_1` won on CV and became version 3, because 0.4081
  beats the 0.3822 of version 2.

The run was made from commit `52831ad` with uncommitted changes, and the
`lgbm_cat` reference is not in `configs/modular.yaml`. The parameters above
come from the MLflow run, which logs each candidate's full configuration.

## MLflow tracking and registry

Set `MLFLOW_TRACKING_URI` and run `python -m src.models.train`. Training stops
before it starts if the server is unreachable; `--no-tracking` skips MLflow.

Each mode has its own experiment: `flight-delay/baseline`,
`flight-delay/ablations` and `flight-delay/search`. An execution is a parent
run with one nested run per candidate. Candidates log their parameters,
effective configuration (`config.json`), metrics, pipeline, classification
report, confusion matrix, Git commit and split hashes. Subgroup summaries use
groups with at least 100 flights; the full detail is in `metrics.json`.

**Promotion rule.** The candidate selected by CV becomes a new version of
`flight-delay-severity` with the alias `staging`. It takes the alias `champion`
only if its validation Macro F1 is strictly higher than the Dummy reference and
the current champion, on the same validation file.


## Issue #43 — fixed selected configuration retraining

Install `docker/requirements-training.txt` in the local training environment.
The official entrypoint is `python -m src.models.train --config configs/config.yaml --mode fixed`.
Set `MLFLOW_TRACKING_URI=http://10.17.0.175:5000` when executing from another host.
Training rejects a scikit-learn version different from the configured serving version.
It rebuilds the published temporal splits, constructs a new incremental Leverage
5% coreset, performs one CPU XGBoost fit and evaluates the official external
validation. It performs no optimization, cross-validation fits or feature selection.
Use `--no-tracking` for an isolated local execution. Use `--promotion disabled|dry-run|apply`
(see below). Both local execution and the VM1 job use the same entrypoint.

`the fixed_model section of configs/feature_selection.yaml` contains the ordered 217 selected columns, the
winning hyperparameters, the original 25 sampling columns, feature catalogue,
feature settings and historical window boundaries. The boundaries describe
historical feature context only. They do not execute cross-validation.
`data/reference/airports.dat` is the airport/timezone snapshot whose SHA-256 was
recorded by the original Colab preparation. Every run verifies that snapshot.

The original `mature`, `take_rows`, `supplement` and `fit` implementations are
shared in `src.models.coreset` and `src.models.factory`; the experimental Colab callers import those
functions as well. Leverage bases, class quotas, weighted sampling, FoldData,
encoding, the feature generator and metric accumulator remain shared. Replay uses
the same visible-predecessor and interval rules as the production API. Optional
training metadata carries labels separately from the named feature matrix.

### Sampling and reproducibility

Official train is [2022-01-01, 2023-07-01), validation is
[2023-07-01, 2023-10-01), and reserved test is [2023-10-01, 2024-01-01).
The historic final fold's initial incremental block is [2022-08-08, 2022-11-25),
followed by [2022-11-25, 2023-02-15) and [2023-02-15, 2023-07-01).
Earlier train rows provide the observation history. The initial block uses a
rounded 5% budget. Extensions retain previously selected rows and add the budget
needed to reach floor(eligible cumulative rows / 20), with original class quotas.
TrS and V labels mature before 2023-02-15; the final extension matures before
2023-07-01. All sampling boundaries are configurable in configs/config.yaml.

Every execution uses a new output directory. Sampling persists positions,
source-file identities and seed. Reports record official split hashes, the frozen
configuration hash, source provenance, feature semantics and resource measures.
This reproduces the methodology with a new sample. It does not assert identity
with the historical initial sample or byte-identical GPU-trained weights.

### Registry and deployment

The candidate is registered as flight-delay-severity with alias staging and a
verified selected configuration bundle. Promotion re-evaluates the resolved compatible selected configuration
champion over the same validation snapshot and exact eligible positional rows and
labels. The candidate must strictly beat both Dummy and that champion in Macro-F1.
A tie retains champion. An unsupported incumbent stays active and requires a
compatible evaluator before promotion. The incumbent alias is checked again
before promotion. Workflow training concurrency serializes training jobs; MLflow
aliases do not offer compare-and-swap against external concurrent writers.

A successful promotion enables the VM2 job, which calls the installed
`deploy_model.sh` with its existing smoke test and rollback. Installing a model
requires a VM2 serving image compatible with this bundle and its dependencies.
No test contacts the VM1 Registry. Tests use a fake client, or a temporary local SQLite
registry for the end-to-end smoke and dry-run path.

### Promotion modes, smoke profile and MLflow evidence

`--promotion` selects how the rule is used. `disabled` registers staging only.
`dry-run` re-evaluates the champion on the candidate's exact validation population.
It records candidate, Dummy and champion Macro-F1 in `promotion/comparison.json`,
and it never writes the `champion` alias. `apply` moves `champion` when the rule
passes. `--no-promote` remains an alias of `disabled`. Since #84 the CLI default
is `dry-run`: `champion` only moves with an explicit `apply`.
The VM1 workflow defaults to `dry-run`. It refuses `apply` outside `main`. Its VM2
job runs only after an applied promotion on `main`. A dry-run or disabled job
compares the champion alias before and after training and fails if it changed.

`--profile smoke --smoke-days N` runs the same entrypoint and code path. It keeps
only the first N days of each incremental sampling block and of validation. A smoke
run logs to `<experiment>/smoke`, registers under the `smoke-test` alias and cannot
apply promotion. Smoke metrics are pipeline evidence, not model-quality evidence.

Each fixed run logs the following:

- Parameters: XGBoost hyperparameters, seed, threads, feature widths, sampling method and boundaries, selection trial, and train/eligible rows.
- Metrics: validation Macro-F1, accuracy, balanced accuracy, log loss, per-class precision/recall/F1/support and Dummy Macro-F1.
- Stage metrics: `stage.<splits|sampling|engineering|fitting|bundle|evaluation|registry>.seconds` and `.rss_peak_bytes`, plus `total.*`. `total.cgroup_peak_bytes` is included when the container exposes it.
- Tags: train, validation, population and split-manifest hashes, frozen-config hash, `coreset_sha256` over the persisted sample positions, git commit and the champion alias at start.
- Artifacts: confusion matrix, classification report, the ordered 217 and 25 feature lists, config.yaml and feature_selection.yaml, sample indices, the report and the pyfunc model containing the verified bundle.

After aliasing, the run loads `models:/<name>@<alias>` from the Registry and
predicts 500 encoded training rows. It requires predictions and probabilities
equal to the local bundle and stores `registry/verification.json`.

### VM1 resources and completion evidence

The workflow requires runner labels self-hosted, linux, vm1, Git LFS, Docker,
Compose for VM2 deployment, and Python 3 for reading the result. It checks out
LFS objects, mounts raw data read-only, writes processed data and output to a
run-specific directory and runs as the runner UID. Configuration sets one CPU
thread, a 2304 MiB container RAM limit with 1024 MiB of swap on top, a 512 MiB
host reserve and a 256 MiB in-process reserve. The job refuses to train if
available host memory cannot meet the RAM limit plus the host reserve, or if
free swap is below the swap allowance. The smoke profile uses its own RAM limit,
`smoke_container_memory_mb` (1536 MiB, under which the #43 smoke completed),
so it can run while MLflow holds more memory; every other protection still
applies. The RAM limit is what protects MLflow;
swap only gives the training container headroom. The host sampler records
available RAM, container memory and swap, and MLflow health every 15 seconds.
VM1 has 4.9 GiB of RAM and 2 CPUs. MLflow uses 1.1 to 1.9 GiB, which leaves
about 2.3 to 3.1 GiB available.

The smoke profile completed within a 1536 MiB limit (1.28 GiB process peak).
The full profile ran out of memory under that limit: the container held about
1.2 GiB through feature engineering and was killed within seconds of fitting
starting. Before loading the training matrix, `load_into_ram` compares the
float32 matrix size and the in-process reserve with the host's available memory
and the headroom under the container's cgroup v2 limit, whichever is smaller.
A fit that does not fit therefore stops with a `MemoryError` that states the
required size, instead of being killed without a message.

With a 2304 MiB limit and no swap, the full profile passed that check but was
killed again. The process still held about 1.3 GiB after feature engineering,
reached the limit within a minute of fitting starting, and was killed after
18 minutes at the limit. The 1024 MiB swap allowance covers that shortfall.
Releasing the memory still held after feature engineering before fitting
remains the lasting fix.

Stage reports measure elapsed seconds and sampled Python-process peak RSS.
The whole-run measure includes preparation, fitting and evaluation. It does not
measure the Docker build or all cgroup memory. A VM1 acceptance execution must
also record host/cgroup peak, image size, disk usage and MLflow health while the
job runs. The historical GPU fit measured 101.9 seconds and 4.19 GiB process
RSS, which does not predict VM1 CPU runtime.

The full profile completed on VM1 in workflow run 48200466683 (commit 0545258,
`promotion=dry-run`). MLflow run `5089bb600fe14641a6f557dae413d1e5` registered
version 6 under `staging`. Validation Macro-F1 was 0.6287 over 1,738,087 flights,
against 0.6277 for the champion (version 4) and 0.2900 for Dummy. The dry-run
rule would promote it; the champion alias stayed on version 4.

| Stage | Seconds | Process peak RSS |
|---|---:|---:|
| splits | 19 | 0.46 GiB |
| sampling | 995 | 1.01 GiB |
| engineering | 1,805 | 1.28 GiB |
| fitting | 1,148 | 2.25 GiB |
| bundle | 1 | 0.95 GiB |
| evaluation | 924 | 1.43 GiB |
| registry | 926 | 1.40 GiB |
| total | 5,830 | 2.25 GiB |

The container cgroup peak reached its 2304 MiB RAM limit during fitting, so
the run depended on the swap allowance. MLflow stayed healthy throughout. The
smoke profile completed earlier in run 48119587669 (version 5 under
`smoke-test`, 383 seconds).

An applied promotion and the VM2 installation have not been executed on the
VMs: `apply` is accepted only on `main`, where the workflow arrived with PR #79
on 11 December.

## Issue #48 — continuous training on labelled rounds

Continuous training retrains the frozen configuration of the fixed retraining on
the champion's 2022-2023 data plus the labelled leaderboard rounds. The data
choices, and how they were checked against champion version 4, are in
[data decisions](data_decisions.md#continuous-training-on-labelled-rounds--issue-48).

### Running it

On VM 1, dispatch `training.yml` with `pipeline: continuous`, a `profile`
(`smoke` or `full`) and a `promotion` mode (`dry-run` by default; `apply` only
on `main`). It is also started by input drift: when the hourly drift report
finds drifted features on a new complete flight day, `monitoring-reports.yml`
dispatches it with the inputs of `monitoring.retrain` (`continuous`, `smoke`,
`dry-run`), at most once per day (`docs/docker_packaging.md`). A drop in Macro
F1 does not start it, since labels arrive late.

1. The `export-rounds` job runs on VM 2, where the traffic log lives. It runs
   `python -m src.data.rounds` from the checked-out code in the deployed serving
   image, and hands `labelled_rounds.parquet` and its manifest to VM 1 as a
   workflow artifact, kept for 7 days.
2. The `train` job on VM 1 puts them in `data/rounds`, then runs
   `dvc add data/rounds`, `dvc repro` and `dvc push --run-cache`, all inside the
   training image. The DVC cache and the `vm1` remote live in
   `continuous_training.dvc_host_dir` (`/home/mlops/dvc`), outside the cleaned
   checkout.
3. `python -m src.models.continuous register` registers the candidate and
   applies the promotion rule. It runs outside DVC, because it writes to MLflow
   and compares against whichever champion is current.

Locally, with the rounds already exported to `data/rounds`, run the same three
commands: `dvc add data/rounds`, `dvc repro` and
`python -m src.models.continuous register --promotion dry-run`.

### Stages

Each stage of `dvc.yaml` is `python -m src.models.continuous <stage>`. DVC reruns
only the stages whose code, data or parameters changed.

| Stage | Output |
|---|---|
| `splits` | Official temporal splits, published to the fixed run `continuous` |
| `months` | BTS months the round days read: their own and the previous one |
| `context` | Those BTS months, copied from `data/raw` when verified, otherwise fetched as serving does |
| `rounds` | Round flights matched to their BTS rows, split into training and held-out days (`rounds.json`) |
| `base_sample` | The champion's 2022-2023 coreset, rebuilt with the fixed-retraining sampler |
| `base_features` | The 217 frozen features of that coreset |
| `rounds_sample` | Training-round flights added to the coreset (`coreset.strategy`) |
| `rounds_features` | Their 217 features, with the round labels as targets |
| `train` | One CPU XGBoost fit, frozen into a serving bundle; rates freeze at the held-out start |
| `evaluate` | Candidate metrics on the held-out rounds (`holdout.json`, a DVC metric) |

### Registry and promotion

The candidate registers as `staging` (`smoke-test` for a smoke run) in the
experiment `flight-delay/continuous-training`, through the same
`register_fixed_candidate` as the fixed retraining. Promotion downloads the
champion's bundle and scores it on the same held-out flights and labels. The
candidate must strictly beat both Dummy and the champion in Macro-F1. Any bundle
whose training cutoff is later than the held-out start is refused.

Besides what a fixed run logs, the run records:

- **Tags:** `training_strategy=continuous`, `dvc.lock_sha256`, `data.version`
  (md5 of the rounds), `dvc.md5.*` for every stage dependency and output, and
  the held-out start and end.
- **Parameters:** rounds fraction, number of sampled and training-round
  flights, and held-out days and flights.
- **Artifacts:** `dvc/` (`dvc.lock`, `dvc.yaml`, `data/rounds.dvc`,
  `dvc-versions.json`), `data/rounds.json`, `evaluation/holdout.json`, and
  `sampling/base_samples` and `sampling/round_samples`.

The model version carries `data_version`, `dvc_lock_sha256` and
`smoke_request`: one held-out flight that `deploy_model.sh` sends to the API
after installing the model.

### Lineage, environment and recovery

From a registered version, every input of the training it came from can be
identified, as tags or artifacts of the version and its run:

| What | Where |
|---|---|
| Code | `git.commit` and `git.branch` (run and version) |
| BTS data | `dvc.md5.data/raw` and `dvc.md5.data/raw/manifest.json`, the Git LFS files the `splits` stage read |
| Labelled rounds | `data.version` (md5 in `dvc.lock`), `data.rounds_sha256`, `dvc/rounds.dvc` |
| Prepared data and coreset | `dvc.lock_sha256`, `dvc/dvc.lock`, `coreset_sha256`, `sampling/` (indices, seed, source files and order) |
| Splits | `data.split_manifest_sha256`, `data.train_sha256` |
| Configuration | `config/config.yaml` and `config/feature_selection.yaml` as the run used them, `config.frozen_sha256` |
| Features and hyperparameters | `features/`, the run parameters, `seed` |
| Environment | `docker.image`, `docker.image_digest`, `docker.image_id`, `docker.base_image` and `env.lock_sha256` (run and version) |
| Deployment | `deployment.vm2` on the version: the serving image and time of each healthy deployment (`deploy_model.sh`) |

**Training image.** On every run, on any branch, `training.yml` builds the
image from the commit and pushes it to GHCR as
`ghcr.io/<repository>-training:vm1-<commit>-<run id>` before training starts,
with the commit and branch as OCI labels.
It records the environment tags, including `docker.image_digest`, the
registry digest that pulls this exact image. Only when the job ends does it
remove the local copies from VM 1; the copy in GHCR stays. A failed push stops
the run before training. As a second way back, `docker/Dockerfile.train` pins
its base image by digest and installs `docker/requirements-training.lock` with
`--require-hashes`, so the commit also rebuilds the environment. The
`<commit>` tags that the CD workflow publishes on `main` are built on GitHub
runners, so they are not the image a training run used.

**Recovery.** `python -m src.models.restore` rebuilds a training's working
copy from MLflow:

```sh
python -m src.models.restore --version 7 --target ../restore-v7 --pull
# On VM 1, where the remote is a local folder:
python -m src.models.restore --run-id <id> --target /tmp/restore \
  --pull --remote-url /home/mlops/dvc/remote
```

1. It checks out `git.commit` into a new Git worktree.
2. It replaces the configuration with the one the run logged, because the
   smoke profile edits it inside the container.
3. It puts back `dvc.lock` and `data/rounds.dvc`, and refuses a `dvc.lock` whose
   sha256 differs from `dvc.lock_sha256`.
4. With `--pull`, it fetches every input and output from the DVC remote into
   the worktree's own empty cache and records `dvc status`.

For a fixed run, which does not use DVC, it downloads the coreset indices and
feature lists to `restored/`; the BTS data comes from Git LFS at the commit.
`restore.json` lists what was recovered, what was verified, the
`docker pull` command for the image's digest, and the `docker build` command
that rebuilds it. Then `dvc repro` (continuous) or
`python -m src.models.train --mode fixed` (fixed) retrains with the same
inputs.

**Keeping old versions.** Each run's `dvc.lock` is kept in MLflow, not in Git,
so `dvc gc` cannot know which objects older runs need. Never run `dvc gc` on
the `vm1` cache or remote. Objects are stored by content hash, so a later run
never overwrites an earlier one.

**Changing the pipeline.** A new dataset, split, sampling rule, feature,
model, hyperparameter or retraining strategy goes in as a dependency,
parameter or stage of `dvc.yaml`, and DVC reruns only what it affects. Runs
already registered are unaffected: they are recovered from their own commit,
`dvc.lock` and configuration. `tests/test_dvc_pipeline.py` checks in CI that
the project's `dvc.yaml` forms a valid graph. On a small pipeline built the
same way, it also checks that:

- an unchanged pipeline reruns nothing;
- a parameter change reruns only the stage that reads it;
- new rounds rerun what depends on them;
- `dvc push` stores the data;
- `restore` recovers the data from an MLflow run, with an empty cache.

### Evidence

Tests: `tests/test_continuous.py` and `tests/test_rounds.py` run every stage on
synthetic data, and run registration against a local SQLite MLflow, including a
candidate bundle whose files are DVC cache links.

**Smoke on the VMs, 11 December 2026.** Workflow run 48791907697 at commit
`b63fe6e`, with `pipeline=continuous`, `profile=smoke`, `smoke_days=5` and
`promotion=dry-run`. Every job step passed in 8 min 36 s: 2 min 08 s for the
export on VM 2, and 5 min 46 s for `dvc add`, `dvc repro`, `dvc push` and
registration on VM 1. The values below were read on VM 1 after the run, from
the runner checkout, `/home/mlops/dvc` and the MLflow REST API.

- **Rounds incorporated** (`rounds.json`). 457,000 received flights; none were
  unmatched in BTS, none disagreed with BTS labels and none were duplicates.
  - Training days: 1–5 February 2024, 87,848 flights; 4,391 were sampled into
    the coreset (`incremental`, 5%).
  - Held-out days: 23–27 February 2024, 60,581 flights.
  - The smoke base coreset holds 13,680 rows.
- **DVC versions the data.** `dvc.lock` records all 10 stages, and
  `data/rounds.dvc` records the rounds folder. The cache and the `vm1` remote
  each hold 168 objects (285 MB) after `dvc push --run-cache`.
- **MLflow records the matching lock.** Run `ecf2e8d133d744928ac53b1a70b23bd3`
  in `flight-delay/continuous-training/smoke` has these tags:
  - `dvc.lock_sha256` = `60620ed0…2df2247`, the sha256 of the `dvc.lock` left
    on VM 1;
  - `data.version` = `a9467d78…3292ff`, the md5 that `dvc.lock` gives
    `data/rounds/labelled_rounds.parquet`;
  - 27 `dvc.md5.*` tags and `git.commit` = `b63fe6e`.

  The `dvc/` artifacts hold `dvc.lock`, `dvc.yaml`, `rounds.dvc` and
  `dvc-versions.json`. Model version 7 is `READY` under the `smoke-test` alias
  and carries the same `data_version` and `dvc_lock_sha256`.
- **Promotion on the held-out rounds (dry-run)**, on the same 60,581 flights
  (`population_sha256` `a956c576…`):

  | Model | Macro-F1 |
  |---|---:|
  | Candidate | 0.5948 |
  | Champion v4 | 0.6246 |
  | Control v6 | 0.6232 |
  | Dummy | 0.3059 |

  `promotion_would_pass=False`, as expected from a five-day smoke coreset.
  `control.same_base_coreset=False`, because the smoke limits the base sample;
  v6's coreset is `064b1fb0…`. The aliases after the run are `champion`=4,
  `staging`=6 and `smoke-test`=7, so the champion is unchanged.

Earlier smoke attempts failed and were fixed:

| Commit | Fix |
|---|---|
| `8183429` | The DVC remote user goes in the URL, so the local URL override is valid |
| `57ec204` | `USER` is passed to the container, whose uid has no passwd entry |
| `458098b` | DVC-linked outputs are read from the repository path |
| `b63fe6e` | The bundle is copied before MLflow saves the model |

Failed run `1c37751962af…` is left in the smoke experiment; it registered no
model version.

**Smoke after the merge with `main`, 11 December 2026.** Workflow run
48834692715 at commit `044f520`, with the same inputs, passed every step in
14 min 18 s, including the image build and push. The values below were read
from GHCR, VM 1 and the MLflow REST API after the run.

- **Training image in GHCR.** Tag
  `vm1-044f5208c89267bbdbe2433aae6db824e35d5dad-48834692715`, digest
  `sha256:8ddef9e9…4b5fe1`. Its OCI labels name the branch
  `feature/5.2-dvc-continuous-training`, the commit and the repository.
- **Removed from VM 1.** No training image and no training container is left;
  `/` has 4.5 GB free. The DVC cache and remote hold 286 MB each.
- **Lineage in MLflow.** Run `8c1710900c994cb6b5a76075c21118ca` and model
  version 8 carry `git.commit`, `git.branch`, `docker.image`,
  `docker.image_digest` (the GHCR digest), `docker.image_id`,
  `docker.base_image`, `env.lock_sha256`, `data.version` and
  `dvc.lock_sha256`. The `dvc/` artifacts hold `dvc.lock` and `rounds.dvc`.
- **Promotion (dry-run)** on the same 60,581 held-out flights: candidate
  0.5948, champion v4 0.6246, control v6 0.6232, `promotion_would_pass=False`.
  The aliases after the run are `champion`=4, `staging`=6 and `smoke-test`=8.


## Issue #84 — one pipeline in Docker and Colab

Docker and Google Colab run the same training pipeline, through the same
entrypoint and options:

```sh
python -m src.models.train --config configs/config.yaml --mode fixed \
  --profile smoke --smoke-days 1 --promotion dry-run --threads 1 \
  --tuning optuna --trials 1
```

Neither the notebook nor the workflow holds training logic. Both only prepare
the environment and call this command.

### Options

| Option | Effect |
|---|---|
| `--tuning none` (default) | Fits the frozen winner's hyperparameters (`configs/feature_selection.yaml`) |
| `--hyperparameters FILE` | Fits XGBoost parameters from a YAML or JSON file, optionally under `xgb:`; parameters it leaves out keep their frozen values |
| `--tuning optuna` | Runs an Optuna study on the coreset, then fits the final model with the best trial |
| `--trials N` | Completed trials the study must reach (default `training.tuning.trials`, or `smoke_trials` for a smoke run) |
| `--resume-study RUN_ID` | Continues the study stored in that MLflow run |
| `--study-name NAME` | Names a new study (default `fixed-<UTC time>`) |
| `--threads N`, `--memory-reserve-mb N` | Computational resources; they override `training.fixed` and are recorded on the run |
| `--promotion` | `dry-run` by default: the candidate is registered, and `champion` moves only with an explicit `apply` (on `main`, VM 1) |

Resources set how much of the machine the run uses, never what it computes.
Docker also gets its CPU and RAM limits from `docker run`, and Colab from its
runtime type. The lock installs `xgboost-cpu`, so training is CPU-only on both.
A different number of threads can change the floating-point results, so runs
meant to be equivalent keep the same `--threads`.

### The same environment

| | Docker | Colab |
|---|---|---|
| Code | The image built from the commit (`docker/Dockerfile.train`) | `git clone` of the branch; the commit goes on the run |
| Python | `python:3.12-slim`, pinned by digest: 3.12.16 | uv installs `training.runtime.python_version` (3.12.16) in `/content/venv` |
| Packages | `docker/requirements-training.lock`, `--require-hashes` | The same lock, `uv pip sync --require-hashes` |
| Data | `data/raw` from Git LFS, mounted read-only | `data/raw` from Git LFS |
| Configuration, seeds | `configs/` of the commit | `configs/` of the commit |
| Splits, coreset, features | Rebuilt by the pipeline from the data and seed | Rebuilt by the pipeline from the data and seed |
| MLflow | `MLFLOW_TRACKING_URI` of VM 1 | VM 1 through Tailscale |

`TRAINING_PLATFORM` is `docker` in the image and `colab` in the notebook. On
those two platforms `src/models/runtime.py` refuses to train unless:

- Python is exactly `training.runtime.python_version`;
- every package of the lock that applies to the platform is installed at its
  locked version.

Elsewhere (a developer checkout, CI) the check is only recorded. The runtime
(platform, Python, CPU count, RAM, lock hash, mismatches) is logged as
`environment/runtime.json` and as the tags `training.platform`, `env.python`,
`env.runtime_verified` and `resources.*`. When the base image changes,
`training.runtime.python_version` changes with it;
`tests/test_tuning.py` checks that the two stay consistent.

### Running in Docker

On VM 1, dispatch `training.yml` with `pipeline: fixed` and the new inputs:

- `tuning` (`none` or `optuna`);
- `trials`;
- `resume_study`.

The job builds and pushes the image as before, and passes `--threads` from
`training.fixed.threads`. On any other Docker host, build from a clean checkout,
because a Windows checkout with CRLF line endings changes the lock hash:

```sh
docker build -f docker/Dockerfile.train -t laia-training .
docker run --rm -e MLFLOW_TRACKING_URI=http://<vm1>:5000 \
  -e GIT_COMMIT=$(git rev-parse HEAD) -e GIT_BRANCH=$(git branch --show-current) \
  -v "$PWD/data/raw:/app/data/raw:ro" -v "$PWD/runs/processed:/app/data/processed" \
  -v "$PWD/runs/models:/app/models" laia-training \
  python -m src.models.train --mode fixed --output-dir models/docker-smoke \
  --profile smoke --smoke-days 1 --promotion dry-run --threads 1 --tuning optuna --trials 1
```

### Running in Colab

Open `notebooks/colab_training.ipynb` and set the first cell (`BRANCH`, the
pipeline options). Then add the Colab secrets:

- `TS_AUTHKEY`, a Tailscale auth key of the project tailnet;
- `GITHUB_TOKEN`, only if the repository becomes private.

Run the cells in order:

1. Clone the branch and pull `data/raw` from LFS.
2. Install uv (the version pinned in `requirements.lock`), Python 3.12.16 and
   the training lock into `/content/venv`, then run the runtime check.
3. Start Tailscale in userspace mode with an HTTP proxy on `localhost:1055`.
   This is the connection used earlier for the feature study. VM 1 is
   `laia-g12-vm1` on the tailnet, and only the training process goes through
   the proxy.
4. Run the command above with `TRAINING_PLATFORM=colab`.
5. Print the run, version, metrics and hashes.
6. Optionally compare the run with a Docker run.

No credential is stored in the repository or written to a cell output.

### Optuna in the pipeline

`src/models/tuning.py` runs after sampling and feature engineering, before the
final fit:

- **Data.** The engineered coreset is split at `training.tuning.validation_start`,
  which must be an inner sampling boundary. The default is 2023-02-15, the
  start of T. Trials fit on the sampled flights before it and are scored on
  the sampled flights from it on. Rates and vocabularies freeze at that date,
  and the training rows matured before it, as in the historical `tr_v` refit.
  Scoring uses the coreset rows of T. Their class mix is natural (the class
  quotas are proportional), but within each class they are weighted by
  leverage, so the score is a cheap proxy that ranks trials, not an estimate
  of production Macro-F1. The official validation split is never used to
  choose. It scores only the final candidate and the champion.
- **Search.** `experiments.optimize`, the loop of the experimental studies,
  with a TPE sampler seeded by `training.seed`. The space
  (`training.tuning.search_space`) uses the declaration format of
  `configs/experimental_optimization.yaml` and the ranges of the joint study
  behind the frozen winner. It must name every frozen XGBoost parameter. Trial
  0 is the frozen winner itself, so the best trial never scores below it on
  the tuning split.
- **Final fit.** The best trial's parameters replace the frozen ones. The
  model is fitted on the whole coreset by the same `fit_bundle`, and evaluated
  and registered like a fixed run. `frozen.json` in the bundle records
  `trial: optuna#<number>`; the study is named by the run's tags.

### MLflow layout and recovery

All runs go to the experiment `flight-delay/nodrift-retraining`, or
`flight-delay/nodrift-retraining/smoke` for a smoke run:

```text
optuna-<study>                  study run   (optuna.role=study)
├── trial-000 … trial-NNN       trial runs  (optuna.role=trial)
└── fixed-retraining-<profile>  the final candidate, registered as a model version
```

- **Study run.**
  - Tags: `study.*` (the identity below), `git.commit`, `training.platform`
    and the session that last resumed it.
  - Parameters: sampler, seed, objective, split.
  - Artifacts: `tuning/study.db` (the Optuna SQLite storage), `trials.csv`,
    `search_space.json`.
  - Metrics: `best_tuning_macro_f1` and `complete_trials`, by step.
  - When the candidate is registered: `candidate_run_id` and
    `registered_version`.
- **Trial run.**
  - Parameters: the trial's flattened configuration.
  - Metrics: `tuning_macro_f1`, log loss, accuracy, balanced accuracy, ROC AUC
    and per-class F1, plus fit and scoring time and peak RSS.
  - Tags: `optuna.trial_number`, `optuna.reference` and `resources.threads`.
  - The run is `FINISHED`, or `FAILED` if its fit failed or the session was
    interrupted.
- **Candidate run.** Everything a fixed run logs (see Issue #43), plus:
  - the tags `optuna.study_run_id`, `optuna.best_trial` and
    `hyperparameters.source` (`frozen`, `file` or `optuna`);
  - the artifacts `tuning/summary.json` and
    `registry/verification_predictions.csv` (the classes and probabilities of
    the 500 verification rows);
  - `predictions_sha256` in `report.json`, a hash of every validation class in
    population order.

  The model version carries `hyperparameters.source`, `training.platform` and
  `env.python`.

The database is uploaded after every trial. `--resume-study <study run id>`
downloads it and continues until `--trials` trials are complete, in Docker or
Colab, whichever ran the earlier trials. Before it does, it checks that the
study's identity is unchanged. The identity is:

- the train split's content hash (the split manifest names a random run id,
  so its hash identifies a run, not data);
- the frozen configuration and `coreset_sha256`;
- the profile and smoke days;
- the seed, tuning split, objective, search space and base parameters.

Any difference refuses the resume and leaves the study run as it was. The
resumed session reopens the same study run, marks the trials an interrupted
session left `RUNNING` as `FAILED`, and nests a new candidate under it.
Optuna's sampler is reseeded on resume, so a resumed study does not repeat the
suggestions an uninterrupted one would have made. Each trial's configuration
stays in the study as the `configuration` user attribute.

Any trial, model or artifact can be recovered from MLflow:

- `mlflow.pyfunc.load_model("models:/flight-delay-severity/<version>")`;
- `optuna.load_study(storage="sqlite:///<downloaded study.db>")`;
- `python -m src.models.restore --run-id <candidate run>`, for the code,
  configuration, coreset indices and image.

### Equivalence between Docker and Colab

```sh
python -m scripts.compare_training_runs <docker run id> <colab run id>
```

The script reads both candidate runs and their studies from MLflow. These
must be identical:

- the commit, Python version and lock hash;
- the content hashes of the train and validation splits, and the hashes of
  the validation population, frozen configuration and coreset;
- the feature lists, run parameters and chosen hyperparameters;
- the training and eligible row counts;
- the validation predictions hash and confusion matrix;
- the trial numbers, the best trial and every trial's parameters.

Count-based metrics (F1, precision, recall, accuracy, supports, in validation
and in every trial) must agree to 1e-12, because equal predicted classes give
equal confusion matrices. Two tolerances are allowed:

- **Probabilities, 1e-6.** On the verification rows. XGBoost predicts in
  float32, and 1e-6 is about eight float32 steps at 1.0. That leaves room for
  a different instruction order on another CPU, and is far below what a
  different model would produce.
- **Log losses and ROC AUC, 1e-6.** They average those probabilities.

Timing, memory and the bundle digest are not compared. The digest covers
`fit.json`, which holds the fit time. `tests/test_tuning.py` checks that two
identical runs pass and that a different model fails.

### Evidence, 11 December 2026

Both smoke runs used the same settings: `--profile smoke --smoke-days 1
--promotion dry-run --threads 1 --tuning optuna --trials 1`. Both logged to the
VM 1 MLflow, experiment `flight-delay/nodrift-retraining/smoke`.

| | Docker | Colab |
|---|---|---|
| Where | `docker/Dockerfile.train` image (commit `07e377f`), 1 CPU, 2304 MiB | `notebooks/colab_training.ipynb` (commit `239f3e9`), Tailscale to VM 1 |
| Runtime | `docker`, Python 3.12.16, lock verified | `colab`, Python 3.12.16, lock verified |
| Candidate run | `87625ae3bfc34abdb88cf5d11a7c60bc` | `f550bd56e6f649aa95c403236e08491b` |
| Study run | `optuna-fixed-20261211T193601Z` | `optuna-fixed-20261211T204635Z` (`c2e97ce9…`) |
| Version | 9 (`smoke-test`) | 11 (`smoke-test`) |
| Validation Macro-F1 (17,503 flights) | 0.572968 | 0.572968 |
| Champion v4, dry-run | 0.622448, not promoted | 0.622448, not promoted |

Running `scripts/compare_training_runs.py` on the two runs passed 54 of 55
checks. These were identical, with a difference of 0 on every numeric value,
so no tolerance was needed:

- the train and validation splits;
- the validation population and the coreset;
- the frozen configuration, the lock and the Python version;
- the features, parameters and hyperparameters;
- the validation predictions hash and confusion matrix;
- every validation metric, including the log loss;
- the probabilities of the 500 verification rows;
- the trial's parameters and metrics.

The one difference is `git.commit`. Between the two commits only the
notebook and this document changed.

In MLflow, the Colab run is complete:

- the study run holds `study.db`, `trials.csv` and `search_space.json`;
- `trial-000` and the candidate are its nested runs;
- version 11 is `READY` and loads with `mlflow.pyfunc.load_model`.

The aliases after both runs are `champion`=4 and `staging`=6, with
`smoke-test` on the latest smoke. An earlier Docker run with 5 days and 3
trials was stopped by hand; its study and trial runs are marked `KILLED`.

### Compatibility with DVC and continuous training

The fixed path is unchanged when `--tuning none`, and the continuous pipeline
(`dvc.yaml`, `src/models/continuous.py`) is untouched. It still calls
`fit_bundle` and `register_fixed_candidate`, whose new arguments are
optional. `tune()` takes engineered day files, a frozen configuration and a
split date, so a later continuous stage can tune on its base and round
features before its `train` stage, without a second implementation.
Continuous training itself is outside this issue.

## Experimental and operational pipelines

Both pipelines enter through `python -m src.models.train --config configs/config.yaml`.
Choose `--mode fixed` for the one-fit operational retraining. Choose
`--mode experimental` for the original Colab sequence: preparation, baseline
folds, progressive feature rankings, joint Optuna study and historical refits.
An explicit subset can be resumed with `--stages prepare baseline ranking`,
`--stages optimize`, or `--stages refit`. Stages must remain in that order.
This mode does not update the production Registry. The VM1 workflow explicitly
selects fixed and does not invoke experimental optimization.

`training.experimental` defines the workspace and artifact paths. The original
algorithms and settings remain in configs/experimental_optimization.yaml,
configs/feature_selection.yaml and configs/sampling_features.json. The existing
experimental entrypoints remain supported:

| Stage | Shared implementation | Official stage |
| --- | --- | --- |
| Preparation and temporal baselines | models.experimental.temporal.prepare / TemporalExperiment | prepare / baseline |
| Rankings and top-k evaluation | models.experimental.rankings.run_rankings | ranking |
| Joint feature-window and hyperparameter search | models.experimental.study.run_joint_search | optimize |
| Historical refits | models.experimental.study.run_refit | refit |

The joint study preserves its original two development folds and remaining-fold
assessment, TPE sampler, seeded search, reference checks and SQLite persistence.

Both Optuna searches (temporal step 8 and the joint study) run through one loop,
`src.models.experiments.optimize`. Their spaces are declared under `search_spaces` in
configs/experimental_optimization.yaml: a dotted path into the candidate
(`xgb.max_depth`, `k`, `windows`) maps to an `int`, `float` or `categorical`
distribution, with optional `step` and `log`. A string bound such as
`window_limit` is supplied by the caller. Each trial suggests the YAML families,
evaluates the resulting candidate through `factory.fit_precomputed` and
`evaluation.evaluate_precomputed`, and stores it as the `configuration` user
attribute that refit reads. With the same seed, the YAML spaces reproduce the
original hard-coded samples trial by trial (tests/test_training.py). Interrupted
trials are marked failed and the study resumes from SQLite.
Original notebooks LAIA_Progressive5.ipynb, LAIA_Optuna_Joint.ipynb and
LAIA_Final_Refit.ipynb remain available. The original ZIP snapshots remain intact.

Shared code lives in the existing modules: dataset for raw/calendar reads,
replay and selection_dataset for feature generation, coreset for
FoldData, incremental supplements, class quotas and leverage
races, factory.fit_precomputed for estimator fitting, and evaluation for metrics.
The operational profile uses frozen columns and one final fit. Experimental
modules keep their original rankings, candidate search and temporal evaluation.

Install requirements.txt for the experimental entrypoints, including Optuna.
The original default configuration uses CUDA and needs a compatible GPU and NVML.
CPU execution requires setting device: cpu in the experimental settings.
The CPU training image intentionally provides the operational profile dependencies.
Existing prepared caches must pass their original source/data/seed fingerprints;
a changed source fingerprint can require a fresh experimental workspace.
Preserved code and synthetic regression tests do not establish numerical equality
with the full historical GPU study. That requires the complete data/caches and
an independently authorized experimental execution.


## Code organization and compatibility

The project has one public training entrypoint, src.models.train. It imports
each mode only when that mode runs:

| Package | Contents | Used by |
| --- | --- | --- |
| `src/models` | dataset, coreset, factory, transformers, evaluation (metrics and resource sampling), artifacts, tracking | every mode |
| `src/models` | experiments (temporal CV, ablations, staged A/B/C search, Optuna loop) | baseline, ablations, sequential, experimental |
| `src/features` | history (entities, windows, categorical composition), generate (feature datasets and relations), selection_dataset (sampling datasets, global history), operations, flightsense, replay, temporal_audit | every mode and serving |
| `src/models/experimental` | temporal (Colab preparation and baselines), rankings, study (Optuna joint study and refits) | experimental only |

Fixed retraining never imports `src.models.experimental`; a test enforces it.
No experimental algorithm was replaced. Tests compare the moved functions with
the original Colab archives. One-off Colab studies (Top 25 CVTT comparisons,
CoreTab coresets), the superseded feature-selection pilot and the completed
Colab-to-MLflow import were removed on
8 December 2026. They remain in git history before commit `b193ade`.

Deployment and audit utilities are named by responsibility: sync_model_bundle,
validate_feature_replay, audit_feature_availability and evaluate_model_months.
Historical registry identifiers, source archive names and serialized Python
module aliases are data in configs/config.yaml under mlflow.historical_import
and compatibility. scripts.__init__ resolves legacy serialized class imports
lazily. API environment aliases accept existing VM configuration and prefer the
current PERIOD_*, BTS_ARCHIVE_DIR and FEATURE_CACHE_* names.

The production Compose cache is feature-cache. Its physical volume defaults to
the existing deployment volume and can be set with FEATURE_CACHE_VOLUME.
New bundle installations use the bundles directory. Rollback restores the saved
environment and the previous model pointer. Existing bundles are selected through
PERIOD_MODEL_ROOT or the legacy environment alias recorded in configuration.
New Optuna studies use study_name from configs/experimental_optimization.yaml.
To resume a historical SQLite study, set that parameter to its recorded name.
