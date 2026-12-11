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
  [nodrift-temporal-audit.md](nodrift-temporal-audit.md).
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
| MLflow import and verification | [nodrift-mlflow.md](nodrift-mlflow.md) |
| Serving, `/predict-period` and VM 2 deployment | [nodrift-deployment.md](nodrift-deployment.md) |
| Replay validation | [nodrift-replay.md](nodrift-replay.md) |
| Temporal audit and monthly evaluation | [nodrift-temporal-audit.md](nodrift-temporal-audit.md) |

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
