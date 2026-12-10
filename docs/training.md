# Training decisions and validation

How the training pipeline is built, and the evidence from the controlled
baseline run that chose the first model.

## Current champion

Since 7 December the `champion` (version 4 of `flight-delay-severity`) is the
No-Drift model, not the baseline below. It is an XGBoost model trained outside
this pipeline, from an Optuna study (trial 66), on features built from flight
history visible before the scheduled departure: aircraft rotation and route
and airline delay rates. It was refitted on train, validation and test, and
imported into MLflow with its study, folds and feature code. The rest of this
document describes the project's own training pipeline, which still produces
the new candidates.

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

These come from the earlier `numpy.array_split` folds; `TimeSeriesSplit` can
shift boundaries when the day count is not divisible by splits + 1.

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
