# Training decisions and validation

Historical baseline evidence and current training architecture. Categorical
encoding lives inside the training pipeline (`src/models/factory.py`, `modular`
mode). The standalone Issue #4 module `src/features/encoders.py` was never
wired into training and was removed on 1 December 2026; references below to
Issue #4 describe the historical baseline run.

## Issue #5 (2.1): baseline training decisions and evidence

### Configuration and scope

`python -m src.models.train --config configs/config.yaml` runs the five
configured baselines end-to-end from the published Issue 1.5 manifest.
Paths, years, target thresholds, temporal intervals, feature columns, model
types/hyperparameters, sample size, seed, threads and batch sizes are explicit
in that YAML. Native fitted defaults and overrides are also exported in each
model's `config.json`; `random_state` and `n_jobs` come from the single global
seed/thread settings rather than conflicting per-model copies.

The default is the validated **controlled** profile: 100,000 training flights,
seed 42, one thread, 10,000-row read/evaluation batches and three CV folds.
Previously `sample_size: null` attempted to retain all 9,811,971 eligible
training flights and exceeded the 1,024 MiB retention guard. The controlled
default makes the ordinary one-command baseline usable with that budget.
Full-data fitting remains an explicit `sample_size: null` configuration with
an independently adequate memory budget; the controlled run is not evidence
of full-data training or final-test performance.

Explicit Logistic `multi_class: multinomial` and LightGBM `objective: multiclass`
name the backends that the previous library defaults already resolved for
three classes. Synthetic equivalence tests compare all five candidates with
their original implicit parameter sets. No target, split boundary or estimator
family has changed. Optional Modular/ablations/A-B-C settings in `configs/modular.yaml`
are separate from this default baseline; their real-data performance has not
been established and they are not used to justify the selection below.

### Inputs, eligibility and missing values

The reader resolves `data/processed/temporal_split_manifest.json` through
`load_published_splits()`, never a guessed train filename. It projects only
required columns and scans in bounded PyArrow batches. Issue 1.5's persisted
splits contain raw rows; training delegates filtering/features/target to
Issue 1.3 rather than assuming the split files are already model-ready.

Keep only `CANCELLED == 0`, `DIVERTED == 0` and observed `ARR_DELAY`; unknown
flags are excluded as well. Such rows lack an eligible completed-flight
label, so filtering them defines the prediction population. This excludes
no flight merely for a large finite arrival delay. Impossible/fractional
scheduled HHMM, negative distance and nonfinite schedule/outcome values fail
validation. Null optional schedule fields remain missing; nonpositive
scheduled duration becomes missing at the training adapter, preserving the
row and its label. This adds no change to the ingestion or split contracts.

Median imputation is learned only on each fold's training rows. It is a simple
reference robust to skewed duration/distance distributions and valid extremes;
it is not claimed to be an empirically optimal imputer. Entirely missing
columns keep a stable dimension. StandardScaler follows imputation for Logistic
Regression because HHMM, miles and minutes have different numerical scales
under L2 regularization. Dummy and LightGBM use passthrough scaling: the former
ignores feature values, and tree split ordering does not require standard units.

### Effective feature columns and encoders

Issue 1.3's 13-column allowlist remains the safety boundary. The baseline's
ColumnTransformer selects the following seven numeric columns, in this order:

| Feature | Origin | Reason for inclusion |
| --- | --- | --- |
| `MONTH` | Recomputed from `FL_DATE` | Calendar seasonality without a year identifier |
| `DAY_OF_WEEK` | Recomputed from `FL_DATE`, Monday=1 | Weekly operating patterns |
| `CRS_DEP_TIME` | Scheduled HHMM | Planned time of day is available before departure |
| `CRS_ARR_TIME` | Scheduled HHMM | Planned arrival time complements route/schedule information |
| `CRS_ELAPSED_TIME` | Scheduled minutes | Planned route duration; never actual elapsed time |
| `DISTANCE` | Scheduled route miles | Route length known before departure |
| `DISTANCE_GROUP` | `floor(DISTANCE/250)+1`, capped at 11 by Issue 1.3 | BTS distance bands as a coarse numeric reference |

`FL_DATE` is retained for ordering, calendar derivation and fold assignment,
but excluded from the estimator. `OP_UNIQUE_CARRIER` and `ORIGIN` remain aligned
subgroup metadata. `DEST`, carrier/origin codes and derived time-block strings
are excluded from `minimal_numeric` because it is the reproducible numeric
reference while official Issue #4 encoding remains a separate dependency.
This exclusion is not evidence that airport/carrier information is unhelpful.
Year, identifiers and post-departure variables remain excluded as justified
in Issue #3 above. `ARR_DELAY` creates y and never appears in X.

The optional `modular` mode uses native OneHotEncoder with `handle_unknown='ignore'`,
after a categorical SimpleImputer constant `__MISSING__`. This distinguishes
missing input and avoids failures on new codes without fitting categories on
validation. Both operations are inside the serialized train-fitted object.
No target encoding, frequency encoding or learned rare-category grouping is
claimed. There is **no rare-category threshold**: a rare code seen in training
keeps its own column, and an unseen code becomes all zeros. The
`minimal_numeric` baseline uses no categorical column at all.

Optional binning, feature selection, z-score treatment and tsfresh are disabled
in the controlled baseline. Optional Modular modes are documented below.
BTS contains no real per-record history for causal tsfresh extraction, so no
historical features were fabricated. No future-flight aggregate is used.
The inactive legacy IQR factor 1.5/minimum route size 20 and selector `k=all`
are exploratory compatibility defaults, not thresholds selected by this run
or an assertion of completed EDA justification. Optional Modular z-score threshold
3 is likewise a candidate convention, not an empirically selected BTS cutoff.

### Target thresholds

Use `target.thresholds.on_time_max=15` and `moderate_delay_max=60`: on_time
is `<15`, moderate is `15 <= delay <60`, severe is `>=60` minutes. These are
the fixed operational class definitions required by Issue 1.3, not cutoffs
optimized on validation/test. The 60-minute boundary explicitly isolates
hour-long delays; retaining the specified 15-minute tolerance and common
thresholds makes labels comparable across ingestion analysis, training and
serving. Tests cover both boundaries. There is no additional optimized
decision threshold: classifiers return their ordinary predicted class.

### Temporal sampling, cross-validation and fixed validation

Keep the existing intervals: train `[2022-01-01, 2023-07-01)`, fixed validation
`[2023-07-01, 2023-10-01)`, reserved test `[2023-10-01, 2024-01-01)`.
The seasonality rationale is documented in Issue 1.5 above. Input dates must
respect these intervals; training cannot silently mix published splits.

The 100,000-flight sample allocates approximately proportional quotas to every
eligible training day, with at least one row per day and seeded random-priority
selection within each day. This bounds retained training data while preserving
coverage of all 546 days/18 months. It is not class balancing and not a random
train/validation split. The sample contains 78,551 on_time, 14,221 moderate and
7,228 severe flights. Every candidate receives the same sample and folds.
The 100,000 size is a resource-controlled reference, supported by the completed
run's approximately 396 MiB process peak and minority examples in every fold;
it was not optimized against validation. The 1,024 MiB guard with conservative
8x DataFrame headroom protects retained data but is not an OS-enforced RAM cap.

| Fold | Train dates, inclusive | Train rows | CV dates, inclusive | CV rows |
| --- | --- | ---: | --- | ---: |
| 1 | 2022-01-01 to 2022-05-17 | 24,318 | 2022-05-18 to 2022-10-01 | 25,795 |
| 2 | 2022-01-01 to 2022-10-01 | 50,113 | 2022-10-02 to 2023-02-14 | 24,321 |
| 3 | 2022-01-01 to 2023-02-14 | 74,434 | 2023-02-15 to 2023-06-30 | 25,566 |

Sort by FL_DATE, divide unique days into four consecutive blocks, and expand
training over previous blocks. Never split a day across train/CV validation.
Each fit constructs a fresh complete pipeline, including imputation/scaling
and any enabled encoder/selector/sampler; no fitted mask or statistic crosses
fold boundaries. CV is the common comparison budget, not three months sampled
from the fixed validation period.

Rank by mean CV Macro F1, then lowest mean CV log loss, then experiment name.
Each candidate also receives a new fit on all 100,000 sampled training rows
and integral evaluation on the fixed validation's 1,738,087 eligible flights.
These fixed-validation results confirm generalization and do not enter ranking.
The test was neither evaluated nor hashed in these baseline runs. No model
was refitted on train plus validation, and no final-test performance is claimed.

### Class imbalance choice and observed results

The sample preserves the natural imbalance: 78.551% on_time, 14.221% moderate,
7.228% severe. Compare Dummy prior and both unweighted/balanced Logistic and
LightGBM. `class_weight='balanced'` uses `w_c = N / (3*n_c)` from that fit's y,
including within each CV training window. For the final sample the weights are
approximately 0.42435, 2.34395 and 4.61170 respectively. Preprocessing statistics
are unweighted; validation metrics use the observed validation distribution.
No over/under-sampling is used in the controlled baseline.

Observed completed run: `models/runs/20261109T232325685039Z`; official split
version: `40e5ff79a3824d949e1e78e9cf34e410`. The earlier instrumented run under
`models/experiments/issue5_controlled_20261109T210352Z` has the same CV and fixed
validation scores and records day coverage and an exact joblib round-trip check.
The table below is versioned documentation; generated model/data files remain
local artifacts, not required by synthetic tests or CI.

| Candidate | Mean CV Macro F1 | Mean CV log loss | Fixed-val Macro F1 | Fixed-val log loss | Severe F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy prior | 0.293052 | 0.659053 | 0.289963 | 0.692257 | 0 |
| Logistic | 0.293052 | 0.645517 | 0.289967 | 0.669883 | 0.000014 |
| Logistic balanced | 0.339880 | 1.075136 | 0.366728 | 1.055070 | 0.212883 |
| LightGBM | 0.295262 | 0.655351 | 0.290105 | 0.662470 | 0.000014 |
| LightGBM balanced | **0.363473** | 0.954210 | **0.382187** | 0.999798 | **0.219839** |

Select LightGBM balanced because it wins the specified CV Macro F1 objective,
not because fixed validation selected it. Unweighted classifiers almost always
predict on_time; class weighting makes the minority classes detectable. The
trade-off is explicit: balanced LightGBM has worse fixed-val log loss than
unweighted LightGBM. Severe recall/precision are 0.449518/0.145498; Logistic
balanced has higher severe recall 0.514798 but precision 0.134186 and lower
global Macro F1. This supports balanced LightGBM as this numeric baseline,
without claiming calibrated probabilities or an optimal operational cost rule.

### Metrics, efficiency and inference artifact

Every fixed-validation report includes Macro F1, log loss, accuracy, balanced
accuracy, precision/recall/F1/support per class, confusion matrix, and the same
metrics for each OP_UNIQUE_CARRIER and ORIGIN (15 carriers, 342 origins in the
observed run). Metadata is aligned after eligibility filtering. Batch evaluation
accumulates counts and log-loss sums before calculating final metrics; it does
not average batch F1. Classes are explicitly ordered as moderate_delay, on_time,
severe_delay in probability matrices and manifests.

| Candidate | Final fit seconds | Fixed-val predict + predict_proba seconds | Pipeline bytes |
| --- | ---: | ---: | ---: |
| Dummy prior | 0.749 | 46.023 | 3,404 |
| Logistic | 1.836 | 50.435 | 4,444 |
| Logistic balanced | 1.692 | 51.133 | 4,460 |
| LightGBM | 3.583 | 144.822 | 1,030,357 |
| LightGBM balanced | 4.433 | 144.074 | 1,030,594 |

Fit times include train-fitted preprocessing; inference times include both
prediction calls and their transformations, excluding I/O/metric assembly.
They are measurements, not reproducibility assertions about elapsed time or
serialized byte size. Seeds, input hashes, library versions, Git commit/dirty
state and source fingerprints identify each run. JSON and the single joblib
object are written atomically with explicit run states.

`pipeline.joblib` contains the native sklearn (or imbalanced-learn) inference pipeline and frozen preprocessing config. Filtering/target creation
remain outside inference. It accepts DataFrames from the existing FlightRecord /
records_to_frame request contract, including missing optional values, and
returns ordered class labels; optional encoders are inside the same object.
`/classify` loads this object since Issue 2.3 (#7).

### Native pipeline composition

`factory.create_estimator()` translates the named YAML model and resolves seed
and thread overrides. `factory.build_pipeline(estimator, config, preprocessing,
seed)` receives an already-created estimator and does not inspect its type or
name. It returns a native pipeline, with no strategy wrapper or model/feature/
strategy registries:

```text
FlightFeatures -> outliers -> engineering -> tsfresh -> ColumnTransformer
              -> selection -> sampling -> estimator
```

Disabled stages are `passthrough`. With resampling enabled the object is a native
imbalanced-learn Pipeline; otherwise it is a sklearn Pipeline. Sampling runs only
during fit. ColumnTransformer routes selected numeric, binned and categorical
columns to their applicable transformations. Native nested parameters such as
`model__C` and `columns__numeric__imputer__n_neighbors` work directly.

`create_model()` only connects YAML settings to those two functions. Every CV fit
creates fresh objects. Baseline, ablations and sequential A/B/C continue to use
the same temporal CV and scoring function. Artifact diagnostics and effective
configuration inspection live in `artifacts.py`; the Runner calls the model's
`fit`, `predict` and `predict_proba` contract.

Previously generated joblib files containing the removed `PipelineStrategy`
class require the code version that created them to load. Historical files and
metrics have not been rewritten; newly exported artifacts contain native
pipelines. This refactor does not rerun the historical BTS experiment.

### Optional Modular modes and execution

All modes reuse the same Factory, day-based CV, Evaluation and Artifact Export.
The optional `configs/modular.yaml` overlay changes only training settings and uses
a smaller 5,000-row sample for exploratory KNN/encoding configurations.

```powershell
python -m src.models.train --mode baseline
python -m src.models.train --mode ablations --experiment-config configs/modular.yaml
python -m src.models.train --mode sequential --experiment-config configs/modular.yaml --stages A B C
```

Use `--stages A`, `B` or `C` for an isolated stage. Ablations change one family
relative to an explicit reference. Sequential search uses sklearn ParameterSampler,
without Optuna: A selects preprocessing/engineering, B selection, and C model
parameters/imbalance. Only configurations propagate between stages; every fold
fits new transformers and selectors. CV selects candidates; fixed validation
evaluates the final winners. Automatic modes reject final-test evaluation.

The Modular composition supports train-fitted z-score cell treatment, Simple/KNN
imputation, Standard/MinMax/Robust scaling, column-specific KBinsDiscretizer,
OneHotEncoder with unknown categories ignored, existing OperationalFeatures,
SelectKBest/SelectPercentile, and random over/under-sampling during fit only.
Legacy RouteIQR remains for compatibility. tsfresh requires explicit per-record
history, finite observations strictly before scheduled departure, and the same
naive local clock as the schedule. No such history is present in ordinary BTS
inputs, so extraction is disabled by default and no series is fabricated.

Each run records configuration, input hashes, source fingerprint, metrics,
fold results, times, serialized size and running/completed/failed status.
`search.json` records stage candidates and failures; `summary.json` records
selection and ablation differences. The 186-test local suite and Black/flake8
checks passed at the acceptance review. The work was merged through PR #31
with hosted CI, and `/classify` loads the pipeline since Issue 2.3 (#7).


### Sklearn training refactor (10 November 2026)

The current implementation uses `TimeSeriesSplit` over sorted unique flight days,
then maps its indices back to flight rows. `cv_splits` must be at least two.
`sklearn.model_selection.cross_validate` clones and fits the pipeline for baseline
and ablation CV. The historical fold boundaries and scores above were produced
by the earlier `numpy.array_split` implementation and have not been rerun; new
fold boundaries can differ when the day count is not divisible by splits + 1.

Sequential A/B/C keeps only stage orchestration and YAML translation in project
code. `ParameterSampler` draws each stage's budget of configurations;
`GridSearchCV` evaluates those candidates together with the incoming reference,
using the same day-level folds, Macro F1 and negative log loss. Including the
reference preserves it if alternatives fail or lose. Only configurations pass
between stages. A fresh `cross_validate` call collects the selected candidate's
full fold/subgroup reports. Search timings are mean fit times from `cv_results_`,
not individual fold timings. Fixed validation and test never enter the search.

Classification metrics use `sklearn.metrics`. The project retains only input
checks, subgroup iteration and a bounded-memory accumulator: confusion matrices
and unnormalized log losses are summed across batches. A weighted class-pair
table lets sklearn compute precision/recall/F1 from the accumulated confusion
matrix without storing all predictions. This is not an average of batch F1s.

`factory.py` separates column resolution, numeric/binned routing, the existing
categorical branch and optional resampling into small builders. It still returns
native sklearn/imbalanced-learn pipelines. Existing encoder behavior is unchanged.
`training_frame` remains outside the inference pipeline because it filters rows
and builds y; inference transformations remain inside the serialized pipeline.

## Issue #6 (2.2): MLflow tracking and registry

Set `MLFLOW_TRACKING_URI` to the server and run `python -m src.models.train`.
Training stops before it starts if the server is unreachable. `--no-tracking`
skips MLflow.

Each training mode has its own experiment: `flight-delay/baseline`,
`flight-delay/ablations` and `flight-delay/search`. An execution is a parent run
with one nested run per candidate. Candidates log their parameters, metrics,
pipeline, classification report, confusion matrix, Git commit and split hashes.
Subgroup summaries use groups with at least 100 flights; the full detail is in
`metrics.json`.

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
passes. `--no-promote` remains an alias of `disabled`. The CLI default stays `apply`.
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
VMs: `apply` is accepted only on `main`, so they can run only after merge.

## Issue #48 — continuous training on labelled rounds

Continuous training retrains the frozen configuration of the fixed retraining on
the champion's 2022-2023 data plus the labelled leaderboard rounds. The data
choices, and how they were checked against champion version 4, are in
[data decisions](data_decisions.md#continuous-training-on-labelled-rounds--issue-48).

### Running it

On VM 1, dispatch `training.yml` with `pipeline: continuous`, a `profile`
(`smoke` or `full`) and a `promotion` mode (`dry-run` by default; `apply` only
on `main`). A drift or degradation alert does not dispatch it yet; that waits
for the alert rules (#47).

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
