# No-Drift training snapshot

The code and configuration that trained the No-Drift champion (`champion`
version 4 of `flight-delay-severity`), copied byte for byte from the
`model/artifacts/bundle/training_source` artifact of the `tr_v` run
(`c09d1fcfa7204fae96ef0677c1bfbab9`, experiment `laia/nodrift/final-refit`) in
the VM 1 MLflow. It ran in Google Colab on a GPU, outside the project's
training pipeline, with scikit-learn 1.6.1 and XGBoost 3.2.0. Design and
results are in [docs/training.md](../docs/training.md).

It is a frozen record, not maintained code: it is excluded from linting, type
checks and coverage, and its `src/` is an older copy of the project's modules
(it still has `src/features/encoders.py`). Run it from this directory, so that
`import src` resolves to the snapshot.

## Entry points

| Module | Docstring | Role |
| --- | --- | --- |
| `src/models/feature_selection.py` | Train-only feature selection on all rows of the existing LAIA CVTT folds | Builds the 435-feature catalogue and the train-only rankings |
| `scripts/evaluate_top25_cvtt.py` | Prepare published training days and evaluate one frozen Top 25 on CVTT | `prepare` writes `prepared.json`: the 546 days, the three folds and the airport table hash |
| `src/models/nodrift.py` | Nested temporal evaluation and separate deployment of LAIA No-Drift | Per-fold caches and the 5% class-stratified leverage-score coresets |
| `src/models/nodrift_progressive.py` | Progressive Total Gain on a completed No-Drift baseline cache | Total-gain ranking on a fold cache |
| `src/models/nodrift_joint.py` | Joint Optuna tuning on frozen 5% LAIA No-Drift coresets | The study `laia-nodrift-joint-feature-windows-gain`; trial 66 won |
| `src/models/nodrift_final.py` | Fit the frozen Optuna winner on Tr+V and then on Tr+V+T | The `tr_v` (evaluated on T) and `tr_v_t` (deployed) refits |
| `scripts/compare_top25_leverage.py` | Evaluate Leverage Score and uniform stratified sampling with a fixed budget | Sampling comparison |

`configs/experimental_optimization.yaml` holds the seed, device and coreset
sizes; `configs/feature_selection.yaml` the history entities and windows.

## Not included

- The airport table `data/interim/feature-selection-airports.dat` (1.1 MB,
  SHA-256 `9387cdb38df5bd664da823f8ccb69fdd9b33a1888f5b7cca09c34a3cd9ff59f9`,
  the `airports` hash in `prepared.json`). It is in the same MLflow artifact.
- The BTS data and the fold caches. `data/processed/temporal_split_manifest.json`
  points to the published train split (2022-01-01 to 2023-06-30).
