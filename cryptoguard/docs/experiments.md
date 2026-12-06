# Experimental Setup and Reproducibility

This document summarizes the verified Milestone 1 experimental setup, configuration conventions, planned model comparisons, and exact verification commands. The binding evaluation rules are frozen in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Current Status

- **Completed (Milestone 1 + Milestone 2.1):** EDA, strict dataset loader and validator, directed PyG graph construction, chronological splitting, isolated PyG graph partitioning, train-only preprocessing, and shared evaluation framework (`cryptoguard.evaluation`).
- **Implemented & Canonical Benchmark Stabilized (Milestone 2.2 — Validation Phase):** All five tabular models (**Dummy Classifier**, **Logistic Regression**, **Random Forest**, **XGBoost**, and **MLP**), the schema `v2.2.2` artifact/decision verification pipeline (`cryptoguard.training.tabular_trainer`), output-isolated CLI (`scripts/train_tabular.py`), and synchronized notebook (`notebooks/02_tabular_baselines.ipynb`) are verified on the validation split (`30–34`) under the pinned canonical CPU reference environment ([../configs/tabular/environment.cpu.lock.txt](../configs/tabular/environment.cpu.lock.txt)). Model implementation completion is distinct from final Milestone 2 benchmark acceptance and deferred held-out test reporting.
- **Held-out test set protection:** Test split (`35–49`, `16,670` labeled transactions) has **not** been evaluated. Final test reporting is deferred until all Milestone 2 tabular models and Milestone 3 graph candidate configurations are frozen.
- **Not yet run (Milestones 3–4):** GNN and hybrid models have not been trained yet.

## Milestone 2.2 Canonical Validation Results (Validation Split: Time Steps 30–34 Only)

Executed via `python scripts/train_tabular.py --write-manifest reports/milestone_2_2_canonical_manifest.json` (`configs/tabular/baselines.yaml`, `seed=42`, `fit_on="train_time"`, labeled training `26,381`, labeled validation `3,513`; `test_set_evaluated=false`) in the canonical CPU reference environment (**Python `3.13.6`**, `numpy 2.5.5`, `pandas 3.1.1`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, OpenBLAS `0.3.34.237.2`, Windows 11 AMD64, `20` logical CPUs). The compact Git-tracked reference manifest is stored at [../reports/milestone_2_2_canonical_manifest.json](../reports/milestone_2_2_canonical_manifest.json).

Optimized-threshold Precision, Recall, F1, and MCC below are measured **in-sample on validation** using the threshold selected to maximize validation illicit F1; reference `t=0.5` F1 is reported alongside. Undefined metrics (such as Dummy MCC when all predictions belong to one class) are displayed as `—`, never `0.0`. All 17 final model bundles (`9` controlled + `8` tuned) use schema version `2.2.2` (training/scaler-fit/validation feature-matrix fingerprints, CRLF/LF-normalized code/config hashes, SHA-256 artifact manifests, live probability verification `max |diff| <= 2.22e-16`, and exact frozen classification decision agreement).

### 1. Controlled Feature Ablation (Fixed Starting Hyperparameters, Seed = 42)

Keeps model hyperparameters identical across `local_only` (93) and `local_plus_aggregated` (165) (9 configurations across all 5 models). Note that the 72 precomputed aggregated features (`feature_94..feature_165`) already encode intra-snapshot 1-hop neighborhood statistics.

| Model | Feature Set | Scaled | Val AP | Val ROC-AUC | F1@0.5 | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`prior`) | Shared ref. | No | 0.168232 | 0.500000 | 0.0000 | 0.1088 | 0.1682 | 1.0000 | 0.2880 | — | 0.08 |
| Logistic Regression | `local_only` (93) | Yes | 0.763539 | 0.960786 | 0.7827 | 0.5458 | 0.8373 | 0.7665 | 0.8004 | 0.7632 | 0.54 |
| Logistic Regression | `local_plus_aggregated` (165) | Yes | 0.743928 | 0.957206 | 0.7162 | 0.7638 | 0.7717 | 0.8409 | 0.8049 | 0.7644 | 0.75 |
| Random Forest | `local_only` (93) | No | 0.989168 | 0.996521 | 0.9568 | 0.4607 | 0.9738 | 0.9442 | 0.9588 | 0.9507 | 5.85 |
| Random Forest | `local_plus_aggregated` (165) | No | 0.988375 | 0.995461 | 0.9688 | 0.4773 | 0.9894 | 0.9509 | 0.9698 | 0.9641 | 12.67 |
| XGBoost | `local_only` (93) | No | 0.986647 | 0.996874 | 0.9426 | 0.5045 | 0.9696 | 0.9171 | 0.9426 | 0.9319 | 9.42 |
| XGBoost | `local_plus_aggregated` (165) | No | 0.978729 | 0.995541 | 0.8281 | 0.1072 | 0.9125 | 0.9357 | 0.9240 | 0.9085 | 6.82 |
| MLP | `local_only` (93) | Yes | 0.881254 | 0.981610 | 0.8930 | 0.9490 | 0.9337 | 0.8816 | 0.9069 | 0.8892 | 63.97 |
| MLP | `local_plus_aggregated` (165) | Yes | 0.897067 | 0.980604 | 0.8638 | 0.3747 | 0.8718 | 0.8748 | 0.8733 | 0.8476 | 57.17 |

### 2. Independently Tuned Validation Models (Selected by Validation AP)

Modest validation-only search budgets across substantive models (6 trials per `(model, feature_set)` for LR, RF, and XGBoost; 4 trials per `(model, feature_set)` for MLP = 44 total trials, logged in each model's `tuning_trials.json` and `experiments/tabular/milestone_2_2_summary.json`). Explicit `tuning.base_params` in `configs/tabular/baselines.yaml` ensures all non-tuned settings (including MLP `batch_size=256`, `max_iter=200`, `early_stopping=false`) match the controlled baseline. Class weights (`"balanced"`, XGBoost `"auto"` = `23510 / 2871 ≈ 8.1888`) are computed exclusively from labeled training rows.

| Model | Feature Set | Winning Tuned Settings | Val AP | Val ROC-AUC | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `local_only` (93) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.862310 | 0.979036 | 0.6565 | 0.9034 | 0.8545 | 0.8783 | 0.8549 | 2.36 |
| Logistic Regression | `local_plus_aggregated` (165) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.834511 | 0.976011 | 0.8367 | 0.8961 | 0.8613 | 0.8783 | 0.8546 | 2.01 |
| Random Forest | `local_only` (93) | `n_estimators=300, max_depth=None, min_samples_leaf=2, class_weight=balanced` | 0.989327 | 0.996660 | 0.5455 | 0.9643 | 0.9611 | 0.9627 | 0.9552 | 6.77 |
| Random Forest | `local_plus_aggregated` (165) | `n_estimators=300, max_depth=20, min_samples_leaf=5, class_weight=balanced` | 0.989011 | 0.997208 | 0.6047 | 0.9828 | 0.9645 | 0.9735 | 0.9683 | 10.26 |
| XGBoost | `local_only` (93) | `n_estimators=300, max_depth=8, lr=0.05, subsample=0.8, colsample=0.8, spw=auto` | 0.989021 | 0.997379 | 0.8376 | 0.9837 | 0.9171 | 0.9492 | 0.9402 | 12.80 |
| XGBoost | `local_plus_aggregated` (165) | `n_estimators=300, max_depth=8, lr=0.05, subsample=0.8, colsample=0.8, spw=auto` | 0.988916 | 0.997612 | 0.5679 | 0.9660 | 0.9628 | 0.9644 | 0.9572 | 14.59 |
| MLP | `local_only` (93) | `hidden=(256, 128), alpha=0.001, lr=0.001, batch_size=256, max_iter=200` | 0.903182 | 0.985512 | 0.4707 | 0.9207 | 0.9239 | 0.9223 | 0.9066 | 112.36 |
| MLP | `local_plus_aggregated` (165) | `hidden=(256, 128), alpha=0.001, lr=0.001, batch_size=256, max_iter=200` | 0.905558 | 0.982721 | 0.1047 | 0.8787 | 0.8951 | 0.8868 | 0.8638 | 103.37 |

### 3. Historical Pre-Stabilization Reference Note (Commit `b049b94`, Python `3.14.7`)

An earlier teammate notebook run (`b049b94`, executed on an unpinned Python `3.14.7` environment before `tuning.base_params` was made explicit) produced identical Random Forest (`0.989168`/`0.988375` fixed; `0.989327`/`0.989011` tuned) and Dummy (`0.168232`) scores, but slightly different Logistic Regression (`0.763658`/`0.742421` fixed; `0.867948`/`0.836481` tuned), XGBoost (`0.985805`/`0.973702` fixed; `0.988363`/`0.990391` tuned), and MLP (`0.881254`/`0.888729` fixed; `0.921284`/`0.912129` tuned) validation APs. For tuned MLP, one verified configuration difference was that tuning previously inherited `batch_size="auto"` (`200`) from `mlp.py` defaults instead of the controlled `batch_size=256`. Differences in unpinned numerical/ML package wheels, BLAS/OpenMP runtimes, and multithreaded reduction orders between Python `3.14.7` and canonical Python `3.13.6` are plausible explanations for the remaining discrepancies, though they were not experimentally isolated as causal factors. Historical pre-stabilization local summaries are archived separately under `experiments/tabular/historical/pre_stabilization/`.

## Frozen Dataset Partition Summary

Verified on the local Elliptic Bitcoin dataset (`cryptoguard/data/raw/elliptic/`):

| Partition | Time Steps | Total Nodes | Directed Edges | Supervised Nodes | Unknown (`-1`) | Licit (`0`) | Illicit (`1`) | Illicit Rate (Labeled) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 1–29 | 120,804 | 140,223 | 26,381 | 94,423 | 23,510 | 2,871 | 10.88% |
| Validation | 30–34 | 15,461 | 16,620 | 3,513 | 11,948 | 2,922 | 591 | 16.82% |
| Test | 35–49 | 67,504 | 77,512 | 16,670 | 50,834 | 15,587 | 1,083 | 6.50% |
| **Total** | **1–49** | **203,769** | **234,355** | **46,564** | **157,205** | **42,019** | **4,545** | **9.76%** |

Cross-partition edges: `0`.

## Configurations, Feature Sets, and Scaling

- **Canonical tabular baseline configuration:** [../configs/tabular/baselines.yaml](../configs/tabular/baselines.yaml) defines the frozen chronological split (`[1, 29]` / `[30, 34]` / `[35, 49]`), controlled feature-ablation defaults, and modest validation-only tuning grids used by `scripts/train_tabular.py` and `notebooks/02_tabular_baselines.ipynb`. [../configs/baseline.example.yaml](../configs/baseline.example.yaml) remains as the original Milestone 1 example schema.
- **Canonical feature sets:**
  - `local_only`: `93` numerical features (`0:93`).
  - `local_plus_aggregated`: `165` numerical features (`0:165`).
- **Scaling policy:**
  - Default `fit_on="train_time"` (`120,804` training-period nodes) for GNNs and linear models.
  - Optional `fit_on="train_labeled"` (`26,381` labeled training nodes) for labeled-only tabular ablations.
  - Unscaled copies from `select_feature_set()` for Random Forest and XGBoost.
- **Scaler verification:** `TrainOnlyStandardScaler` matches `sklearn.preprocessing.StandardScaler` with `0.0` max absolute difference across `mean_`, `scale_`, `var_`, `val`, and `test` for all four `(feature_set, fit_on)` combinations on the full Elliptic dataset.

## Planned Model Comparisons and Ablations

Planned under [RESEARCH_PLAN.md](RESEARCH_PLAN.md) and [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md):

| Family | Models | Feature Inputs | Status |
|---|---|---|---|
| Tabular baselines (M2.2) | Dummy, Logistic Regression, Random Forest, XGBoost, MLP | `local_only` (93), `local_plus_aggregated` (165); unscaled for trees/dummy, scaled for LR/MLP | Complete on validation (`30–34`); held-out test untouched |
| Graph baselines (M3) | GCN, GraphSAGE, GAT | Isolated `train`/`val`/`test` PyG partitions, scaled `local_only` and `local_plus_aggregated` | Planned (`TBD`) |
| Hybrid encoder (M4) | GraphSAGE–GAT node embeddings + XGBoost | Raw only, embeddings only, raw + embeddings, raw + structural stats (documenting embedding generation split) | Planned (`TBD`) |

### Evaluation Metrics and Random Seeds

- **Primary metric:** Step-function illicit-class **Average Precision (AP)** (distinct from trapezoidal PR-AUC).
- **Secondary metrics:** Illicit-class F1, precision, recall, and MCC (threshold tuned on validation only), `Recall@K`, `Precision@K`, Brier score / Log Loss probability quality checks, and training/inference compute cost.
- **Reproducibility requirements:** Fix and log random seeds, dependency versions, feature set, scaler `fit_scope`, class weights/sampling, validation threshold, and Git commit hash; report multi-seed mean and variability.

## Shared Evaluation Framework & Result Schema (Milestone 2.1)

The model-agnostic evaluation package (`cryptoguard.evaluation`) depends only on `numpy` at import time, uses `scikit-learn` lazily when available (with exact NumPy fallbacks for lightweight CI), and loads `matplotlib` lazily only when calling plotting utilities.

### Example Workflow

```python
from cryptoguard.evaluation import evaluate, select_threshold

# 1. Select and freeze threshold strictly on validation predictions
selection = select_threshold(y_val, val_probs, objective="f1")
assert selection.feasible and selection.threshold is not None

# 2. Apply frozen threshold to test predictions and export artifacts
result = evaluate(
    y_true=y_test,
    y_prob=test_probs,
    threshold=selection.threshold,
    time_steps=test_time_steps,
    tx_ids=test_tx_ids,
    model="random_forest",
    feature_set="local_only",
    seed=42,
    split="test",
    threshold_source="validation",
    threshold_objective=selection.objective,
    output_dir="experiments/example_run",
    export_predictions=True,
)
```

### Serialized JSON Schema (`evaluation_results.json`)

Strict RFC 8259 JSON (`allow_nan=False`); undefined metrics serialize as `null`, and `temporal_metrics.csv` / `predictions.csv` (`tx_id,time_step,y_true,y_prob,y_pred`) export alongside when requested:

```json
{
  "model": "random_forest",
  "feature_set": "local_only",
  "seed": 42,
  "split": "test",
  "threshold": 0.38,
  "threshold_source": "validation",
  "threshold_objective": "f1",
  "n_samples": 16670,
  "n_illicit": 1083,
  "n_licit": 15587,
  "illicit_prevalence": 0.064967,
  "metrics": {},
  "undefined_metrics": {},
  "confusion_matrix": {},
  "ranking_metrics": {},
  "temporal_metrics": [],
  "temporal_macro_metrics": {},
  "temporal_macro_counts": {}
}
```

(Values above are illustrative schema examples, not experimental model results.)

## Verification Commands

Run from `cryptoguard/` after installing dependencies (see [../README.md](../README.md)):

```bash
# Full regression suite with strict project warnings (requires [ml,dev] + torch)
python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning

# Lightweight CI test subset (requires only [dev])
python -m pytest -q -W error::RuntimeWarning -W error::UserWarning \
  tests/test_temporal_split.py \
  tests/test_preprocessing.py \
  tests/test_day4_graph_partitioning.py \
  tests/test_data_modularization.py \
  tests/test_metrics.py \
  tests/test_thresholding.py \
  tests/test_temporal_evaluation.py \
  tests/test_evaluator.py \
  tests/test_tabular_models.py \
  tests/test_tabular_training.py

# Tabular CPU CI test subset (requires [dev,tabular] — pandas, sklearn, xgboost, joblib, pyyaml, matplotlib)
python -m pytest -q -W error::RuntimeWarning -W error::UserWarning \
  tests/test_elliptic_time_steps.py \
  tests/test_metrics.py \
  tests/test_thresholding.py \
  tests/test_temporal_evaluation.py \
  tests/test_evaluator.py \
  tests/test_tabular_models.py \
  tests/test_tabular_training.py

# Lint and format check (requires ruff from [dev])
python -m ruff check src tests scripts notebooks/02_tabular_baselines.ipynb
python -m ruff format --check src tests scripts notebooks/02_tabular_baselines.ipynb

# Full local Elliptic CSV, graph, EDA, and canonical M2.2 tabular benchmark (requires data/raw/elliptic/*.csv)
python scripts/check_data.py
python scripts/check_graph.py
python scripts/run_eda.py
python scripts/train_tabular.py --write-manifest reports/milestone_2_2_canonical_manifest.json
```

## Existing Experimental Limitations

- Milestone 2.2 has stabilized canonical validation (`30–34`) results for all five tabular baselines (Dummy, Logistic Regression, Random Forest, XGBoost, and MLP), while the held-out test split (`35–49`) remains strictly untouched until Milestone 3 graph models are finalized.
- One larger MLP tuning configuration (`(256, 128)`) reaches `max_iter=200` with a scikit-learn `ConvergenceWarning` under the frozen Milestone 2 search budget.
- Predictions on Elliptic snapshots represent retrospective snapshot screening signals, not prospective real-time AML detection (see [data_leakage.md](data_leakage.md)).
- Remote GitHub Actions CI ([../../.github/workflows/ci.yml](../../.github/workflows/ci.yml)) runs both the lightweight `[dev]` test/Ruff job and the `tabular-cpu-tests` (`[dev,tabular]`, including CSV-backed dataset loading smoke tests) job; full PyTorch/PyG graph tests require a local or GPU `[ml]` environment.
