# Experimental Setup and Reproducibility

This document summarizes the verified Milestone 1 experimental setup, configuration conventions, planned model comparisons, and exact verification commands. The binding evaluation rules are frozen in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Current Status

- **Completed (Milestone 1 + Milestone 2.1):** EDA, strict dataset loader and validator, directed PyG graph construction, chronological splitting, isolated PyG graph partitioning, train-only preprocessing, and shared evaluation framework (`cryptoguard.evaluation`).
- **In Progress (Milestone 2.2 — Validation Phase):** Shared tabular training infrastructure (`cryptoguard.training.tabular_trainer`, `scripts/train_tabular.py`), collaborative notebook (`notebooks/02_tabular_baselines.ipynb`), and all five tabular model modules (**Dummy Classifier**, **Logistic Regression**, **Random Forest**, **XGBoost**, and **MLP**) are implemented and covered by the test suite. Below are the previously verified validation results (`30–34`) for Dummy, Logistic Regression, and XGBoost; full 5-model validation execution for Random Forest and MLP (`scripts/train_tabular.py`) is ready to run.
- **Held-out test set protection:** Test split (`35–49`, `16,670` labeled transactions) has **not** been evaluated. Final test reporting is deferred until all Milestone 2 tabular models and Milestone 3 graph candidate configurations are frozen.
- **Not yet run (Milestones 3–4):** GNN and hybrid models have not been trained yet.

## Milestone 2.2 Validation Results — Implemented Models (Validation Split: Time Steps 30–34 Only)

Executed via `python scripts/train_tabular.py` (`configs/tabular/baselines.yaml`, `seed=42`, `fit_on="train_time"`, labeled training `26,381`, labeled validation `3,513`; `test_set_evaluated=false`; summary written to `experiments/tabular/implemented_models_summary.json`). Optimized-threshold Precision, Recall, F1, and MCC below are measured **in-sample on validation** using the threshold selected to maximize validation illicit F1; reference `t=0.5` F1 is reported alongside. All saved artifacts use schema version `2.2.1` (SHA-256 artifact manifest, dataset/code/config identities, saved `validation_predictions.csv`, and frozen `threshold.json`) and passed live reload verification (`max |diff| = 0.0`).

> **Scope & Historical Artifacts Note:** The tables below publish **only** currently reproducible models implemented in this branch (`dummy`, `logistic_regression`, `xgboost`). Historical pre-split 5-model artifacts (including earlier Random Forest and MLP directories under `experiments/tabular/`) are preserved untouched on disk, but Random Forest and MLP are **not** reported here as current reproducible results until teammates complete `random_forest.py` and `mlp.py`.

### 1. Controlled Feature Ablation (Fixed Starting Hyperparameters, Seed = 42)

Keeps model hyperparameters identical across `local_only` (93) and `local_plus_aggregated` (165) (5 configurations across implemented models). Note that the 72 precomputed aggregated features (`feature_94..feature_165`) already encode intra-snapshot 1-hop neighborhood statistics.

| Model | Feature Set | Scaled | Val AP | Val ROC-AUC | F1@0.5 | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`prior`) | Shared ref. | No | 0.168232 | 0.500000 | 0.0000 | 0.1088 | 0.1682 | 1.0000 | 0.2880 | — | 0.05 |
| Logistic Regression | `local_only` (93) | Yes | 0.763539 | 0.960786 | 0.7827 | 0.5458 | 0.8373 | 0.7665 | 0.8004 | 0.7632 | 0.39 |
| Logistic Regression | `local_plus_aggregated` (165) | Yes | 0.743928 | 0.957206 | 0.7162 | 0.7638 | 0.7717 | 0.8409 | 0.8049 | 0.7644 | 0.39 |
| XGBoost | `local_only` (93) | No | 0.986647 | 0.996874 | 0.9426 | 0.5045 | 0.9696 | 0.9171 | 0.9426 | 0.9319 | 2.03 |
| XGBoost | `local_plus_aggregated` (165) | No | 0.978729 | 0.995541 | 0.8281 | 0.1072 | 0.9125 | 0.9357 | 0.9240 | 0.9085 | 3.14 |

### 2. Independently Tuned Validation Models (Selected by Validation AP)

Modest validation-only search budgets across implemented substantive models (6 trials per `(model, feature_set)` for Logistic Regression and XGBoost = 24 total trials, logged in each model's `tuning_trials.json` and `experiments/tabular/implemented_models_summary.json`). Class weights (`"balanced"`, XGBoost `"auto"` = `23510 / 2871 ≈ 8.1888`) are computed exclusively from labeled training rows.

| Model | Feature Set | Winning Tuned Settings | Val AP | Val ROC-AUC | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `local_only` (93) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.862310 | 0.979036 | 0.6565 | 0.9034 | 0.8545 | 0.8783 | 0.8549 | 1.08 |
| Logistic Regression | `local_plus_aggregated` (165) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.834511 | 0.976011 | 0.8367 | 0.8961 | 0.8613 | 0.8783 | 0.8546 | 0.91 |
| XGBoost | `local_only` (93) | `n_estimators=300, max_depth=8, lr=0.05, subsample=0.8, colsample=0.8, spw=auto` | 0.989021 | 0.997379 | 0.8376 | 0.9837 | 0.9171 | 0.9492 | 0.9402 | 2.69 |
| XGBoost | `local_plus_aggregated` (165) | `n_estimators=300, max_depth=8, lr=0.05, subsample=0.8, colsample=0.8, spw=auto` | 0.988916 | 0.997612 | 0.5679 | 0.9660 | 0.9628 | 0.9644 | 0.9572 | 11.84 |

*Pending full validation run (`python scripts/train_tabular.py --models random_forest mlp`):* Random Forest and MLP builders/tests/notebook sections are implemented; validation metrics will be recorded after executing the full run.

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
| Tabular baselines (M2.2) | Dummy, Logistic Regression, XGBoost *(implemented & validated)*; Random Forest, MLP *(implemented, awaiting full validation run)* | `local_only` (93), `local_plus_aggregated` (165); unscaled for trees/dummy, scaled for LR/MLP | In progress (validation only; held-out test untouched) |
| Graph baselines (M3) | GCN, GraphSAGE, GAT | Isolated `train`/`val`/`test` PyG partitions, scaled `local_only` and `local_plus_aggregated` | Planned (`TBD`) |
| Hybrid encoder (M4) | GraphSAGE–GAT node embeddings + XGBoost | Raw only, embeddings only, raw + embeddings, raw + structural stats (documenting embedding generation split) | Planned (`TBD`) |

### Evaluation Metrics and Random Seeds

- **Primary metric:** Illicit-class PR-AUC.
- **Secondary metrics:** Illicit-class F1, precision, and recall (threshold tuned on validation only), `Recall@K`, `Precision@K`, calibration where appropriate, and `p95` inference latency / compute cost.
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

# Tabular CPU CI test subset (requires [dev,tabular] — sklearn, xgboost, joblib, pyyaml, matplotlib)
python -m pytest -q -W error::RuntimeWarning -W error::UserWarning \
  tests/test_metrics.py \
  tests/test_thresholding.py \
  tests/test_temporal_evaluation.py \
  tests/test_evaluator.py \
  tests/test_tabular_models.py \
  tests/test_tabular_training.py

# Lint and format check (requires ruff from [dev])
python -m ruff check src tests scripts notebooks/02_tabular_baselines.ipynb
python -m ruff format --check src tests scripts notebooks/02_tabular_baselines.ipynb

# Full local Elliptic CSV, graph, EDA, and M2.2 tabular baselines (requires data/raw/elliptic/*.csv)
python scripts/check_data.py
python scripts/check_graph.py
python scripts/run_eda.py
python scripts/train_tabular.py
```

## Existing Experimental Limitations

- Milestone 2.2 has verified validation (`30–34`) results for Dummy, Logistic Regression, and XGBoost; Random Forest and MLP are implemented in `models/tabular/` and awaiting their full validation run (`scripts/train_tabular.py`), while the held-out test split (`35–49`) remains strictly untouched.
- Predictions on Elliptic snapshots represent retrospective snapshot screening signals, not prospective real-time AML detection (see [data_leakage.md](data_leakage.md)).
- Remote GitHub Actions CI ([../../.github/workflows/ci.yml](../../.github/workflows/ci.yml)) runs both the lightweight `[dev]` test/Ruff job and the `tabular-cpu-tests` (`[dev,tabular]`) job; full PyTorch/PyG graph tests require a local or GPU `[ml]` environment.
