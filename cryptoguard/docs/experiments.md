# Experimental Setup and Reproducibility

This document summarizes the verified Milestone 1 experimental setup, configuration conventions, planned model comparisons, and exact verification commands. The binding evaluation rules are frozen in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Current Status

- **Completed (Milestone 1 + Milestone 2.1):** EDA, strict dataset loader and validator, directed PyG graph construction, chronological splitting, isolated PyG graph partitioning, train-only preprocessing, and shared evaluation framework (`cryptoguard.evaluation`).
- **Complete (Milestone 2.2 — Validation Phase):** Shared tabular training infrastructure (`cryptoguard.training.tabular_trainer`, `scripts/train_tabular.py`), collaborative notebook (`notebooks/02_tabular_baselines.ipynb`), and all five tabular models (**Dummy Classifier**, **Logistic Regression**, **Random Forest**, **XGBoost**, and **MLP**) are complete and verified on the validation split (`30–34`).
- **Held-out test set protection:** Test split (`35–49`, `16,670` labeled transactions) has **not** been evaluated. Final test reporting is deferred until all Milestone 2 tabular models and Milestone 3 graph candidate configurations are frozen.
- **Not yet run (Milestones 3–4):** GNN and hybrid models have not been trained yet.

## Milestone 2.2 Validation Results — Implemented Models (Validation Split: Time Steps 30–34 Only)

Executed via `python scripts/train_tabular.py` (`configs/tabular/baselines.yaml`, `seed=42`, `fit_on="train_time"`, labeled training `26,381`, labeled validation `3,513`; `test_set_evaluated=false`; summary written to `experiments/tabular/milestone_2_2_summary.json`). Optimized-threshold Precision, Recall, F1, and MCC below are measured **in-sample on validation** using the threshold selected to maximize validation illicit F1; reference `t=0.5` F1 is reported alongside. All saved artifacts use schema version `2.2.1` (SHA-256 artifact manifest, dataset/code/config identities, saved `validation_predictions.csv`, and frozen `threshold.json`) and passed live reload verification (`max |diff| <= 2.22e-16`).

### 1. Controlled Feature Ablation (Fixed Starting Hyperparameters, Seed = 42)

Keeps model hyperparameters identical across `local_only` (93) and `local_plus_aggregated` (165) (9 configurations across all 5 models). Note that the 72 precomputed aggregated features (`feature_94..feature_165`) already encode intra-snapshot 1-hop neighborhood statistics.

| Model | Feature Set | Scaled | Val AP | Val ROC-AUC | F1@0.5 | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`prior`) | Shared ref. | No | 0.168232 | 0.500000 | 0.0000 | 0.1088 | 0.1682 | 1.0000 | 0.2880 | — | 0.06 |
| Logistic Regression | `local_only` (93) | Yes | 0.763658 | 0.959991 | 0.7806 | 0.5455 | 0.8346 | 0.7597 | 0.7954 | 0.7575 | 0.37 |
| Logistic Regression | `local_plus_aggregated` (165) | Yes | 0.742421 | 0.956601 | 0.7175 | 0.7928 | 0.7927 | 0.8088 | 0.8007 | 0.7599 | 0.52 |
| Random Forest | `local_only` (93) | No | 0.989168 | 0.996521 | 0.9568 | 0.4607 | 0.9738 | 0.9442 | 0.9588 | 0.9507 | 1.66 |
| Random Forest | `local_plus_aggregated` (165) | No | 0.988375 | 0.995461 | 0.9688 | 0.4773 | 0.9894 | 0.9509 | 0.9698 | 0.9641 | 2.30 |
| XGBoost | `local_only` (93) | No | 0.985805 | 0.996630 | 0.9391 | 0.3152 | 0.9455 | 0.9391 | 0.9423 | 0.9307 | 1.58 |
| XGBoost | `local_plus_aggregated` (165) | No | 0.973702 | 0.994704 | 0.8299 | 0.1124 | 0.9044 | 0.9442 | 0.9238 | 0.9083 | 2.72 |
| MLP | `local_only` (93) | Yes | 0.881254 | 0.981610 | 0.8930 | 0.9490 | 0.9337 | 0.8816 | 0.9069 | 0.8892 | 16.45 |
| MLP | `local_plus_aggregated` (165) | Yes | 0.888729 | 0.978130 | 0.8482 | 0.3653 | 0.8206 | 0.8900 | 0.8539 | 0.8239 | 15.89 |

### 2. Independently Tuned Validation Models (Selected by Validation AP)

Modest validation-only search budgets across substantive models (6 trials per `(model, feature_set)` for LR, RF, and XGBoost; 4 trials per `(model, feature_set)` for MLP = 44 total trials, logged in each model's `tuning_trials.json` and `experiments/tabular/milestone_2_2_summary.json`). Class weights (`"balanced"`, XGBoost `"auto"` = `23510 / 2871 ≈ 8.1888`) are computed exclusively from labeled training rows.

| Model | Feature Set | Winning Tuned Settings | Val AP | Val ROC-AUC | Opt. Thresh | Val Prec (opt) | Val Rec (opt) | Val F1 (opt) | Val MCC (opt) | Train Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `local_only` (93) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.867948 | 0.979658 | 0.7316 | 0.9400 | 0.8477 | 0.8915 | 0.8725 | 0.91 |
| Logistic Regression | `local_plus_aggregated` (165) | `C=10.0, solver=lbfgs, max_iter=2000, class_weight=None` | 0.836481 | 0.976645 | 0.8164 | 0.8846 | 0.8816 | 0.8831 | 0.8594 | 0.94 |
| Random Forest | `local_only` (93) | `n_estimators=300, max_depth=None, min_samples_leaf=2, class_weight=balanced` | 0.989327 | 0.996660 | 0.5455 | 0.9643 | 0.9611 | 0.9627 | 0.9552 | 1.39 |
| Random Forest | `local_plus_aggregated` (165) | `n_estimators=300, max_depth=20, min_samples_leaf=5, class_weight=balanced` | 0.989011 | 0.997208 | 0.6047 | 0.9828 | 0.9645 | 0.9735 | 0.9683 | 1.71 |
| XGBoost | `local_only` (93) | `n_estimators=300, max_depth=6, lr=0.1, spw=auto` | 0.988363 | 0.997197 | 0.8395 | 0.9835 | 0.9103 | 0.9455 | 0.9360 | 1.74 |
| XGBoost | `local_plus_aggregated` (165) | `n_estimators=300, max_depth=4, lr=0.1, spw=1.0` | 0.990391 | 0.998128 | 0.3919 | 0.9711 | 0.9679 | 0.9695 | 0.9633 | 1.94 |
| MLP | `local_only` (93) | `hidden_layer_sizes=(256, 128), alpha=0.001, lr=0.001` | 0.921284 | 0.986269 | 0.7675 | 0.9287 | 0.9036 | 0.9160 | 0.8994 | 33.77 |
| MLP | `local_plus_aggregated` (165) | `hidden_layer_sizes=(128, 64), alpha=0.0001, lr=0.001` | 0.912129 | 0.983601 | 0.1858 | 0.8524 | 0.9188 | 0.8844 | 0.8608 | 14.39 |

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

- Milestone 2.2 has verified validation (`30–34`) results for all five tabular baselines (Dummy, Logistic Regression, Random Forest, XGBoost, and MLP), while the held-out test split (`35–49`) remains strictly untouched.
- Predictions on Elliptic snapshots represent retrospective snapshot screening signals, not prospective real-time AML detection (see [data_leakage.md](data_leakage.md)).
- Remote GitHub Actions CI ([../../.github/workflows/ci.yml](../../.github/workflows/ci.yml)) runs both the lightweight `[dev]` test/Ruff job and the `tabular-cpu-tests` (`[dev,tabular]`) job; full PyTorch/PyG graph tests require a local or GPU `[ml]` environment.
