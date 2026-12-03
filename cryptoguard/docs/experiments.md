# Experimental Setup and Reproducibility

This document summarizes the verified Milestone 1 experimental setup, configuration conventions, planned model comparisons, and exact verification commands. The binding evaluation rules are frozen in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Current Status

- **Completed (Milestone 1):** EDA, strict dataset loader and validator, directed PyG graph construction, chronological splitting, isolated PyG graph partitioning, and train-only preprocessing.
- **Not yet run (Milestones 2–4):** No baseline, GNN, or hybrid models have been trained yet. All benchmark metrics remain `TBD`.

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

- **Example configuration file:** [../configs/baseline.example.yaml](../configs/baseline.example.yaml) illustrates the planned YAML schema (`seed: 42`, chronological split `[1, 29]` / `[30, 34]` / `[35, 49]`, Random Forest baseline, evaluation metrics). No training CLI is implemented yet.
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
| Tabular baselines (M2) | Logistic Regression, Random Forest, XGBoost | `local_only` (93), `local_plus_aggregated` (165); unscaled for trees, scaled for LR | Planned (`TBD`) |
| Graph baselines (M3) | GCN, GraphSAGE, GAT | Isolated `train`/`val`/`test` PyG partitions, scaled `local_only` and `local_plus_aggregated` | Planned (`TBD`) |
| Hybrid encoder (M4) | GraphSAGE–GAT node embeddings + XGBoost | Raw only, embeddings only, raw + embeddings, raw + structural stats (documenting embedding generation split) | Planned (`TBD`) |

### Evaluation Metrics and Random Seeds

- **Primary metric:** Illicit-class PR-AUC.
- **Secondary metrics:** Illicit-class F1, precision, and recall (threshold tuned on validation only), `Recall@K`, `Precision@K`, calibration where appropriate, and `p95` inference latency / compute cost.
- **Reproducibility requirements:** Fix and log random seeds, dependency versions, feature set, scaler `fit_scope`, class weights/sampling, validation threshold, and Git commit hash; report multi-seed mean and variability.

## Verification Commands

Run from `cryptoguard/` after installing dependencies (see [../README.md](../README.md)):

```bash
# Full Day 3 + Day 4 regression suite with strict project warnings (requires [ml,dev] + torch)
python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning

# Lightweight CI test subset (requires only [dev])
python -m pytest -q -W error::RuntimeWarning -W error::UserWarning \
  tests/test_temporal_split.py \
  tests/test_preprocessing.py \
  tests/test_day4_graph_partitioning.py \
  tests/test_data_modularization.py

# Lint check (requires ruff from [dev])
python -m ruff check src tests

# Full local Elliptic CSV, graph, and reproducible EDA verification (requires data/raw/elliptic/*.csv)
python scripts/check_data.py
python scripts/check_graph.py
python scripts/run_eda.py
```

## Existing Experimental Limitations

- No training scripts, hyperparameter sweeps, or model evaluation runners exist yet (scheduled for Milestone 2+).
- Predictions on Elliptic snapshots represent retrospective snapshot screening signals, not prospective real-time AML detection (see [data_leakage.md](data_leakage.md)).
- Remote GitHub Actions CI ([../../.github/workflows/ci.yml](../../.github/workflows/ci.yml)) runs the lightweight `[dev]` test subset; full PyTorch/PyG tests require a local or GPU ML environment.
