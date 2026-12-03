# Milestone 1 Completion Report — Data Foundation

**Overall Status:** **COMPLETE** — All Milestone 1 data loading, validation, directed PyG graph construction, chronological splitting, train-only standardization, inductive partitioning, reproducible EDA, documentation, linting/formatting, and test acceptance criteria are verified on the full local Elliptic dataset.

This report records the verified release state of CryptoGuard++ at the close of Milestone 1 and establishes the frozen foundation for Milestone 2 (tabular baselines) and Milestone 3 (inductive GNNs). It explicitly distinguishes **Verified Results**, **Expected Reference Values**, **Untested Assumptions**, and **Out-of-Scope / Environment Notes**.

---

## 1. Repository & Package Assessment

The data package under `cryptoguard/src/cryptoguard/data/` follows a flat, acyclic, single-responsibility architecture:

| Module | Responsibility | Import-Time Dependencies |
|---|---|---|
| `validation.py` | Canonical schema constants, lossless `int64` parsing, shared array/label/mask/edge validators. | Stdlib, NumPy (lazy `pandas` via `sys.modules`) |
| `elliptic_loader.py` | String-first CSV loading, canonical ID merge, directed edge mapping, temporal edge checks. | NumPy, Pandas |
| `features.py` | Feature-set definitions (`local_only` 93, `local_plus_aggregated` 165), slicing, provenance validation. | Stdlib, NumPy |
| `scaling.py` | `TrainOnlyStandardScaler` (`float64` accumulation, Chan–Golub–LeVeque constant-feature detection, `float32` output). | Stdlib, NumPy |
| `temporal_split.py` | Disjoint chronological windows (`1–29`, `30–34`, `35–49`), labeled-only masks, and `summarize_split()`. | Stdlib, NumPy |
| `partitioning.py` | Isolated PyG `Data` partition extraction (`partition_graph_by_time`), edge filtering, and verified mask attachment (`attach_masks_to_graph`). | Stdlib, NumPy (lazy `torch`, `torch_geometric`) |
| `preprocessing.py` | High-level orchestration (`preprocess_features`, `prepare_feature_sets`, `preprocess_graph_partitions`) + explicit backward-compatible re-exports. | Stdlib, NumPy (lazy `torch`) |
| `__init__.py` | Unified eager NumPy exports + PEP 562 lazy exports for `elliptic_loader`. | NumPy eager; `elliptic_loader` lazy |

`src/cryptoguard/graph/build_graph.py` owns directed PyG graph construction from `EllipticData`, and `src/cryptoguard/features/` remains a clean placeholder (`.gitkeep`) for future engineered features without overlapping `data/features.py`.

---

## 2. Elliptic Dataset Verification (Expected vs. Verified)

Executed via `scripts/check_data.py`, `scripts/check_graph.py`, and `scripts/run_eda.py` against `cryptoguard/data/raw/elliptic/`:

| Property | Expected Reference | Verified Observed | Match |
|---|---:|---:|:---:|
| Transaction nodes $\|V\|$ | 203,769 | 203,769 | Yes |
| Directed edges $\|E\|$ | 234,355 | 234,355 | Yes |
| Chronological time steps | 49 (`1–49`) | 49 (`1–49`) | Yes |
| Total numerical features | 165 | 165 | Yes |
| Local numerical features (`local_only`) | 93 | 93 | Yes |
| Precomputed 1-hop aggregates | 72 | 72 | Yes |
| Illicit transactions (`1`) | 4,545 | 4,545 | Yes |
| Licit transactions (`0`) | 42,019 | 42,019 | Yes |
| Unknown transactions (`-1`) | 157,205 | 157,205 | Yes |

Additional verified integrity properties:
- **Unique transaction IDs:** `203,769` (`0` duplicates); exact 1:1 feature–class alignment; all edge endpoints exist in `features`.
- **Edge integrity:** `0` cross-time-step edges, `0` duplicate directed edges, `0` self-loops, `0` mutual reverse edge pairs; directed payment orientation (`txId1 -> txId2`) preserved.
- **Missing / non-finite / constant features:** `0` missing or non-finite values; `0` constant features in full dataset and training window (`1–29`).
- **Graph connectivity & degrees:** `0` isolated nodes in full graph and across every partition; `49` weakly connected components.
  - **In-degree:** min `0`, median `1.0`, mean `1.1501`, p90 `1.0`, p99 `9.0`, max `284` (`55,322` nodes with in-degree `0`).
  - **Out-degree:** min `0`, median `1.0`, mean `1.1501`, p90 `2.0`, p99 `5.0`, max `472` (`37,424` nodes with out-degree `0`).
- **Full-dataset class imbalance:** `9.2451:1` licit-to-illicit among labeled nodes (`46,564` labeled = `22.85%`; `157,205` unknown = `77.15%`).

---

## 3. Frozen Chronological Protocol & Graph Partition Verification

Frozen in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) (Train: `1–29`, Validation: `30–34`, Test: `35–49`; Illicit: `1`, Licit: `0`, Unknown: `-1`; `local_only` `93` & `local_plus_aggregated` `165`; train-only standardization; strict inductive graph partitioning; retrospective snapshot classification):

| Split | Time Steps | Nodes | Directed Edges | Isolated Nodes | Labeled | Unknown (`-1`) | Licit (`0`) | Illicit (`1`) | Illicit Rate (Labeled) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 1–29 | 120,804 | 140,223 | 0 | 26,381 | 94,423 | 23,510 | 2,871 | 10.88% |
| Validation | 30–34 | 15,461 | 16,620 | 0 | 3,513 | 11,948 | 2,922 | 591 | 16.82% |
| Test | 35–49 | 67,504 | 77,512 | 0 | 16,670 | 50,834 | 15,587 | 1,083 | 6.50% |
| **Total** | **1–49** | **203,769** | **234,355** | **0** | **46,564** | **157,205** | **42,019** | **4,545** | **9.76%** |

Verified mask and partition invariants:
- **Temporal mask coverage:** Temporal masks (`train_time`, `val_time`, `test_time`) are mutually exclusive and collectively exhaustive over all valid dataset nodes (`120,804 + 15,461 + 67,504 = 203,769`), with `0` cross-partition edges.
- **Supervised mask coverage:** Supervised masks (`train_labeled`, `val_labeled`, `test_labeled` / `supervised_mask`) are mutually exclusive and collectively exhaustive over **labeled nodes only** (`26,381 + 3,513 + 16,670 = 46,564`), strictly excluding all `157,205` unknown (`-1`) nodes while retaining unknown nodes in `*_time` / `unlabeled_mask` as within-partition graph context.
- **Partition isolation & storage:** `train`, `val`, and `test` are physically independent PyG `Data` subgraphs with locally remapped `int64` `edge_index`, preserved `tx_id`, `orig_node_idx`, directed edge ordering/multiplicity, isolated-node & empty-partition support (verified on synthetic graphs), and independent owned tensor storage (`not np.shares_memory`).
- **Tabular–GNN population identity:** Verified that tabular `masks.*_labeled` and GNN `partitions.*.supervised_mask` expose bit-for-bit identical ordered `tx_id`, `time_step`, `y`, raw `x`, and scaled `x`.

---

## 4. Feature Configurations, Standardization & Curated EDA Artifacts

- **Feature configurations verified:** `local_only` (`0:93`, `93` features) and `local_plus_aggregated` (`0:165`, `165` features), returning owned C-contiguous `float32` copies (`select_feature_set`) for unscaled tree models and train-only standardized arrays (`preprocess_features`, `preprocess_graph_partitions`) for linear/neural/GNN models.
- **Train-only scaler parity:** `TrainOnlyStandardScaler` matches `sklearn.preprocessing.StandardScaler` with `0.0` max absolute difference on the full Elliptic dataset across all four `(feature_set, fit_on)` combinations (`local_only` / `local_plus_aggregated` × `train_time` / `train_labeled`), including exact/near-constant columns via Chan–Golub–LeVeque variance error bounds, `float64` accumulation, `float32` output, and overflow/non-finite rejection.
- **Counterfactual held-out leakage test:** Perturbing held-out (`val`/`test`) features prior to partitioning produces bit-for-bit identical training features, scaler statistics, adjacency, and fixed-weight two-layer directed message-passing outputs (`max |diff| = 0.0`), while the full-graph global-centering positive control leaks (`max |diff| > 1.0`).
- **Descriptive temporal distribution drift (strictly descriptive analysis — never used for model selection, feature engineering decisions, threshold selection, or hyperparameter tuning):**
  - Per-step volume ranges from `1,089` nodes / `1,168` edges (step 27) to `7,880` nodes / `9,164` edges (step 1).
  - Per-step labeled illicit rate ranges from `0.28%` (step 46) to `35.97%` (step 13).
  - Under `fit_on="train_time"`, scaled training features have `max |mean| = 3.18e-8` and `std ∈ [0.99999996, 1.00000003]`, whereas validation (`max |mean| = 2.2521`, `max std = 3.3924`, median KS `0.0688` local / `0.0548` aggregated) and test (`max |mean| = 3.3873`, `max std = 10.6471`, median KS `0.0742` local / `0.0761` aggregated) reflect natural temporal drift.
- **Curated Milestone 1 EDA artifacts preserved for GitHub documentation** (~773 KB total; raw datasets, processed data, experiments, and other generated outputs remain excluded in `.gitignore`):
  - [../reports/figures/01_temporal_nodes_edges.png](../reports/figures/01_temporal_nodes_edges.png) — Nodes and directed edges across time steps `1–49`.
  - [../reports/figures/02_class_distribution_over_time.png](../reports/figures/02_class_distribution_over_time.png) — Stacked class counts and labeled illicit rate over time.
  - [../reports/figures/03_degree_distributions.png](../reports/figures/03_degree_distributions.png) — Directed in-degree and out-degree distributions (log–log).
  - [../reports/figures/04_temporal_feature_drift.png](../reports/figures/04_temporal_feature_drift.png) — Descriptive train-only standardized mean shift and KS drift across local vs. aggregated features.
  - [../reports/figures/eda_summary.json](../reports/figures/eda_summary.json) — Machine-readable summary of verified Milestone 1 dataset and split statistics.

---

## 5. Scientific Assumptions, Untested Assumptions & Leakage Caveats

This pipeline enforces **snapshot-level temporal isolation** for **retrospective snapshot classification** under an **inductive partition-first** protocol. It does **not** establish leakage-free real-time transaction scoring:

1. **Precomputed 1-hop neighborhood features (`feature_94..feature_165`):** May incorporate downstream transactions within the same snapshot.
2. **Original CSV normalization provenance (untested assumption):** Released Elliptic features arrive pre-normalized; whether original dataset normalization excluded future snapshots is undocumented and cannot be verified from the published CSVs.
3. **Chronological splitting alone does not eliminate transaction-level leakage:** Within-snapshot edges and aggregates reflect closed-window topology rather than arrival-time causality.
4. **Full-snapshot message passing:** GNN message passing over an entire snapshot incorporates intra-snapshot neighbors that may arrive after a target transaction.
5. **`local_only` caveat:** Excluding the 72 aggregated features reduces reliance on precomputed neighborhood aggregates but does not prove complete leakage freedom.

---

## 6. Verification Results & Environment Notes

### Verified Checks

| Check | Command (run from `cryptoguard/`) | Observed Result |
|---|---|---|
| Full test suite (strict project warnings) | `python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning` | **125 passed** (0 project warnings) |
| Lightweight CI simulation (blocking `pandas`, `sklearn`, `torch`, `torch_geometric`) | `pytest` on 4 lightweight CI test files with `sys.meta_path` blocker | **40 passed, 10 skipped** (0 errors/warnings) |
| Ruff lint check (`ruff 0.17.6`) | `python -m ruff check src tests scripts` | **All checks passed!** (`0` errors) |
| Ruff format check (`ruff 0.17.6`) | `python -m ruff format --check src tests scripts` | **20 files already formatted** (`0` diffs) |
| Raw CSV validation | `python scripts/check_data.py` | **PASSED** (`203,769` nodes, `234,355` edges) |
| Full PyG graph validation | `python scripts/check_graph.py` | **PASSED** (exact tensor shapes, dtypes, `0` cross-step edges) |
| Reproducible EDA & drift audit | `python scripts/run_eda.py` | **PASSED** (4 PNG figures + `eda_summary.json`) |
| Repository hygiene & secret scan | Root + `cryptoguard/` `.gitignore` audit, `desktop.ini` untracked, regex credential scan | **PASSED** (`0` secrets scanned; raw datasets excluded) |

### Out-of-Scope / Environment Notes

- **Static type checker (`mypy`):** Not declared in `cryptoguard/pyproject.toml` and intentionally not introduced.
- **Milestone 2 tree packages (`xgboost`, `lightgbm`):** Not yet installed in `.venv`; not required for Milestone 1 and to be installed when starting Milestone 2.
- **Upstream third-party warning:** `torch 2.15.0+cpu` + `torch-geometric 2.8.1` emits an upstream `FutureWarning` (`torch.jit.script` is deprecated) when importing `torch_geometric`. Documented in [architecture.md](architecture.md); not globally suppressed.

---

## 7. Milestone 2 & 3 Readiness

Milestone 1 data interfaces are verified ready for:
- **Milestone 2 tabular baselines** (`DummyClassifier`, Logistic Regression, Random Forest, XGBoost, LightGBM, MLP): unscaled (`select_feature_set`) and train-only standardized (`preprocess_features` / `prepare_feature_sets`) matrices for both `93` and `165` features, aligned with `masks.*_labeled`, `tx_id`, and `time_step`.
- **Milestone 3 inductive GNNs** (GCN, GraphSAGE, GAT): physically isolated `GraphTemporalPartitions` / `PreprocessedGraphPartitions` (`partition_graph_by_time` → `preprocess_graph_partitions`) exposing identical supervised `tx_id` evaluation sets as the tabular path.
