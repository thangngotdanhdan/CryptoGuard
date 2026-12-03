# Elliptic Bitcoin Dataset Specification

This document defines the schema, graph structure, feature sets, validation rules, and known limitations of the Elliptic Bitcoin dataset used in CryptoGuard++.

## Source and Local Storage

- **Dataset:** [Elliptic Bitcoin Dataset (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019).
- **Canonical local path:** `cryptoguard/data/raw/elliptic/` (ignored by `.gitignore`; raw CSVs are never committed).
- **Required files:**
  - `elliptic_txs_features.csv` — headerless, `203,769` rows × `167` columns (`txId`, `time_step`, `feature_1`..`feature_165`).
  - `elliptic_txs_classes.csv` — header `txId,class`, `203,769` rows.
  - `elliptic_txs_edgelist.csv` — header `txId1,txId2`, `234,355` directed edges.

## Transaction Graph Structure

The dataset forms a directed transaction graph $G = (V, E)$ partitioned into `49` discrete temporal snapshots (`time_step` $\in \{1, \dots, 49\}$), each spanning roughly two weeks of Bitcoin activity.

| Property | Verified Count |
|---|---:|
| Transaction nodes $\|V\|$ | 203,769 |
| Directed edges $\|E\|$ | 234,355 |
| Numerical features per node | 165 |
| Discrete time steps | 49 (1–49) |
| Weakly connected components | 49 (largest: 7,880 nodes) |
| Cross-time-step edges | 0 |
| Self-loops | 0 |
| Duplicate directed edges | 0 |
| Mutual reverse edge pairs | 0 |
| Isolated nodes (full graph) | 0 |

Directed edge orientation (`txId1 -> txId2`) represents payment flow and is preserved without symmetrization.

## Labels and Class Imbalance

Raw string labels in `elliptic_txs_classes.csv` are mapped to canonical `int64` encodings (`cryptoguard.data.validation.LABEL_MAPPING`):

| Raw Class | Encoded Label | Constant | Count | Share of All Nodes | Share of Labeled Nodes |
|---|---:|---|---:|---:|---:|
| `"1"` | `1` | `ILLICIT_LABEL` | 4,545 | 2.23% | 9.76% |
| `"2"` | `0` | `LICIT_LABEL` | 42,019 | 20.62% | 90.24% |
| `"unknown"` | `-1` | `UNKNOWN_LABEL` | 157,205 | 77.15% | — |

The full-dataset licit-to-illicit ratio among labeled nodes is `9.2451:1`. Unknown nodes (`-1`) are unlabeled and are never treated as licit negative examples; they are excluded from supervised loss and evaluation metrics while remaining available as graph context inside their permitted temporal partition.

## Feature Representation and Feature Sets

Column `0` (`txId`) and column `1` (`time_step`) are kept separate from model inputs and are never included in the numerical feature matrix `x`. The remaining `165` anonymized numerical features (`feature_1`..`feature_165`, stored as `float32`) divide into two groups:

| Feature Set Name | Constant | Column Slice | Count | Contents |
|---|---|---|---:|---|
| `local_only` | `NUM_LOCAL_FEATURES` | `0:93` | 93 | Local transaction features (`feature_1`..`feature_93`). |
| `local_plus_aggregated` | `NUM_TOTAL_FEATURES` | `0:165` | 165 | 93 local features plus 72 precomputed 1-hop neighborhood aggregates (`feature_94`..`feature_165`). |

The EDA ([../notebooks/01_elliptic_eda.ipynb](../notebooks/01_elliptic_eda.ipynb)) confirmed `0` missing values, `0` infinite values, `0` constant features, and `104` highly correlated feature pairs in the training window (`1–29`).

## Data Validation Contract

Enforced by `cryptoguard.data.validation`, `cryptoguard.data.elliptic_loader`, and `cryptoguard.graph.build_graph`:

1. **Exact integer parsing without `float64` loss:** `txId` and `time_step` columns are read as raw strings (`dtype=str`) and validated via `validate_strict_int64()` before merging or casting. This preserves exact `int64` precision for IDs exceeding $2^{53}$ and rejects subtle fractional tokens (such as `"29.0000000000000001"`) that IEEE-754 `float64` would round to integers.
2. **Forbidden types and values:** Rejects missing (`None`, `NaN`, `pd.NA`, empty strings), `np.ma.MaskedArray` masked entries, booleans (including mixed lists such as `[True, 2]`), complex numbers, `datetime64`/`timedelta64`, fractional numbers, and out-of-range values.
3. **Unique transaction IDs:** Enforced via one-to-one merge in `load_elliptic()` after canonical `int64` normalization (detecting canonical duplicates such as `"70"` and `"070"`) and via uniqueness validation in `build_graph()`.
4. **Temporal bounds and edge integrity:** Time steps must be integers in `[1, 49]`. Edge endpoints must reference valid node indices in `[0, num_nodes - 1]`, and cross-time-step edges are rejected in both `load_elliptic()` and `build_graph()`.
5. **Label domain and sentinel checks:** Graph labels must belong to `{-1, 0, 1}` in `build_graph()`. Custom `unknown_label` sentinels in preprocessing cannot collide with `0` (`LICIT_LABEL`) or `1` (`ILLICIT_LABEL`).
6. **Transaction ID alignment and feature provenance:**
   - All node tensors (`x`, `y`, `time_step`, `tx_id`) and graph partitions maintain explicit alignment to original `txId`s (`orig_node_idx` records full-graph indices on partitions).
   - External feature overrides in `attach_masks_to_graph()` require explicit `x_scaled_tx_ids` verified for uniqueness, completeness, and exact row order against `graph.tx_id`.
   - Declared `feature_set` metadata (`"local_only"` vs. `"local_plus_aggregated"`) is checked against the actual feature matrix column count (`93` vs. `165`) with no silent relabeling or truncation.

## Dataset Limitations

- **Anonymized features and unknown prior normalization:** Released features appear pre-normalized (means near 0, standard deviations near 1), but whether original dataset normalization used only early time steps is undocumented.
- **Precomputed 1-hop aggregates:** The 72 aggregated features (`feature_94`..`feature_165`) may incorporate downstream transactions within the same snapshot. See [data_leakage.md](data_leakage.md).
- **Label sparsity and selection bias:** `77.15%` of nodes are unlabeled; labeled-edge homophily statistics reflect only the `14.37%` of training edges with two labeled endpoints (`h = 0.9501`, adjusted homophily `h_adj = 0.5315`, with high variance across snapshots).
- **Historical scope:** Transactions are historical Bitcoin snapshots and do not represent live AML production feeds.
