# Data Leakage Prevention and Temporal Framing

This document details CryptoGuard++'s temporal isolation guarantees, leakage safeguards, and unresolved dataset-level caveats. See [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) for the frozen Milestone 1 evaluation rules.

## Retrospective Snapshot Classification vs. Real-Time Scoring

Each Elliptic `time_step` represents a closed snapshot (~2 weeks) of Bitcoin transactions with `0` edges crossing between snapshots.

- **Retrospective snapshot classification (this project's protocol):** Transactions are classified after a snapshot closes, when all intra-snapshot edges and precomputed features for that snapshot exist.
- **Real-time transaction scoring (not supported by Elliptic):** Scoring a transaction at arrival time before subsequent transactions in the same snapshot occur. Chronological splitting by `time_step` does **not** establish transaction-arrival causality.

All results reported under this protocol must be framed as retrospective snapshot classification.

## Chronological Partitioning

Transactions are partitioned chronologically by `time_step` without shuffling:

| Partition | Time Steps | Total Nodes | Directed Edges | Supervised (Labeled) | Unknown (`-1`) |
|---|---:|---:|---:|---:|---:|
| Train | 1–29 | 120,804 | 140,223 | 26,381 | 94,423 |
| Validation | 30–34 | 15,461 | 16,620 | 3,513 | 11,948 |
| Test | 35–49 | 67,504 | 77,512 | 16,670 | 50,834 |

- **Temporal masks (`*_time`) vs. supervised masks (`*_labeled` / `supervised_mask`):** Temporal masks include unlabeled (`-1`) nodes as permitted within-partition graph context. Supervised masks strictly exclude `-1` nodes from training loss, threshold selection, and evaluation metrics.
- **Cross-partition edges:** `0` across train, validation, and test in the released Elliptic graph, enforced programmatically during loading, graph construction, and partitioning.

## Partition-First Graph Isolation vs. Full-Graph Masking

### Inductive vs. Transductive Evaluation

- **Inductive partition-first evaluation (canonical):** `partition_graph_by_time()` constructs three physically independent PyTorch Geometric `Data` subgraphs (`train`, `val`, `test`) with locally remapped edge indices (`0 .. n_part - 1`). Held-out validation and test nodes are physically absent during training.
- **Full-graph masking (`attach_masks_to_graph`):** Retains all `203,769` nodes in one `Data` object with boolean masks attached. Even though released Elliptic has `0` cross-time-step edges (so local neighborhood message passing does not cross split boundaries), global graph operations (e.g., global feature centering, unmasked batch normalization, or full-graph reductions) still read held-out node features.

This leakage channel is verified permanently by `test_counterfactual_held_out_perturbation_before_partitioning_with_positive_control` in [../tests/test_day4_graph_partitioning.py](../tests/test_day4_graph_partitioning.py):

1. Perturbing held-out (`val`/`test`) features before partitioning leaves training features, masks, scaler statistics, adjacency, and fixed-weight two-layer directed message-passing outputs bit-for-bit identical under the partition-first pipeline.
2. A positive control applying full-graph global mean subtraction before the same two-layer message passing leaks held-out perturbations into training outputs (`max |diff| > 1.0`).

### External Feature Override Caveat

When `attach_masks_to_graph()` receives an external `x_scaled` matrix, it requires explicit `x_scaled_tx_ids` verified for uniqueness, completeness, and exact order against `graph.tx_id`. Identity validation prevents silent row swaps (e.g., assigning a test transaction's features to a training node), but it does **not** prove that arbitrary external features were computed without future information. Use `partition_graph_by_time()` followed by `preprocess_graph_partitions()` for all training and evaluation pipelines.

## Train-Only Feature Normalization

`TrainOnlyStandardScaler` fits feature means and variances exclusively on training-period rows and reuses those frozen statistics to transform validation and test partitions without refitting:

- **Default fit scope (`fit_on="train_time"`):** Fits on all `120,804` training-period nodes (steps `1–29`, including unlabeled training context nodes) to match the feature distribution seen by GNN encoders during training.
- **Labeled-only fit scope (`fit_on="train_labeled"`):** Fits strictly on the `26,381` labeled training nodes for labeled-only tabular ablations.
- **Post-scaling drift check:** On the full Elliptic dataset (`fit_on="train_time"`), scaled training features have `max |mean| = 3.18e-8` and `std` in `[0.99999996, 1.00000003]`, while validation (`max |mean| = 2.25`, `max std = 3.39`) and test (`max |mean| = 3.39`, `max std = 10.65`) preserve natural temporal drift without look-ahead centering.

## Known Unresolved Leakage Risks and Limitations

Chronological splitting and train-only scaling prevent cross-snapshot leakage introduced by our pipeline, but they **do not eliminate** the following dataset-inherent risks:

1. **72 precomputed neighborhood features (`feature_94`..`feature_165`):** Computed over 1-hop neighbors within each snapshot; may include downstream transactions occurring after a node's arrival time within that snapshot. Ablating `local_only` (93 features) against `local_plus_aggregated` (165 features) is required to measure sensitivity.
2. **Intra-snapshot graph topology:** Within-snapshot edges capture full-window connectivity rather than causal arrival-time subgraphs.
3. **Original CSV normalization provenance:** Published Elliptic features are already normalized; whether that preprocessing excluded future snapshots is unknown.
4. **Two-stage hybrid training embeddings (future Milestone 4):** Feeding in-sample GNN training embeddings directly into XGBoost can cause embedding overfitting. Future hybrid experiments must explicitly document whether training embeddings are in-sample or generated out-of-fold / via rolling-origin / dedicated encoder-fit splits.
