# Evaluation and Leakage Prevention Protocol — v1.0 (Frozen — Milestone 1)

This protocol is **frozen at the close of Milestone 1** before baseline model training (Milestone 2). Every experiment comparing tabular, graph, and hybrid models must follow this protocol identically, and any deviation must be documented explicitly in the experiment record.

## 1. Problem Framing: Retrospective Snapshot Classification

- **Task framing:** **Retrospective temporal snapshot classification** — classifying labeled Bitcoin transactions after each discrete Elliptic time-step snapshot closes.
- **Not prospective real-time scoring:** This protocol does **not** represent prospective transaction-arrival scoring. Within a single time-step snapshot, intra-snapshot transaction edges and precomputed neighborhood aggregates may incorporate downstream transactions that arrived later in the same snapshot.
- **Target:** Binary classification on **labeled** transactions (`illicit = 1`, `licit = 0`).
- **Unknown nodes (`-1`):** Unlabeled. Unknown nodes are strictly excluded from supervised training loss, threshold selection, and evaluation metrics, and are **never** treated as licit (`0`). They remain preserved as unlabeled graph context inside their permitted temporal partition.

## 2. Frozen Chronological Split and Evaluation Population

- **Training period:** time steps `1–29` (`120,804` nodes, `140,223` directed edges, `26,381` labeled: `2,871` illicit, `23,510` licit, `94,423` unknown).
- **Validation period:** time steps `30–34` (`15,461` nodes, `16,620` directed edges, `3,513` labeled: `591` illicit, `2,922` licit, `11,948` unknown).
- **Test period:** time steps `35–49` (`67,504` nodes, `77,512` directed edges, `16,670` labeled: `1,083` illicit, `15,587` licit, `50,834` unknown).
- **Identical evaluation population:** All tabular, GNN, and hybrid models **must** be evaluated on the exact same supervised transaction IDs (`tx_id`) in validation (`3,513`) and test (`16,670`).

## 3. Partition-First Graph Construction and Isolation

- **Canonical pipeline:** `load_elliptic()` → `build_graph()` → `partition_graph_by_time()` → `preprocess_graph_partitions()`.
- **No validation/test graph access during model fitting:** `partition_graph_by_time()` constructs three physically independent PyTorch Geometric `Data` partitions (`train`, `val`, `test`) with locally remapped directed `edge_index`, preserved `tx_id`/`orig_node_idx`, and `0` cross-partition edges.
- **Model fitting boundary:** Encoders, scalers, normalization layers, and classifiers must receive **only** `partitions.train` during training. Validation (`partitions.val`) is used solely for model selection and decision-threshold tuning; test (`partitions.test`) is held out for final reporting only.
- **Full-graph mask helper (`attach_masks_to_graph`):** Reserved for diagnostics/inspection. Any external feature override requires explicit `x_scaled_tx_ids` matching `graph.tx_id`; identity validation verifies row alignment only and does **not** prove external features were computed without future information.

## 4. Canonical Feature Configurations and Preprocessing

- **`local_only` (`93` features, columns `0:93`):** Anonymized local transaction features (`feature_1..feature_93`), excluding the 72 precomputed neighborhood aggregates.
- **`local_plus_aggregated` (`165` features, columns `0:165`):** All `93` local features plus `72` precomputed 1-hop neighborhood aggregate features (`feature_94..feature_165`).
- **Provenance enforcement:** Declared `feature_set` metadata must match the exact feature column count (`93` or `165`); `txId` and `time_step` are never included as model features.
- **Default scaler fit scope:** `TrainOnlyStandardScaler` fits strictly on training-period features with default `fit_on="train_time"` (all `120,804` training-period nodes in steps `1–29`, matching GNN message-passing context). `fit_on="train_labeled"` (`26,381` labeled training nodes) is supported for labeled-only tabular ablations and must be logged explicitly when used.
- **Reuse without refitting:** The training-fitted scaler is reused unchanged for validation and test transformations.
- **Unscaled features for tree-based baselines:** Unscaled owned copies of `local_only` and `local_plus_aggregated` are provided via `select_feature_set()` for Random Forest and XGBoost baselines.
- **Descriptive-only held-out EDA policy:** Any full-dataset or held-out validation/test statistics computed during EDA (such as temporal drift diagnostics) are strictly descriptive and must **never** be used for model selection, feature engineering decisions, threshold selection, or hyperparameter tuning.

## 5. Documented Intra-Snapshot Availability Limitations

- **Precomputed 72 neighborhood features:** May aggregate statistics from downstream transactions occurring later within the same time-step snapshot.
- **Intra-snapshot graph topology:** Directed edges within a snapshot reflect all transactions observed up to snapshot close, not strictly causal arrival order.
- **Released CSV normalization provenance:** Published Elliptic features arrive pre-normalized; whether original dataset normalization used training-only periods is unknown.
- Chronological splitting prevents cross-snapshot (future-period) leakage, but does **not** claim proven transaction-arrival leakage freedom. Both `local_only` and `local_plus_aggregated` must be evaluated and compared transparently.

## 6. Hybrid Model Safeguards (Two-Stage GNN → XGBoost)

- For any two-stage hybrid model (e.g., GraphSAGE–GAT encoder → XGBoost):
  - Explicitly document how training node embeddings are generated and whether they are **in-sample** (encoded on the same training nodes used to fit the GNN) or **out-of-sample** (out-of-fold / rolling-origin / dedicated encoder-fit time split).
  - Never generate training embeddings using validation or test graph structure, features, or labels.
  - Compare hybrid models against raw-feature RF and XGBoost baselines on the exact same supervised `tx_id` sets, time windows, and metrics.

## 7. Shared Evaluation, Thresholding, and Reporting Standards

- **Positive class:** Always illicit (`1`); licit (`0`) is negative; unknown (`-1`) is strictly excluded from supervised evaluation via supervised masks or `filter_supervised_inputs()`.
- **Primary model-selection metric:** Step-function **Average Precision (AP)** (distinct from trapezoidal PR-AUC).
- **Validation-only threshold selection:** Classification thresholds are chosen strictly on validation labels and predictions (`cryptoguard.evaluation.select_threshold`, defaulting to maximum illicit F1 over exact prediction-score boundaries with ties broken toward the higher threshold). The chosen threshold is frozen for pooled and per-timestep test evaluation and is **never** re-optimized on test labels or individual test snapshots.
- **Investigation-budget ranking metrics:** `Precision@K`, `Recall@K`, and `Lift@K` (`K ∈ {100, 500}` and top `1%`/`5%`, ceiling-rounded, deterministic `tx_id` tie-breaking) measure **labeled-population ranking quality only**, not operational triage across unlabeled transactions.
- **Temporal reporting:** Report both pooled test metrics and unweighted macro-averages across valid test snapshots (alongside exact contributing snapshot counts); never present pooled and macro-average metrics as interchangeable.
- Fix and log random seeds, package versions, feature configuration, scaler `fit_scope`, class weights/sampling, frozen validation threshold, and Git commit hash. Report multi-seed mean and variability rather than a single cherry-picked run.

| Experiment | Feature set | Protocol | Val AP | Test AP | Test illicit F1 | Recall@K | Latency |
|---|---|---|---|---|---|---|---|
| Dummy Classifier (`prior`) | Shared reference | Retrospective snapshot (validation-only M2.2) | See `experiments.md` | TBD (held out) | TBD | TBD | TBD |
| Logistic Regression | Scaled `local_only` / `local_plus_aggregated` | Retrospective snapshot (train-only scaler) | See `experiments.md` | TBD (held out) | TBD | TBD | TBD |
| Random Forest | Unscaled `local_only` / `local_plus_aggregated` | Retrospective snapshot | Pending (teammate-owned) | TBD (held out) | TBD | TBD | TBD |
| XGBoost | Unscaled `local_only` / `local_plus_aggregated` | Retrospective snapshot | See `experiments.md` | TBD (held out) | TBD | TBD | TBD |
| MLP (non-graph control) | Scaled `local_only` / `local_plus_aggregated` | Retrospective snapshot (no random early-stopping) | Pending (teammate-owned) | TBD (held out) | TBD | TBD | TBD |
| GCN | Scaled `local_only` / `local_plus_aggregated` | Inductive partition-first | TBD | TBD | TBD | TBD | TBD |
| GraphSAGE | Scaled `local_only` / `local_plus_aggregated` | Inductive partition-first | TBD | TBD | TBD | TBD | TBD |
| GAT | Scaled `local_only` / `local_plus_aggregated` | Inductive partition-first | TBD | TBD | TBD | TBD | TBD |
| GraphSAGE–GAT → XGBoost | Raw + learned embeddings (document embedding split) | Inductive partition-first | TBD | TBD | TBD | TBD | TBD |

## 8. Meaning of Predictions

Predicted illicit probabilities are **risk-screening signals** to prioritize human review on historical data, not proof of illegal activity. Always report false-positive costs and calibration limits alongside ranking metrics.
