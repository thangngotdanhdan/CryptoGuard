# Milestone 4.3.2 — Temporal Correctness & Leakage Prevention Audit

- **Generated (UTC):** `2026-12-16T14:18:23.083412+00:00`
- **Protocol:** T4 transaction step-close snapshot-isolated evaluation (`train: 1–29`, `val: 30–34`, `held-out: 35–49` strictly excluded and unevaluated).
- **Zero Cross-Step Edges Verified:** `0` edges cross snapshot boundaries within `steps 1–34`.
- **Held-Out Isolation:** `67,504` held-out transactions (`steps 35–49`) were never passed to any encoder, feature scaler, or model forward pass.

## 1. Per-Encoder Temporal Guarantees

1. **Directed Structural Encoding (`DSE`, `6` dims):**
   - Computed independently per snapshot `G_t` (`t in 1..34`) via iterative sparse matvecs `(A^T)^k @ 1` and `A^k @ 1` (`k = 1, 2, 3`) followed by `log1p`.
   - Verified `all_snapshots_dag = True` (`total_cycle_nodes = 0`) across all `34/34` snapshots — confirming positive-length closed-walk counts `diag(A^k)` are identically zero on every eligible transaction snapshot.
   - Maximum raw walk count across `1–34`: `1,101` (strictly within exact `float64` integer precision `< 2^53`; `0` nonfinite entries).
2. **Anchor-based Positional Encoding (`AnchorPE`, `16` dims):**
   - Anchors selected deterministically within each snapshot `G_t` using canonical sorted `tx_ids` (`PCG64([42, step, 4321])`), strictly label-independent and never drawing anchors from future snapshots.
   - Multi-source BFS executed on the undirected view of `G_t` only (original directed edges preserved for `DirectionalSAGEConv`).
   - Across `steps 1–34`: `unreachable_entries = 0 / 2,180,240` (`0.00%`, because every snapshot `1–34` is a single weakly connected component); mean unique anchor coverage per snapshot = `46.67%`; max finite BFS distance = `752`.
3. **Laplacian Positional Encoding (`LapPE`, `8` dims):**
   - Computed independently per snapshot `G_t` on sparse `L = I - D^(-1/2) A_sym D^(-1/2)` with zero validation-fitted cross-snapshot alignment.
   - All `34/34` snapshots converged (`max_residual = 5.35e-13`, `max_orthogonality_fro_err = 4.61e-15`).
4. **Train-Only Preprocessing:**
   - Concatenated feature matrices `[X_T4 || X_enc]` are standardized exclusively via `preprocess_node_features(..., fit_mask=train_time, scale=True, missing_strategy="train_median")` fitted solely on `steps 1–29`.
5. **Automated Prefix-Invariance & Negative Controls:**
   - Automated pytest suite (`tests/test_structural_positional_encodings.py`) verifies bit-for-bit prefix invariance for all three encoders on both snapshot-isolated (`compute_snapshot_graph_encodings`) and cumulative-cutoff (`compute_cutoff_historical_encodings`, reusable future A2 interface) APIs, plus non-vacuous negative controls confirming future graph edges measurably alter earlier nodes when cutoff enforcement is disabled.
6. **Epistemic Qualification:**
   - Cutoff-restricted encodings prevent future *topological* leakage; however, the underlying `18` `T4` node features remain **provenance-restricted archival features** (retaining upstream whole-release z-scoring F3 and external dictionary recovery F6) and are **not** certified fully leakage-free.
