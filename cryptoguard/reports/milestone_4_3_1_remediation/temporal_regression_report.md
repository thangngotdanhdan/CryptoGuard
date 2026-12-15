# Temporal & Mathematical Regression Verification Report (F06 & F09)

## 1. Gap Identified in Review (F09 & F06)

Previously, `tests/test_elliptic_pp_gnn.py` verified 4-part prefix invariance only on the six original Milestone 4.3 architectures through `_build_m43_model` and `_eval_exact_a2_cutoffs`, without directly instantiating `MultiAggrGraphSAGE` or exercising `scripts/run_multi_aggr_ablation.py::_eval_a2_exact`. In addition, sampled-degree vs. full-neighborhood degree semantics for `SUM / ln(deg + 2)` had no dedicated regression test.

## 2. Direct Extension-Specific Temporal Tests Added (`tests/test_multi_aggr_graphsage.py`)

- **`test_direct_multi_aggr_2layer_prefix_invariance_and_future_isolation`:**
  - Directly instantiates `MultiAggrGraphSAGE` across `6` configurations: `MEAN`, `Raw SUM`, `LogSUM`, `MAX`, `LogSUM+MEAN+MAX (incoming)`, and `LogSUM+MEAN+MAX (separate directional)`.
  - Compares a base synthetic Elliptic++ graph (`steps 1..6`, train `1..4`, val `5..6`) against an extended graph (`steps 1..8`) where future transactions (`steps 7..8`) add edges targeting **both 1-hop context nodes (`a_06`) and validation targets (`a_08`, `a_09`, `a_10`)**, AND future nodes' feature vectors are mutated to `1e5`.
  - Calls `_eval_a2_exact(..., return_diagnostics=True)` directly and verifies:
    - Exact validation index alignment (`np.testing.assert_array_equal`).
    - Exact validation incoming degree equality (`degs_b == degs_f`) — confirming `log_deg` degree scaling is strictly unaffected by ineligible future edges.
    - Maximum absolute probability difference `<= 1e-6` across all 6 variants.
    - Identical per-layer branch contribution norms (`<= 1e-5`).
- **`test_sampled_degree_semantics_and_full_neighborhood_parity`:**
  - Explicitly verifies that `_aggregate_branch(..., aggr="sum", sum_scaling="log_deg")` divides by `ln(2 + 2)` on a sampled 2-neighbor edge index vs. `ln(5 + 2)` on a full 5-neighbor edge index (proving `log_deg` uses supplied edge-index degree and is a degree-dependent attenuation heuristic, not an unbiased sampling estimator).
  - Verifies untruncated 2-hop sampling (`sample_k_hop_temporal_subgraph(..., fanouts=(1000, 1000))`) reproduces `_eval_a2_exact` within `<= 1e-6`.

## 3. Direct Mathematical Regression Tests Added

| Test Function | Verified Property | Status |
|---|---|---|
| `test_exact_sum_mean_max_and_log_deg_values_with_isolated_and_negative_nodes` | Hand-computable SUM, LogSUM, MEAN, negative MAX, isolated `0.0` | PASS |
| `test_completely_empty_edge_index_returns_exact_zero_neighborhood` | `(2, 0)` edge index returns exact `0.0` neighborhood & root+bias output for incoming and directional modes | PASS |
| `test_directional_manual_example_and_nonempty_direction_normalization` | Exact manual verification of `(0,0)->0`, `(in-only)->1`, `(out-only)->1`, `(both)->1/2` with `log_deg` | PASS |
| `test_finite_nonzero_gradients_across_all_14_directional_matrices` | All 14 root + directional branch weight matrices across 2 layers receive finite nonzero gradients | PASS |
| `test_analytical_parameter_count_formula` | `P = (1 + b)(d*h + h^2) + 3h + 1` verified across 11 T4/A2 configs | PASS |
| `test_branch_norm_vector_cancellation_does_not_imply_causal_importance` | Opposing large vectors cancel to `0.0` while reporting `>45%` norm shares each | PASS |
| `test_zero_masking_sum_and_max_reproduces_mean_identically` | Exact `0.0` max diff when zeroing SUM/MAX projections | PASS |
| `test_permutation_invariance_gradients_prelu_and_contribution_norms` | Node/edge permutation equivariance, PReLU WD grouping, share sum `= 1.0` | PASS |
