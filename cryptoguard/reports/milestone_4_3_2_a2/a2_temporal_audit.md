# Milestone 4.3.2 — Address A2 Temporal Leakage & Structural Correctness Audit

- **Generated (UTC):** `2026-12-16T17:47:00+00:00`
- **Regression Suite:** `tests/test_a2_dse_extension.py` (`7/7` comprehensive test functions covering all 12 required verification areas + non-vacuous negative controls + prepared mmap cache integrity)
- **Production Runner Audited:** `scripts/run_a2_dse_confirmation.py` (exercising both sampled training batches via `build_a2_sampled_training_batch` and exact per-cutoff validation via `eval_exact_a2_cutoffs`)
- **Overall Temporal Audit Verdict:** **PASS** (zero leakage paths detected; non-vacuous negative controls confirmed in both training and validation)

---

## 1. Verification Matrix (All 12 Mandatory Controls)

| # | Mandatory Verification Area | Test Function in `test_a2_dse_extension.py` | Verification Mechanism & Outcome |
|---:|---|---|---|
| 1 | Directed cyclic walk-count correctness | `test_directed_cyclic_walk_counts_multiplicity_revisits_and_zero_adj_powers` | Analytical hand-computed counts on 5-node cyclic graph (`2-cycle` + `3-cycle` + isolated node) matched `compute_directed_structural_encoding(..., check_closed_walks=False)` to `1e-6` (`PASS`). |
| 2 | Walk multiplicity & node revisits vs. simple paths / unique reachability | `test_directed_cyclic_walk_counts_multiplicity_revisits_and_zero_adj_powers` | Explicitly verifies `out_walk_3` and `in_walk_3` strictly exceed unique reachable-node counts (`<= 4`) due to cyclic revisits and parallel walks (`PASS`). |
| 3 | Node & feature alignment under local reindexing / row permutation | `test_local_reindexing_permutation_alignment_and_train_only_preprocessing_invariance` | Permutes raw address order and transaction rows with separate RNG seed; confirms entity-keyed scaled 19d base features, cutoff-specific DSE rows, and exact validation probabilities match identically (`max diff < 1e-6`, `PASS`). |
| 4 | Exact cutoff-specific target features | `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` | Directly inspects the feature matrix constructed for target `addr_v_val` at `cutoff = 3` in both `build_a2_sampled_training_batch` and `eval_exact_a2_cutoffs`; matches `DSE(c=3)[v]` exactly and differs from `DSE(c=4)[v]` (`PASS`). |
| 5 | Exact cutoff-specific 1st-hop context features | `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` | Directly inspects `addr_u1` (1st-hop incoming neighbor of `addr_v_val` at `c=3`) inside both training batch and validation subgraph; confirms `x[u1, 19:] == DSE_scaled(c=3)[u1]` and `!= DSE_scaled(c=4)[u1]` (`PASS`). |
| 6 | Exact cutoff-specific 2nd-hop context features | `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` | Directly inspects `addr_u2` (2nd-hop neighbor `u2 -> u1 -> v_val` at `c=3`) inside both training batch and validation subgraph; confirms `x[u2, 19:] == DSE_scaled(c=3)[u2]` and `!= DSE_scaled(c=4)[u2]` (`PASS`). |
| 7 | Prefix invariance under appended future edges and nodes | `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` + `test_local_reindexing_permutation_alignment_and_train_only_preprocessing_invariance` | Appends future steps (`5–6`) and future edges at step `4`; confirms byte-for-byte identical `DSE(c)` hashes, scaled features, training batch tensors, and validation predictions for all earlier cutoffs `c <= 3` (`PASS`). |
| 8 | Train-only preprocessing invariance & fit-population audit | `test_local_reindexing_permutation_alignment_and_train_only_preprocessing_invariance` | Mutates validation/future graph edges & features; verifies base 19d scaler (`scaler_sha256`), DSE scaler (`scaler_sha256`), and exact `fit_sample_count == expected_train_addresses` (1 row per training address at first appearance) are bit-for-bit invariant (`PASS`). |
| 9 | Cache cutoff identity, invalidation & future-node rejection | `test_cache_cutoff_identity_invalidation_and_future_node_rejection` | Tests: (a) rejecting `cutoff` mismatch in cache metadata, (b) rejecting `dse_config_sha256` mismatch, (c) rejecting corrupted raw `.npy` / mmap `.bin` bytes, (d) rejecting lookup of an ineligible future node (`first_step > c`), and (e) round-trip parity of `save_prepared_a2_cache` / `load_prepared_a2_cache` (`PASS`). |
| 10 | Deterministic 6d noise control & strict RNG isolation | `test_a2_noise_control_determinism_rng_isolation_and_cutoff_constancy` | Confirms: identical noise across repeated calls and entity row permutations; distinct noise across seeds `{42, 123, 2024}`; zero change to Python `random`, NumPy global RNG, or PyTorch CPU RNG states; zero held-out (`steps > val_end`) noise generation; exact invariance across cutoffs `c = 1..val_end` (`PASS`). |
| 11 | Identical target populations & exact parameter counts across `C0–C2` | `test_nine_config_preflight_identical_targets_exact_params_and_protected_guards` | Executes the actual 9-config preflight routine on synthetic data and confirms identical `val_cohort_sha256` across all 9 configs, exact parameter counts `16,129` (`C0`), `17,281` (`C1`), `17,281` (`C2`), zero model weight mutation during smoke check, and protected-path rejection guards (`PASS`). |
| 12 | Zero explicit adjacency powers (`A @ A`) on A2 encoding path | `test_a2_production_encoding_path_never_builds_adjacency_powers` | Monkeypatches `scipy.sparse.csr_matrix.__matmul__`, `csc_matrix.__matmul__`, and `spmatrix.__matmul__` to raise `AssertionError` on any sparse-by-sparse multiplication, then executes `compute_cutoff_historical_encodings` and `build_a2_cutoff_dse_store` end-to-end (`PASS`). |

---

## 2. Non-Vacuous Multi-Hop Negative Controls (Training & Validation)

To rule out vacuous passes (e.g., models ignoring context features or 2-hop neighbors being disconnected from targets), `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` explicitly constructs a controlled leak where future step-4 edges alter `addr_u1` (1-hop context) and `addr_u2` (2-hop context) without altering `addr_v_val`'s own step-3 features, then injects the leaked step-4 DSE row **only** at `u1` or **only** at `u2`:

1. **1-Hop Context Leak Negative Control (Training Batch & Exact Validation):**
   - Replacing `DSE(c=3)[u1]` with `DSE(c=4)[u1]` strictly alters target `addr_v_val`'s predicted logit/probability in **both** `build_a2_sampled_training_batch` and `eval_exact_a2_cutoffs` (`|Δprob| > 1e-4`, `PASS`).
2. **2-Hop Context Leak Negative Control (Training Batch & Exact Validation):**
   - Replacing **only** `DSE(c=3)[u2]` with `DSE(c=4)[u2]` (keeping `v_val` and `u1` strictly uncorrupted at `c=3`) strictly alters target `addr_v_val`'s predicted logit/probability in **both** `build_a2_sampled_training_batch` and `eval_exact_a2_cutoffs` (`|Δprob| > 1e-5`, `PASS`).
3. **Full-Graph vs. Exact 2-Hop Dependency-Induced Validation Parity (Synthetic + Real Data):**
   - Synthetic test verifies exact 2-hop validation matches full-graph cutoff validation to `< 1e-6`.
   - Real-data parity check against the saved Milestone 4.3 `graphsage_dir` checkpoint across all `20,290` validation targets (`steps 30–34`) verified **`max_abs_prob_diff = 1.490 × 10^-7`** (`mean_abs_diff = 4.711 × 10^-9`), confirming zero fanout truncation and exact mathematical equivalence for 2-layer message passing.

---

## 3. Real-Data Preflight Temporal Guard Verification

Across all `9 / 9` real-data preflight checks (`reports/milestone_4_3_2_a2/a2_preflight_results.csv`):
- `max_time_step_materialized = 34`: While the shared `EllipticPlusPlusLoader` physically reads the full Elliptic++ CSV tables (`steps 1–49`) during dataset schema validation and ingestion (skipping unused 182 tx / 55 wallet feature columns), all `steps 35–49` records are **immediately filtered out prior to any experimental participation** — zero held-out nodes or edges participate in graph projection, DSE computation, noise generation, scaler fitting, training, threshold selection, or validation evaluation.
- `fit_sample_count = 474,120` (exact match to total eligible training addresses in `steps 1–29`; zero repeated observations and zero validation rows in scaler fitting).
- `n_train_labeled = 152,613`, `n_val_labeled = 20,290`, and `val_cohort_sha256 = de794920a45bfb512dd3aecae2ce9349df1f96d2fa865cf167e7cc72ba8ae033` are **bit-for-bit identical** across all 9 configurations (`A2_C0`, `A2_C1`, `A2_C2` × seeds `42, 123, 2024`).
- `test_set_evaluated = False` across all 9 configurations, and `experiments/elliptic_pp/gnn/structural_positional_confirmation/address_a2/` remains completely empty (`0` files).
