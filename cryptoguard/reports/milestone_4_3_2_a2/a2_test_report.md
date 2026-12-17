# Milestone 4.3.2 — Address A2 Extension Test & Code Quality Verification Report

- **Generated (UTC):** `2026-12-16T17:48:00+00:00`
- **Python Environment:** `.venv` (`Python 3.13.6`, `pytest 9.2.0`, `torch 2.15.0+cu132`, `torch_geometric 2.8.1`)
- **Overall Verification Verdict:** **PASS (`407 / 407` full pytest suite passed; `0` failed; `0` skipped; Ruff lint & format clean)**

---

## 1. Execution Summary

| Verification Suite | Scope | Command | Result | Duration |
|---|---|---|---:|---:|
| **A2 Mandatory Temporal & Cyclic Suite** | `tests/test_a2_dse_extension.py` | `python -m pytest cryptoguard/tests/test_a2_dse_extension.py ... -v` | **`7 / 7` PASSED** | — |
| **Core SPE Suite** | `tests/test_structural_positional_encodings.py` | Included in focused 30-test run | **`20 / 20` PASSED** | — |
| **T4 DSE Confirmation Suite** | `tests/test_dse_confirmation.py` | Included in focused 30-test run | **`3 / 3` PASSED** | `33.99 s` (all 30) |
| **Full Repository Pytest Suite** | `cryptoguard/tests/` (all test modules) | `python -m pytest cryptoguard/tests/ -q` | **`407 / 407` PASSED** | `126.73 s` |
| **Ruff Lint Check** | `directed_se.py`, `pipeline.py`, `run_a2_dse_confirmation.py`, `test_a2_dse_extension.py` | `python -m ruff check ...` | **All checks passed!** | `< 1 s` |
| **Ruff Format Check** | Same 4 new/modified Python files | `python -m ruff format --check ...` | **4 files already formatted** | `< 1 s` |

---

## 2. Detailed Breakdown of New A2 Regression Suite (`tests/test_a2_dse_extension.py`)

All `7` comprehensive test functions passed on the final code (`source_code_fingerprint = b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`):

1. `test_directed_cyclic_walk_counts_multiplicity_revisits_and_zero_adj_powers` — **PASSED**
   - Verifies hand-computed exact directed walk counts ($k = 1, 2, 3$, in/out, `log1p`) on a 5-node cyclic directed graph (`2-cycle` + `3-cycle` + parallel paths + isolated node).
   - Verifies walk counts reflect multiplicity and cyclic node revisits rather than unique reachability or simple paths.
   - Verifies `check_closed_walks=False` reports `is_dag=False`, Kahn residual node count `cycle_node_count=3` (which equals `3` on this 5-node fixture because the 3-node cycle has no downstream tail), `closed_walk_diagnostic_enabled=False`, and `float64` exact-integer ceiling metadata.
2. `test_a2_production_encoding_path_never_builds_adjacency_powers` — **PASSED**
   - Monkeypatches `scipy.sparse.csr_matrix.__matmul__`, `csc_matrix.__matmul__`, and `spmatrix.__matmul__` to raise `AssertionError` if any sparse-by-sparse product (`A @ A`) is invoked.
   - Executes `compute_cutoff_historical_encodings` and `build_a2_cutoff_dse_store` end-to-end with zero matrix-matrix calls.
3. `test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls` — **PASSED**
   - Exercises the actual production training batch builder (`build_a2_sampled_training_batch`) and exact per-cutoff validator (`eval_exact_a2_cutoffs`).
   - Verifies target (`v`), 1st-hop context (`u1`), and 2nd-hop context (`u2`) nodes all receive exact `cutoff = c` DSE features (`!= DSE(c+1)`).
   - Confirms non-vacuous negative controls: injecting leaked future `c+1` DSE at `u1` alone or `u2` alone measurably alters target predictions in both sampled training batches and exact validation.
   - Confirms exact 2-hop dependency-induced validation matches naive full-graph cutoff validation (`max_diff < 1e-6`).
4. `test_local_reindexing_permutation_alignment_and_train_only_preprocessing_invariance` — **PASSED**
   - Permutes raw address order and transaction rows; confirms entity-keyed scaled features, DSE digests, and exact validation probabilities remain invariant (`< 1e-6`).
   - Mutates validation/future graph edges & features; confirms train-only 19d and 6d scalers and exact first-appearance fit population (`fit_sample_count == expected_train_addresses`) are bit-for-bit invariant.
5. `test_cache_cutoff_identity_invalidation_and_future_node_rejection` — **PASSED**
   - Verifies rejection of tampered cutoff metadata, tampered `dse_config_sha256`, tampered raw `.npy` payload bytes, lookup of ineligible future nodes (`first_step > c`), and prepared read-only mmap cache (`save_prepared_a2_cache` / `load_prepared_a2_cache`) round-trip parity & byte-tamper rejection.
6. `test_a2_noise_control_determinism_rng_isolation_and_cutoff_constancy` — **PASSED**
   - Confirms entity-aligned determinism under row permutation, seed distinctiveness (`42, 123, 2024`), zero consumption of Python/NumPy/PyTorch global RNG states, zero held-out noise generation, and exact invariance across cutoffs `c = 1..val_end`.
7. `test_nine_config_preflight_identical_targets_exact_params_and_protected_guards` — **PASSED**
   - Exercises the full 9-config preflight routine on synthetic fixtures: identical `val_cohort_sha256` across all 9 configs, exact parameter counts `16,129` (`C0`), `17,281` (`C1`), `17,281` (`C2`), zero model weight mutation during smoke check, finite gradients & validation probabilities, and protected-path write rejection.

---

## 3. Existing Test Compatibility & Regression Verification

- All `20 / 20` tests in `tests/test_structural_positional_encodings.py` pass without modification, confirming that adding `check_closed_walks: bool = True` (default `True`) to `DirectedSEConfig` preserves 100% of verified T4 pilot behavior and closed-walk diagnostics.
- All `3 / 3` tests in `tests/test_dse_confirmation.py` pass without modification.
- All `407 / 407` tests across the entire repository (`cryptoguard/tests/`) pass with zero regressions.
- An incidental IDE auto-refactor that had created a stray partial copy at `src/cryptoguard/graph/models/` and rewritten imports to `cryptoguard.graph.models` in 8 tracked and 10 untracked files was detected by the test suite and cleanly reverted prior to final verification (restoring byte-for-byte identity on all tracked files against `HEAD = 5cb5613` and restoring `scripts/run_t4_dse_confirmation.py` to its exact historical T4 manifest SHA-256).
