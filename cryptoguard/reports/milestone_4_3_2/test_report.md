# Milestone 4.3.2 — Test, Lint, & Verification Report

- **Generated (UTC):** `2026-12-16T14:26:42.994842+00:00`
- **Git Base Checkpoint:** `5cb56133817f3049c4e8d213b4929631aa591927` (no automatic staging, committing, or pushing performed)

## 1. Automated Test Results

| Suite | Command | Result | Duration |
|---|---|---|---:|
| Focused M4.3.2 Encoding, Spectral, Temporal, & Runner Suite | `pytest cryptoguard/tests/test_structural_positional_encodings.py -v` | **`20 passed, 0 failed`** | `21.36 s` |
| Full Applicable CryptoGuard Test Suite | `pytest cryptoguard/tests/ -q` | **`397 passed, 0 failed`** | `115.67 s` |
| Ruff Lint Check (7 new files) | `ruff check src/cryptoguard/graph/encodings scripts/run_t4_encoding_pilot.py tests/test_structural_positional_encodings.py` | **`All checks passed! (0 errors)`** | `< 1 s` |
| Ruff Format Check (7 new files) | `ruff format --check src/cryptoguard/graph/encodings scripts/run_t4_encoding_pilot.py tests/test_structural_positional_encodings.py` | **`7 files already formatted`** | `< 1 s` |

## 2. Focused Regression Coverage (`tests/test_structural_positional_encodings.py`)

- **Directed Structural Encoding (`5` tests):** Hand-computable diamond+tail DAG (distinguishing 2-hop walk counts from unique reachable counts), empty & isolated graphs, high-degree hub stability (`250,000` 3-hop walks, zero overflow), node permutation equivariance, and DAG closed-walk degeneracy vs. directed 3-cycle positive control.
- **Anchor-based Positional Encoding (`3` tests):** Exact parity against independent pure-Python `deque` multi-source BFS, strict separation of unreachable (`0.0`) from zero distance (`1.0`), determinism, label independence, and `entity_id` permutation equivariance.
- **Laplacian Positional Encoding (`4` tests):** Analytical path graph $P_6$ eigenvalues & exact symmetry, disconnected components + isolated node null-space multiplicity (`total_null_space_dim == 3`), repeated eigenvalues ($C_10$) + canonical sign convention + permutation equivariance, and large sparse `eigsh` shift-invert path (`n = 220`, `max_residual < 1e-9`, `ortho_err < 1e-9`).
- **Temporal Correctness & Runner Integration (`8` tests):** Snapshot prefix invariance for all 3 encoders, cumulative-cutoff historical prefix invariance + non-vacuous negative controls for all 3 encoders, train-only preprocessing invariance & feature SHA-256 sensitivity, and synthetic end-to-end 4-variant T4 pilot runner verification (exact parameter counts `15,937 / 17,089 / 19,009 / 17,473`, protected-path guard, entity alignment, reload parity `<= 1e-6`, `test_set_evaluated = False`).

## 3. Notebook Execution & Protected Artifact Integrity

- **Notebook 07 (`notebooks/07_elliptic_pp_structural_positional_encoding.ipynb`):** Executed cleanly from a fresh kernel (`48 s`, `14` cells, `6/6` sequential code cells, `0` errors, `4` embedded PNGs, `0` training calls, SHA-256 `c1e6d64ac8231e088ac6ccbb571165de195c62026f2ab4003c02e751d1d1d94e`).
- **Independent Checkpoint Replay (`4/4` on CUDA):** `ap_diff = 0.00e+00`, `max_abs_prob_diff <= 1.19e-07`, `100%` `entity_id` and `encoding_feature_sha256` match.
- **Protected Historical Integrity:** Track A `1,555/1,555` PASS; raw Elliptic++ `8/8` PASS; original M4.3 `144/144` PASS; M4.3.1 exploratory `76/76` PASS; M4.3.1 confirmation `90/90` PASS; frozen Notebook 06 (`4d3c0bf44c4faff1...`) PASS; frozen M4.3.1 reports `9/9` PASS; held-out `steps 35–49` prediction files `0`.
