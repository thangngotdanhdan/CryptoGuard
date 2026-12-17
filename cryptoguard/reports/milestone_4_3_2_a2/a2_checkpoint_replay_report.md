# Milestone 4.3.2 — Address A2 Independent Checkpoint Replay & Integrity Verification Report

- **Generated (UTC):** `2026-12-16T20:13:00+00:00`
- **Production Source Fingerprint (13 files):** `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`
- **Validation Cohort Verified:** `n_val = 20,290`, `n_pos = 1,753` (`8.64%`), steps `30–34`, `val_cohort_sha256 = de794920a45bfb512dd3aecae2ce9349df1f96d2fa865cf167e7cc72ba8ae033`
- **Replay Verdict:** **`9 / 9` PASSED** (`max_abs_prob_diff = 1.490 × 10^-7`, `max_ap_diff = 6.552 × 10^-7`, `54 / 54` run artifact hashes matched, `9 / 9` preflight configs matched)

---

## 1. Replay Methodology

All nine saved checkpoints (`experiments/elliptic_pp/gnn/structural_positional_confirmation/address_a2/<variant_id>/seed_<seed>/model.pt`) were independently reloaded into freshly instantiated `DirectionAwareGraphSAGE` models (`direction_mode="separate"`, 2 layers, `h=64`, ReLU, dropout `0.3`) and evaluated on CUDA using the production cutoff-specific exact 2-hop dependency-induced inference path (`eval_exact_a2_cutoffs`, zero fanout truncation, `steps 30–34`) over the cryptographically verified read-only mmap cache (`data/processed/a2_dse_cache/`).

For every run, verification checked:
1. All `5` payload files listed in `artifact_manifest.json` (`config.json`, `model.pt`, `summary.json`, `training_history.csv`, `validation_predictions.csv`) match their SHA-256 digests (`45 / 45` payload files + `9 / 9` manifests).
2. `config_canonical_sha256` matches the pre-execution preflight table (`a2_preflight_results.csv`, `9 / 9`) and checkpoint header (`9 / 9`).
3. `source_code_sha256` matches the live 13-file production source fingerprint (`b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`, `9 / 9`).
4. Actual trainable parameter count matches exact specification (`16,129` for `C0`; `17,281` for `C1` and `C2`).
5. `validation_predictions.csv` matches `ctx.val_global_idx` element-for-element on `entity_id`, `time_step`, and `y_true` (`20,290` rows, `1,753` positives, steps `30–34`).
6. Saved validation probabilities agree with replayed checkpoint probabilities to float32 rounding (`< 1e-6`), and all metrics (`AP`, `ROC-AUC`, `F1@0.5`, `F1@opt`, `Precision`, `Recall`, `MCC`, `threshold_opt`) match `summary.json` to `< 1e-12`.
7. `test_set_evaluated = False` and `held_out_evaluated = False` in every `config.json`, `summary.json`, and `artifact_manifest.json`.

---

## 2. Per-Run Checkpoint Replay Table

| Variant | Seed | Params | Config SHA-256 (12) | Saved AP | Replayed AP | `|ΔAP|` | Max `|Δprob|` | Manifest (5/5) | Preflight Match | Status |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|
| `A2_C0_dir_baseline` | 42 | 16,129 | `29f6cd427448` | `0.770399` | `0.770399` | `2.73 × 10^-7` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C0_dir_baseline` | 123 | 16,129 | `6c90d40a1e3e` | `0.776583` | `0.776583` | `6.55 × 10^-7` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C0_dir_baseline` | 2024 | 16,129 | `a8f2d9ac1b3c` | `0.779704` | `0.779704` | `1.94 × 10^-7` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C1_dir_dse` | 42 | 17,281 | `edf099c48b14` | `0.868059` | `0.868059` | `0.00` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C1_dir_dse` | 123 | 17,281 | `e864772316ee` | `0.863274` | `0.863274` | `1.51 × 10^-8` | `1.49 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C1_dir_dse` | 2024 | 17,281 | `f4c8eae5fa15` | `0.843715` | `0.843715` | `1.11 × 10^-16` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C2_dir_noise_control` | 42 | 17,281 | `2af329508d25` | `0.723004` | `0.723004` | `0.00` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C2_dir_noise_control` | 123 | 17,281 | `d90d4c21288c` | `0.740562` | `0.740562` | `1.11 × 10^-16` | `1.19 × 10^-7` | PASS | PASS | **PASS** |
| `A2_C2_dir_noise_control` | 2024 | 17,281 | `fb70ca402fd0` | `0.757448` | `0.757448` | `1.11 × 10^-16` | `1.19 × 10^-7` | PASS | PASS | **PASS** |

---

## 3. Feature & Degree Consistency Check

During replay, raw 1-hop incoming and outgoing DSE walk counts recovered from `CutoffDSEStore` (`expm1(dse_scaled * scale + mean)`) were compared against exact cutoff-restricted CSR incoming and outgoing degrees across all `20,290` validation targets (`steps 30–34`):
- Maximum 1-hop incoming degree discrepancy: **`0`** (`count(in_deg > 15) = 3,355`, exact match to verified Milestone 4.3.1 audit).
- Maximum 1-hop outgoing degree discrepancy: **`0`** (`count(out_deg > 15) = 559`, exact match to `reports/milestone_4_3/a2_degree_audit.json`).
- Held-out `steps 35–49` had zero experimental participation during replay (the verified mmap cache contains only `max_time_step_materialized = 34`; while the shared dataset loader physically reads the full Elliptic++ CSV tables during Stage 1 ingestion, all `steps 35–49` records are excluded before graph projection, encoding, preprocessing, training, and evaluation).
