# CryptoGuard — Milestone 4.3.2 Final Summary & Freeze Decision

- **Freeze Status:** **COMPLETE AND FROZEN** (independent Codex scientific review: **APPROVED — NO MATERIAL BLOCKERS**)
- **Freeze Date (UTC):** `2026-12-17`
- **Base Git Checkpoint:** `5cb56133817f3049c4e8d213b4929631aa591927` (Milestone 4.3.1 frozen baseline)
- **Preserved Production Source Fingerprints:**
  - Historical Transaction `T4` confirmation closure (`12` files): `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d`
  - Address `A2` production closure (`13` files): `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`
  - Preserved Milestone 4.3.1 original `46`-file closure: `46 / 46` byte-for-byte intact
- **Experimental Inventory Covered:** **`43` runs total** — `4` Transaction `T4` pilot runs (`24/24` files verified, `4/4` replayed at `max |Δprob| = 1.19 × 10^-7`), `30` controlled Transaction `T4` DSE confirmation runs (`180/180` files verified, `30/30` replayed at `max |Δprob| = 2.68 × 10^-7`), and `9` controlled Address `A2` DSE confirmation runs (`54/54` files verified, `9/9` replayed at `max |Δprob| = 1.49 × 10^-7`, `max |ΔAP| = 6.55 × 10^-7`).
- **Held-Out Test Exclusion (`steps 35–49`):** While the shared `EllipticPlusPlusLoader` physically reads the full Elliptic++ CSV tables (`steps 1–49`) during dataset ingestion and schema validation, all held-out `steps 35–49` records are immediately filtered out prior to graph construction, encoding, preprocessing, training, threshold selection, and evaluation (**zero experimental participation**; `test_set_evaluated = false` across all `43` runs; `0` held-out prediction files exist).
- **Research Notebook 07:** [../../notebooks/07_elliptic_pp_structural_positional_encoding.ipynb](../../notebooks/07_elliptic_pp_structural_positional_encoding.ipynb) updated with all R01–R03 and held-out wording clarifications and cleanly re-executed from a fresh kernel without model retraining (`25` cells, `13/13` code cells executed, `0` errors, `9` embedded PNG figures, `1,892,960` bytes, SHA-256 `d0cdca794f0d2cef9e08c743eb95124837ed9af729b72547e918ef54cd6c501e`).
- **Machine-Verifiable Freeze Manifest:** [milestone_4_3_2_freeze_manifest.json](milestone_4_3_2_freeze_manifest.json) (preserves historical execution manifests untouched and records revised post-R01/R03 document hashes separately).

---

## 1. Scientific Reporting Corrections Applied at Freeze (R01–R03 & Held-Out Distinction)

All three non-blocking Codex review corrections and the dataset-loading distinction were applied across the affected Milestone 4.3.2 A2 Markdown reports and Notebook 07 while leaving all historical execution manifests (`pilot_artifact_manifest.json`, `confirmation_artifact_manifest.json`, `a2_confirmation_artifact_manifest.json`), CSVs, JSONs, and model checkpoints untouched:

1. **R01 — Kahn Residual Node Counts vs. Actual Cycle Membership:** Renamed reported cumulative A2 cyclic node counts (`2,372` at `c = 1`, `72,870` at `c = 29`, `81,539` at `c = 34`, stored in the `cycle_node_count` diagnostic field of `_kahn_cycle_count`) to **Kahn residual node counts**. A nonzero Kahn residual certifies cyclic structure (`is_dag = False`), but acts as an **upper bound** on strict cycle membership because Kahn's topological peeling retains both nodes belonging strictly to directed cycles (non-trivial strongly connected components) and all downstream nodes reachable from a cycle.
2. **R02 — Early-Stopping & Observed Training-Efficiency Framing:** Replaced unsupported convergence phrasing with accurate early-stopping statements: all `9 / 9` A2 runs triggered validation-AP early stopping under `patience = 20` within `max_epochs = 200` (`best_epoch` `16–86`, `total_epochs` `36–106`), and `A2_C1_dir_dse` stopped after fewer observed epochs on average (`60.0` vs. `84.0` for `A2_C0`), yielding `21.7%` lower total 3-seed training duration (`2,478.8 s` vs. `3,164.4 s`) without proving full optimization convergence. On T4, all `5/5` `C1` and `C3` runs reached epoch `200/200`, leaving behavior beyond `200` epochs unverified.
3. **R03 — Qualified Causal, Control, and Subgroup Statements:** Qualified all comparisons against tested baselines, parameter-matched controls, and noise controls — explicitly noting that A2 evaluated an exact-shape/exact-parameter 6d noise control (`A2_C2`, `17,281` params, `−3.52 pp` below `A2_C0`) rather than a wider 19d A2 baseline, that neither T4 nor A2 isolates which specific sub-component of DSE (1-hop projected unique-neighbor counts, 2/3-hop walk counts, or cutoff-evolving context DSE) drives gains or exhaustively rules out alternative capacity/regularization/initialization effects, that DSE is not claimed to inherently require message passing, and that subgroup contrasts (including the `outgoing_degree == deg_0` reversal and `same_step` vs. `prior_step` context patterns) are strictly descriptive associations.
4. **Physical Dataset Loading vs. Experimental Participation:** Distinguished shared-loader physical CSV ingestion (`EllipticPlusPlusLoader` reads the full `steps 1–49` Elliptic++ CSV tables during schema validation) from zero experimental participation of held-out `steps 35–49` in graph projection, encoding, preprocessing, training, threshold selection, or evaluation.

---

## 2. Independently Verified Cross-Task Results (Strictly Non-Pooled)

### 2.1 Transaction `T4` — Snapshot-Isolated DAGs (`n_val = 3,513`, `n_pos = 591`, `16.82%`)

- **Stage 1 Pilot (`seed = 42`, `4` runs):** `E0_baseline = 0.751976`, `E1_directed_se = 0.769474` (`+1.75 pp`), `E2_anchor_pe = 0.678589` (`−7.34 pp`), `E3_laplacian_pe = 0.366994` (`−38.50 pp`). AnchorPE and LapPE were shelved for M4.3.2.
- **Stage 2 Controlled Confirmation (`5` seeds `42, 123, 2024, 3407, 7777`, `30` runs):**
  - `C1_dir_dse` (`24d`, `17,089` params): **`0.759600 ± 0.011583`** AP (median `0.765515`).
  - `C0_dir_baseline` (`18d`, `15,937` params): `0.675614 ± 0.146087` AP (median `0.741163`; includes seed-2024 early-stopping plateau `0.415306`).
  - `C2_dir_param_matched` (`18d`, `h = 67`, `17,287` params): `0.658356 ± 0.160950` AP (median `0.720938`; includes seed-42 plateau `0.373144`).
  - `C3_dir_noise_control` (`24d`, `17,089` params): `0.715657 ± 0.013229` AP (median `0.719262`).
  - `C4_self_only_baseline` (`18d`, `10,689` nominal params): `0.573505 ± 0.089385` AP; `C5_self_only_dse` (`24d`, `11,457` nominal params): `0.411518 ± 0.070631` AP.
  - **Paired Contrasts:** `Delta 1 (C1 − C0) = +8.40 ± 14.97 pp` (median `+2.62 pp`, `4/5` favorable); `Delta 2 (C1 − C2) = +10.12 ± 16.70 pp` (median `+3.26 pp`, `5/5`); `Delta 3 (C1 − C3) = +4.39 ± 1.44 pp` (median `+4.54 pp`, `5/5`).

### 2.2 Address `A2` — Cumulative Cyclic Historical-Prefix Graphs (`n_val = 20,290`, `n_pos = 1,753`, `8.64%`)

- **Stage 3 Controlled Confirmation (`3` seeds `42, 123, 2024`, `9` runs):**

| Configuration | Dim | Params | Seed 42 AP | Seed 123 AP | Seed 2024 AP | Mean AP ± Sample Std | Mean ROC-AUC | Mean F1@0.5 | Mean F1@opt | Mean MCC | Mean Best/Total Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A2_C1_dir_dse`** | 25 | 17,281 | `0.868059` | `0.863274` | `0.843715` | **`0.858349 ± 0.012897`** | **`0.9538`** | **`0.8080`** | **`0.8219`** | **`0.8151`** | `40.0 / 60.0` |
| **`A2_C0_dir_baseline`** | 19 | 16,129 | `0.770399` | `0.776583` | `0.779704` | **`0.775562 ± 0.004736`** | `0.9312` | `0.6940` | `0.7378` | `0.7174` | `64.0 / 84.0` |
| **`A2_C2_dir_noise_control`** | 25 | 17,281 | `0.723004` | `0.740562` | `0.757448` | **`0.740338 ± 0.017223`** | `0.9341` | `0.5575` | `0.7152` | `0.6879` | `31.3 / 51.3` |

- **Prespecified Paired Contrasts (`A2`):**
  - `Delta 1 = AP(A2_C1) − AP(A2_C0)`: `+9.77, +8.67, +6.40 pp` → **`+8.28 ± 1.72 pp`** (median `+8.67 pp`, `3/3` favorable; `+2.26 pp` ROC-AUC, `+8.41 pp` F1@opt, `+9.77 pp` MCC).
  - `Delta 2 = AP(A2_C1) − AP(A2_C2)`: `+14.51, +12.27, +8.63 pp` → **`+11.80 ± 2.97 pp`** (median `+12.27 pp`, `3/3` favorable; `+1.97 pp` ROC-AUC, `+10.67 pp` F1@opt, `+12.72 pp` MCC).
- **Per-Cutoff & Subgroup Highlights (Descriptive Only):** `A2_C1` beat `A2_C0` on `5/5` validation cutoffs (`15/15` pairs, `+5.66` to `+26.47 pp`) and beat `A2_C2` on `5/5` cutoffs (`14/15` pairs). It improved all five incoming-degree strata and both `in_deg <= 15` (`+7.83 pp`) and `in_deg > 15` (`+28.53 pp`, `n_pos = 12`), while showing descriptive reversals on `outgoing_degree == deg_0` (`−11.31 pp` vs. `C0`, `0/3`) and `walk3_11_100` (`−3.17 pp` vs. `C0`) and near-parity on `has_prior_step_context` (`+0.40 pp`). Zero-positive strata (`outgoing_degree > 20`, `out_deg > 15`) are explicitly flagged as `NaN` (`ap_defined = False`).
- **Separately Qualified Historical Reference (Never Pooled):** Original M4.3 single-seed `graphsage_dir` (`AP = 0.771109`).
- **Measured A2 Resource Footprint:** `31.85 s` one-time 34-cutoff DSE build (`282.26 MiB` compact storage; `1.96 s` verified mmap reload); `7,807.85 s` (`2.17 h`) total training across `9` runs (`8,077.0 s` / `2.24 h` wall); peak CUDA VRAM `75.02 MiB` (`0.92%` of RTX 4060 `8 GiB`); peak CPU RSS `1,838.87 MiB`.

---

## 3. Architectural Decision & Handoff to Milestone 4.4

- **Retained Optional Structural Encoding Module:** Retain **Directed Structural Encoding (`DSE`)** (`src/cryptoguard/graph/encodings/directed_se.py`, iterative `float64` sparse matvec with `check_closed_walks=False` on cyclic cumulative prefixes) as a low-cost, cutoff-consistent **optional structural encoding module**.
- **Next Milestone:** **Milestone 4.4 — Heterogeneous GNNs** on Elliptic++ (native typed relations `AddrTx`, `TxAddr`, `TxTx` via PyG `HeteroData`, early leakage controls, and controlled optional `DSE` ablation).
- **Epistemic Guardrail Preserved:** Track B remains an archival architecture-development benchmark on the released Elliptic++ cohort; held-out `steps 35–49` remain excluded from experimental participation until final benchmark evaluation.
