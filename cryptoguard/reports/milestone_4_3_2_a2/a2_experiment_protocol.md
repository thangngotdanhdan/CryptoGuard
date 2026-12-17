# Milestone 4.3.2 — Address A2 Directed Structural Encoding (DSE) Experiment Protocol

- **Milestone:** `4.3.2` — Structural and Positional Encoding (Bounded Address A2 Extension)
- **Status:** `PREFLIGHT PASSED — PENDING NINE-RUN EXECUTION` (zero real-data A2 DSE confirmation runs executed)
- **Generated (UTC):** `2026-12-16T17:47:00+00:00`
- **Production Runner:** `scripts/run_a2_dse_confirmation.py`
- **Production Source Fingerprint (13 files):** `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`
- **Historical T4 Confirmation Source Fingerprint (preserved):** `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d`
- **Base Git Checkpoint:** `5cb56133817f3049c4e8d213b4929631aa591927`
- **Dataset Authorization Basis:** `docs/permissions/elliptic_pp_permission.md` (verified non-commercial academic research permission)
- **Held-Out Test Partition (`steps 35–49`):** Strictly untouched and unevaluated (`test_set_evaluated = False`)

---

## 1. Scientific Scope & Research Question

Following independent verification of the 30-run Transaction T4 DSE confirmation study (`PASS WITH NON-BLOCKING LIMITATIONS — READY FOR A2 EXTENSION`), this protocol defines a bounded, controlled nine-run extension on the Address A2 task.

**Primary Question:** Does augmenting the 19 cutoff-consistent historical topology address features (`A2`) with 6 cutoff-specific Directed Structural Encoding (`DSE`) features improve validation Average Precision (AP) on the Directional GraphSAGE MEAN backbone beyond:
1. the matched-backbone 19-feature baseline (`A2_C0_dir_baseline`), and
2. an exact input-shape and exact parameter-count random-noise control (`A2_C2_dir_noise_control`)?

**Track B Archival Framing:** Track B remains an archival architecture-development benchmark with explicit temporal controls. Neither `A2` nor `A2 + DSE` is claimed to be fully leakage-free or equivalent to prospective transaction-arrival detection: all features describe the released Elliptic++ cohort rather than the complete Bitcoin ledger, projected address-to-address edges represent co-occurrence within discrete transaction time steps (`1..34`) rather than verified pairwise value flows, and label-observation dates remain unavailable.

---

## 2. Prespecified Nine-Run Experimental Matrix

Exactly three configurations across three random seeds (`42, 123, 2024`) are authorized (`3 × 3 = 9` fresh runs):

| Configuration | Input Features | Input Dim | Hidden Dim | Layers | Direction Mode | Exact Trainable Params | Parameter Comparison |
|---|---|---:|---:|---:|---|---:|---|
| `A2_C0_dir_baseline` | Original 19d A2 historical topology | 19 | 64 | 2 | `separate` (`W_root`, `W_in`, `W_out`) | **16,129** | Baseline reference |
| `A2_C1_dir_dse` | 19d A2 + 6d cutoff-specific DSE (`k=1,2,3` in/out `log1p`) | 25 | 64 | 2 | `separate` (`W_root`, `W_in`, `W_out`) | **17,281** | `+1,152` params vs. `C0` (`6 × 64 × 3`) |
| `A2_C2_dir_noise_control` | 19d A2 + 6d fixed entity-aligned `N(0, 1)` noise | 25 | 64 | 2 | `separate` (`W_root`, `W_in`, `W_out`) | **17,281** | **Exact shape & parameter match to `C1`** |

- **Output Namespace:** `experiments/elliptic_pp/gnn/structural_positional_confirmation/address_a2/<variant_id>/seed_<seed>/`
- **Historical Single-Seed Reference (Never Pooled):** The original Milestone 4.3 single-seed A2 Directional GraphSAGE MEAN result (`AP = 0.771109`) remains a separately qualified historical reference and must never be pooled into `A2_C0_dir_baseline` summary statistics.
- **No Additional Configurations Authorized:** No wider baselines, AnchorPE, LapPE, self-only variants, multi-aggregation backbones, or hyperparameter searches are part of this study.

---

## 3. Frozen Dataset, Graph, and Temporal Protocol

| Component | Exact Specification | Verified Value |
|---|---|---|
| Task & Label Policy | Binary address classification (`illicit = 1`, `licit = 0`; unknown excluded from loss/eval, retained in message passing) | `474,120` eligible train nodes (`152,613` labeled); `20,290` labeled val targets |
| Chronological Split | First-appearance cutoff (`Protocol A`): Train `steps 1–29`, Validation `steps 30–34`, Held-out `steps 35–49` (excluded) | Identical `val_cohort_sha256 = de794920a45bfb512dd3aecae2ce9349df1f96d2fa865cf167e7cc72ba8ae033` across all 9 configs |
| Graph Construction | Timestamped address projection (`input_addr -> output_addr` from `AddrTx`/`TxAddr` at discrete tx `Time step`), `max_time_step = 34`, `max_edges_per_tx = None`, self-loops removed, duplicate pairs collapsed to earliest step | `135,864` active txs, `35,265` self-loops removed, `41,162` duplicates collapsed, `1,733,646` unique directed edges (`1,443,070` in `1..29`; `290,576` in `30..34`) |
| Edge Policy at Cutoff `c` | Strictly `edge_step <= c` and both endpoints `first_step <= c` | Enforced in both training batches and exact validation |
| Backbone Architecture | `DirectionAwareGraphSAGE` (`direction_mode="separate"`, MEAN aggregation, 2 MP layers, `h=64`, ReLU, dropout `0.3`, no artificial self-loops) | Verified exact `16,129` / `17,281` / `17,281` |
| Optimizer & Objective | Adam (`lr = 0.001`, `weight_decay = 0.0005`), unweighted `BCEWithLogitsLoss`, `max_epochs = 200`, early-stopping `patience = 20` | Best checkpoint selected by Validation AP; operating threshold selected by Validation F1 |
| Training Sampling | Cutoff-pure mini-batches (`batch_size = 1,024`, `163` batches/epoch), dual-direction 2-hop neighbor sampling (`fanouts = [15, 10]`) within `G_{<= c}` | Preserves exact M4.3 A2 Directional GraphSAGE training protocol |
| Validation Evaluation | Exact cutoff-enforced evaluation across `steps 30–34` (`n = 20,290`) via **exact 2-hop dependency-induced cutoff subgraphs** (`fanouts = (10^9, 10^9)`, zero fanout truncation) | Independently verified against saved M4.3 full-graph `graphsage_dir` checkpoint: **`max_abs_prob_diff = 1.490 × 10^-7`** (`mean_abs_diff = 4.711 × 10^-9`) across all `20,290` targets |
| Sampling vs. Exact Validation Scope | Sampled fanouts `[15, 10]` during training vs. exact untruncated 2-hop neighborhoods during validation | Preserved explicitly from M4.3/M4.3.1 without silent changes |

---

## 4. Train-Only Preprocessing Policy

All feature scalers (`fit_feature_scaler` / `transform_features`) are fit strictly on training observations (`steps 1–29`) with zero validation or held-out participation:

1. **Original 19d A2 Features (`x_base`):** Fit once on all `474,120` eligible training addresses (`first_step <= 29`). `9` structurally constant columns under Protocol A (`hist_active_steps_count`, `hist_prev_active_steps_count`, `hist_prev_input_incidence_count`, `hist_prev_output_incidence_count`, `hist_has_previous_history`, `hist_cutoff_step_span`, `hist_steps_since_prev_active`, `hist_activity_freq_per_step`, `hist_delta_interactions_vs_prev_active`) receive zero variance / zero shift; `0` missing values imputed (`scaler_sha256 = 2a73eaf1832c8eef8c43b636a2238e1aca90724f1d7156b67567539dcb8b017b`).
2. **6d Cutoff-Specific DSE Features (`A2_C1_dir_dse`):** Fit once on exactly **one observation per eligible training address at its own first-appearance cutoff in `steps 1–29`** (`fit_sample_count = 474,120`). This avoids repeating earlier-appearing addresses across multiple later cutoffs and excludes every validation cutoff (`30–34`) and every held-out node/edge (`35–49`). The single frozen scaler (`scaler_sha256 = 96301a01eba174c193eadf5da4085d35f9b1cf4ed0699119080e2da94fd4bb55`, `0` constant columns, `0` imputed values) is then applied to transform all 34 cutoffs (`c = 1..34`) uniformly for target, 1-hop context, and 2-hop context nodes.
3. **6d Entity-Aligned Noise Control (`A2_C2_dir_noise_control`):** Generated deterministically per seed (`PCG64([seed, 94322])`) for permitted addresses (`steps 1–34`) only, ordered by stable string address ID, fixed across all epochs and cutoffs, and standardized using a train-only scaler fit on the same `474,120` training addresses.

---

## 5. Prespecified Paired Contrasts & Reporting Rules (Post-Execution)

Once the nine runs are authorized and executed, primary statistical comparisons will report:

- **Primary Contrast 1 (`Delta 1`):** Paired per-seed validation AP difference `AP(A2_C1_dir_dse, s) - AP(A2_C0_dir_baseline, s)` across `s in {42, 123, 2024}` (mean, std, min, max, favorable seed count `/3`).
- **Primary Contrast 2 (`Delta 2`):** Paired per-seed validation AP difference `AP(A2_C1_dir_dse, s) - AP(A2_C2_dir_noise_control, s)` across `s in {42, 123, 2024}` (exact parameter-count and input-shape control).
- **Diagnostics:** Per-timestep validation AP (`steps 30–34`), degree-stratified validation AP (incoming and total projected degree strata), early-stopping diagnostics (`best_epoch` and `total_epochs` vs. `200` under `patience = 20`), checkpoint reload verification (`max_abs_prob_diff`), and per-run resource metrics.
- **Explicit Statistical Limitation:** Three seeds evaluated on one reused validation cohort (`steps 30–34`, `n = 20,290`) quantify seed dispersion on that fixed split and cannot establish formal statistical significance or independent out-of-sample generalization.
