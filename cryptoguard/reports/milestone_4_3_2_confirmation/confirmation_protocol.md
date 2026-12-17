# Milestone 4.3.2 — Controlled Multi-Seed DSE Confirmation Protocol

- **Protocol Status:** **PRESPECIFIED & FROZEN PRIOR TO EXECUTION**
- **Created (UTC):** `2026-12-16`
- **Authorization Basis:** Approved following independent Codex scientific review of the 4-run T4 pilot (`PASS WITH NON-BLOCKING LIMITATIONS — READY FOR CONTROLLED DSE CONFIRMATION`).
- **Base Frozen Git Checkpoint:** `5cb56133817f3049c4e8d213b4929631aa591927`
- **Artifact Namespace:** `experiments/elliptic_pp/gnn/structural_positional_confirmation/transaction_t4/<variant_id>/seed_<seed>/`
- **Non-Pooling Guarantee:** All `30` confirmation runs are executed freshly through one consistent runner (`scripts/run_t4_dse_confirmation.py`). The four exploratory pilot runs under `experiments/elliptic_pp/gnn/structural_positional_encoding/` are preserved untouched and **never pooled** into confirmation statistics (including `seed = 42`).

---

## 1. Prespecified Scientific Qualifications & Corrections to Exploratory Pilot Framing

Preserving the original pilot artifacts unchanged, this protocol records six mandatory scientific qualifications established by the independent review:

1. **Single-seed pilot scope:** The exploratory pilot (`E1_directed_se = 0.769474` vs. `E0_baseline = 0.751976`, `+1.75 pp` at `seed = 42`) establishes an observed single-seed improvement, **not** general superiority or statistical significance.
2. **No causal proof for positional-encoding failure:** Underperformance of `E2_anchor_pe` (`0.678589`) and `E3_laplacian_pe` (`0.366994`) does **not** causally prove that cross-snapshot coordinate misalignment alone caused their degradation.
3. **Timestep vs. degree-stratum pattern:** Both positional encodings underperformed `E0_baseline` on every validation timestep (`steps 30–34`), **not** on every degree stratum (in the exploratory pilot, `E2_anchor_pe` exceeded `E0` on `deg_gt_5` [`0.0401` vs. `0.0170`] and `E3_laplacian_pe` exceeded `E0` on `deg_3_5` [`0.2425` vs. `0.2258`]).
4. **High-degree small-sample instability:** The `degree > 5` validation stratum (`in_degree + out_degree > 5`) contains only **`6` illicit positive transactions** out of `265` labeled targets (`2.26%` prevalence), making AP estimates in that bin inherently high-variance and sensitive to single-node rank swaps.
5. **Unverified convergence at epoch 200:** In the pilot, `E1_directed_se` achieved its best validation AP at epoch `200 / 200`, so full optimization convergence has not been established. Per the frozen protocol below, all confirmation runs retain `max_epochs = 200` and `patience = 20` uniformly (without selectively extending `DSE`).
6. **Deterministic LapPE ≠ basis invariance:** Constructing Laplacian eigenvectors deterministically via canonical `entity_id` ordering and max-abs sign fixing ensures reproducible execution on a fixed graph, but does **not** establish genuine sign/basis invariance across graphs or degenerate eigenspaces.

---

## 2. Approved Six-Configuration Confirmation Matrix (`30` Fresh Runs)

**Random Seeds (`5`):** `42, 123, 2024, 3407, 7777`

| Configuration | Block | Backbone & Direction | Input Features (`dim`) | Hidden Dim | Actual Parameters | Control Role |
|---|---|---|---:|---:|---:|---|
| `C0_dir_baseline` | Block 1 | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) | `64` | `15,937` | Reference directional baseline |
| `C1_dir_dse` | Block 1 | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) + DSE (`6`) = `24` | `64` | `17,089` | Primary DSE candidate (`+1,152` params vs. `C0`) |
| `C2_dir_param_matched` | Block 1 | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) | `67` | `17,287` | Approximately parameter-matched wider baseline (`+198` params, `+1.16%` more than `C1`) |
| `C3_dir_noise_control` | Block 1 | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) + 6d Noise = `24` | `64` | `17,089` | Exact input-shape (`24`) and exact parameter-count (`17,089`) noninformative control |
| `C4_self_only_baseline` | Block 2 | Empty-Edge GraphSAGE (`self_only`) | T4 (`18`) | `64` | `10,689`* | Non-message-passing neural baseline |
| `C5_self_only_dse` | Block 2 | Empty-Edge GraphSAGE (`self_only`) | T4 (`18`) + DSE (`6`) = `24` | `64` | `11,457`* | Standalone structural-feature control without message passing |

> \* **Self-Only Parameter Note (`C4`, `C5`):** Retained directly from the reviewed empty-edge `GraphSAGE MEAN` (`SAGEConv`) implementation fed an empty edge index `(2, 0)`. Its nominal trainable parameter count (`10,689` for `C4`, `11,457` for `C5`) includes inactive neighborhood projection weights (`lin_l.weight`) that multiply zero-aggregated neighbor vectors (`0` gradient); active root + bias + head weights are `5,377` (`C4`) and `5,761` (`C5`).

---

## 3. Noise-Control Specification (`C3_dir_noise_control`)

- **Dimensions:** Exactly `6` standard-normal (`N(0, 1)`) columns (`noise_ctrl_00..noise_ctrl_05`), concatenated in the exact column positions occupied by DSE in `C1`.
- **Independence & Determinism:** Generated from an isolated `numpy.random.Generator(numpy.random.PCG64([int(seed), 90432]))` RNG stream completely independent of original features, graph structure, labels, and PyTorch/NumPy/Python model-init & dropout RNG streams.
- **Entity Alignment & Held-Out Isolation:** Generated exclusively over **eligible transactions (`time_step <= 34`, `136,265` rows)** sorted in canonical ascending `tx_ids` order and mapped back to row positions; held-out nodes (`steps 35–49`) never participate in noise generation and remain `0.0`.
- **Fixed Across Epochs:** Generated once per confirmation seed and held fixed throughout training and validation (never resampled per epoch); preprocessed with the identical train-only `preprocess_node_features(..., fit_mask=train_time, scale=True)` pipeline.

---

## 4. Frozen Training, Evaluation, & Statistical Analysis Protocol

- **Data & Graph:** Elliptic++ `T4` (`tx_provenance_restricted_18`, archival provenance-restricted — NOT certified leakage-free), snapshot-isolated `transaction_step_close` (`train: steps 1–29`, `val: steps 30–34`, `held-out: steps 35–49` strictly unevaluated).
- **Training Settings (All 30 Runs):** `2` GNN layers, `ReLU`, `dropout = 0.3`, `Adam` (`lr = 0.001`, `weight_decay = 0.0005`), `BCEWithLogitsLoss` (no positive class weighting), `max_epochs = 200`, `patience = 20`, full-batch CUDA execution, validation AP checkpoint selection, validation-only F1 threshold selection.
- **Primary Endpoint:** Pooled validation Average Precision (`n_val = 3,513`, `n_pos = 591`, `16.82%` prevalence).
- **Five Prespecified Paired Contrasts (Computed Per Seed `s in {42, 123, 2024, 3407, 7777}`):**
  - `Delta 1 = AP(C1) − AP(C0)` — overall DSE benefit over standard directional baseline.
  - `Delta 2 = AP(C1) − AP(C2)` — DSE benefit beyond approximately parameter-matched wider capacity.
  - `Delta 3 = AP(C1) − AP(C3)` — DSE benefit beyond exact-shape noninformative added features.
  - `Delta 4 = AP(C5) − AP(C4)` — standalone structural feature benefit without message passing.
  - `Delta 5 = Delta 1 − Delta 4 = [AP(C1) − AP(C0)] − [AP(C5) − AP(C4)]` — descriptive interaction between DSE and directional message passing (not interpreted as definitive causal synergy).
- **Descriptive Stratifications:**
  - Per-timestep AP across validation steps `30–34`.
  - Total directed degree (`in_degree + out_degree`) bins: `deg_1` (`1,644` / `282`), `deg_2` (`1,150` / `264`), `deg_3_5` (`454` / `39`), `deg_gt_5` (`265` / `6`, unstable due to `6` positives).
- **Statistical Scope Caveat:** Five seeds quantify optimization variability on one fixed validation partition (`steps 30–34`); they do **not** establish independent out-of-sample generalization.
