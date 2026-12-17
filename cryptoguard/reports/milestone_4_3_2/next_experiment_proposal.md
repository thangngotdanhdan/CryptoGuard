# Milestone 4.3.2 — Proposed Confirmation Stage (Controls & Multi-Seed Evaluation)

Based on the exploratory 4-run T4 pilot (`E1_directed_se = 0.769474 [+1.75 pp]` vs. `E0_baseline = 0.751976`; `E2_anchor_pe = 0.678589 [-7.34 pp]`; `E3_laplacian_pe = 0.366994 [-38.50 pp]`), **only Directed Structural Encoding (`DSE`)** warrants advancing to a controlled multi-seed confirmation stage. Naive concatenated `AnchorPE` and `LapPE` should be retired as standalone concatenated input features on disconnected multi-snapshot graphs (future spectral/anchor work would require sign-/basis-invariant or P-GNN message-passing architectures rather than raw concatenation).

## 1. Prespecified Confirmation Matrix (T4, 5 Seeds: `42, 123, 2024, 3407, 7777`)

| Variant | Backbone / Direction | Input Features | Hidden Dim | Approx. Params | Scientific Control Purpose |
|---|---|---|---:|---:|---|
| `C0_dir_baseline` | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) | `64` | `15,937` | Reference baseline across 5 seeds |
| `C1_dir_dse` | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) + DSE (`6`) | `64` | `17,089` | Primary candidate (`+6` directed walk counts) |
| `C2_dir_param_matched` | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) | `67` | `17,153` | **Parameter-matched capacity control** (isolates `+1,152` param gain vs. structural signal) |
| `C3_dir_noise_control` | Dir-GraphSAGE MEAN (`separate`) | T4 (`18`) + Fixed 6d N(0,1) noise | `64` | `17,089` | **Exact-param noninformative-feature control** (tests whether 6 random dims reproduce any gain) |
| `C4_self_only_baseline` | Self-Only GraphSAGE (`empty edges`) | T4 (`18`) | `64` | `10,689` | Feature-only neural control without DSE |
| `C5_self_only_dse` | Self-Only GraphSAGE (`empty edges`) | T4 (`18`) + DSE (`6`) | `64` | `11,073` | **Self-only + DSE control** (measures how much DSE gain comes purely from tabular structural features without message passing!) |

- **Total planned confirmation runs:** `6` configurations × `5` seeds = `30` full-batch T4 CUDA runs (`~4.5 minutes` total wall time on RTX 4060 at `~8.5 s/run`).
- **Paired Primary Contrasts (Matched Seeds):**
  1. `C1_dir_dse − C0_dir_baseline` (overall DSE gain over baseline)
  2. `C1_dir_dse − C2_dir_param_matched` (structural gain beyond matched parameter capacity)
  3. `C1_dir_dse − C3_dir_noise_control` (structural gain beyond exact-shape noninformative inputs)
  4. `C5_self_only_dse − C4_self_only_baseline` and `C1_dir_dse − C5_self_only_dse` (disentangling tabular walk features vs. synergy with directional message passing)
- **Optional Sensitivity Check (Only if Prespecified Separately):** Because both `E0` (`best_ep=190`) and `E1` (`best_ep=200`) were still improving near epoch `200`, record whether increasing `max_epochs` from `200` to `400` (`patience=40`) changes the relative `C1 − C0` margin under matched budgets.

## 2. Future Cutoff-Restricted A2 Extension (Deferred Until T4 Confirmation Passes)

- If `DSE` confirms a consistent positive paired margin over `C0`, `C2`, and `C3` on `T4`, evaluate cutoff-restricted `DSE` on Address `A2` using the already-implemented `compute_cutoff_historical_encodings` interface (strictly `node_first_step <= c`, `edge_first_step <= c` per cutoff `c`) on the **Directional GraphSAGE MEAN** backbone — never on the full untimestamped released address graph.
- Held-out steps `35–49` remain strictly untouched throughout confirmation.
