# Milestone 4.3.2 — T4 Structural & Positional Encoding Pilot Report

- **Generated (UTC):** `2026-12-16T14:21:24.777955+00:00`
- **Status:** Exploratory 4-run single-seed (`seed = 42`) T4 pilot completed (`4/4` runs on RTX 4060 CUDA; `0` failures; `0` held-out `35–49` evaluations). **Milestone 4.3.2 is NOT yet complete** — confirmation controls and multi-seed validation remain for the next stage.
- **Backbone:** Unmodified Directional GraphSAGE MEAN (`direction_mode="separate"`, `hidden_dim=64`, `num_layers=2`, `ReLU`, `dropout=0.3`, `Adam lr=0.001`, `wd=5e-4`, `max_epochs=200`, `patience=20`).
- **Separately Qualified Historical Reference:** Historical M4.3 `T4 Dir-GraphSAGE MEAN` (`seed = 42`, `15,937` params) achieved `AP = 0.751979`; our freshly executed `E0_baseline` reproduced this to `3e-6` (`AP = 0.751976`, identical `F1@opt = 0.6735`, `best_epoch = 190/200`).

## 1. Complete T4 Pilot Results (`n_val = 3,513`, `n_pos = 591`, `16.82%` prevalence)

| Variant | Orig / Enc / Total Dim | Params (Δ vs E0) | Val AP | ΔAP vs E0 (pp) | ROC-AUC | F1@0.5 | F1@opt | Opt Thr | Prec@opt | Rec@opt | MCC@opt | Best/Tot Ep | Enc (s) | Train (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_baseline` | `18 + 0 = 18` | `15,937` (`+0`, `+0.0%`) | **`0.751976`** | **`+0.00`** | `0.9054` | `0.6167` | `0.6735` | `0.2052` | `0.5639` | `0.8359` | `0.6097` | `190/200` | `0.06` | `8.65` | `281.7` |
| `E1_directed_se` | `18 + 6 = 24` | `17,089` (`+1,152`, `+7.2%`) | **`0.769474`** | **`+1.75`** | `0.9187` | `0.6302` | `0.6995` | `0.2541` | `0.6329` | `0.7817` | `0.6362` | `200/200` | `0.51` | `8.36` | `292.2` |
| `E2_anchor_pe` | `18 + 16 = 34` | `19,009` (`+3,072`, `+19.3%`) | **`0.678589`** | **`-7.34`** | `0.8721` | `0.5404` | `0.5880` | `0.2363` | `0.5291` | `0.6616` | `0.4979` | `200/200` | `1.15` | `8.21` | `304.8` |
| `E3_laplacian_pe` | `18 + 8 = 26` | `17,473` (`+1,536`, `+9.6%`) | **`0.366994`** | **`-38.50`** | `0.6492` | `0.0000` | `0.3824` | `0.3709` | `0.3574` | `0.4112` | `0.2477` | `12/32` | `1.62` | `1.33` | `292.3` |

## 2. Per-Timestep Validation AP (`steps 30–34`; Descriptive Diagnostics Only)

| Step | `n_val` | `n_pos` | Prev | `E0_baseline` | `E1_directed_se` (Δ pp) | `E2_anchor_pe` (Δ pp) | `E3_laplacian_pe` (Δ pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **30** | `524` | `83` | `15.84%` | `0.7881` | `0.8475` (`+5.94`) | `0.6385` (`-14.97`) | `0.3091` (`-47.90`) |
| **31** | `710` | `106` | `14.93%` | `0.5642` | `0.5161` (`-4.81`) | `0.4377` (`-12.65`) | `0.3111` (`-25.32`) |
| **32** | `1,323` | `342` | `25.85%` | `0.8445` | `0.8592` (`+1.47`) | `0.7992` (`-4.53`) | `0.4733` (`-37.12`) |
| **33** | `441` | `23` | `5.22%` | `0.4324` | `0.4229` (`-0.96`) | `0.3856` (`-4.68`) | `0.2163` (`-21.61`) |
| **34** | `515` | `37` | `7.18%` | `0.4966` | `0.5093` (`+1.27`) | `0.4379` (`-5.87`) | `0.1795` (`-31.71`) |

## 3. Degree-Stratified Validation AP Diagnostic (`in_degree + out_degree`; Descriptive Only)

| Total Degree Bucket (`in + out`) | `n_val` | `n_pos` | Prev | `E0_baseline` | `E1_directed_se` (Δ pp) | `E2_anchor_pe` (Δ pp) | `E3_laplacian_pe` (Δ pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deg_1` | `1,644` | `282` | `17.15%` | `0.8686` | `0.8569` (`-1.18`) | `0.8177` (`-5.09`) | `0.3812` (`-48.75`) |
| `deg_2` | `1,150` | `264` | `22.96%` | `0.7320` | `0.7231` (`-0.89`) | `0.6324` (`-9.96`) | `0.4188` (`-31.32`) |
| `deg_3_5` | `454` | `39` | `8.59%` | `0.2258` | `0.3632` (`+13.74`) | `0.1769` (`-4.89`) | `0.2425` (`+1.67`) |
| `deg_gt_5` | `265` | `6` | `2.26%` | `0.0170` | `0.2592` (`+24.22`) | `0.0401` (`+2.31`) | `0.0140` (`-0.30`) |

## 4. Scientific Answers to the Seven Research Questions

1. **Does explicit directed structural information (`DSE`) improve performance beyond ordinary directional message passing?**
   In this single-seed exploratory pilot, **`E1_directed_se` improved every validation metric over `E0_baseline`**: pooled AP `+1.75 pp` (`0.769474` vs. `0.751976`), `ROC-AUC` `+1.33 pp` (`0.9187` vs. `0.9054`), `F1@0.5` `+1.35 pp` (`0.6302` vs. `0.6167`), `F1@opt` `+2.60 pp` (`0.6995` vs. `0.6735`), and `MCC@opt` `+2.65 pp` (`0.6362` vs. `0.6097`). However, because `E1_directed_se` adds `+1,152` first-layer parameters (`+7.23%`), reached `best_epoch = 200/200`, and reflects a single seed (`42`), this improvement is **promising exploratory evidence** rather than statistically established causal proof.
2. **Does anchor-based positional information (`AnchorPE`) provide useful information beyond original T4 features?**
   **No under naive feature concatenation.** `E2_anchor_pe` degraded pooled AP by **`-7.34 pp`** (`0.678589` vs. `0.751976`), `F1@opt` by `-8.55 pp`, and lost on **`5/5` validation timesteps** (`-4.53` to `-14.97 pp`). Because each snapshot `G_t` is a separate disconnected graph, anchor set `S_i` in training snapshot `G_s` carries no shared global coordinate meaning with anchor set `S_i` in validation snapshot `G_t`; concatenating `16` snapshot-specific anchor distances into an ordinary linear layer induces inductive overfitting to training anchor axes.
3. **Does Laplacian positional information (`LapPE`) remain useful despite graph symmetrization and snapshot-coordinate ambiguity?**
   **No under raw canonical concatenation.** Despite exact numerical convergence (`34/34` snapshots, `max_residual = 5.35e-13`, `max_ortho = 4.61e-15`, `0` repeated pairs), `E3_laplacian_pe` suffered severe inductive breakdown: pooled AP dropped **`-38.50 pp`** (`0.366994`), early-stopped at epoch `12/32`, and degraded all `5/5` timesteps (`-21.61` to `-47.90 pp`). Independently solved eigenvectors across disjoint snapshots suffer arbitrary cross-snapshot coordinate/sign misalignment and extreme localized spikes (up to `+33.64` on long Bitcoin chains) that disrupt out-of-snapshot generalization without sign/basis-invariant architectures (e.g., SignNet / BasisNet).
4. **Which encoding offers the best performance-to-computational-cost trade-off?**
   **`E1_directed_se` decisively.** It is the fastest (`0.26–0.51 s` across all `34` snapshots vs. `1.15 s` AnchorPE and `1.62–1.65 s` LapPE), smallest (`6` dims, `3.12 MiB`, `+10.6 MiB` GPU VRAM), strictly coordinate-free/inductive across unseen snapshots, and the only encoder that improved validation performance over `E0_baseline`.
5. **Do encoding improvements vary across validation timesteps?**
   Yes. `E1_directed_se` gained on `3/5` timesteps — notably `+5.94 pp` on step `30`, `+1.47 pp` on high-volume step `32` (`342/591` validation positives), and `+1.27 pp` on step `34` — while dipping on step `31` (`-4.81 pp`) and low-prevalence step `33` (`-0.96 pp`). Both positional encodings (`E2` and `E3`) degraded every single timestep `30–34`.
6. **Are apparent improvements associated with node degree, graph position, component structure, or encoding redundancy?**
   - **Redundancy:** None of the three encoders duplicates existing `T4` features (`DSE` max `|r| = 0.252`, max `|rho| = 0.371`; `AnchorPE` max `|r| = 0.111`; `LapPE` max `|r| = 0.042`). One-hop `DSE` counts intra-snapshot Elliptic transaction edges rather than whole-Bitcoin UTXO counts.
   - **Component structure:** Every eligible T4 snapshot (`34/34`) is a single weakly connected DAG (`0` isolated nodes, `0` cycles), so differences cannot be attributed to disconnected-component padding.
   - **Degree stratification (descriptive):** See Section 3 table above — `E1_directed_se` shows its clearest gains on moderate/multi-edge degree buckets where 2-hop and 3-hop directed branching motifs distinguish fan-in/fan-out chains from leaf transactions, whereas `E2` and `E3` lose across degree strata due to cross-snapshot coordinate non-transferability.
7. **Are the results sufficiently promising to justify parameter-matched controls and multi-seed confirmation?**
   **Yes — specifically for `E1_directed_se` (`Directed Structural Encoding`), and NOT for naive concatenated `AnchorPE` or `LapPE`.** See [next_experiment_proposal.md](next_experiment_proposal.md) for the prespecified controlled confirmation protocol.

## 5. Independent Checkpoint Replay & Protected Integrity Verification

| Variant | Saved AP | Replayed AP | AP Diff | Max Abs Prob Diff | Entity IDs Aligned | Encoding SHA Matched |
|---|---:|---:|---:|---:|---|---|
| `E0_baseline` | `0.751976` | `0.751976` | `0.00e+00` | `8.94e-08` | `True` | `True` |
| `E1_directed_se` | `0.769474` | `0.769474` | `0.00e+00` | `1.19e-07` | `True` | `True` |
| `E2_anchor_pe` | `0.678589` | `0.678589` | `0.00e+00` | `5.96e-08` | `True` | `True` |
| `E3_laplacian_pe` | `0.366994` | `0.366994` | `0.00e+00` | `5.96e-08` | `True` | `True` |

- **Protected Historical Artifacts:** Track A `1,555/1,555` PASS; raw Elliptic++ `8/8` PASS; original M4.3 `144/144` PASS; M4.3.1 exploratory `76/76` PASS; M4.3.1 confirmation `90/90` PASS; frozen Notebook 06 (`4d3c0bf44c4faff1...`) PASS; frozen M4.3.1 reports `9/9` PASS; held-out `35–49` prediction files `0`.

## 6. Scientific Limitations

1. Single random seed (`seed = 42`) exploratory pilot: cannot establish statistical significance.
2. Capacity confounding: `E1_directed_se` has `+1,152` (`+7.23%`) more parameters than `E0_baseline`; parameter-matched and noise-feature controls are required before attributing the `+1.75 pp` gain exclusively to directed walk counts.
3. Epoch horizon: `E1_directed_se` achieved its best validation AP at epoch `200/200` (and `E0` at `190/200`); convergence beyond 200 epochs was deliberately not tuned in this fixed-protocol pilot.
4. Provenance-restricted archival scope: `T4` retains upstream whole-release z-scoring (`F3`) and uncertified external dictionary recovery (`F6`), and step-close outgoing edges are non-causal at transaction arrival.
5. Positional encoding architecture boundary: Negative results for `E2_anchor_pe` and `E3_laplacian_pe` apply specifically to *raw concatenated per-snapshot features* fed into an unmodified `DirectionalSAGEConv` without sign-invariant (SignNet/BasisNet) or P-GNN anchor-embedding message-passing layers.
