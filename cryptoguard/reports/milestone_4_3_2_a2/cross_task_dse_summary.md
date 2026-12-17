# Milestone 4.3.2 — Cross-Task Directed Structural Encoding (DSE) Scientific Summary (T4 vs. A2)

- **Generated (UTC):** `2026-12-16T20:14:00+00:00`
- **Scope:** Comparative synthesis of the two independently verified Track B confirmation studies in Milestone 4.3.2 — Transaction T4 (`30` runs, `5` seeds) and Address A2 (`9` runs, `3` seeds).
- **Non-Pooling Policy:** Transaction T4 and Address A2 differ in entity type, graph topology, temporal aggregation, sampling regime, prevalence, and seed count. Validation AP scores are **never pooled** across tasks.

---

## 1. Side-by-Side Task & Experimental Comparison

| Dimension | Transaction T4 Study (`reports/milestone_4_3_2_confirmation/`) | Address A2 Study (`reports/milestone_4_3_2_a2/`) |
|---|---|---|
| **Entity & Task** | Illicit transaction classification (`18` provenance-restricted features) | Illicit address classification (`19` cutoff-consistent historical topology features) |
| **Graph Structure** | **Snapshot-isolated DAGs** (`34/34` acyclic; `0` closed walks) | **Cumulative historical-prefix cyclic graphs** (`34/34` cyclic; up to `81,539` Kahn residual nodes at `c=34` — upper bound on strict cycle membership) |
| **DSE Walk Semantics** | Finite directed walks in isolated DAG snapshot `G_t` (`max walk = 752`) | Directed walks **with cyclic multiplicity & revisits** in cumulative `G_{<= c}` (`max walk = 1,389,849`) |
| **Feature Dynamics** | Static per-snapshot node features & DSE | First-appearance 19d A2 features + **cutoff-dependent 6d DSE** (`31.81%–33.27%` of train nodes evolve as context) |
| **Training / Validation Protocol** | Full-batch training & exact snapshot validation (`n_val = 3,513`, `n_pos = 591`, `16.82%`) | Cutoff-pure mini-batch sampled training (`batch=1024`, `fanouts=[15,10]`) + exact 2-hop cutoff validation (`n_val = 20,290`, `n_pos = 1,753`, `8.64%`) |
| **Seeds & Run Count** | `5` seeds (`42, 123, 2024, 3407, 7777`), `6` variants (`30` runs) | `3` seeds (`42, 123, 2024`), `3` variants (`9` runs) |
| **Directional Baseline AP** | `C0`: `0.675614 ± 0.146087` *(median `0.741163`; includes seed-2024 plateau `0.4153`)* | `A2_C0`: **`0.775562 ± 0.004736`** *(tight across all 3 seeds; `0` plateaus)* |
| **Directional DSE AP** | `C1`: **`0.759600 ± 0.011583`** *(all 5 runs reached epoch `200/200`)* | `A2_C1`: **`0.858349 ± 0.012897`** *(all 3 runs early-stopped at `36–86` epochs)* |
| **Directional Noise Control AP** | `C3` (24d, `17,089` params): `0.715657 ± 0.013229` | `A2_C2` (25d, `17,281` params): `0.740338 ± 0.017223` |
| **Paired DSE − Baseline** | **`+8.40 ± 14.97 pp`** (`4/5` favorable; median `+2.62 pp`) | **`+8.28 ± 1.72 pp`** (`3/3` favorable; median `+8.67 pp`) |
| **Paired DSE − Noise Control** | **`+4.39 ± 1.44 pp`** (`5/5` favorable; median `+4.54 pp`) | **`+11.80 ± 2.97 pp`** (`3/3` favorable; median `+12.27 pp`) |
| **Per-Cutoff Consistency (`30–34`)** | `C1 > C0` on `5/5` mean cutoffs (`C1 > C3` on `5/5`) | `A2_C1 > A2_C0` on **`5/5` cutoffs (`15/15` pairs)**; `A2_C1 > A2_C2` on **`5/5` cutoffs (`14/15` pairs)** |
| **Early-Stopping Behavior (`max_epochs=200`, `patience=20`)** | Unverified beyond 200 for `C1` & `C3` (`10/10` reached `200/200`) | All `9/9` runs triggered early stopping before epoch `200` (`best_ep` `16–86`, `total_epochs` `36–106`; early stopping does not prove full optimization convergence) |

---

## 2. Direct Answers to the Seven Prespecified Scientific Questions

1. **Does DSE improve directional address classification?**
   **Yes — strongly and consistently across all three seeds on the `steps 30–34` validation cohort.** `A2_C1_dir_dse` achieved `0.858349 ± 0.012897` AP versus `0.775562 ± 0.004736` for `A2_C0_dir_baseline` (`Delta 1 = +8.28 ± 1.72 pp`, `3/3` favorable seeds, range `+6.40` to `+9.77 pp`), accompanied by `+2.26 pp` ROC-AUC, `+8.41 pp` F1@opt, and `+9.77 pp` MCC. Unlike T4 — where the large mean `+8.40 pp` gain over `C0` was heavily amplified by one baseline early-stopping plateau (`C0/seed=2024 = 0.4153`, leaving a `+2.62 pp` median gain) — A2 exhibits a **stable baseline (`std = 0.0047`)** and a genuinely large median gain (**`+8.67 pp`**).

2. **Does DSE outperform the exact-shape noise control?**
   **Yes — decisively (`3/3` favorable seeds, `Delta 2 = +11.80 ± 2.97 pp`).** Whereas fixed 6d standard-normal noise degraded `A2_C2_dir_noise_control` to `0.740338 ± 0.017223` (`−3.52 pp` below `A2_C0`), 6d cutoff-specific DSE rose `+8.28 pp` above `A2_C0` and `+11.80 pp` above `A2_C2`. This parallels T4 (`+4.39 ± 1.44 pp`, `5/5` seeds) while showing a wider observed separation against the exact-parameter noise control on A2; however, because no wider 19d A2 baseline was run and random noise differs in optimization geometry from structured features, this does not exhaustively rule out all capacity or regularization explanations.

3. **Are improvements consistent across seeds and validation cutoffs?**
   **Yes at the pooled and per-cutoff level; heterogeneous across fine-grained structural strata.** Across seeds, `A2_C1 > A2_C0` on `3/3` seeds and `A2_C1 > A2_C2` on `3/3` seeds. Across validation cutoffs (`steps 30–34`), `A2_C1` beat `A2_C0` in **`5/5` cutoffs (`15/15` seed-cutoff pairs)** and beat `A2_C2` in **`5/5` cutoffs (`14/15` pairs)**, with largest gains on steps 30 (`+22.36 pp`) and 31 (`+26.47 pp`). However, degree-stratified diagnostics reveal clear subgroup heterogeneity: DSE **underperformed** on sink-only addresses (`outgoing_degree == deg_0`: `−11.31 pp` vs. `C0`, `0/3` seeds) and intermediate 3-hop walk counts (`walk3_11_100`: `−3.17 pp`), and was near-neutral on targets with prior-step historical context (`+0.40 pp`).

4. **Does the advantage observed on T4 transfer to A2?**
   **Yes — in fact, the observed advantage over both a stable baseline and the exact-shape noise control is larger and more uniform on cumulative cyclic A2 graphs than on snapshot-isolated T4 DAGs** (median `Delta 1`: `+8.67 pp` on A2 vs. `+2.62 pp` on T4; mean `Delta 2` vs. noise: `+11.80 pp` on A2 vs. `+4.39 pp` on T4). Importantly, this demonstrates that iterative `log1p`-transformed directed walk counts remain empirically effective even when cumulative graphs contain pervasive directed cycles (`34/34` cutoffs cyclic, `max_walk = 1.39 × 10^6`).

5. **Does redundancy with the original 19 A2 features limit DSE usefulness?**
   **No — not at the pooled or per-cutoff level.** Although `dse_out_walk_1_log1p` correlated strongly in rank (`Spearman ρ = 0.9515`) with `hist_tx_as_input_count` and `dse_in_walk_1_log1p` correlated at `ρ = 0.7341` with `hist_tx_as_output_count`, DSE still delivered `+8.28 pp` over `A2_C0`. Three non-redundant properties distinguish DSE from the 19 first-appearance A2 features (without establishing which single factor is causal): (a) multi-hop `k = 2, 3` walk counts (`ρ = 0.38–0.80`), (b) projected unique-neighbor counts rather than transaction incidence counts, and (c) cutoff-evolving context DSE (changing for `31.81%–33.27%` of training addresses over time).

6. **Does DSE offer a favorable performance-to-computational-cost trade-off?**
   **Yes — strongly favorable in observed runtime and memory.** With `check_closed_walks=False` (zero `A @ A` matrix powers), building all 34 cumulative A2 DSE cutoffs took only **`31.85 s`** (`282.26 MiB` compact storage, cached once and reloaded via verified read-only mmap in `1.96 s`). Training added only `+1,152` parameters (`+7.1%`) and `+0.96 MiB` peak CUDA VRAM (`75.02` vs. `74.06 MiB`), while showing **`21.7%` lower observed total 3-seed training duration** (`2,478.8 s` vs. `3,164.4 s` for `A2_C0`) because `A2_C1` triggered validation-AP early stopping after fewer observed epochs on average (`60.0` vs. `84.0` under `patience = 20`).

7. **Should DSE be retained as a candidate for future heterogeneous GNN experiments?**
   **Yes — recommended as a prespecified, low-cost structural feature module candidate for Milestone 4.4 (Heterogeneous GNNs).** It should be retained with explicit scientific caveats: (a) keep cutoff-specific historical-prefix semantics for address/heterogeneous nodes (never static final-cutoff features), (b) test whether heterogeneous relation types (`AddrTx`, `TxAddr`, `TxTx`) subsume or complement projected DSE, and (c) inspect sink-only (`out_deg == 0`) address behavior where homogeneous projected DSE underperformed.

---

## 3. Preserved Epistemic Boundaries

- **Observed Gains vs. Causal Proof:** Both T4 and A2 studies establish strong, reproducible empirical validation AP gains over the tested directional baselines and exact-shape noise controls under frozen protocols. Neither study isolates every possible causal factor (e.g., 1-hop vs. 2/3-hop walk ablations, static vs. evolving context DSE ablation, or why `out_deg == 0` reversed on A2).
- **No Claim of Inherent Message-Passing Requirement:** Consistent with the T4 scientific addendum, we do **not** claim that DSE inherently requires message passing.
- **Archival Track B Framing & Held-Out Partition Exclusion:** Both studies evaluate a single reused validation partition (`steps 30–34`) on released Elliptic++ data. While the shared dataset loader physically reads the full Elliptic++ CSV tables (`steps 1–49`) during data ingestion, held-out `steps 35–49` records have zero experimental participation in graph construction, encoding, preprocessing, training, threshold selection, or evaluation (`0` test evaluations).
