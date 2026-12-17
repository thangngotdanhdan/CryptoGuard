# Research Roadmap Decision Record — Track A / Track B / Track C Reframing (Milestone 4.1)

**Decision Date (UTC):** `2026-12-09`
**Decision Status:** **ACTIVE (Provisional Roadmap)**
**Preserved Historical Records:** [../reports/milestone_3_9_2/feasibility_report.md](../reports/milestone_3_9_2/feasibility_report.md), [../reports/milestone_3_9_4/milestone_summary.md](../reports/milestone_3_9_4/milestone_summary.md), [../reports/track_a/freeze_decision.md](../reports/track_a/freeze_decision.md), and [TRACK_B_ROADMAP.md](TRACK_B_ROADMAP.md) are preserved unmodified as historical records.

---

## 1. Context & Rationale for Roadmap Update

At the close of Milestone 3.9.4, **Track A** (original Elliptic released-data archival validation benchmark) was formally frozen with `160` unique archived benchmark runs recomputed at `0.000e+00` maximum discrepancy, `1,555 / 1,555` protected historical artifacts verified, `312` passing unit tests, zero held-out (`35–49`) evaluation, and documented upstream temporal feature leakage (`F1–F11`).

The Milestone 3.9.2 feasibility study established two practical realities for full Bitcoin blockchain reconstruction:
1. **Unresolved third-party mapping and label usage permissions** (Benzik transaction crosswalk license `Unknown`, Elliptic++ joined-data rights unverified, original Elliptic `CC BY-NC-ND 4.0` non-redistribution terms).
2. **Hardware ceiling for full-scale ledger replay:** Full-scale Kondor ledger reconstruction (`~60 GB` compressed inputs + Parquet/DuckDB spill; `336 GB` RAM / `192` threads reported by Liang et al.) exceeds the local 16 GiB RAM / ~30 GiB free-disk laptop environment.

**Decision:** Rather than blocking all heterogeneous, temporal, and geometric graph machine learning research until institutional storage and mapping permissions are finalized, CryptoGuard++ adopts a **three-track research structure** that develops and evaluates advanced graph architectures on the official **Elliptic++** release first (**Track B**), while **deferring—not abandoning—full point-in-time blockchain reconstruction** (**Track C**).

---

## 2. Updated Three-Track Terminology

| Track | Official Name | Dataset & Scientific Scope | Temporal Leakage Status |
|---|---|---|---|
| **Track A** | **Original Elliptic Archival Validation Benchmark** | Frozen Milestone 1–3.8 tabular + homogeneous Euclidean GNN benchmark (`160` unique runs; `reports/track_a/`). | Confirmed upstream temporal leakage (`F1–F3`, `F5`); archival validation only. |
| **Track B** | **Elliptic++ Architecture Development & Archival Evaluation** | Active Milestone 4–5 research on the official Elliptic++ transaction + wallet/address heterogeneous graph (`git-disl/EllipticPlusPlus`). | **NOT leakage-free.** Inherits Track A transaction leakage (`F1–F3`), unverified extraction clocks on the 17 additional transaction features, whole-window/unverified address aggregations, and untimestamped `AddrAddr` projections. |
| **Track C** | **Leakage-Controlled Evaluation & Point-in-Time Reconstruction** | Deferred Milestone 6 work: Liang's reconstructed address features under an appropriate protocol, blockchain extraction pilot, point-in-time transaction & address reconstruction, causal heterogeneous graphs, and independent leakage audit. | Target track for leakage-controlled causal evaluation (planned, unimplemented). |

> **Critical Guardrail:** Track B results must **never** be described as leakage-free or prospective real-time detection performance. Track B evaluates architectural expressiveness, inductive biases, scalability, and heterogeneous/geometric modeling under explicit archival caveats.

---

## 3. Early Leakage-Controlled Evaluation Gate (Mandatory Before Extensive Tuning)

To avoid deferring all scientific validity checks until Milestone 6, CryptoGuard++ enforces an **early leakage-controlled evaluation gate** before extensive hyperparameter or curvature tuning in Milestones 4 and 5:

1. **Structural cutoff & prefix-invariance gate (active in M4.1):** Every cutoff-restricted graph view (`get_snapshot`, `get_historical_graph`, `get_temporal_sequence`) must exclude untimestamped `AddrAddr` projections by default, remap active nodes locally without future index leakage, and pass automated structural prefix-invariance tests.
2. **Feature-group sensitivity & control gate (M4.2–M4.4):** Before scaling heterogeneous or hyperbolic architectures, compare (a) full released features vs. explicitly flagged subsets (e.g., excluding known future-leaking `out_txs_degree` and `Aggregate_feature_37..72` successor aggregates), (b) `self_only` structural controls, and (c) candidate address split protocols (`first_appearance_cohort` vs. `strict_non_overlapping_window` vs. `temporal_observation`) on validation (`30–34`).
3. **Held-out reservation gate:** Keep the held-out test window (`time_step` `35–49`) strictly unscored throughout Track B architecture development.
4. **Early Liang reference check (before Milestone 5.4+):** Where licensing and compute permit, run an early sanity check on Liang's released reconstructed address features (under a documented cohort/cutoff protocol) before committing heavy compute to full-scale hyperbolic/mixed-curvature tuning.

---

## 4. Provisional Active Roadmap (Milestones 4–6)

> **Temporal Resolution Caveat:** This roadmap is **provisional** and subject to refinement based on the observed Elliptic++ temporal schema (49 discrete snapshots spaced ~2 weeks apart, each spanning `< 3` hours, with no verified intra-step timestamps and no timestamps on `AddrAddr`). Not every continuous-time temporal architecture (e.g., event-stream TGN/TGAT requiring sub-second event clocks) is directly feasible on discrete snapshot resolution without documented discrete-snapshot adaptations.

### Milestone 4 — Elliptic++ Graph Learning (Track B)
- **4.1:** Elliptic++ Integration and Temporal Data Audit (**COMPLETE** — `reports/milestone_4_1/`).
- **4.2:** Transaction and Address Tabular Baselines (**COMPLETE** — `reports/milestone_4_2/`, strictly separated protocols, train-only preprocessing).
- **4.3:** Homogeneous GNN Baselines (**COMPLETE** — `reports/milestone_4_3/`, transaction `T4` & address `A1`/`A2` homogeneous screening).
- **4.3.1:** Multi-Aggregator GraphSAGE Ablation & Multi-Seed Confirmation (**COMPLETE AND FROZEN — `2026-12-16`**; `19` exploratory runs + `15` multi-seed A2 confirmation runs; local Git checkpoint `c15cf4afc847b210a269bf6e44cbf04b633efee9`; source closure `e4cd84c4259f7eb7e63eb7e29dbb16abcacd35e5752186762875efa3595ace14`; freeze records in [../reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md](../reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md) and [../reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_manifest.json](../reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_manifest.json)).
- **4.3.2:** Structural and Positional Encoding (**COMPLETE AND FROZEN — `2026-12-17`**; `4` T4 pilot runs + `30` controlled T4 DSE confirmation runs + `9` controlled A2 DSE confirmation runs = `43` runs; historical T4 source fingerprint `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d`; A2 production source fingerprint `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`; **Directed Structural Encoding (`DSE`) retained as an optional structural encoding module**; freeze records in [../reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md](../reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md) and [../reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_manifest.json](../reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_manifest.json)).
- **4.4:** Heterogeneous GNNs — Temporal-Ready Heterogeneous Graph Construction & Native Typed Message Passing (**NEXT — READY**; verified PyG `HeteroData` pipelines, early leakage-control checks, and `DSE` retained as an optional structural encoding module).
- **4.5:** Relational GCN (R-GCN).
- **4.6:** Heterogeneous GraphSAGE.
- **4.7:** Heterogeneous Graph Transformer (HGT).
- **4.8:** Hybrid Models (heterogeneous graph embeddings + GBDTs with strict out-of-fold / leakage-checked embedding protocol).
- **4.9:** Multi-Task Learning (joint transaction + address prediction with separate task-specific masks).
- **4.10:** Temporal GNN (discrete-snapshot temporal architectures adapted to the 49-step schema).
- **4.11:** Controlled Static versus Temporal Comparison.

### Milestone 5 — Geometric Deep Learning (Track B)
- **5.1:** Graph Geometry and Hyperbolicity Analysis ($\delta$-hyperbolicity, sectional curvature proxies, hierarchy structure on Elliptic++).
- **5.2:** Hyperbolic Homogeneous GNN.
- **5.3:** Hyperbolic Heterogeneous GNN.
- **5.4:** Hyperbolic Temporal Heterogeneous GNN.
- **5.5:** Mixed-Curvature and Euclidean–Hyperbolic Models.

### Milestone 6 — Leakage-Controlled Evaluation (Track C)
- Evaluate Liang's reconstructed address features under an appropriate protocol.
- Revisit blockchain extraction feasibility (clearing mapping & label usage permissions + institutional storage/compute).
- Reconstruct point-in-time transaction features (`T18` core + explicit fee/coinbase policies).
- Reconstruct point-in-time address features (Policy B strict pre-transaction prefix state).
- Construct temporally valid heterogeneous graphs.
- Conduct an independent temporal leakage audit (Milestone 3.9.2 falsification test suite).
- Re-evaluate selected architectures from Milestones 4–5 (never assuming Track A/B rankings transfer automatically to Track C).

---

## 5. Addendum — Milestone 4.3.1 Freeze Decision (`2026-12-16`)

- **Status:** **COMPLETE AND FROZEN** following independent scientific verification PASS (`19` exploratory runs + `15` multi-seed A2 confirmation runs; `15/15` checkpoints independently replayed at `max_abs_prob_diff = 5.96e-08`; Notebook 06 preserved and verified cleanly; held-out test steps `35–49` remain **strictly unevaluated**).
- **Scope Separation:** Historical single-seed bidirectional `M4.3 Dir-GraphSAGE MEAN` (`direction_mode="separate"`, `AP = 0.771109` on `A2`, `0.751979` on `T4`) is strictly separated from the `15`-run multi-seed incoming-only `A2` confirmation study (`mean AP = 0.5145–0.5534` across seeds `42, 123, 2024`). Neither set is pooled with the other.
- **Verified A2 Validation Degree `>15` Counts (Steps `30–34`):** `25` (step `30`), `86` (step `31`), `113` (step `32`), `3,093` (step `33`), and `38` (step `34`) — totaling `3,355 / 20,290` (`16.54%`) validation targets exceeding the first-hop training fanout of `15` (`92.19%` concentrated in step `33`).
- **Backbone Decision for Milestone 4.3.2 (Structural and Positional Encoding):** Adopt **Directional GraphSAGE MEAN** (`direction_mode="separate"`) as the primary backbone for Milestone 4.3.2 because bidirectional message passing provides the largest observed validation gain on both `A2` and `T4`, while retaining multi-aggregation (`LogSUM`, `LogSUM + MEAN + MAX`) as a documented future candidate once bidirectional multi-seed baselines and positional encodings are established.

---

## 6. Addendum — Milestone 4.3.2 Freeze Decision (`2026-12-17`)

- **Status:** **COMPLETE AND FROZEN** following independent Codex scientific approval (`4` T4 pilot runs + `30` controlled T4 DSE confirmation runs + `9` controlled A2 DSE confirmation runs = **`43` runs**; `43/43` checkpoints independently replayed within float32 tolerance; Notebook 07 executed cleanly from a fresh kernel with `0` errors).
- **Independently Verified Cross-Task Results (Strictly Non-Pooled):**
  - **Transaction `T4` (`5` seeds `42, 123, 2024, 3407, 7777`, snapshot-isolated DAGs, `n_val = 3,513`, `n_pos = 591`):** `C1_dir_dse = 0.759600 ± 0.011583` AP vs. `C0_dir_baseline = 0.675614 ± 0.146087` (`Delta 1 = +8.40 ± 14.97 pp`, median `+2.62 pp`, `4/5` favorable), `C2_dir_param_matched = 0.658356 ± 0.160950` (`Delta 2 = +10.12 ± 16.70 pp`, `5/5`), and `C3_dir_noise_control = 0.715657 ± 0.013229` (`Delta 3 = +4.39 ± 1.44 pp`, `5/5`). AnchorPE (`0.678589`) and LapPE (`0.366994`) underperformed in the seed-42 pilot and were shelved for M4.3.2.
  - **Address `A2` (`3` seeds `42, 123, 2024`, cumulative cyclic historical-prefix graphs `c = 1..34`, `n_val = 20,290`, `n_pos = 1,753`):** `A2_C1_dir_dse = 0.858349 ± 0.012897` AP vs. `A2_C0_dir_baseline = 0.775562 ± 0.004736` (`Delta 1 = +8.28 ± 1.72 pp`, median `+8.67 pp`, `3/3` favorable) and exact-shape/exact-parameter `A2_C2_dir_noise_control = 0.740338 ± 0.017223` (`Delta 2 = +11.80 ± 2.97 pp`, median `+12.27 pp`, `3/3` favorable). Historical single-seed M4.3 `graphsage_dir` (`0.771109`) remains separately qualified and unpooled.
- **Scientific Qualifications Applied at Freeze (R01–R03 & Held-Out Distinction):**
  - **R01:** Cumulative A2 cyclic diagnostics (`2,372` at `c=1` → `81,539` at `c=34`) are **Kahn topological-peeling residual node counts** (cycle members plus downstream nodes reachable from cycles), which certify cyclic structure (`is_dag = False`) and upper-bound strict SCC cycle membership.
  - **R02:** All `9/9` A2 runs triggered validation-AP early stopping under `patience = 20` within the 200-epoch budget (`best_epoch` `16–86`, `total_epochs` `36–106`; `A2_C1` stopped after fewer observed epochs on average — `60.0` vs. `84.0` — lowering total 3-seed training duration by `21.7%`), without proving full optimization convergence.
  - **R03:** Observed DSE gains over the tested baselines and noise controls do not exhaustively rule out all capacity/regularization/initialization explanations (no wider 19d A2 baseline was evaluated), do not isolate which DSE sub-component drives gains, do not claim DSE inherently requires message passing, and treat subgroup patterns (including `out_deg == 0` underperformance and `same_step` vs. `prior_step` context contrasts) as strictly descriptive associations.
  - **Held-Out Partition Distinction:** While the shared `EllipticPlusPlusLoader` physically reads the full Elliptic++ CSV tables (`steps 1–49`) during dataset ingestion, all held-out `steps 35–49` records are excluded before graph construction, encoding, preprocessing, training, threshold selection, and evaluation (`test_set_evaluated = False`, `0` held-out artifacts).
- **Architectural Handoff to Milestone 4.4 (Heterogeneous GNNs):** Retain **Directed Structural Encoding (`DSE`)** as a low-cost, cutoff-consistent **optional structural encoding module** (`src/cryptoguard/graph/encodings/directed_se.py`), and advance to **Milestone 4.4 — Heterogeneous GNNs** on Elliptic++.
