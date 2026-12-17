# Milestone 4.3.2 — Freeze Proposal (Pending Final Independent Scientific Acceptance)

- **Generated (UTC):** `2026-12-16T20:14:00+00:00`
- **Current Milestone Status:** **SUPERSEDED BY FINAL FREEZE — SEE `milestone_4_3_2_freeze_summary.md` AND `milestone_4_3_2_freeze_manifest.json`** *(historical pre-freeze proposal retained for provenance; Codex independent review subsequently approved Milestone 4.3.2 for freezing).*
- **Held-Out Test Partition (`steps 35–49`):** Excluded from all experimental participation across all Milestone 4.3.2 studies (`test_set_evaluated = False`, `0` test artifacts; the shared dataset loader physically reads the full Elliptic++ CSV tables during ingestion and filters out `steps 35–49` prior to graph construction, encoding, preprocessing, training, and evaluation).

---

## 1. Completed Scope of Milestone 4.3.2

Milestone 4.3.2 systematically evaluated Structural and Positional Encodings (DSE, AnchorPE, LapPE) on the Elliptic++ Track B benchmark across three gated stages:

1. **Stage 1 — Transaction T4 Pilot (`4` runs, seed `42`; independently verified):**
   - `E0_baseline` (`0.751976`), `E1_directed_se` (`0.769474`, `+1.75 pp`), `E2_anchor_pe` (`0.678589`, `−7.34 pp`), `E3_laplacian_pe` (`0.366994`, `−38.50 pp`).
   - Established empirical justification to advance DSE while shelving AnchorPE and LapPE for Milestone 4.3.2.
2. **Stage 2 — Transaction T4 Controlled Multi-Seed DSE Confirmation (`30` runs, `6` configs × `5` seeds; independently reviewed: `PASS WITH NON-BLOCKING LIMITATIONS`):**
   - `C1_dir_dse`: `0.759600 ± 0.011583` AP vs. `C0_dir_baseline` (`0.675614 ± 0.146087`; `+8.40 ± 14.97 pp`, `4/5` favorable, median `+2.62 pp`), `C2_dir_param_matched` (`+10.12 ± 16.70 pp`, `5/5`), and `C3_dir_noise_control` (`+4.39 ± 1.44 pp`, `5/5`).
   - All non-blocking review corrections were applied transparently via Notebook 07 Cell 18 and `reports/milestone_4_3_2_confirmation/scientific_addendum_a2_gate.md`.
3. **Stage 3 — Address A2 Cutoff-Specific DSE Extension (`9` runs, `3` configs × `3` seeds; `9/9` preflight passed, `9/9` completed & replayed):**
   - `A2_C1_dir_dse`: **`0.858349 ± 0.012897`** AP vs. `A2_C0_dir_baseline` (`0.775562 ± 0.004736`; **`+8.28 ± 1.72 pp`**, `3/3` favorable) and `A2_C2_dir_noise_control` (`0.740338 ± 0.017223`; **`+11.80 ± 2.97 pp`**, `3/3` favorable).
   - `9 / 9` checkpoints replayed with `max_abs_prob_diff = 1.490 × 10^-7`, `max_ap_diff = 6.552 × 10^-7`, `54 / 54` artifact hashes verified, `407 / 407` full pytest suite passed, Ruff clean, zero `adj @ adj` adjacency powers on the A2 encoding path.

---

## 2. Proposed Freeze Artifacts & Provenance Closure

Upon explicit user approval following final independent scientific review, Milestone 4.3.2 can be formally frozen with:

- **Production Code Closure (A2 13-file fingerprint `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`; historical T4 12-file fingerprint `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d` preserved):**
  - `src/cryptoguard/graph/encodings/{__init__,directed_se,anchor_pe,laplacian_pe,pipeline}.py`
  - `scripts/{run_t4_encoding_pilot,run_t4_dse_confirmation,run_a2_dse_confirmation}.py`
  - `tests/{test_structural_positional_encodings,test_dse_confirmation,test_a2_dse_extension}.py`
- **Experimental Run Artifacts (kept out of Git per repository policy; hashed locally in manifests):**
  - `4` T4 pilot runs (`24` files) — `reports/milestone_4_3_2/pilot_artifact_manifest.json`
  - `30` T4 confirmation runs (`180` files) — `reports/milestone_4_3_2_confirmation/confirmation_artifact_manifest.json`
  - `9` A2 confirmation runs (`54` files) — `reports/milestone_4_3_2_a2/a2_confirmation_artifact_manifest.json`
- **Reports & Notebook:**
  - `reports/milestone_4_3_2/`, `reports/milestone_4_3_2_confirmation/`, `reports/milestone_4_3_2_a2/`
  - `notebooks/07_elliptic_pp_structural_positional_encoding.ipynb` (complete T4 pilot + T4 confirmation + A2 confirmation, dynamically loaded, fresh-kernel executed, `0` errors)

---

## 3. Recommended Next Milestone Direction (Conditional on Freeze Approval)

- **Advance to Milestone 4.4 (Heterogeneous GNNs on Elliptic++)**, evaluating message passing over native typed relations (`AddrTx`, `TxAddr`, `TxTx`) without discarding transaction-address bipartite structure.
- **Retain Directed Structural Encoding (`DSE`) as an optional, cutoff-consistent structural feature module** for controlled ablation in Milestone 4.4, while keeping Track B strictly framed as an archival architecture-development benchmark and keeping held-out `steps 35–49` sealed until final benchmark evaluation.
- **Do NOT freeze Milestone 4.3.2, update the roadmap freeze status, or create Git commits until final independent scientific review passes and the user explicitly approves freezing.**
