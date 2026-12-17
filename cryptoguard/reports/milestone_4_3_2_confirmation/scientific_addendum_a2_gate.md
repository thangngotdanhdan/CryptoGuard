# Milestone 4.3.2 — T4 Scientific Addendum & Notebook 07 Correction Record (A2 Extension Gate)

- **Generated (UTC):** `2026-12-16T16:51:00+00:00`
- **Purpose:** Transparently record the non-blocking scientific reporting corrections requested after the independent Codex review (`PASS WITH NON-BLOCKING LIMITATIONS — READY FOR A2 EXTENSION`), without modifying any original T4 confirmation experimental artifacts, metrics, or the historical integrity manifest (`confirmation_artifact_manifest.json`).

---

## 1. Preservation of Historical T4 Artifacts and Manifest

- **Untouched Experimental Artifacts:** All `30 / 30` T4 confirmation run directories (`180` files) and all `10` original report deliverables listed in `reports/milestone_4_3_2_confirmation/confirmation_artifact_manifest.json` remain byte-for-byte unchanged.
- **Preserved Historical T4 Source Fingerprint:** `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d` (recorded at T4 confirmation execution prior to the A2 cyclic diagnostic update in `directed_se.py` and `pipeline.py`).
- **Preserved Historical Notebook 07 Fingerprint in `confirmation_artifact_manifest.json`:** `d7a7330f4b1973b46e6dac8e429c22a3a22994399a5c80d500c68d3047d4b2da` (`1,200,671` bytes). That manifest record is deliberately left unedited as historical provenance for the pre-addendum snapshot.

---

## 2. Intentional Notebook 07 Reporting Correction

Only **Cell 18** (`### Scientific Interpretation & Confirmation Limitations` in Section 20) of `notebooks/07_elliptic_pp_structural_positional_encoding.ipynb` was edited, followed by a clean fresh-kernel re-execution (`19` cells, `9/9` code cells, `0` errors, `6` embedded PNG figures, zero retraining):

| Item | Previous Text / Value | Corrected Text / Value |
|---|---|---|
| `deg_3_5` favorable seeds vs. `C0` (Cell 18, bullet 3) | `4/5` against `C0` (narrative slip) | **`5/5` favorable seeds against both `C0` and `C3`** (matches `degree_stratified_results.csv`: `favorable_vs_c0_seeds = 5`, `favorable_vs_c3_seeds = 5`) |
| Notebook 07 SHA-256 | `d7a7330f4b1973b46e6dac8e429c22a3a22994399a5c80d500c68d3047d4b2da` (`1,200,671` bytes) | **`5b8658c25b920b055cff44f9cf8de925713aa5bde01b81014004fa18839f2e53`** (`1,201,753` bytes) |

---

## 3. Formal Scientific Qualifications Superseding Earlier Narrative Phrasing

The following six qualifications govern interpretation of both `confirmation_report.md` and Notebook 07 Section 20 (superseding any stronger informal phrasing in earlier narrative prose while preserving all exact numerical results unchanged):

1. **Observed Seed Dispersion vs. Proven Stability:** Across the five confirmation seeds, `C1_dir_dse` exhibited **lower observed seed dispersion** (`std = 0.0116` vs. `0.1461` for `C0`), not proven optimization stability.
2. **Tested Controls vs. Exhaustive Causal Elimination:** `C1_dir_dse` outperformed the tested wider baseline (`C2_dir_param_matched`, `h=67`, `+1.16%` more parameters) on `5/5` seeds and outperformed the tested exact-shape noise control (`C3_dir_noise_control`) on `5/5` seeds, **without ruling out every alternative explanation** (e.g., input-feature interactions, regularization, or initialization geometry).
3. **Architecture Contrast vs. Inherent Requirement:** DSE benefited the tested directional architecture (`C1` vs. `C0`) and performed poorly in the tested self-only architecture (`C5` vs. `C4`). **This does not establish that DSE inherently requires message passing**, particularly given early-stopping plateaus in `C0/seed=2024`, `C2/seed=42`, and `4/5` `C5` seeds under `patience = 20`. `Delta 5` remains a strictly descriptive interaction.
4. **Post-Hoc Four-Seed Sensitivity Analyses:** Any four-seed sensitivity calculations excluding single-seed early-stopping plateaus (`C0/seed=2024`, `C2/seed=42`) are explicitly **post-hoc**. All primary statistics retain all five prespecified seeds.
5. **Unverified Convergence Beyond 200 Epochs:** All five `C1_dir_dse` runs and all five `C3_dir_noise_control` runs reached their best validation AP at epoch `200/200`; full convergence beyond the frozen 200-epoch budget has not been established.
6. **Single Reused Validation Cohort:** Five random seeds evaluated on one reused validation cohort (`steps 30–34`, `n_val = 3,513`, `n_pos = 591`) quantify optimization seed dispersion on that split and **do not establish independent out-of-sample generalization**. Held-out steps `35–49` remain strictly unevaluated.
