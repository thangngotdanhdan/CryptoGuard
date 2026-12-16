# CryptoGuard — Milestone 4.3.1 Final Summary & Freeze Decision

- **Freeze Status:** **COMPLETE AND FROZEN** (independent scientific verification: **PASSED**)
- **Freeze Timestamp (UTC):** `2026-12-16T10:51:49.271435+00:00`
- **Local Git Checkpoint SHA:** `c15cf4afc847b210a269bf6e44cbf04b633efee9` (`feat(gnn): checkpoint reviewed multi-aggregator GraphSAGE and confirmation runner`)
- **Verified Production Source Closure (`46` files):** `e4cd84c4259f7eb7e63eb7e29dbb16abcacd35e5752186762875efa3595ace14`
- **Experimental Inventory Covered:** **`34` runs total** — `19` preserved exploratory single-seed runs (`10` Transaction `T4` + `9` Address `A2`, `76/76` SHA-256 verified, `legacy_exploratory_unhardened`) + `15` prespecified multi-seed Address `A2` confirmation runs (`5` incoming variants × `3` seeds `42, 123, 2024`, `90/90` SHA-256 verified, `15/15` checkpoints replayed at `max_abs_prob_diff = 5.96e-08`, `max_ap_diff = 6.68e-07`).
- **Held-Out Test Protection:** **Held-out steps `35–49` remain strictly unevaluated** (`test_set_evaluated = false` across all runs; `0` held-out prediction files exist).
- **Notebook 06 Preservation:** [../../notebooks/06_elliptic_pp_homogeneous_gnn.ipynb](../../notebooks/06_elliptic_pp_homogeneous_gnn.ipynb) preserved untouched (`27` cells, `14/14` clean sequential code cells, `0` errors, `10` PNG figures, SHA-256 `4d3c0bf44c4faff194253c3dbc8ed28b846ddb5046d543bb2410f44b921a30f6`).
- **Freeze Manifest:** [milestone_4_3_1_freeze_manifest.json](milestone_4_3_1_freeze_manifest.json)

---

## 1. Strict Separation: Historical Bidirectional Reference vs. Multi-Seed Incoming Confirmation

| Study Scope | Direction Policy | Seeds | Task / Cohort | Validation AP | Status / Pooling Rule |
|---|---|---|---:|---:|---|
| **Historical M4.3 Reference (`M43_dir_mean`)** | Bidirectional (`separate`, `16,129` params on `A2`; `15,937` on `T4`) | `1` (`42`) | `A2` (`20,290`) / `T4` (`3,513`) | **`0.771109`** (`A2`) / **`0.751979`** (`T4`) | Separately qualified single-seed historical reference; **never pooled** into confirmation stats |
| **Exploratory Multi-Aggr Screening (`multi_aggr_ablation/`)** | `18` incoming + `1` bidirectional `C3` (`T4`) | `1` (legacy default `42`) | `10` `T4` + `9` `A2` runs | `T4`: `0.2938–0.7444`; `A2`: `0.5005–0.5489` | Untouched exploratory archive (`76/76` hashes); **never pooled** into confirmation stats |
| **Prespecified Multi-Seed Confirmation (`multi_aggr_confirmation/`)** | Incoming-only (`5` variants, unified `MultiAggrGraphSAGE`) | `3` (`42, 123, 2024`) | `A2` (`20,290` targets, `1,753` illicit) | **`0.514535` – `0.553396`** (mean across `3` seeds) | Primary confirmation benchmark (`15/15` verified & replayed) |

---

## 2. Independently Verified Multi-Seed Confirmation Results (Address `A2`, Incoming-Only)

### Per-Variant Aggregate Statistics (`3` Seeds; Non-Pooled)

| Variant | Params | Seed 42 AP | Seed 123 AP | Seed 2024 AP | Mean AP ± Std | Mean ROC-AUC | Mean F1@0.5 | Mean F1@opt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C2_sum_mean_max_logdeg` | `21,441` | `0.533959` | `0.563449` | `0.562780` | **`0.553396 ± 0.016837`** | `0.9100` | `0.4776` | `0.6364` |
| `V2s_sum_logdeg` | `10,817` | `0.535817` | `0.535647` | `0.527621` | **`0.533028 ± 0.004684`** | `0.8759` | `0.1633` | `0.6192` |
| `V2_sum_raw` | `10,817` | `0.528382` | `0.531831` | `0.532122` | **`0.530779 ± 0.002080`** | `0.8787` | `0.1906` | `0.6126` |
| `C1_mean_param_matched` | `21,527` | `0.529980` | `0.522712` | `0.529379` | **`0.527357 ± 0.004034`** | `0.9078` | `0.1997` | `0.6414` |
| `V1_mean` | `10,817` | `0.517820` | `0.525135` | `0.500651` | **`0.514535 ± 0.012569`** | `0.8981` | `0.0334` | `0.6195` |

### Prespecified Paired Contrasts (Matched Seeds `42, 123, 2024`)

| Comparison | Tier | Seed 42 (pp) | Seed 123 (pp) | Seed 2024 (pp) | Mean ± Std (pp) | Seeds Favoring A | Mean ΔROC-AUC (pp) | Mean ΔF1@opt (pp) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `Delta_1`: LogSUM vs MEAN h=64 | primary | `+1.80` | `+1.05` | `+2.70` | **`+1.85 ± 0.82`** | `3/3` | `-2.22` | `-0.02` |
| `Delta_2`: LogSUM vs Raw SUM | primary | `+0.74` | `+0.38` | `-0.45` | **`+0.22 ± 0.61`** | `2/3` | `-0.28` | `+0.66` |
| `Delta_3`: Log Triple vs LogSUM | secondary | `-0.19` | `+2.78` | `+3.52` | **`+2.04 ± 1.96`** | `2/3` | `+3.41` | `+1.72` |
| `Delta_4`: Log Triple vs MEAN h=94 | secondary | `+0.40` | `+4.07` | `+3.34` | **`+2.60 ± 1.95`** | `3/3` | `+0.22` | `-0.49` |

### Per-Cutoff Validation AP & Verified Degree `> 15` Distribution (`steps 30–34`; Descriptive Only)

*(Pooled validation AP remains the primary endpoint; per-cutoff unweighted averages are never substituted for pooled AP. Verified validation target incoming degree `> 15` counts across steps `30–34`: **`25, 86, 113, 3093, 38`** — total `3,355 / 20,290 = 16.54%`, with `92.19%` concentrated in step `33`.)*

| Step | `n_val` | `n_pos` | Prev | Targets `deg > 15` | `V1_mean` AP | `V2_sum_raw` AP | `V2s_sum_logdeg` AP | `C2` Triple AP | `C1` MEAN h=94 AP | LogSUM − MEAN (pp) | LogSUM − RawSUM (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **30** | `2,517` | `131` | `5.20%` | `25` (`0.99%`) | `0.3992 ± 0.0284` | `0.4504 ± 0.0157` | `0.4493 ± 0.0044` | `0.4106 ± 0.0175` | `0.3773 ± 0.0024` | `+5.01` | `-0.12` |
| **31** | `4,284` | `139` | `3.24%` | `86` (`2.01%`) | `0.2130 ± 0.0533` | `0.2425 ± 0.0202` | `0.2323 ± 0.0057` | `0.2648 ± 0.0353` | `0.2306 ± 0.0261` | `+1.94` | `-1.02` |
| **32** | `4,487` | `764` | `17.03%` | `113` (`2.52%`) | `0.4780 ± 0.0226` | `0.4626 ± 0.0070` | `0.4628 ± 0.0134` | `0.4975 ± 0.0294` | `0.5088 ± 0.0169` | `-1.52` | `+0.03` |
| **33** | `5,430` | `271` | `4.99%` | `3,093` (`56.96%`) | `0.7534 ± 0.0322` | `0.8216 ± 0.0033` | `0.8275 ± 0.0023` | `0.8213 ± 0.0049` | `0.7461 ± 0.0303` | `+7.41` | `+0.59` |
| **34** | `3,572` | `448` | `12.54%` | `38` (`1.06%`) | `0.7166 ± 0.0150` | `0.7160 ± 0.0094` | `0.7217 ± 0.0024` | `0.7281 ± 0.0038` | `0.7236 ± 0.0070` | `+0.51` | `+0.58` |

---

## 3. Independently Verified Scientific Conclusions

1. **`LogSUM` vs. `MEAN h=64` (`Delta_1`):** Across all `3/3` matched seeds, `V2s_sum_logdeg` outperformed equally parameterized `V1_mean` on pooled AP (`+1.85 ± 0.82 pp`), while `V1_mean` achieved higher mean `ROC-AUC` (`0.8981` vs. `0.8759`, `-2.22 pp`) and matched `F1@opt` (`0.6195` vs. `0.6192`).
2. **`LogSUM` vs. `Raw SUM` (`Delta_2`):** Logarithmic degree scaling (`SUM / ln(deg_supplied + 2)`) was **not** confirmed as a large or universally dominant gain over raw `SUM` on pooled AP (`+0.22 ± 0.61 pp`; `2/3` seeds favoring `LogSUM`, `1/3` favoring `Raw SUM`), revising the single-seed exploratory impression (`+1.86 pp`). On step `33`, `LogSUM` modestly led `Raw SUM` (`+0.59 pp`, `0.8275` vs. `0.8216`).
3. **Triple Aggregation vs. Standalone `LogSUM` (`Delta_3`):** `C2_sum_mean_max_logdeg` (`21,441` params) achieved the highest mean pooled AP (`0.553396 ± 0.016837`) and highest mean `ROC-AUC` (`0.9100`), outperforming standalone `V2s_sum_logdeg` (`10,817` params) by `+2.04 ± 1.96 pp` (`2/3` seeds: `+2.78 pp` on seed `123`, `+3.52 pp` on seed `2024`, vs. `-0.19 pp` on early-stopped seed `42`), reversing the single-seed exploratory hypothesis that `MEAN`/`MAX` diluted `LogSUM`. Note that `Delta_3` combines aggregator diversity with `~2×` parameter capacity and shows higher seed variance.
4. **Capacity Control (`Delta_4`):** Doubling `MEAN` width (`C1_mean_param_matched`, `h=94`, `21,527` params) improved pooled AP over `V1_mean` (`+1.28 pp`) and achieved the highest mean `F1@opt` (`0.6414`), but trailed parameter-matched `C2` on `3/3` seeds (`+2.60 ± 1.95 pp`) and failed to improve step `33` (`0.7461` vs. `0.7534`).
5. **Cutoff Sensitivity (Descriptive Only):** Per-cutoff AP varies strongly across steps `30–34` alongside prevalence shifts (`3.24%` to `17.03%`) and step-`33` incoming degree shift (`3,093 / 3,355` targets `>15`). `SUM`-containing variants gained `+6.8` to `+7.4 pp` over `MEAN` on step `33` with `~6–13×` lower seed std, whereas standalone `SUM` trailed `MEAN` on high-prevalence step `32` (`0.463` vs. `0.478–0.509`), where `C2` (`0.4975`) retained most of the `MEAN` advantage.
6. **Transaction `T4` Exploratory Finding:** In single-seed `T4` screening, standalone `SUM` and incoming multi-aggregator variants collapsed (`AP = 0.2938–0.3974`), except `V6_sum_max_raw` (`0.6806`) and bidirectional `C3_dir_sum_mean_max_logdeg` (`0.7444`, still slightly below `M43_dir_mean` at `0.7520`).

---

## 4. Backbone Recommendation for Milestone 4.3.2 (Structural and Positional Encoding)

- **Recommended Primary Backbone:** **Directional GraphSAGE MEAN** (`direction_mode="separate"`). Bidirectional message passing delivered the largest observed validation gain across both tasks (`A2 AP = 0.771109` vs. `0.553396` best incoming confirmation mean; `T4 AP = 0.751979`), provides a clean, parameter-efficient baseline (`16,129` / `15,937` params), and avoids confounding positional-encoding gains with aggregator-scaling heuristics.
- **Retained Future Candidate:** **Multi-aggregation (`LogSUM` and `LogSUM + MEAN + MAX`)** is retained as a documented future candidate (e.g., to test bidirectional multi-aggregation or combine with positional encodings after establishing clean Directional GraphSAGE MEAN + PE baselines).

---

## 5. Protected Artifact Integrity & Remaining Scientific Limitations

- **Verified Integrity:** Track A `1,555/1,555` PASS; Elliptic++ raw CSVs `8/8` PASS; original M4.3 `144/144` (`18` manifests) PASS; untouched legacy M4.3.1 exploratory `76/76` (`19` dirs) PASS; confirmation runs `90/90` (`15` dirs) PASS; confirmation reports `8/8` PASS; Notebook 06 untouched (`4d3c0bf44c4faff1...`); total confirmation compute `4,613.9 s` (`76.90 min`), peak CUDA VRAM `1,526.9 MiB`.
- **Remaining Scientific Limitations:**
  1. Three random seeds (`n = 3`) on one validation split (`steps 30–34`) do not establish formal statistical significance or general superiority.
  2. Repeated validation evaluation on `steps 30–34` is not independent held-out confirmation; held-out `steps 35–49` remain unevaluated.
  3. `SUM / ln(deg_supplied + 2)` is a degree-attenuation heuristic under sampled-training (`fanouts = [15, 10]`) vs. exact-validation degree semantics, not demonstrated optimization stability.
  4. Track B `A2` operates on discrete ~fortnightly step-close snapshots with train-window (`1–29`) scaling and `O(n_in × n_out)` projected co-occurrence edges, not real-time transaction-arrival scoring.
  5. Confirmation experiments covered incoming-only `A2` variants; historical `M4.3 Dir-GraphSAGE MEAN` (`0.771109`) remains single-seed and separately qualified.

---

## 6. Selective Post-Confirmation Git Commit Proposal (Pending User Approval — NOT Staged/Committed/Pushed)

**Proposed Commit Message:**
`docs(gnn): freeze Milestone 4.3.1 confirmation results, Notebook 06 Section 22, and roadmap update`

**Proposed Explicit Allowlist (`12` files — `0` personal filesystem paths, `0` checkpoints/predictions/datasets):**
- `cryptoguard/docs/ROADMAP_DECISION_M4_1.md`
- `cryptoguard/notebooks/06_elliptic_pp_homogeneous_gnn.ipynb`
- `cryptoguard/reports/milestone_4_3_1_confirmation/checkpoint_replay_report.md`
- `cryptoguard/reports/milestone_4_3_1_confirmation/confirmation_artifact_manifest.json`
- `cryptoguard/reports/milestone_4_3_1_confirmation/confirmation_report.md`
- `cryptoguard/reports/milestone_4_3_1_confirmation/confirmation_results.csv`
- `cryptoguard/reports/milestone_4_3_1_confirmation/confirmation_summary.csv`
- `cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_manifest.json`
- `cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md`
- `cryptoguard/reports/milestone_4_3_1_confirmation/paired_comparisons.csv`
- `cryptoguard/reports/milestone_4_3_1_confirmation/per_cutoff_results.csv`
- `cryptoguard/reports/milestone_4_3_1_confirmation/resource_usage.csv`

**Explicitly Excluded (Do NOT stage or commit):**
- cryptoguard/experiments/elliptic_pp/gnn/multi_aggr_confirmation/ (model checkpoints, entity-level validation predictions, training histories)
- cryptoguard/experiments/elliptic_pp/gnn/multi_aggr_ablation/ (legacy exploratory checkpoints & predictions)
- cryptoguard/reports/milestone_4_3_1_remediation/second_remediation_report.md (contains personal local filesystem paths)
- cryptoguard/docs/permissions/ (private dataset permission correspondence)
- cryptoguard/data/raw/ and cryptoguard/data/processed/ (raw/processed datasets)
- Unrelated working-tree modifications/untracked artifacts outside Milestone 4.3.1 (e.g., Track A / M4.1–M4.3 docs/scripts/tests, README.md, stray files)
