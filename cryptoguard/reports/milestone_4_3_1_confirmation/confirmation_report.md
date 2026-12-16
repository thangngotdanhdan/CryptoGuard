# Milestone 4.3.1 — Multi-Seed A2 Confirmation Study Report

- **Generated (UTC):** `2026-12-15T13:34:17.012730+00:00`
- **Local Git Checkpoint SHA:** `c15cf4afc847b210a269bf6e44cbf04b633efee9`
- **Verified Production Source Closure (`46` files):** `e4cd84c4259f7eb7e63eb7e29dbb16abcacd35e5752186762875efa3595ace14`
- **Execution Status:** **`15 / 15` completed (`0` failed, `0` skipped, `0` held-out evaluations)**
- **Artifact Namespace:** `experiments/elliptic_pp/gnn/multi_aggr_confirmation/address_a2/<variant_id>/seed_<seed>/`
- **Non-Pooling Guarantee:** Zero historical seed-42 exploratory runs (`multi_aggr_ablation/`) or legacy PyG `SAGEConv` checkpoints were pooled into any statistic below.

## 1. Aggregate Confirmation Results (`n_val = 20,290`, `n_pos = 1,753`, prevalence `8.64%`)

| Variant | Params | Seed 42 AP | Seed 123 AP | Seed 2024 AP | Mean AP ± Std | Min / Max AP | Mean ROC-AUC | Mean F1@0.5 | Mean F1@opt | Mean Best/Total Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C2_sum_mean_max_logdeg` | `21,441` | `0.533959` | `0.563449` | `0.562780` | **`0.553396 ± 0.016837`** | `0.533959 / 0.563449` | `0.9100` | `0.4776` | `0.6364` | `78.3 / 98.3` |
| `V2s_sum_logdeg` | `10,817` | `0.535817` | `0.535647` | `0.527621` | **`0.533028 ± 0.004684`** | `0.527621 / 0.535817` | `0.8759` | `0.1633` | `0.6192` | `32.7 / 52.7` |
| `V2_sum_raw` | `10,817` | `0.528382` | `0.531831` | `0.532122` | **`0.530779 ± 0.002080`** | `0.528382 / 0.532122` | `0.8787` | `0.1906` | `0.6126` | `52.3 / 72.3` |
| `C1_mean_param_matched` | `21,527` | `0.529980` | `0.522712` | `0.529379` | **`0.527357 ± 0.004034`** | `0.522712 / 0.529980` | `0.9078` | `0.1997` | `0.6414` | `66.3 / 86.3` |
| `V1_mean` | `10,817` | `0.517820` | `0.525135` | `0.500651` | **`0.514535 ± 0.012569`** | `0.500651 / 0.525135` | `0.8981` | `0.0334` | `0.6195` | `53.3 / 73.3` |

> **Separately Qualified Historical Reference (Not Pooled / Not Re-Run):** Historical single-seed `M4.3 Dir-GraphSAGE MEAN` (`direction_mode="separate"`, `16,129` params) achieved pooled validation AP **`0.771109`** on the same `A2` cohort. Incoming-only models evaluated here remain substantially below bidirectional message passing; none of the incoming variants should be described as the strongest overall `A2` architecture.

## 2. Prespecified Paired Comparisons (Matched Seeds `42, 123, 2024`)

| Comparison | Tier | Seed 42 (pp) | Seed 123 (pp) | Seed 2024 (pp) | Mean ± Std (pp) | Favorable Seeds (A vs B) | Mean ΔROC-AUC (pp) | Mean ΔF1@opt (pp) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `Delta_1`: LogSUM vs MEAN h=64 | primary | `+1.80` | `+1.05` | `+2.70` | **`+1.85 ± 0.82`** | `3/3 vs 0/3` | `-2.22` | `-0.02` |
| `Delta_2`: LogSUM vs Raw SUM | primary | `+0.74` | `+0.38` | `-0.45` | **`+0.22 ± 0.61`** | `2/3 vs 1/3` | `-0.28` | `+0.66` |
| `Delta_3`: Log Triple vs LogSUM | secondary | `-0.19` | `+2.78` | `+3.52` | **`+2.04 ± 1.96`** | `2/3 vs 1/3` | `+3.41` | `+1.72` |
| `Delta_4`: Log Triple vs MEAN h=94 | secondary | `+0.40` | `+4.07` | `+3.34` | **`+2.60 ± 1.95`** | `3/3 vs 0/3` | `+0.22` | `-0.49` |

## 3. Per-Cutoff Validation AP Analysis (`steps 30–34`; Descriptive Only)

*(Pooled validation AP above remains the primary endpoint; per-cutoff unweighted averages are never substituted for pooled AP.)*

| Step | `n_val` | `n_pos` | Prev | `V1_mean` AP | `V2_sum_raw` AP | `V2s_sum_logdeg` AP | `C2` Triple AP | `C1` MEAN h=94 AP | LogSUM − MEAN (pp) | LogSUM − RawSUM (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **30** | `2,517` | `131` | `5.20%` | `0.3992 ± 0.0284` | `0.4504 ± 0.0157` | `0.4493 ± 0.0044` | `0.4106 ± 0.0175` | `0.3773 ± 0.0024` | `+5.01` | `-0.12` |
| **31** | `4,284` | `139` | `3.24%` | `0.2130 ± 0.0533` | `0.2425 ± 0.0202` | `0.2323 ± 0.0057` | `0.2648 ± 0.0353` | `0.2306 ± 0.0261` | `+1.94` | `-1.02` |
| **32** | `4,487` | `764` | `17.03%` | `0.4780 ± 0.0226` | `0.4626 ± 0.0070` | `0.4628 ± 0.0134` | `0.4975 ± 0.0294` | `0.5088 ± 0.0169` | `-1.52` | `+0.03` |
| **33** | `5,430` | `271` | `4.99%` | `0.7534 ± 0.0322` | `0.8216 ± 0.0033` | `0.8275 ± 0.0023` | `0.8213 ± 0.0049` | `0.7461 ± 0.0303` | `+7.41` | `+0.59` |
| **34** | `3,572` | `448` | `12.54%` | `0.7166 ± 0.0150` | `0.7160 ± 0.0094` | `0.7217 ± 0.0024` | `0.7281 ± 0.0038` | `0.7236 ± 0.0070` | `+0.51` | `+0.58` |

- **Step-33 Degree-Shift Concentration Context:** Step `33` contains `3,093 / 3,355` (`92.19%`) of all validation targets exceeding the first-hop training fanout of `15` (`56.96%` of step `33`'s `5,430` targets). On step `33`, `LogSUM` (`0.8275 ± 0.0023`) differs from `MEAN h=64` (`0.7534`) by **`+7.41 pp`** and from `Raw SUM` (`0.8216`) by **`+0.59 pp`**.

## 4. Scientific Assessment of the Five Prespecified Questions

1. **Does `LogSUM` consistently outperform `MEAN h=64`?**
   `V2s_sum_logdeg` (`0.533028 ± 0.004684`) outperformed equally parameterized `V1_mean` (`0.514535 ± 0.012569`) on **`3/3` seeds** with mean paired `Delta_1 = +1.85 ± 0.82 pp` AP. However, on secondary metrics `V1_mean` achieved higher mean `ROC-AUC` (`0.8981` vs. `0.8759`, `Delta = -2.22 pp`) and comparable `F1@opt` (`0.6195` vs. `0.6192`, `Delta = -0.02 pp`), so the choice depends on whether ranking precision (`AP`) or global ranking (`ROC-AUC`) is prioritized.
2. **Does `LogSUM` consistently outperform `Raw SUM`?**
   `V2s_sum_logdeg` vs. `V2_sum_raw` (`0.530779 ± 0.002080`) yielded `Delta_2 = +0.22 ± 0.61 pp` AP across **`2/3` seeds** (favoring `LogSUM` on `2/3` and `Raw SUM` on `1/3`), substantially smaller and less uniform than the single-seed exploratory gap (`+1.86 pp`). Thus, `log_deg` scaling (`SUM / ln(deg + 2)`) is NOT confirmed as a large or universally dominant improvement over raw `SUM` across seeds on pooled AP, though its per-cutoff behavior (especially step `33`) warrants descriptive inspection.
3. **Does triple aggregation (`LogSUM + MEAN + MAX`) improve over standalone `LogSUM`?**
   `C2_sum_mean_max_logdeg` (`0.553396 ± 0.016837`, `21,441` params) vs. standalone `V2s_sum_logdeg` (`10,817` params) produced `Delta_3 = +2.04 ± 1.96 pp` AP (`2/3` favoring triple vs. `1/3` favoring standalone `LogSUM`), alongside `+3.41 pp` higher mean `ROC-AUC` (`0.9100` vs. `0.8759`) and `+1.72 pp` higher mean `F1@opt` (`0.6364` vs. `0.6192`). Notably, `seed_42` (`-0.19 pp`, early-stopped at epoch `44/64`) was the lone seed where triple did not beat standalone `LogSUM`, whereas seeds `123` (`+2.78 pp`, best epoch `99`) and `2024` (`+3.52 pp`, best epoch `92`) both exceeded `0.562` AP — directly revising the single-seed exploratory impression that `MEAN` and `MAX` weakened `LogSUM`. Because `C2` has `~2×` the parameters of `V2s`, `Delta_3` combines aggregator diversity with added capacity and shows substantial seed variance (`std = 1.96 pp`).
4. **Does increasing `MEAN` capacity explain observed differences?**
   No — not for pooled validation AP. Doubling `MEAN` width (`C1_mean_param_matched`, `h=94`, `21,527` params) raised mean pooled AP by `+1.28 pp` over `V1_mean` (`0.527357 ± 0.004034` vs. `0.514535 ± 0.012569`) and yielded the highest mean `F1@opt` (`0.6414`) and strong `ROC-AUC` (`0.9078`), yet still trailed parameter-matched `C2` on **`3/3` seeds** with `Delta_4` (`Log Triple − MEAN h=94`) `= +2.60 ± 1.95 pp` (`+0.40`, `+4.07`, `+3.34 pp`) and trailed standalone `LogSUM` (`10,817` params) by `-0.57 pp` on pooled AP. On degree-shifted step `33`, `C1_mean_param_matched` (`0.7461 ± 0.0303`) did not improve over `V1_mean` (`0.7534 ± 0.0322`), remaining `~7.5 pp` below all `SUM`-containing variants.
5. **Does aggregator performance vary substantially across validation cutoffs?**
   Yes — per-cutoff AP varies sharply across `steps 30–34` alongside changing class prevalence (`3.24%` in step `31` to `17.03%` in step `32`) and incoming degree distributions (step `33` concentrates `92.19%` of validation targets exceeding fanout `15`). Descriptively, `SUM`-containing variants (`V2_sum_raw`, `V2s_sum_logdeg`, `C2`) outperform `MEAN` variants by `+6.8` to `+7.4 pp` on step `33` (`0.821–0.827` vs. `0.746–0.753`) with ~6–13× lower seed standard deviation (`0.0023–0.0049` vs. `0.0303–0.0322`), whereas standalone `SUM` variants trail `MEAN` on high-prevalence step `32` (`0.463` vs. `0.478–0.509`), where `C2` (`0.4975`) recovers most of the `MEAN` advantage. Per-cutoff differences remain descriptive diagnostics, not causal proof.

## 5. Resource Usage, Replay, & Protected Artifact Integrity

- **Total Confirmation Wall Time (`15` runs):** `4613.9 s` (`76.90 min`); peak CUDA VRAM across all `15` runs: `1526.9 MiB` (RTX 4060 `8 GiB`, zero OOM events).
- **Checkpoint Replay:** `15 / 15` checkpoints replayed with exact alignment (`max_abs_prob_diff = 5.96e-08`, `max_ap_diff = 6.68e-07`).
- **Protected Historical Artifacts:** Track A `1,555/1,555`, Elliptic++ raw `8/8`, original M4.3 `144/144`, untouched legacy M4.3.1 exploratory `76/76` (`19` dirs), `0` held-out (`35–49`) files.

## 6. Scientific Limitations

1. **Three-Seed Scope:** With `n = 3` random seeds on a single validation partition (`steps 30–34`), these results cannot establish formal statistical significance or general superiority across independent datasets.
2. **Repeated Validation Evaluation:** Evaluating multiple architectures on the same `steps 30–34` validation cohort is not independent held-out confirmation (`steps 35–49` remain untouched).
3. **Sampled-Train vs. Exact-Val Degree Semantics:** `SUM / ln(deg_supplied + 2)` remains a degree-dependent attenuation heuristic; magnitude attenuation does not establish optimization stability or eliminate sampling-induced distribution shift.
4. **Track B Archival & Step-Close Scope:** `A2` operates on discrete ~fortnightly step-close snapshots with train-window (`1–29`) scaling and projected co-occurrence edges (`O(n_in × n_out)`), not real-time transaction-arrival scoring.
5. **Incoming-Only Scope:** Historical `M4.3 Dir-GraphSAGE MEAN` (`0.771109`) remains substantially higher in AP than all incoming-only variants evaluated here.
