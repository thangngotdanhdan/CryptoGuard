# Milestone 4.3.2 — Controlled Multi-Seed T4 DSE Confirmation Report

- **Generated (UTC):** `2026-12-16T15:58:38.267793+00:00`
- **Execution Status:** **`30 / 30` fresh runs completed (`Block 1: 20/20`, `Block 2: 10/10`, `0` failures, `0` held-out evaluations)**
- **Non-Pooling Guarantee:** Zero exploratory pilot runs (`structural_positional_encoding/`) were pooled into any statistic below (including `seed = 42`).
- **Source Closure Fingerprint:** `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d` | **DSE Feature SHA-256:** `c42e628e2b3b7c053d528602467f582b8564ff010da5d96047b8f579dd638c7f`
- **Protocol Status:** Prespecified in [confirmation_protocol.md](confirmation_protocol.md). **Milestone 4.3.2 is NOT yet frozen/complete** pending review and potential A2 extension decision.

## 1. Aggregate Confirmation Results (`n_val = 3,513`, `n_pos = 591`, `16.82%` prevalence; 5 Seeds)

| Variant | Dim / h | Params | Mean AP ± Std | Median AP | Min / Max AP | Mean ROC-AUC | Mean F1@0.5 | Mean F1@opt | Mean MCC@opt | Mean Best/Tot Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_dir_baseline` | `18 / 64` | `15,937` | **`0.675614 ± 0.146087`** | `0.741163` | `0.415306 / 0.751970` | `0.8572` | `0.4465` | `0.6206` | `0.5524` | `143.4 / 153.8` |
| `C1_dir_dse` | `24 / 64` | `17,089` | **`0.759600 ± 0.011583`** | `0.765515` | `0.742062 / 0.769453` | `0.9139` | `0.6149` | `0.6869` | `0.6211` | `200.0 / 200.0` |
| `C2_dir_param_matched` | `18 / 67` | `17,287` | **`0.658356 ± 0.160950`** | `0.720938` | `0.373144 / 0.759354` | `0.8565` | `0.3837` | `0.6183` | `0.5431` | `128.8 / 140.8` |
| `C3_dir_noise_control` | `24 / 64` | `17,089` | **`0.715657 ± 0.013229`** | `0.719262` | `0.693006 / 0.727162` | `0.8935` | `0.4554` | `0.6263` | `0.5634` | `200.0 / 200.0` |
| `C4_self_only_baseline` | `18 / 64` | `10,689` | **`0.573505 ± 0.089385`** | `0.548812` | `0.490932 / 0.721686` | `0.8575` | `0.0000` | `0.6406` | `0.5827` | `41.8 / 61.8` |
| `C5_self_only_dse` | `24 / 64` | `11,457` | **`0.411518 ± 0.070631`** | `0.376289` | `0.349291 / 0.512146` | `0.7843` | `0.0079` | `0.5017` | `0.4067` | `25.0 / 45.0` |

> **Self-Only Parameter Qualification (`C4`, `C5`):** Nominal parameter counts (`10,689` / `11,457`) come from the existing empty-edge `SAGEConv` implementation and include inactive neighborhood weights (`lin_l.weight`, zero gradient); active root + bias + head weights are `5,377` (`C4`) and `5,761` (`C5`).

## 2. Five Prespecified Paired Contrasts (Matched Seeds `42, 123, 2024, 3407, 7777`)

| Contrast | Description | Seed 42 | Seed 123 | Seed 2024 | Seed 3407 | Seed 7777 | Mean ± Std (pp) | Median (pp) | Favorable Seeds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Delta_1` | AP(C1) - AP(C0): Overall DSE benefit | `+1.75` | `-0.81` | `+35.02` | `+2.62` | `+3.41` | **`+8.40 ± 14.97`** | `+2.62` | `4/5` |
| `Delta_2` | AP(C1) - AP(C2): DSE beyond capacity (h=67) | `+39.63` | `+0.34` | `+0.62` | `+6.77` | `+3.26` | **`+10.12 ± 16.70`** | `+3.26` | `5/5` |
| `Delta_3` | AP(C1) - AP(C3): DSE beyond 6d noise control | `+5.26` | `+2.28` | `+3.84` | `+4.54` | `+6.06` | **`+4.39 ± 1.44`** | `+4.54` | `5/5` |
| `Delta_4` | AP(C5) - AP(C4): Standalone DSE (self-only) | `-26.32` | `-17.25` | `+2.12` | `-22.11` | `-17.43` | **`-16.20 ± 10.91`** | `-17.43` | `1/5` |
| `Delta_5` | Delta_1 - Delta_4: Descriptive DSE x MP interaction | `+28.07` | `+16.45` | `+32.90` | `+24.73` | `+20.84` | **`+24.60 ± 6.36`** | `+24.73` | `5/5` |

> **Early-Stopping Plateau Transparency Note:** Under the frozen `patience = 20` schedule, `C0_dir_baseline` early-stopped at epoch `11/31` on `seed = 2024` (`AP = 0.4153`) and `C2_dir_param_matched` early-stopped at epoch `10/30` on `seed = 42` (`AP = 0.3731`), whereas **`C1_dir_dse` had `0/5` early-stopping collapses** (`5/5` trained to epoch `200`, `AP in [0.7421, 0.7695]`). Excluding those single-seed collapses as a descriptive sensitivity check (not dropping seeds from primary reporting!), `C1_dir_dse` still outperforms `C0_dir_baseline` by **`+1.74 ± 1.83 pp`** (`3/4` seeds; 5-seed median `+2.62 pp`) and outperforms `C2_dir_param_matched` by **`+2.75 ± 2.99 pp`** (`4/4` seeds; 5-seed median `+3.26 pp`). `Delta_3` (`C1 − C3`) has **zero early-stopping collapses in either arm** (`5/5` ran to ep `200`) and favors `C1` on **`5/5` seeds by `+4.39 ± 1.44 pp`**.

## 3. Per-Timestep Validation AP (`steps 30–34`; Descriptive Only)

| Step | `n_val` | `n_pos` | Prev | `C0` Baseline | `C1` Dir+DSE | `C2` h=67 | `C3` 6d Noise | `C4` Self-Only | `C5` Self+DSE | `C1−C0` (pp) | `C1−C3` (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **30** | `524` | `83` | `15.84%` | `0.6695 ± 0.1963` | `0.8255 ± 0.0180` | `0.6345 ± 0.2114` | `0.7178 ± 0.0481` | `0.5767 ± 0.1788` | `0.3891 ± 0.1882` | `+15.59` | `+10.76` |
| **31** | `710` | `106` | `14.93%` | `0.5096 ± 0.0564` | `0.4952 ± 0.0261` | `0.5013 ± 0.0818` | `0.4475 ± 0.0331` | `0.4214 ± 0.0750` | `0.4812 ± 0.0962` | `-1.44` | `+4.77` |
| **32** | `1,323` | `342` | `25.85%` | `0.7652 ± 0.1643` | `0.8523 ± 0.0065` | `0.7612 ± 0.1704` | `0.8224 ± 0.0117` | `0.7949 ± 0.0436` | `0.5240 ± 0.0891` | `+8.71` | `+2.99` |
| **33** | `441` | `23` | `5.22%` | `0.4224 ± 0.1392` | `0.4478 ± 0.0201` | `0.3974 ± 0.1035` | `0.4624 ± 0.0501` | `0.4017 ± 0.1661` | `0.2980 ± 0.0925` | `+2.54` | `-1.46` |
| **34** | `515` | `37` | `7.18%` | `0.4502 ± 0.1220` | `0.5037 ± 0.0163` | `0.4198 ± 0.1237` | `0.4776 ± 0.0259` | `0.5321 ± 0.0536` | `0.1779 ± 0.0785` | `+5.35` | `+2.61` |

## 4. Degree-Stratified Validation AP (`in_degree + out_degree`; Descriptive Only)

*(Caution: `deg_gt_5` contains only `6` illicit positives out of `265` targets — AP estimates in this stratum are inherently unstable and sensitive to individual node rank changes.)*

| Degree Bin (`in + out`) | `n_val` | `n_pos` | Prev | `C0` Baseline | `C1` Dir+DSE | `C2` h=67 | `C3` 6d Noise | `C4` Self-Only | `C5` Self+DSE | `C1−C0` Mean / Med (pp) | `C1−C3` Mean (pp) | Fav vs C0 / C3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `deg_1` | `1,644` | `282` | `17.15%` | `0.7563 ± 0.2199` | `0.8484 ± 0.0124` | `0.7466 ± 0.2001` | `0.8317 ± 0.0066` | `0.6465 ± 0.1380` | `0.4066 ± 0.1256` | `+9.21 / -0.93` | `+1.67` | `2/5` / `4/5` |
| `deg_2` | `1,150` | `264` | `22.96%` | `0.6928 ± 0.0704` | `0.7175 ± 0.0076` | `0.6571 ± 0.1534` | `0.7032 ± 0.0243` | `0.6171 ± 0.0537` | `0.4837 ± 0.1123` | `+2.47 / -0.22` | `+1.43` | `2/5` / `3/5` |
| `deg_3_5` | `454` | `39` | `8.59%` | `0.2412 ± 0.0512` | `0.3625 ± 0.0260` | `0.2316 ± 0.0227` | `0.2074 ± 0.0055` | `0.1557 ± 0.0222` | `0.1815 ± 0.0534` | `+12.13 / +12.96` | `+15.51` | `5/5` / `5/5` |
| `deg_gt_5` | `265` | `6` | `2.26%` | `0.0167 ± 0.0012` | `0.1512 ± 0.0884` | `0.0164 ± 0.0016` | `0.0176 ± 0.0003` | `0.0141 ± 0.0002` | `0.0142 ± 0.0005` | `+13.45 / +9.07` | `+13.36` | `5/5` / `5/5` |

## 5. Scientific Assessment of the Seven Research Questions

1. **Does DSE consistently improve pooled AP over the standard directional baseline (`Delta 1`)?**
   Yes — `C1_dir_dse` (`0.759600 ± 0.011583`) outperformed `C0_dir_baseline` (`0.675614 ± 0.146087`) on **`4/5` seeds** (`mean Delta_1 = +8.40 ± 14.97 pp`, median `+2.62 pp`, non-collapsed 4-seed mean `+1.74 pp`), with only `seed = 123` slightly favoring `C0` (`-0.81 pp`). `C1_dir_dse` also achieved the highest mean `ROC-AUC` (`0.9139`), `F1@0.5` (`0.6149`), `F1@opt` (`0.6869`), and `MCC@opt` (`0.6211`) and exhibited markedly tighter seed variance (`std = 0.0116` vs. `0.1461` for `C0`).
2. **Does DSE outperform the approximately parameter-matched wider baseline (`Delta 2`)?**
   Yes — `C1_dir_dse` (`17,089` params) outperformed `C2_dir_param_matched` (`h=67`, `17,287` params, `+1.16%` larger) on **`5/5` seeds** (`mean Delta_2 = +10.12 ± 16.70 pp`, median `+3.26 pp`, non-collapsed 4-seed mean `+2.75 pp`). Simply widening `Directional GraphSAGE MEAN` does not reproduce DSE's performance or optimization stability.
3. **Does DSE outperform the exact-shape random-noise control (`Delta 3`)?**
   Yes — cleanly and without any early-stopping confounding. Both `C1_dir_dse` and `C3_dir_noise_control` (`17,089` params, `24` dims) trained smoothly to `200/200` epochs on `5/5` seeds, yet `C1_dir_dse` outperformed `C3_dir_noise_control` (`0.715657 ± 0.013229`) on **`5/5` seeds** by **`+4.39 ± 1.44 pp`** (min `+2.28 pp`, max `+6.06 pp`), ruling out input-width or parameter-count artifacts as the source of the gain.
4. **Does DSE improve predictions without message passing (`Delta 4`)?**
   **No.** Without message passing, `C5_self_only_dse` (`0.411518 ± 0.070631`) **underperformed** `C4_self_only_baseline` (`0.573505 ± 0.089385`) on **`4/5` seeds** (`Delta_4 = -16.20 ± 10.91 pp`; median `-17.43 pp`). Under the frozen `patience = 20` schedule, `C5` early-stopped rapidly on `4/5` seeds (`best_ep = 6, 12, 16, 22`). Standalone directed walk counts without neighbor feature aggregation do not improve self-only transaction classification here.
5. **Is there evidence of a descriptive positive interaction between DSE and message passing (`Delta 5`)?**
   Yes — `Delta_5 = Delta_1 − Delta_4 = +24.60 ± 6.36 pp` (`5/5` seeds positive, median `+24.73 pp`). Descriptively, DSE helps when paired with directional message passing (`+` across `4/5` seeds vs. `C0` and `5/5` vs. `C2`/`C3`) while degrading self-only classification (`4/5` seeds negative). Because `C4`, `C5`, and `C0/seed=2024` experienced early-stopping dynamics under `patience = 20`, `Delta_5` is treated strictly as a descriptive interaction rather than definitive causal synergy.
6. **Are DSE improvements concentrated in particular timesteps or degree groups?**
   - **Timesteps (`30–34`):** `C1_dir_dse` beat `C0_dir_baseline` in mean AP on `4/5` timesteps (`30, 32, 33, 34`; trailing step `31` by `-1.44 pp`) and beat collapse-free `C3_dir_noise_control` on `4/5` timesteps (`30, 31, 32, 34` by `+2.61` to `+10.76 pp`; trailing low-positive step `33` [`23` positives] by `-1.46 pp`), with the largest margins on steps `30` and `32`.
   - **Degree strata (descriptive):** On `deg_3_5` (`454` targets, `39` positives), `C1_dir_dse` (`0.3625 ± 0.0260`) consistently outperformed `C0` (`+12.13 pp` mean / `+12.96 pp` median, `5/5` seeds) and `C3` (`+15.51 pp`, `5/5` seeds), confirming the exploratory mid-high-degree gain persists across seeds! On `deg_gt_5` (`265` targets, **only `6` positives**), `C1_dir_dse` averaged `0.1512 ± 0.0884` (`+13.45 pp` vs `C0`, `5/5` seeds; `+13.36 pp` vs `C3`, `5/5` seeds) — positive across seeds yet highly variable (`std = 0.0884`), reflecting small-sample instability from 6 positives.
7. **Does DSE offer a favorable performance-to-computational-cost trade-off?**
   Yes: DSE construction across all `34` eligible snapshots takes `0.26–0.51 s` on CPU (`3.12 MiB`), adds only `+1,152` parameters (`+7.2%`) and `+10.5 MiB` GPU VRAM (`292.2` vs. `281.7 MiB`), and runs full-batch training in `~8.1 s/seed`, while delivering the highest mean AP, ROC-AUC, F1@opt, and MCC@opt and zero early-stopping collapses across all 5 seeds.

## 6. Resource Usage, Replay, & Protected Integrity

- **Total Training Wall Time (`30` runs):** `164.8 s` (`2.75 min`); peak CUDA VRAM `292.2 MiB`; peak CPU RSS `2174.0 MiB`.
- **Independent Checkpoint Replay:** `30 / 30` passed (`max_abs_prob_diff = 2.68e-07`, `max_ap_diff = 1.11e-16`).
- **Protected Historical Artifacts:** Track A `1,555/1,555`, raw Elliptic++ `8/8`, original M4.3 `144/144`, M4.3.1 exploratory `76/76`, M4.3.1 confirmation `90/90`, frozen Notebook 06 (`4d3c0bf44c4faff1...`), frozen M4.3.1 reports `9/9`, M4.3.2 pilot runs `24/24`, M4.3.2 pilot reports `12/12`, held-out `35–49` prediction files `0`.

## 7. Remaining Limitations

1. Five seeds on one validation split (`steps 30–34`) quantify optimization variability, not independent out-of-sample generalization (`steps 35–49` remain unevaluated).
2. All `5/5` `C1_dir_dse` (and `5/5` `C3_dir_noise_control`) runs reached `best_epoch = 200/200`; full convergence beyond 200 epochs remains unverified under the frozen budget.
3. Single-seed early-stopping plateaus (`C0/seed=2024`, `C2/seed=42`, and `4/5` `C5` seeds) affect raw mean contrasts (`Delta 1`, `Delta 2`, `Delta 4`, `Delta 5`); median and non-collapsed checks are reported alongside means.
4. `T4` features remain provenance-restricted archival inputs (`F3`, `F6`), and step-close outgoing edges are non-causal at transaction arrival.
