# Milestone 4.3.2 — Address A2 Controlled DSE Confirmation Study Report

- **Generated (UTC):** `2026-12-16T20:13:00+00:00`
- **Execution Status:** **`9 / 9` fresh runs completed (`0` failed, `0` skipped, `0` held-out evaluations)**
- **Production Runner:** `scripts/run_a2_dse_confirmation.py`
- **Production Source Fingerprint (13 files):** `b9164e6e326bd5104acecae702e378e14f9c45497726a7e2fdea546e3c95b739`
- **Base Git Checkpoint:** `5cb56133817f3049c4e8d213b4929631aa591927` (`0` staged files)
- **Artifact Namespace:** `experiments/elliptic_pp/gnn/structural_positional_confirmation/address_a2/<variant_id>/seed_<seed>/`
- **Validation Cohort Verified:** `n_val = 20,290`, `n_pos = 1,753` (`8.64%`), steps `30–34`, `val_cohort_sha256 = de794920a45bfb512dd3aecae2ce9349df1f96d2fa865cf167e7cc72ba8ae033`
- **Non-Pooling Guarantee:** The historical single-seed Milestone 4.3 Directional GraphSAGE MEAN reference (`AP = 0.771109`) is kept strictly separate and is never pooled into `A2_C0_dir_baseline` statistics.

---

## 1. Aggregate Confirmation Results (All Three Seeds Retained)

| Configuration | Dim | Params | Seed 42 AP | Seed 123 AP | Seed 2024 AP | Mean AP ± Sample Std | Median (Min / Max) | Mean ROC-AUC | Mean F1@0.5 | Mean F1@opt | Mean Prec / Rec | Mean MCC | Mean Best/Total Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A2_C1_dir_dse`** | 25 | 17,281 | `0.868059` | `0.863274` | `0.843715` | **`0.858349 ± 0.012897`** | `0.863274` (`0.843715 / 0.868059`) | **`0.9538 ± 0.0048`** | **`0.8080 ± 0.0085`** | **`0.8219 ± 0.0115`** | `0.9411 / 0.7298` | **`0.8151 ± 0.0102`** | `40.0 / 60.0` (`3/3` early-stopped) |
| **`A2_C0_dir_baseline`** | 19 | 16,129 | `0.770399` | `0.776583` | `0.779704` | **`0.775562 ± 0.004736`** | `0.776583` (`0.770399 / 0.779704`) | `0.9312 ± 0.0027` | `0.6940 ± 0.0152` | `0.7378 ± 0.0054` | `0.7971 / 0.6870` | `0.7174 ± 0.0047` | `64.0 / 84.0` (`3/3` early-stopped) |
| **`A2_C2_dir_noise_control`** | 25 | 17,281 | `0.723004` | `0.740562` | `0.757448` | **`0.740338 ± 0.017223`** | `0.740562` (`0.723004 / 0.757448`) | `0.9341 ± 0.0030` | `0.5575 ± 0.1716` | `0.7152 ± 0.0252` | `0.6932 / 0.7397` | `0.6879 ± 0.0276` | `31.3 / 51.3` (`3/3` early-stopped) |

> **Separately Qualified Historical Reference (Not Pooled):** Original Milestone 4.3 single-seed `graphsage_dir` (`16,129` params) achieved `0.771109` pooled validation AP on the same A2 cohort, closely consistent with the fresh `A2_C0_dir_baseline` seed-42 result (`0.770399`) and three-seed mean (`0.775562 ± 0.004736`).

---

## 2. Individual Nine-Run Metrics (`a2_confirmation_results.csv`)

| Variant | Seed | AP | ROC-AUC | F1@0.5 | F1@opt | Precision | Recall | MCC | Threshold | Best/Total Ep | Train Sec | Wall Sec | Peak CUDA | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_C0_dir_baseline` | 42 | 0.770399 | 0.928137 | 0.694566 | 0.736237 | 0.783645 | 0.694238 | 0.714486 | 0.3930 | 41 / 61 | 517.0 | 538.0 | 74.01 MiB | 1,688.3 MiB |
| `A2_C0_dir_baseline` | 123 | 0.776583 | 0.932344 | 0.678522 | 0.733312 | 0.813630 | 0.667427 | 0.714900 | 0.4126 | 65 / 85 | 1,177.9 | 1,208.0 | 74.04 MiB | 1,511.8 MiB |
| `A2_C0_dir_baseline` | 2024 | 0.779704 | 0.933068 | 0.708977 | 0.743706 | 0.794041 | 0.699373 | 0.722862 | 0.4129 | 86 / 106 | 1,469.6 | 1,501.0 | 74.06 MiB | 1,703.8 MiB |
| `A2_C1_dir_dse` | 42 | 0.868059 | 0.954712 | 0.817703 | 0.832432 | 0.940374 | 0.746720 | 0.824952 | 0.5617 | 66 / 86 | 1,142.9 | 1,176.0 | 75.01 MiB | 1,838.9 MiB |
| `A2_C1_dir_dse` | 123 | 0.863274 | 0.958032 | 0.804709 | 0.823717 | 0.933526 | 0.737022 | 0.815810 | 0.6587 | 38 / 58 | 823.2 | 855.0 | 75.02 MiB | 1,459.6 MiB |
| `A2_C1_dir_dse` | 2024 | 0.843715 | 0.948604 | 0.801619 | 0.809555 | 0.949348 | 0.705647 | 0.804639 | 0.6189 | 16 / 36 | 512.7 | 543.0 | 74.98 MiB | 1,532.1 MiB |
| `A2_C2_dir_noise_control` | 42 | 0.723004 | 0.932265 | 0.359610 | 0.733764 | 0.723392 | 0.744438 | 0.708279 | 0.1511 | 52 / 72 | 1,009.8 | 1,040.0 | 74.98 MiB | 1,647.2 MiB |
| `A2_C2_dir_noise_control` | 123 | 0.740562 | 0.932504 | 0.647547 | 0.686456 | 0.641089 | 0.738734 | 0.656492 | 0.2304 | 23 / 43 | 601.6 | 630.0 | 75.02 MiB | 1,657.3 MiB |
| `A2_C2_dir_noise_control` | 2024 | 0.757448 | 0.937538 | 0.665337 | 0.725330 | 0.715078 | 0.735881 | 0.699034 | 0.3202 | 19 / 39 | 553.2 | 586.0 | 74.98 MiB | 1,722.0 MiB |

---

## 3. Prespecified Paired Comparisons (`a2_paired_comparisons.csv`)

| Comparison | Seed 42 (pp) | Seed 123 (pp) | Seed 2024 (pp) | Mean ± Sample Std (pp) | Median (Min / Max) (pp) | Favorable Seeds | Mean ΔROC-AUC (pp) | Mean ΔF1@opt (pp) | Mean ΔMCC (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Delta_1`:** `AP(A2_C1) − AP(A2_C0)` | `+9.77` | `+8.67` | `+6.40` | **`+8.28 ± 1.72`** | `+8.67` (`+6.40 / +9.77`) | **`3 / 3`** | `+2.26 ± 0.61` | `+8.41 ± 1.61` | `+9.77 ± 1.46` |
| **`Delta_2`:** `AP(A2_C1) − AP(A2_C2)` | `+14.51` | `+12.27` | `+8.63` | **`+11.80 ± 2.97`** | `+12.27` (`+8.63 / +14.51`) | **`3 / 3`** | `+1.97 ± 0.76` | `+10.67 ± 2.74` | `+12.72 ± 2.84` |

**Key Observations (Qualified Under Tested Controls — R02 & R03):**
- Adding six fixed standard-normal noise dimensions (`A2_C2_dir_noise_control`, exact parameter and shape match to `A2_C1_dir_dse`) degraded mean pooled AP by **`−3.52 pp`** relative to `A2_C0_dir_baseline` (`0.740338` vs. `0.775562`, `0/3` seeds above baseline). This shows that merely adding six unstructured random dimensions and `+1,152` input-layer parameters did not reproduce `A2_C1`'s gain under the tested noise control; however, because no wider 19d A2 baseline was evaluated and noise features differ in optimization dynamics from structured inputs, this comparison does not exhaustively rule out all alternative capacity, regularization, or initialization mechanisms.
- `A2_C1_dir_dse` achieved the strongest observed validation metrics on **every seed (`3/3`)** and **every secondary metric** (`+2.26 pp` ROC-AUC, `+11.40 pp` F1@0.5, `+8.41 pp` F1@opt, `+9.77 pp` MCC vs. `C0`), with high precision (`0.9411` vs. `0.7971`) and strong default `0.5` probability thresholding (`F1@0.5 = 0.8080` vs. `0.6940` for `C0` and `0.5575` for `C2`).
- Unlike T4 (where all five `C1` and `C3` runs reached the `200/200` epoch budget), **all `9 / 9` A2 runs triggered validation-AP early stopping under `patience = 20`** (`best_epoch` `16–86`, `total_epochs` `36–106` out of `200`), and `A2_C1_dir_dse` stopped after fewer observed epochs on average (`60.0` vs. `84.0` for `C0`). Early stopping reflects the fixed `patience = 20` rule on validation AP rather than proven full optimization convergence.

---

## 4. Per-Cutoff Validation AP Diagnostics (`steps 30–34`, Descriptive Only)

*(Pooled validation AP remains the primary endpoint; per-cutoff metrics are descriptive.)*

| Step | `n_val` | `n_pos` | Prev | `in_deg > 15` | `A2_C0` Mean ± Std | `A2_C1 (DSE)` Mean ± Std | `A2_C2 (Noise)` Mean ± Std | `Delta 1` (`C1−C0`, pp) | `Delta 2` (`C1−C2`, pp) | Fav vs `C0` / `C2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **30** | 2,517 | 131 | 5.20% | 25 | `0.5686 ± 0.0161` | **`0.7922 ± 0.0181`** | `0.6390 ± 0.0503` | **`+22.36`** | **`+15.32`** | `3/3` / `3/3` |
| **31** | 4,284 | 139 | 3.24% | 86 | `0.2753 ± 0.0283` | **`0.5400 ± 0.0513`** | `0.4543 ± 0.0574` | **`+26.47`** | **`+8.57`** | `3/3` / `2/3` |
| **32** | 4,487 | 764 | 17.03% | 113 | `0.7496 ± 0.0085` | **`0.8200 ± 0.0188`** | `0.6953 ± 0.0478` | **`+7.05`** | **`+12.47`** | `3/3` / `3/3` |
| **33** | 5,430 | 271 | 4.99% | 3,093 | `0.9012 ± 0.0037` | **`0.9666 ± 0.0041`** | `0.8910 ± 0.0416` | **`+6.55`** | **`+7.56`** | `3/3` / `3/3` |
| **34** | 3,572 | 448 | 12.54% | 38 | `0.9071 ± 0.0039` | **`0.9637 ± 0.0017`** | `0.8428 ± 0.0513` | **`+5.66`** | **`+12.09`** | `3/3` / `3/3` |

`A2_C1_dir_dse` outperformed `A2_C0_dir_baseline` in **`5 / 5` validation cutoffs (`15 / 15` cutoff-seed pairs)** and outperformed `A2_C2_dir_noise_control` in **`5 / 5` cutoffs (`14 / 15` cutoff-seed pairs; only seed 2024 on step 31 slightly favored `C2`)**. Gains were largest on the hardest, lowest-prevalence early validation cutoffs (steps 30 and 31: `+22.36 pp` and `+26.47 pp` over `C0`) while also pushing high-performing later cutoffs (steps 33 and 34) above `0.96` AP.

---

## 5. Degree-Stratified & Structural Diagnostics (`a2_degree_stratified_results.csv`, Descriptive Only)

Cutoff-restricted degrees match the exact verified M4.3/M4.3.1 buckets (`deg_0`, `deg_1`, `deg_2_5`, `deg_6_20`, `deg_gt_20`) plus fanout-15 truncation boundaries, 3-hop total walk counts, and historical prior-step context indicators. Zero-positive strata explicitly report `NaN` (`ap_defined = False`).

| Stratification Axis | Stratum | `n_val` | `n_pos` | `A2_C0` AP | `A2_C1 (DSE)` AP | `A2_C2 (Noise)` AP | `Delta 1` (pp, fav) | `Delta 2` (pp, fav) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Incoming degree** | `deg_0` | 7,230 | 249 | 0.3741 | **0.5834** | 0.3805 | `+20.93` (`3/3`) | `+20.28` (`3/3`) |
| | `deg_1` | 6,319 | 923 | 0.8245 | **0.8719** | 0.8295 | `+4.74` (`3/3`) | `+4.24` (`3/3`) |
| | `deg_2_5` | 2,034 | 446 | 0.8729 | **0.9541** | 0.7770 | `+8.13` (`3/3`) | `+17.72` (`3/3`) |
| | `deg_6_20` | 1,784 | 125 | 0.8816 | **0.9664** | 0.5837 | `+8.48` (`3/3`) | `+38.26` (`3/3`) |
| | `deg_gt_20` *(low pos)* | 2,923 | 10 | 0.3676 | **0.5328** | 0.2741 | `+16.52` (`2/3`) | `+25.88` (`3/3`) |
| **Outgoing degree** | `deg_0` *(sink-only)* | 10,030 | 223 | 0.4354 | 0.3223 | **0.6338** | **`−11.31` (`0/3`)** | **`−31.15` (`0/3`)** |
| | `deg_1` *(75% of all pos)* | 2,998 | 1,314 | 0.9379 | **0.9773** | 0.8822 | `+3.94` (`3/3`) | `+9.50` (`3/3`) |
| | `deg_2_5` | 6,365 | 210 | 0.2073 | **0.3704** | 0.2290 | `+16.31` (`3/3`) | `+14.14` (`3/3`) |
| | `deg_6_20` *(very low pos)* | 481 | 6 | 0.4824 | **0.8336** | 0.6276 | `+35.13` (`3/3`) | `+20.60` (`3/3`) |
| | `deg_gt_20` *(zero pos)* | 416 | **0** | `NaN` | `NaN` | `NaN` | `undefined` | `undefined` |
| **Fanout-15 (In)** | `in_deg <= 15` | 16,935 | 1,741 | 0.7817 | **0.8600** | 0.7491 | `+7.83` (`3/3`) | `+11.08` (`3/3`) |
| | `in_deg > 15` *(low pos)* | 3,355 | 12 | 0.3142 | **0.5995** | 0.2161 | `+28.53` (`3/3`) | `+38.34` (`3/3`) |
| **Fanout-15 (Out)** | `out_deg <= 15` | 19,731 | 1,753 | 0.7761 | **0.8584** | 0.7416 | `+8.22` (`3/3`) | `+11.67` (`3/3`) |
| | `out_deg > 15` *(zero pos)* | 559 | **0** | `NaN` | `NaN` | `NaN` | `undefined` | `undefined` |
| **3-hop walk total** | `walk3_zero` | 6,745 | 880 | 0.8195 | **0.9210** | 0.7080 | `+10.14` (`3/3`) | `+21.29` (`3/3`) |
| | `walk3_1_10` | 6,359 | 662 | 0.8372 | **0.9163** | 0.7948 | `+7.92` (`3/3`) | `+12.16` (`3/3`) |
| | `walk3_11_100` | 1,880 | 189 | 0.4513 | 0.4196 | **0.8318** | **`−3.17` (`1/3`)** | **`−41.22` (`0/3`)** |
| | `walk3_gt_100` *(low pos)* | 5,306 | 22 | 0.2670 | **0.4982** | 0.1241 | `+23.12` (`3/3`) | `+37.42` (`3/3`) |
| **Historical context** | `same_step_context_only` | 10,294 | 1,102 | 0.7350 | **0.8739** | 0.6588 | **`+13.89` (`3/3`)** | **`+21.50` (`3/3`)** |
| | `has_prior_step_context` | 9,996 | 651 | 0.8521 | 0.8561 | **0.8647** | `+0.40` (`2/3`) | `−0.87` (`1/3`) |

### Diagnostic Interpretation (Strictly Descriptive, Non-Causal)

1. **Broad incoming-degree and truncation-regime improvements:** DSE improved every incoming-degree stratum (`deg_0` through `deg_gt_20`) and both `in_deg <= 15` (`+7.83 pp`, `1,741` positives) and fanout-truncated `in_deg > 15` (`+28.53 pp`, though only `12` positives). Because `in_deg <= 15` accounts for `99.3%` of all validation positives, the observed pooled gain is concentrated in non-truncated targets rather than arising solely from fanout-truncated nodes, though these subgroup breakdowns remain purely descriptive associations.
2. **Notable subgroup reversal on sink-only addresses (`out_deg == 0`):** On the `10,030` receiving-only targets with zero outgoing edges (`223` positives), `A2_C1` (`0.3223`) **underperformed** both `A2_C0` (`0.4354`, `−11.31 pp`, `0/3`) and `A2_C2` (`0.6338`, `−31.15 pp`, `0/3`), whereas on targets with outgoing edges (`out_deg >= 1`, representing `1,530 / 1,753 = 87.3%` of positives), `A2_C1` strongly outperformed both controls (`+3.94` to `+35.13 pp`, `3/3`). A related reversal occurs in the intermediate `walk3_11_100` stratum (`−3.17 pp` vs `C0`), demonstrating clear descriptive heterogeneity across structural regimes without establishing a causal explanation for why sink-only targets degraded.
3. **Same-step vs. prior-step context contrast:** Almost the entire observed pooled DSE advantage over `C0` and `C2` appears among targets whose 1-hop projected neighbors first appear in the **same time step** (`same_step_context_only`, `n = 10,294`, `pos = 1,102`: `+13.89 pp` vs `C0`, `+21.50 pp` vs `C2`, `3/3`), whereas targets connected to older historical context (`has_prior_step_context`, `n = 9,996`, `pos = 651`) already achieve `0.8521` AP under `C0` and show minimal pooled difference (`+0.40 pp` vs `C0`, `−0.87 pp` vs `C2`). This descriptive association does not establish a causal mechanism.
4. **Redundancy did not prevent observed gains:** Despite `dse_out_walk_1_log1p` correlating at `Spearman ρ = 0.9515` with `hist_tx_as_input_count`, adding cutoff-specific 6d DSE coincided with substantial validation AP gains beyond the 19 first-appearance A2 features, without isolating which specific DSE component (1-hop projected unique-neighbor counts, 2/3-hop walk counts, or cutoff-evolving context DSE) accounts for the improvement.

---

## 6. Resource Consumption & Cost-Effectiveness (`a2_resource_usage.csv`)

- **One-time 34-cutoff DSE & cache build:** `31.85 s` DSE computation (`85 s` full Stage 1 audit + verified mmap cache write; `282.26 MiB` compact storage; `1.96 s` verified cache reload per run).
- **Total Training Duration (all 9 runs):** `7,807.85 s` (`130.13 min` / `2.17 h`); total sequential end-to-end wall time: `8,077.0 s` (`134.62 min` / `2.24 h`).
  - `A2_C0_dir_baseline` (3 runs): `3,164.4 s` train (`3,247.0 s` wall, mean `84.0` epochs).
  - `A2_C1_dir_dse` (3 runs): **`2,478.8 s` train (`2,574.0 s` wall, mean `60.0` epochs)** — **`21.7%` less total training time than `A2_C0`** despite slightly higher per-epoch gather cost (`13.91` vs. `12.07 s/epoch`) because `A2_C1` triggered early stopping after fewer observed epochs on average (`60.0` vs. `84.0` under `patience = 20`).
  - `A2_C2_dir_noise_control` (3 runs): `2,164.6 s` train (`2,256.0 s` wall, mean `51.3` epochs).
- **Peak Memory Across All 9 Runs:** Peak GPU VRAM **`75.02 MiB`** (`0.92%` of RTX 4060 `8,192 MiB`); peak Host CPU RSS **`1,838.87 MiB`** (`1.80 GiB` of `16 GiB`).

---

## 7. Scientific Limitations

1. **Three Seeds on One Reused Validation Cohort:** Three seeds (`42, 123, 2024`) on the single reused validation split (`steps 30–34`, `n = 20,290`) quantify observed training dispersion and do **not** establish formal statistical significance or out-of-sample generalization.
2. **Track B Archival & Projected-Graph Scope:** Features and projected `input_addr -> output_addr` edges describe the released Elliptic++ cohort at discrete ~fortnightly step-close cutoffs with unavailable label-observation dates; this benchmark does not simulate prospective transaction-arrival fraud detection.
3. **Subgroup Heterogeneity:** DSE degraded AP on `outgoing_degree == deg_0` (`−11.31 pp` vs. `C0`, `0/3` seeds) and `walk3_11_100` (`−3.17 pp` vs. `C0`, `1/3` seeds), and offered near-zero gain (`+0.40 pp`) on `has_prior_step_context` targets.
4. **No Wider-Baseline Control on A2:** Per the approved 9-run design, A2 evaluated an exact-shape, exact-parameter noise control (`A2_C2`, `17,281` params) rather than a wider 19d baseline; while `A2_C2` degraded below `A2_C0` by `−3.52 pp`, capacity and input-geometry effects are not separately isolated on A2.
5. **Sampled Training vs. Exact Validation Discrepancy & Held-Out Partition Exclusion:** Preserves M4.3/M4.3.1 sampled training (`[15, 10]`) vs. exact untruncated 2-hop validation. While the shared dataset loader physically reads the full Elliptic++ CSV tables (`steps 1–49`) during Stage 1 ingestion, held-out `steps 35–49` are filtered out before graph construction, encoding, preprocessing, training, and evaluation (`test_set_evaluated = False`, `0` held-out artifacts).
