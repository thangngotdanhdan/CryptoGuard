# Milestone 4.3.2 DSE Confirmation — Independent Checkpoint Replay Report

- **Generated (UTC):** `2026-12-16T15:58:28.904057+00:00`
- **Replay Device:** `cuda`
- **Source Closure Fingerprint:** `5643fdfcbbedf721cc311db3ee13b27c1adfcebee19efe81f090a2f6cb5cd12d`
- **Replayed Runs:** **`30 / 30`** (`100%` exact alignment on `entity_id`, `time_step`, `y_true`, and `preprocessed_eligible_sha256`)
- **Maximum Probability Discrepancy (`105,390` node scores across 30 runs):** `2.68e-07`
- **Maximum Validation AP Discrepancy:** `1.11e-16`

| Variant | Seed | Cohort & Preproc Matched | Saved AP | Replayed AP | AP Diff | Max Abs Prob Diff |
|---|---:|---|---:|---:|---:|---:|
| `C0_dir_baseline` | `42` | PASS | `0.751970` | `0.751970` | `0.00e+00` | `1.19e-07` |
| `C0_dir_baseline` | `123` | PASS | `0.750132` | `0.750132` | `0.00e+00` | `5.96e-08` |
| `C0_dir_baseline` | `2024` | PASS | `0.415306` | `0.415306` | `5.55e-17` | `8.94e-08` |
| `C0_dir_baseline` | `3407` | PASS | `0.741163` | `0.741163` | `1.11e-16` | `5.96e-08` |
| `C0_dir_baseline` | `7777` | PASS | `0.719500` | `0.719500` | `0.00e+00` | `5.96e-08` |
| `C1_dir_dse` | `42` | PASS | `0.769453` | `0.769453` | `0.00e+00` | `5.96e-08` |
| `C1_dir_dse` | `123` | PASS | `0.742062` | `0.742062` | `0.00e+00` | `8.94e-08` |
| `C1_dir_dse` | `2024` | PASS | `0.765515` | `0.765515` | `0.00e+00` | `5.96e-08` |
| `C1_dir_dse` | `3407` | PASS | `0.767394` | `0.767394` | `0.00e+00` | `5.96e-08` |
| `C1_dir_dse` | `7777` | PASS | `0.753576` | `0.753576` | `0.00e+00` | `5.96e-08` |
| `C2_dir_param_matched` | `42` | PASS | `0.373144` | `0.373144` | `0.00e+00` | `5.96e-08` |
| `C2_dir_param_matched` | `123` | PASS | `0.738663` | `0.738663` | `0.00e+00` | `2.68e-07` |
| `C2_dir_param_matched` | `2024` | PASS | `0.759354` | `0.759354` | `0.00e+00` | `8.94e-08` |
| `C2_dir_param_matched` | `3407` | PASS | `0.699682` | `0.699682` | `0.00e+00` | `5.96e-08` |
| `C2_dir_param_matched` | `7777` | PASS | `0.720938` | `0.720938` | `1.11e-16` | `1.19e-07` |
| `C3_dir_noise_control` | `42` | PASS | `0.716862` | `0.716862` | `0.00e+00` | `5.96e-08` |
| `C3_dir_noise_control` | `123` | PASS | `0.719262` | `0.719262` | `0.00e+00` | `2.09e-07` |
| `C3_dir_noise_control` | `2024` | PASS | `0.727162` | `0.727162` | `0.00e+00` | `1.19e-07` |
| `C3_dir_noise_control` | `3407` | PASS | `0.721992` | `0.721992` | `0.00e+00` | `5.96e-08` |
| `C3_dir_noise_control` | `7777` | PASS | `0.693006` | `0.693006` | `0.00e+00` | `5.96e-08` |
| `C4_self_only_baseline` | `42` | PASS | `0.721686` | `0.721686` | `0.00e+00` | `0.00e+00` |
| `C4_self_only_baseline` | `123` | PASS | `0.548812` | `0.548812` | `0.00e+00` | `0.00e+00` |
| `C4_self_only_baseline` | `2024` | PASS | `0.490932` | `0.490932` | `0.00e+00` | `0.00e+00` |
| `C4_self_only_baseline` | `3407` | PASS | `0.582512` | `0.582512` | `0.00e+00` | `0.00e+00` |
| `C4_self_only_baseline` | `7777` | PASS | `0.523585` | `0.523585` | `0.00e+00` | `0.00e+00` |
| `C5_self_only_dse` | `42` | PASS | `0.458465` | `0.458465` | `0.00e+00` | `0.00e+00` |
| `C5_self_only_dse` | `123` | PASS | `0.376289` | `0.376289` | `0.00e+00` | `0.00e+00` |
| `C5_self_only_dse` | `2024` | PASS | `0.512146` | `0.512146` | `0.00e+00` | `0.00e+00` |
| `C5_self_only_dse` | `3407` | PASS | `0.361399` | `0.361399` | `0.00e+00` | `0.00e+00` |
| `C5_self_only_dse` | `7777` | PASS | `0.349291` | `0.349291` | `0.00e+00` | `0.00e+00` |
