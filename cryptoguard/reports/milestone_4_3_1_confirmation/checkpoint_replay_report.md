# Milestone 4.3.1 Confirmation — Independent Checkpoint Replay Report

- **Generated (UTC):** `2026-12-15T13:34:08.211131+00:00`
- **Git Checkpoint SHA:** `c15cf4afc847b210a269bf6e44cbf04b633efee9`
- **Source Closure Fingerprint:** `e4cd84c4259f7eb7e63eb7e29dbb16abcacd35e5752186762875efa3595ace14`
- **Replay Device:** `cuda`
- **Replayed Runs:** `15 / 15` (`100%` aligned on `entity_id`, `cutoff_step`, `y_true`, `in_degree`)
- **Maximum Probability Discrepancy Across All 15 Checkpoints (`304,350` node scores):** `5.96e-08`
- **Maximum Validation AP Discrepancy Across All 15 Checkpoints:** `6.68e-07`

| Variant | Seed | IDs/Cutoffs/Labels/Degs Aligned | Saved AP | Replayed AP | AP Diff | Max Abs Prob Diff |
|---|---:|---|---:|---:|---:|---:|
| `V1_mean` | `42` | PASS | `0.517820` | `0.517820` | `0.00e+00` | `2.98e-08` |
| `V1_mean` | `123` | PASS | `0.525135` | `0.525135` | `0.00e+00` | `2.24e-08` |
| `V1_mean` | `2024` | PASS | `0.500651` | `0.500651` | `4.33e-07` | `3.73e-08` |
| `V2_sum_raw` | `42` | PASS | `0.528382` | `0.528383` | `5.18e-07` | `1.49e-08` |
| `V2_sum_raw` | `123` | PASS | `0.531831` | `0.531831` | `1.11e-16` | `9.31e-10` |
| `V2_sum_raw` | `2024` | PASS | `0.532122` | `0.532122` | `0.00e+00` | `2.98e-08` |
| `V2s_sum_logdeg` | `42` | PASS | `0.535817` | `0.535817` | `0.00e+00` | `1.12e-08` |
| `V2s_sum_logdeg` | `123` | PASS | `0.535647` | `0.535647` | `6.68e-07` | `4.47e-08` |
| `V2s_sum_logdeg` | `2024` | PASS | `0.527621` | `0.527621` | `0.00e+00` | `3.26e-09` |
| `C2_sum_mean_max_logdeg` | `42` | PASS | `0.533959` | `0.533959` | `5.51e-07` | `5.96e-08` |
| `C2_sum_mean_max_logdeg` | `123` | PASS | `0.563449` | `0.563449` | `0.00e+00` | `2.98e-08` |
| `C2_sum_mean_max_logdeg` | `2024` | PASS | `0.562780` | `0.562780` | `2.63e-08` | `4.47e-08` |
| `C1_mean_param_matched` | `42` | PASS | `0.529980` | `0.529980` | `1.11e-16` | `2.98e-08` |
| `C1_mean_param_matched` | `123` | PASS | `0.522712` | `0.522712` | `1.11e-16` | `4.47e-08` |
| `C1_mean_param_matched` | `2024` | PASS | `0.529379` | `0.529379` | `0.00e+00` | `2.98e-08` |
