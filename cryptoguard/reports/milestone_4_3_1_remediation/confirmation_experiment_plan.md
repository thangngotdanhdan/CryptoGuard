# Prespecified Multi-Seed A2 Confirmation Experiment Plan (Prepared — NOT Launched)

> **Execution Gate:** **DO NOT LAUNCH** any run in this plan until targeted re-review of Findings `R01`–`R06` returns `PASS` and the user explicitly authorizes multi-seed execution. Verified current state: `0` files exist under `experiments/elliptic_pp/gnn/multi_aggr_confirmation/`.

## 1. Objective & Prespecified Statistical Protocol

Evaluate multi-seed reproducibility of the exploratory Address `A2` incoming-aggregator findings under a single consistent implementation (`MultiAggrGraphSAGE`), isolated `seed_<seed>/` directories, strict manifest/environment validation, and complete dataset/source dependency provenance.

- **Prespecified Primary Endpoint:** **Validation AP (PR-AUC)** on the exact canonical Address `A2` validation cohort (`steps 30–34`, `n_val = 20,290`, `n_pos = 1,753`, prevalence `8.64%`).
- **Prespecified Primary Paired Comparisons (matched by seed `s in {42, 123, 2024}`):**
  1. `V2s_sum_logdeg` (`LogSUM h=64`, `10,817` params) vs. `V1_mean` (`MEAN h=64`, `10,817` params)
  2. `V2s_sum_logdeg` (`LogSUM h=64`, `10,817` params) vs. `V2_sum_raw` (`Raw SUM h=64`, `10,817` params)
- **Prespecified Secondary Paired Comparisons (matched by seed `s in {42, 123, 2024}`):**
  1. `C2_sum_mean_max_logdeg` (`LogSUM + MEAN + MAX h=64`, `21,441` params) vs. standalone `V2s_sum_logdeg` (`LogSUM h=64`, `10,817` params)
  2. `C2_sum_mean_max_logdeg` (`LogSUM + MEAN + MAX h=64`, `21,441` params) vs. `C1_mean_param_matched` (`MEAN h=94`, `21,527` params)
- **Non-Pooling Policy:** Legacy exploratory runs under `experiments/elliptic_pp/gnn/multi_aggr_ablation/` (`seed = 42` defaults) and legacy M4.3 PyG `SAGEConv` checkpoints are **never** pooled into confirmation means, standard deviations, or paired contrasts. All confirmation statistics are computed exclusively over the `15` freshly generated, provenance-certified runs inside `experiments/elliptic_pp/gnn/multi_aggr_confirmation/`.
- **Scope Freeze:** No additional configurations, architectures, or hyperparameter searches will be introduced during confirmation.

## 2. Prespecified 15-Run Matrix (5 A2 Configurations × 3 Seeds)

- **Task:** Address `A2` (`address_historical_topology`, `timestamped_addr_projection`, cutoff-enforced train `1..29`, exact per-cutoff validation `30..34`).
- **Seeds:** `42`, `123`, `2024`.
- **Output Namespace:** `experiments/elliptic_pp/gnn/multi_aggr_confirmation/address_a2/<variant_id>/seed_<seed>/`
- **Training Protocol (Unchanged):** `2` layers, `ReLU`, `dropout = 0.3`, `Adam(lr = 1e-3, weight_decay = 5e-4)`, `BCEWithLogitsLoss`, `max_epochs = 200`, `patience = 20`, `batch_size = 1024`, `fanouts = [15, 10]`, `val_ap` checkpoint selection, `val_f1` threshold selection, `CUDA` (`RTX 4060`), zero held-out (`35–49`) evaluation.

| Variant ID | Configuration | Hidden Dim | Direction | Params | Confirmation Role | Legacy Exploratory Reference *(Not Pooled)* |
|---|---|---:|---|---:|---|---|
| `V1_mean` | `MEAN` | 64 | `incoming` | `10,817` | Essential baseline (unified `MultiAggrGraphSAGE` impl) | M4.3 PyG `SAGEConv`: `0.525355` |
| `V2_sum_raw` | `SUM` (`sum_scaling="none"`) | 64 | `incoming` | `10,817` | Essential control (primary comparison 2) | Legacy exploratory: `0.530334` |
| `V2s_sum_logdeg` | `SUM` (`sum_scaling="log_deg"`) | 64 | `incoming` | `10,817` | Essential candidate (primary comparisons 1 & 2) | Legacy exploratory: `0.548921` |
| `C2_sum_mean_max_logdeg` | `SUM(log) + MEAN + MAX` | 64 | `incoming` | `21,441` | Essential triple candidate (secondary comparisons 1 & 2) | Legacy exploratory: `0.530761` |
| `C1_mean_param_matched` | `MEAN` | 94 | `incoming` | `21,527` | Secondary capacity control specifically for `C2` (`+0.40%` params) | Legacy exploratory: `0.505111` |

## 3. Prespecified Reporting Schema (Post-Confirmation)

For every configuration (over seeds `42, 123, 2024`) report:
- Individual seed Validation AP (`seed_42`, `seed_123`, `seed_2024`), mean AP, sample standard deviation (`ddof = 1`), minimum, and maximum.
- Paired AP differences (`Delta_AP_pp` per seed, mean ± sample std) and **number of favorable seeds** (`0/3`, `1/3`, `2/3`, or `3/3`) for all two primary and two secondary paired comparisons.
- Secondary metrics: `ROC-AUC`, `F1@0.5`, `F1@opt`, precision, recall, MCC, parameter count, best epoch, total epochs, wall-clock training runtime (`s`), peak CUDA memory (`MiB`), and explicit count/log of any failed or interrupted executions (never silently discarded or substituted).
- **Per-cutoff validation performance (`cutoff_step in {30, 31, 32, 33, 34}`):** Report per-step AP and positive counts for all five validation steps, with explicit focus on **step `33`** (`5,430` targets, `271` positives, `3,093 / 5,430 = 56.96%` exceeding first-hop training fanout `15`, median incoming degree `22`, max incoming degree `188`).

## 4. Planned Execution Commands (After Targeted Re-Review Approval Only)

```powershell
# Planned ONLY — do NOT run before independent re-review PASS + explicit user approval:
foreach ($seed in 42, 123, 2024) {
  .venv\Scripts\python.exe cryptoguard/scripts/run_multi_aggr_ablation.py `
    --task address `
    --seed $seed `
    --variants V1_mean,V2_sum_raw,V2s_sum_logdeg,C1_mean_param_matched,C2_sum_mean_max_logdeg `
    --output-root cryptoguard/experiments/elliptic_pp/gnn/multi_aggr_confirmation `
    --permission-basis-doc cryptoguard/docs/permissions/elliptic_pp_permission.md `
    --device cuda
}
```
