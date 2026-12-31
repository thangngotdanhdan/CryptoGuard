# Does elapsed time improve ranking once reuse is known?

**M4.11 · Accepted and frozen** · [Notebook 16](../notebooks/16_elliptic_pp_controlled_comparison.ipynb) · [Benchmark](../reports/controlled_comparison/benchmark.csv) · [Roadmap](TRACK_B_ROADMAP.md)

The [M4.10 comparison](M410_TEMPORAL.md) randomized both prior activity and elapsed gaps. M4.11 separates the two signals by keeping every address with no prior history in place. On neither task did the observed timing consistently outperform this conditional shuffle. These data do not establish equivalence.

## Matched controls

| Arm | Address-origin message multiplier |
|---|---|
| S2 = T0 | One on the cumulative static graph |
| S3 = T1 | One for no prior interaction, otherwise 1 + 2^(−gap/4) |
| S4 = T2 | Same transform after shuffling all gaps, including zeros |
| R | One without prior history and 1.5 otherwise |
| P | S3 after permuting only strictly positive gaps |

Gaps measure steps since the last strictly earlier incident snapshot. Within a step, P uses one assignment per address within each exact ordered pair of current input and reverse-output degrees. Keys follow the S4 ordering, with zero positions excluded from donors and recipients. Self assignments and equal values can leave a gain unchanged. Histograms are preserved within complete strata. A sampled neighborhood may still see a different scale. R fixes amplitude at the four-step half-life. The alternative positive-incidence training mean was 1.568616 and was never fitted. Transaction-origin multipliers are one.

All arms share the 39,617-parameter two-layer GraphSAGE operator, cumulative snapshot-close edges and typed reverses. Inputs comprise 18 restricted transaction fields and 19 first-appearance topology fields. Training on 1–29 used training-only imputation and scaling, 15/10 fanouts, batches up to 1,024, width 64, dropout 0.3, mean binary cross-entropy and Adam with learning rate 0.001 and weight decay 0.0005. Evaluation used the final epoch (30) and full neighborhoods on reused validation steps 30–34. Steps 35–49 remain sealed.

## Paired validation AP

Differences are first arm minus second in percentage points. Dispersion is the sample SD over seeds 42, 123 and 2024. The primary endpoint is S3 minus P for each task.

| Contrast | Transaction mean ± SD | Address mean ± SD |
|---|---:|---:|
| S3 − P | -0.039 ± 0.278 | -2.586 ± 19.944 |
| R − S2 | +0.637 ± 0.145 | -16.934 ± 26.074 |
| S3 − R | +0.029 ± 0.098 | +7.827 ± 41.987 |
| P − S4 | -0.099 ± 0.413 | +15.883 ± 5.949 |
| P − R | +0.068 ± 0.180 | +10.413 ± 25.257 |

R improved over static on transactions at all three seeds. On addresses, keeping the cold mask under permutation improved over S4 at all three seeds. Donor eligibility also changes, limiting attribution. The address S3 versus P pilot direction reversed in both confirmations. A favorable secondary comparison does not resolve the primary question. No causal or statistical significance claims follow.

The [metrics](../reports/controlled_comparison/aggregate.csv) and [paired differences](../reports/controlled_comparison/paired.csv) use native units except columns ending in `_pp`. Positive counts are algebraic signs. Smaller Brier scores and ten-bin expected calibration error are preferable. Optimized F1, precision, recall and MCC use validation-selected operating points. [Coverage](../reports/controlled_comparison/coverage.csv) averages seed-specific ratios. Sources are address–snapshot pairs, messages are reachable address-origin incidences per subgraph, and target exposure includes two-hop paths for addresses. Sampled training spans 30 epochs. Sampled validation is a coverage diagnostic only. [Snapshot AP differences](../reports/controlled_comparison/snapshot_ap.csv) are descriptive and do not replace pooled AP.

## Evidence and accounting

The 12 new fits cover two controls, two tasks and three seeds. All 18 reference outcomes were reused without additional credit. The 80 task rows include three extra shared multi-task heads and two static replications of M4.8.1 F. This gives 75 scientific configurations and 225 unique accepted validation experiments.

All 36 native reloads reproduced the stored outputs bitwise. Independent traversal reported zero probability and metric discrepancy. CPU FP64 changed 11 decision instances at the frozen optimal cutoffs and zero at 0.5. No paired AP sign changed. Formal numerical certification remains inconclusive. Timings for the resumed transaction R pilot and address P seed 2024 are partial.

Run Notebook 16 with NumPy, pandas, Matplotlib and Jupyter to reproduce the aggregate analysis. The [control functions](../scripts/m411_controls.py) and [synthetic tests](../tests/test_m411_controls.py) demonstrate the interventions. The [integrity manifest](../reports/controlled_comparison/integrity.json) covers this public change set except itself. Training inputs and individual outputs are excluded.

## Data access and citation

Elliptic++ is subject to its original distribution terms. Obtain permission independently from the [authors](https://github.com/git-disl/EllipticPlusPlus). No dataset or redistribution rights are provided. Cite Youssef Elmougy and Ling Liu, [Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics](https://doi.org/10.1145/3580305.3599803), KDD 2023.
