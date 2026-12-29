# M4.8.1 | Proposed amendment for matched supervision and temporal stacking

**Design only. Optional and unapproved.** The next open milestone in the original roadmap is M4.10 Temporal GNNs. No extension has run.

## Estimands and data availability

The main question is whether a graph-derived score improves a raw tree beyond a non-graph score from the same historical labels. A secondary question is whether refreshed encoders retain more information. A chronological label is eligible only once its adjudication is available at the fit cutoff. The archive records binary class and observation step. The permission and cohort checks established event-time coverage, without proving label-release time. Require a release-time audit or explicitly restrict any future inference to the archival assumption that prefix labels are known at prefix close. If delays are available, lag or embargo affected labels and recount both classes before locking a design. Do not fill early gaps with future labels.

| Event window | Transactions known / positive | First-appearance addresses known / positive |
| --- | ---: | ---: |
| 1–10 | 12,468 / 524 | 80,031 / 1,242 |
| 11–15 | 3,046 / 628 | 19,335 / 851 |
| 16–20 | 3,375 / 619 | 13,288 / 925 |
| 21–25 | 5,311 / 566 | 33,204 / 3,357 |
| 26–29 | 2,181 / 534 | 6,755 / 1,249 |
| 30–34 | 3,513 / 591 | 20,290 / 1,753 |

Both classes occur throughout the suggested 1–10 → 11–15, 1–15 → 16–20, 1–20 → 21–25, 1–25 → 26–29, 1–29 → 30–34 sequence. It is feasible as an archival design but admitting steps 11–14 downstream changes the target set relative to M4.8. Prefer the shorter aligned sequence below. Early positive counts are limited, especially for the rare address class. Do not use validation to tune windows or epochs.

## Minimum aligned design

Use transaction and address tasks separately, the same three seeds, and immutable ordered target identities. Use known labels at prefix close. Generate scores with fresh fits on 1–14 → 15–19, 1–19 → 20–24, 1–24 → 25–29 and 1–29 → 30–34. The initial prefix contains 1,005 positives among 14,896 transactions and 1,897 among 93,841 addresses. The three downstream blocks have 506, 708 and 652 transaction positives and 701, 2,677 and 2,349 address positives. No encoder can see a label from its scoring block. Fit imputation and scaling anew on each prefix. Preserve cumulative typed edges through each target step, same-step close, first appearance, unknown context only and the sealed evaluation boundary.

| Arm | Design | Role |
| --- | --- | --- |
| A | Existing raw X, 15–29 | Matched downstream baseline |
| B | Fresh raw X, 1–29 | Longer history and sample-size effect together |
| C | Existing frozen-prefix XZ | Descriptive anchor with different selection and vector width |
| D | Tree on one expanding GraphSAGE logit | Scalar-only comparator |
| E | Raw X plus the same out-of-time logit | Primary hybrid |
| F | Direct 1–29 GraphSAGE prediction | Reuse the final expanding fit |
| G | Raw X plus expanding MLP logit | Matched non-graph control |
| H | Raw X plus the first GraphSAGE logit held fixed across blocks | Refresh comparator without another encoder |

A and C reuse accepted results only if cohort and metric hashes match. Otherwise stop for approval. Fix 30 epochs with no validation selection for every new encoder, matched optimizer and width 64. Match MLP depth, raw target inputs, loss, training rows and updates as closely as possible. Document remaining parameter and neighbor-information differences. Reuse the registered CPU tree budget of 300 rounds with one thread. Keep downstream rows exactly 15–29 except B. The same frozen first encoder can score all later cutoffs in H. No fit on generated rows. Graph context may advance at each cutoff without parameter updates.

Primary paired AP differences are E minus G and E minus A within task. Secondary contrasts include E minus H for refresh plus additional prefix labels, E minus D for raw complementarity, D minus F for downstream mapping and training-score shift, and B minus A for expanded raw history. E versus B compares deployment strategies with different tree training cohorts. G versus A captures non-graph historical supervision plus a learned transform. No contrast isolates pure sample size from period composition or pure topology from neighbor attributes. A future size-matched subsample or edge ablation would require separate approval.

Prefer logits to avoid saturation. A sigmoid is monotone, but finite precision and score drift can change bins. Inspect score quantiles, prevalence, Brier and ten-bin ECE by scoring block. A probability arm or learned calibrator would need a separate decision and earlier out-of-time calibration labels. Never concatenate unrelated high-dimensional coordinates across independently trained encoders. Scalars share a positive-class definition but may still shift in scale. No alignment is needed for the frozen prefix.

Reuse historical feature definitions, typed graph indexing, samplers, replay code and accepted aggregate references. M4.4 weights selected on 30–34 cannot generate validation features or F. Earlier windows also exclude weights trained on later targets. Refit every expanding encoder. Accepted M4.8 weights support C only under their original scope.

## Budget and gates

Four GraphSAGE and four MLP fits per task and seed yield 48 encoder fits. Five trees (B, D, E, G, H) per pair yield 30 CPU fits. F requires no extra fit. Budget approximately 1–4 GPU hours, 0.25–1 CPU hour for trees, 6 GiB process RAM, 6 GiB GPU reservation ceiling and 10–20 GiB working disk. These are conservative planning ranges extrapolated from 12 neural and 30 tree fits in about 21 active minutes. Require a separate preflight for larger prefixes, including RAM and checkpoint throughput.

Require disjoint labels, exact join and cache hashes, both classes, deterministic recovery, three native bitwise replays, independent traversal within 1e-5, metric and cutoff differences at most 1e-10, zero native decision changes, independent tree replay and CPU FP64 sensitivity. Stop on failed gates. Missing sensitivity or direction reversals make a contrast inconclusive. Report all seeds regardless of direction. A favorable descriptive finding requires positive mean and positive differences for all three seeds in the relevant primary contrast, with stable sensitivity signs. Technical acceptance is independent of improvement.

## Architecture priorities

| Extension | Information gain and novelty | Temporal constraint | Relative cost |
| --- | --- | --- | --- |
| HGT + XGBoost | Typed attention transfer, moderate novelty | Same prefix and exposure controls | Medium to high |
| HGT + DSE + XGBoost | Incremental directionality, conditional on HGT | Recompute structural features at each cutoff | High |
| R-GCN + XGBoost | Relation-specific robustness, moderate | Corrective protocol and sensitivity gates | Medium |
| Temporal Graph Networks | High value for evolving memory | Chronological state reset and explicit same-step batching | High |
| Temporal Graph Attention Networks | High value for time-aware neighborhoods | No invented order inside coarse steps | High |

Prioritize the matched controls for attribution if separately authorized. M4.10 addresses temporal architecture and remains independent. Its event-time assumptions need their own feasibility review.
