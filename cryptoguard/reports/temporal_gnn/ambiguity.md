# Address discrimination under exact feature equivalence

Group the complete validation population of 20,290 known-label first appearances by the raw 19-column topology vector in fixed field order. Encode a missing entry with its own mask, distinct from observed zero. Signed zero compares equal. Use exact numerical equality before any fitted transformation. Repeat the grouping with snapshot appended as a separate sensitivity analysis.

The pooled grouping has 72 vectors, 27 repeated groups and 14 groups containing both labels. Mixed groups include 20,199 addresses (99.55%). The other 91 observations remain in global evaluation. For each mixed group with P positives and N negatives, enumerate P × N pairs. Award 1 when the positive scores higher, 0.5 for equality and 0 otherwise. Divide total credit by the total 5,532,256 pairs. Average the resulting ratios equally over three seeds. Singletons and single-class groups supply no comparable pairs. Their conditional rank is undefined.

| Grouping | T0 static | T1 true | T2 randomized |
|---|---:|---:|---:|
| Raw vector | 0.897331 | 0.881505 | 0.862058 |
| Raw vector and step | 0.915128 | 0.907000 | 0.899223 |

Macro estimates weight mixed groups equally. The observation-weighted variant uses group size. Both differ from weighting by P × N. An independent direct enumeration reproduced the sorted-rank calculation, tie handling and all three weighting schemes. The same addresses recur in many pairs and the same validation cohort recurs across seeds. The pair count is not an independent sample size.

Within-group concordance asks whether the positive ranks higher after fixing target features. Global ROC-AUC also compares addresses from different groups. Average precision summarizes precision at recall increments across the ranked cohort and depends on prevalence. The three metrics answer different questions.

A deterministic pointwise function with fixed weights and identical effective inputs assigns equal outputs within a group. Every mixed group would then score 0.5 in pair concordance. This mathematical reference requires the same transforms and deterministic evaluation. Snapshot, identity, extra missingness indicators, neighborhood features, relation structure, memory, batch context or stochastic inference can violate the identical-input premise. For this study the graph can distinguish identical target vectors. This result alone cannot identify which graph signal is responsible.
