# M4.4 | What heterogeneous graphs add to validation ranking

**Complete · 43 configurations · 129 accepted production runs.** Each configuration used seeds 42, 123 and 2024. We asked whether typed neighbors, relation handling, structural context or shared supervision improve illicit-node ranking on Elliptic++. Training used steps 1–29 and validation used 30–34. Steps 35–49 remain sealed. AP is average precision. Values below are means and sample standard deviations.

| Study | Arms × seeds | Transaction leader | AP | Address leader | AP |
| --- | ---: | --- | ---: | --- | ---: |
| GraphSAGE | 8 × 3 | T1 | 0.936947 ± 0.006425 | A1 | 0.820585 ± 0.032308 |
| R-GCN Corrective v2 | 12 × 3 | T1 independent | 0.932999 ± 0.001171 | A1 independent | 0.785602 ± 0.034916 |
| HGT | 6 × 3 | H-T1 | 0.923218 ± 0.013678 | H-A1 | 0.845877 ± 0.068151 |
| Directed structural encoding | 12 × 3 | GS T1 C0 | 0.938066 ± 0.004459 | HGT A1 C1 | **0.882940 ± 0.025198** |
| Multi-task study | 5 × 3 | MT-TX | **0.938413 ± 0.000712** | MT-EQUAL | 0.863788 ± 0.009463 |

## Architecture and task dependence

GraphSAGE aggregates typed neighbor means. T1 and A1 outscored the wider T2 and A2 graphs on average. More edges can mix contexts with different label relevance. R-GCN learns directed relation transforms. Within T2, independent transforms reached 0.9326 versus 0.9254 for tying and 0.9230 for basis decomposition. The small independent T2 versus T1 contrast remains numerically inconclusive. The original failed R-GCN execution remains scientifically blocked and contributes zero accepted runs.

HGT conditions attention on node and edge types. H-T1 and H-A1 exceeded U-T1 (0.8923) and U-A1 (0.7590) respectively. The strongest HGT address result also has substantial seed variability. These comparisons cannot isolate attention from differences in parameterization.

The structural study added directed graph statistics with matched controls. For HGT addresses, C1 exceeded C0 by 3.71 AP points and noise C2 by 5.18 points, with gains in all seeds. GraphSAGE transaction C1 fell from the C0 mean of 0.9381 to 0.8959, below noise at 0.9325. There is no uniform structural benefit.

## Sharing and optimization

The transaction leader MT-TX is a **single-task control**. For each of three joint arms across three seeds, address AP rose and transaction AP fell against matched controls. Equal weighting gained 9.060 address points and lost 3.558 transaction points. Increasing transaction weight to 0.75 reduced the transaction loss to 2.280 points while retaining 7.527 address points. These two arms form the joint mean-AP frontier. Increasing address weight to 0.75 lost ground on both means relative to equal weighting.

MT-ADDR selected epoch 1 on seed 42 (AP 0.693751), versus epochs 17 and 19 on confirmations (0.818516 and 0.807292). Equal weighting still gained 5.436 address points on the two confirmations alone. This exploratory sensitivity check leaves the primary three-seed comparison intact.

Unweighted shared gradients opposed one another on 44.65% of 57,750 updates. This association cannot explain the losses causally. Equal weighting selected earlier than MT-TX and later than MT-ADDR for every seed. Exposure, absolute loss scale and joint stopping confound interpretation.

## Cost, numerical evidence and limits

A joint model allocates 52,034 parameters, half the combined allocation of the two controls. Each active loss reaches 39,617. MT-EQUAL consumed 57%, 72% and 43% of the corresponding combined control wall time. The 15 runs totaled 13.934 wall hours with 94 MiB peak CUDA reservation. A host-memory interruption required exact continuation. A separate 22,795-second interval in the last fit includes an unclassified delay. Timers include host overhead and cannot establish GPU busy time. Historical allocator metrics and timing scopes differ.

All 45 MTL native reloads reproduced ordered logits and probabilities bitwise with zero decision discrepancies. CPU FP64 changed 25 decisions at frozen optima and none at 0.5. No paired direction reversed. Formal numerical certification remains inconclusive. Corrected R-GCN acceptance is empirical and retains its FP64 qualification.

Cross-study leaders are descriptive. Only within-study controls match the specified comparisons. Training procedures, inputs, validation selection and capacity differ. Repeated validation, three seeds and upstream feature provenance preclude significance, deployment or prospective claims. Prefer task-specific reporting over a single combined score.

Elliptic++ remains subject to its original distribution terms. Obtain data from its authorized source and cite [Elmougy and Liu, KDD 2023](https://doi.org/10.1145/3580305.3599803). No dataset redistribution is included.
