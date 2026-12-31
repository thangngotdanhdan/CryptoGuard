# CryptoGuard research notebooks

**M4.11 · Controlled static versus temporal comparison · ACCEPTED AND FROZEN** · 225 unique validation experiments across 75 scientific configurations.

[Notebook 16](../notebooks/16_elliptic_pp_controlled_comparison.ipynb) · [Comparison guide](../docs/M411_COMPARISON.md) · [Combined benchmark](../reports/controlled_comparison/benchmark.csv)

[Notebook 15](../notebooks/15_elliptic_pp_temporal_gnn.ipynb) · [Temporal GNN study](../docs/M410_TEMPORAL.md) · [M4.10 benchmark](../reports/temporal_gnn/benchmark.csv) · [Notebook 14](../notebooks/14_elliptic_pp_temporal_stacking.ipynb) · [Temporal stacking study](../docs/M481_STACKING.md) · [M4.8.1 benchmark](../reports/temporal_stacking/benchmark.csv) · [Notebook 13](../notebooks/13_elliptic_pp_hybrid_models.ipynb) · [Hybrid methods](../docs/M48_HYBRID.md) · [Roadmap](../docs/TRACK_B_ROADMAP.md)

The primary comparison found no consistent AP advantage for observed gaps over permuted positive gaps. Equivalence remains unproven. The reuse-only control improved transaction AP over static at all three seeds.

**M4.4 complete · 129 accepted runs** · [Synthesis](../docs/M44_SYNTHESIS.md) · [Notebook 12](../notebooks/12_elliptic_pp_multitask_gnn.ipynb) · [Benchmark](../reports/heterogeneous/mtl/benchmark.csv) · [Research roadmap](../docs/TRACK_B_ROADMAP.md)

**M4.4.2 R-GCN Corrective v2 — ACCEPTED AND FROZEN under the approved empirical numerical protocol.**

The five studies comprise **129 accepted production runs** across 43 configurations (24 + 36 + 18 + 36 + 15). Validation only. The 36 corrected experiments passed 108 CUDA checkpoint reloads with zero native decision discrepancies. CPU FP64 changed 119 decisions. T2 versus T1 and formal numerical certification remain inconclusive. The original failed execution is excluded. [Numerical verification and reproduction](../docs/RGCN_CORRECTIVE_V2.md)

Track A concerns the original Elliptic release. Track B concerns Elliptic++ archival validation. The last six entries are sanitized derivatives of the corresponding studies. Only notebooks present in this publication candidate are linked.

| No. | Title | Objective | Dataset | Approach | Scientific status |
| --- | --- | --- | --- | --- | --- |
| 01 | [Elliptic exploratory analysis](01_elliptic_eda.ipynb) | Examine activity, label coverage and topology | Elliptic | Directed graph and time-series exploration | Completed exploration, Track A |
| 02 | [Tabular baselines](02_tabular_baselines.ipynb) | Compare classifier families and feature sets | Elliptic | Dummy, logistic regression, random forest, XGBoost and MLP | Frozen archival validation, Track A |
| 03 | GNN benchmark synthesis *(unpublished)* | Compare graph baselines and assess leakage | Elliptic | GCN, GraphSAGE and GAT | Frozen archival validation, Track A |
| 04 | Elliptic++ data audit *(unpublished)* | Check temporal availability, quality and relations | Elliptic++ | Schema and temporal audit | Completed audit, Track B |
| 05 | Transaction and address baselines *(unpublished)* | Establish tabular reference results | Elliptic++ | Feature ablations and tabular models | Completed archival validation, Track B |
| 06 | [Homogeneous graph models](06_elliptic_pp_homogeneous_gnn.ipynb) | Measure direction and aggregation effects | Elliptic++ | GCN, GraphSAGE, GAT and controls | M4.3 complete, M4.3.1 frozen |
| 07 | [Structural and positional encoding](07_elliptic_pp_structural_positional_encoding.ipynb) | Test structural descriptors on directed graphs | Elliptic++ | Directed structural encoding and controls | M4.3.2 frozen |
| 08 | [Heterogeneous GraphSAGE](08_graphsage_public.ipynb) | Establish typed message-passing baselines | Elliptic++ | Relation means and temporal graph controls | M4.4.1 ACCEPTED AND FROZEN |
| 09 | [Relational graph convolution](09_elliptic_pp_rgcn.ipynb) | Test relation weighting and numerical stability | Elliptic++ | R-GCN with independent, tied and basis weights | M4.4.2 Corrective v2 ACCEPTED AND FROZEN |
| 10 | [Heterogeneous graph transformer](10_elliptic_pp_hgt.ipynb) | Test attention and graph structure | Elliptic++ | Learned and uniform HGT, matched GraphSAGE | M4.4.3 ACCEPTED AND FROZEN |
| 11 | [Directed structural encoding](11_elliptic_pp_heterogeneous_dse.ipynb) | Compare walk counts with baseline and matched noise | Elliptic++ | GraphSAGE and HGT | M4.4.4 ACCEPTED AND FROZEN |
| 12 | [Multi-task learning](12_elliptic_pp_multitask_gnn.ipynb) | Measure transfer | Elliptic++ | Shared GraphSAGE | M4.4.5 ACCEPTED AND FROZEN |
| 13 | [Hybrid models](13_elliptic_pp_hybrid_models.ipynb) | Test frozen representations | Elliptic++ | GraphSAGE and XGBoost | M4.8 ACCEPTED AND FROZEN |
| 14 | [Temporal stacking](14_elliptic_pp_temporal_stacking.ipynb) | Compare matched historical supervision | Elliptic++ | GraphSAGE, MLP and XGBoost | M4.8.1 ACCEPTED AND FROZEN |
| 15 | [Temporal GraphSAGE](15_elliptic_pp_temporal_gnn.ipynb) | Compare unit, true and randomized message gains | Elliptic++ | Typed GraphSAGE | M4.10 ACCEPTED AND FROZEN |
| 16 | [Controlled comparison](16_elliptic_pp_controlled_comparison.ipynb) | Separate reuse from elapsed duration | Elliptic++ | Matched GraphSAGE | M4.11 ACCEPTED AND FROZEN |

Notebooks 03, 04 and 05 are historical prerequisites outside this publication tree. No download is implied. The public views for 08, 09, 10 and 11 use only the accompanying aggregate reports. Readers can open them without the restricted dataset. No held-out score is reported.

See the [research guide](../docs/HETEROGENEOUS_RELEASE.md) and [08–10 source mapping](../reports/heterogeneous/provenance.json).
