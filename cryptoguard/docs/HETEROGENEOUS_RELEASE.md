# CryptoGuard Track B: Heterogeneous GNN Roadmap and Research Overview

**M4.4 complete · 129 accepted runs** · [Synthesis](../docs/M44_SYNTHESIS.md) · [Notebook 12](../notebooks/12_elliptic_pp_multitask_gnn.ipynb) · [Benchmark](../reports/heterogeneous/mtl/benchmark.csv) · [Research roadmap](../docs/TRACK_B_ROADMAP.md)

## Overview and Milestone Status

**M4.4.2 R-GCN Corrective v2 — ACCEPTED AND FROZEN under the approved empirical numerical protocol.**

The five studies comprise **129 accepted production runs** across 43 configurations (24 + 36 + 18 + 36 + 15). Validation only. The 36 corrected experiments passed 108 CUDA checkpoint reloads with zero native decision discrepancies. CPU FP64 changed 119 decisions. T2 versus T1 and formal numerical certification remain inconclusive. The original failed execution is excluded.

| Milestone | Model | Status | Runs |
| --- | --- | --- | --- |
| M4.4.1 | Heterogeneous GraphSAGE | ACCEPTED AND FROZEN | 24 runs |
| M4.4.2 | [R-GCN Corrective v2](RGCN_CORRECTIVE_V2.md) | ACCEPTED AND FROZEN | 36 runs |
| M4.4.3 | HGT | ACCEPTED AND FROZEN | 18 runs |
| M4.4.4 | Directed structural encoding | ACCEPTED AND FROZEN | 36 runs |
| M4.4.5 | Multi-task learning | ACCEPTED AND FROZEN | 15 runs |

The heterogeneous series ends at M4.4.5. The findings concern retrospective classification.

## Validation Protocol and Methodological Boundaries

Evaluation is validation only: training uses time steps 1-29, validation uses steps 30-34, and held-out steps 35-49 remain sealed. Training-only preprocessing and cutoff graphs cannot undo whole-release standardization or establish within-step availability.

Evaluations use three seeds (42, 123, 2024), with the pilot counted once. Repeated validation limits inference.

## Model-Specific Explanations and Validation Findings

- **M4.4.1 Heterogeneous GraphSAGE (ACCEPTED AND FROZEN, 24 runs):** Aggregates neighbor representations per relation type across heterogeneous transaction and address interactions.
- **M4.4.2 R-GCN Corrective v2.** Independent T1 reached 0.932999 transaction AP. Its difference from T2 changed sign across precisions. A1 reached 0.785602 address AP. The historical execution failed frozen decision replay and stays closed with limitations. Only corrected results enter this benchmark.
- **M4.4.3 HGT (ACCEPTED AND FROZEN, 18 runs):** A Heterogeneous Graph Transformer that applies type-dependent attention over typed nodes and relations. Learned HGT achieved higher mean address AP than GraphSAGE, with substantial variability. Within HGT, learned attention over uniform attention and bipartite HGT over full HGT each won six of six comparisons, but both are descriptive only due to parameter-count confounding. HGT CUDA reproducibility passed, while CPU FP64 sensitivity is separate.

## Public Release Scope, Data Access, and Citation

The historical table covers the first four studies. Legacy run and contrast files now contain HGT only. The original HGT report excluded the failed historical R-GCN execution. The corrected study uses frozen GraphSAGE controls independently.
Individual predictions and fitted thresholds are excluded.

No Elliptic++ data are redistributed here; readers need independent permission for real data.

Citation: Youssef Elmougy and Ling Liu, Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics, KDD 2023, DOI 10.1145/3580305.3599803.

## Reproduce the public results

The publication branch provides the model implementations and a data-free way to reproduce the **presentation** of the validation results. Its files are not byte-identical copies of the private freeze. Original training, checkpoint replay and score-level verification require separately authorized inputs and private artifacts. No command below trains on Elliptic++ or scores the held-out partition.

### Public inputs and interpretation

- [Validation table](../reports/heterogeneous/validation_ap.csv) covers 38 configurations. GraphSAGE and HGT retain three-decimal summaries. Corrective v2 and DSE use six decimals. Each reports mean AP and sample SD across three seeds. Capacity, graph support, attention, feature width and numerical protocols differ across studies. Same-looking controls in separate fits are distinct runs.
- [Comparison chart](../reports/heterogeneous/validation_ap.svg) uses only the rounded table. Error bars show sample SD, not confidence intervals. Compare configurations within a target only. Transaction and address tasks differ in prevalence and evaluation cohort.
- T denotes transaction classification. A denotes address classification using the first-appearance cohort. The control labeled 0 is single-type. Structure 1 uses bipartite edges and 2 uses the full schema. Lowercase c marks constant auxiliary features. R-GCN suffixes name relation weight sharing choices. HGT prefixes H and U mean learned and uniform attention respectively.
- [Notebook 08](../notebooks/08_graphsage_public.ipynb) reads GraphSAGE summaries. Notebook 09 reads [corrected metrics](../reports/heterogeneous/rgcn_metrics.csv) and [16 paired AP differences](../reports/heterogeneous/rgcn_pairs.csv) in raw AP units. Notebook 10 reads [18 HGT runs](../reports/heterogeneous/validation_runs.csv) and [eight HGT contrasts](../reports/heterogeneous/contrasts.csv). Notebook 11 uses the DSE tables below. See [provenance](../reports/heterogeneous/provenance.json).

![Validation AP by model, configuration and task](../reports/heterogeneous/validation_ap.svg)

### Numerical interpretation

For the HGT run table only, F1 and MCC are calculated at the validation-selected operating point. Each is rounded to two decimals in the public run table. AP and ROC-AUC use five and four decimals respectively. Sample deviations use two degrees of freedom. A signed contrast is 100 times the within-seed AP difference calculated before rounding. Columns d42, d123 and d2024 are expressed in percentage points. The prefix G- names the M4.4.1 controls. The reported elapsed seconds describe the fit stage including validation. HGT's additional audit and checkpoint replay time is excluded. Timings depend on the execution environment.

### Inspect the aggregate charts

Start in the repository root with a fresh Python environment. The chart notebooks require NumPy, pandas, Matplotlib and a Python Jupyter kernel. Install them in that environment and run the notebooks with Jupyter, for example with these commands.

```text
python -m pip install numpy pandas matplotlib nbconvert ipykernel
python -m nbconvert --to notebook --execute --stdout cryptoguard/notebooks/08_graphsage_public.ipynb
python -m nbconvert --to notebook --execute --stdout cryptoguard/notebooks/09_elliptic_pp_rgcn.ipynb
python -m nbconvert --to notebook --execute --stdout cryptoguard/notebooks/10_elliptic_pp_hgt.ipynb
```

The commands stream results without changing the notebooks. For interactive viewing open [GraphSAGE](../notebooks/08_graphsage_public.ipynb), [R-GCN](../notebooks/09_elliptic_pp_rgcn.ipynb) or [HGT](../notebooks/10_elliptic_pp_hgt.ipynb) and run all cells.

### Check the research code

Use the [tested CPU setup](RGCN_CORRECTIVE_V2.md) for this release. From the repository root run the following commands.

```text
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e "./cryptoguard[ml,dev]"
python -m pytest -q cryptoguard/tests
```

The public tests use fixtures without restricted datasets. Type validation in some public HGT helpers raises `TypeError` for malformed input. The synthetic corruption test checks for a specific bitwise replay rejection. Neither change alters the acceptance tolerances. A CUDA-specific test requires a CUDA device. The earlier publication checks used Python 3.13.6, PyTorch 2.15.0+cu132 and PyG 2.8.1. These describe the verification environment and do not specify an exact training environment.

| Component | Public source |
| --- | --- |
| Temporal graph assembly | [Cutoff-aware graph store and sampling](../src/cryptoguard/data/elliptic_pp/heterogeneous_graphs.py) |
| GraphSAGE | [Model](../src/cryptoguard/models/gnn/hetero_graphsage.py), [configuration](../configs/gnn/hetero_graphsage.yaml), [runner](../scripts/run_heterogeneous_graphsage.py) |
| R-GCN | [Typed layers](../src/cryptoguard/models/gnn/rgcn.py), [deterministic model](../scripts/rgcn_v2_core.py), [design](../scripts/rgcn_study.py), [fit](../scripts/rgcn_v2_fit.py), [audit](../scripts/rgcn_v2_audit.py) |
| HGT | [Model](../src/cryptoguard/models/gnn/hgt.py), [configuration and metrics](../scripts/hgt_study.py), [pilot fit](../scripts/hgt_pilot_fit.py), [verification](../scripts/hgt_pilot_verify.py) |

These are research utilities. The model-specific entry points take different inputs. The GraphSAGE real-data runner requires local permission documentation. The HGT pilot fit helper is restricted to the pilot seed. Private experiment supervisors, authorizations and freeze verifiers are not distributed. Only the reusable validation controls are retained in the [GraphSAGE verification helper](../scripts/verify_m441.py). Keep real-data outputs and permission documents private. See the [original publication](https://doi.org/10.1145/3580305.3599803) and the authors' [dataset repository](https://github.com/git-disl/EllipticPlusPlus).

## M4.4.4 · Directed structural encoding

**Accepted and frozen under the validation-only protocol.** The study crossed GraphSAGE (GS) and HGT with transaction (T1) and first-appearance address (A1) classification. Three input conditions and seeds 42, 123 and 2024 yielded 36 fits. Training used steps 1–29. Steps 30–34 were reused for validation and model selection. Steps 35–49 remained sealed.

C0 uses the original features. C1 adds incoming and outgoing walk counts of lengths one through three from auxiliary directed graphs. Counts use log1p and training-period standardization. The auxiliary graphs add information beyond the four bipartite message-passing relations. C2 adds six standard-normal channels to match C1's width. Both add 768 parameters over C0. Differences across backbones also reflect unequal parameter counts.

HGT on addresses gained 0.0371 mean AP against C0 and 0.0518 against C2, winning all three seeds against each control. GraphSAGE on addresses beat C0 in three seeds and C2 in two. On transactions both backbones lost mean AP against C0. GraphSAGE lost to both controls in all three seeds. Three seeds and repeated validation use limit generalization. This retrospective analysis cannot establish arrival-time performance or a causal effect.

All 108 CUDA reloads reproduced the archived logits, probabilities and decisions under the prescribed stack. CPU FP64 changed 20 decisions across 20 runs at the frozen validation optimum. No paired AP sign reversed. Reoptimizing the threshold recovered decision agreement but leaves the original sensitivity finding intact.

[Notebook 11](../notebooks/11_elliptic_pp_heterogeneous_dse.ipynb) reads the [12 configuration summaries](../reports/heterogeneous/dse/validation_ap.csv) and [14 paired summaries](../reports/heterogeneous/dse/paired_ap.csv). These tables report raw AP units rounded to six decimals, with sample SD across three seeds. Contrasts use unrounded within-seed differences. Positive counts exclude ties. Interactions compare HGT's C1 minus C0 change with GraphSAGE's. The notebook reproduces aggregate views only.

See the [design](../configs/gnn/heterogeneous_dse_v1.json), [walk construction](../scripts/m444_walks.py), [model inputs](../scripts/m444_model.py) and [verification](../scripts/m444_replay.py). The private execution ledger and experiment bundles are excluded. Run `python -m pytest -q tests -k m444` in the cryptoguard directory with the graph dependencies installed to exercise synthetic fixtures.

## M4.4.5 · Multi-task learning

[Notebook 12](../notebooks/12_elliptic_pp_multitask_gnn.ipynb) and the [results guide](../reports/heterogeneous/mtl/README.md) cover five arms at three seeds. The [complete benchmark](../reports/heterogeneous/mtl/benchmark.csv) has 46 task rows. Three joint configurations each contribute two task summaries but only three runs per configuration. Count 43 distinct study and configuration pairs, giving 129 accepted fits.

Each of nine joint comparisons improved address AP and reduced transaction AP against its matched single-task control. MT-EQUAL reached address AP 0.863788. The best transaction mean, 0.938413, belongs to the single-task MT-TX control. The best address mean, 0.882940, belongs to HGT with directed encoding. Conflict occurred in 44.65% of shared gradient pairs. This is descriptive evidence. CPU FP64 changed 25 frozen decisions without reversing a comparison. Formal certification remains inconclusive. See the [scientific synthesis](M44_SYNTHESIS.md) for limitations.
