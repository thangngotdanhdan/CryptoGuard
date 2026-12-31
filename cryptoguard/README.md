# CryptoGuard++

**M4.11 · Controlled static versus temporal comparison · ACCEPTED AND FROZEN** · 225 unique validation experiments across 75 scientific configurations.

[Notebook 16](notebooks/16_elliptic_pp_controlled_comparison.ipynb) · [Comparison guide](docs/M411_COMPARISON.md) · [Combined benchmark](reports/controlled_comparison/benchmark.csv)

[Notebook 15](notebooks/15_elliptic_pp_temporal_gnn.ipynb) · [Temporal GNN study](docs/M410_TEMPORAL.md) · [M4.10 benchmark](reports/temporal_gnn/benchmark.csv) · [Notebook 14](notebooks/14_elliptic_pp_temporal_stacking.ipynb) · [Temporal stacking study](docs/M481_STACKING.md) · [M4.8.1 benchmark](reports/temporal_stacking/benchmark.csv) · [Notebook 13](notebooks/13_elliptic_pp_hybrid_models.ipynb) · [Hybrid methods](docs/M48_HYBRID.md) · [Roadmap](docs/TRACK_B_ROADMAP.md)

The primary comparison found no consistent AP advantage for observed gaps over permuted positive gaps. Equivalence remains unproven. The reuse-only control improved transaction AP over static at all three seeds.

**M4.4 scientifically complete · 43 configurations · 129 accepted runs** · [Synthesis](docs/M44_SYNTHESIS.md) · [Notebook 12](notebooks/12_elliptic_pp_multitask_gnn.ipynb) · [Benchmark](reports/heterogeneous/mtl/benchmark.csv) · [Research roadmap](docs/TRACK_B_ROADMAP.md)

## Elliptic++ heterogeneous models

**M4.4.5 Multi-task learning — ACCEPTED AND FROZEN.** All nine matched joint comparisons improved address AP and reduced transaction AP.

**M4.4.2 R-GCN Corrective v2 — ACCEPTED AND FROZEN under the approved empirical numerical protocol.**

The five studies comprise **129 accepted production runs** across 43 configurations (24 + 36 + 18 + 36 + 15). Validation only. The 36 corrected experiments passed 108 CUDA checkpoint reloads with zero native decision discrepancies. CPU FP64 changed 119 decisions. T2 versus T1 and formal numerical certification remain inconclusive. The original failed execution is excluded. [Numerical verification and reproduction](docs/RGCN_CORRECTIVE_V2.md)

[Notebook index](notebooks/README.md) | [Roadmap and reproduction guide](docs/HETEROGENEOUS_RELEASE.md) · [M4.4.1–4 validation AP table](reports/heterogeneous/validation_ap.csv) · [M4.4.1–4 comparison figure](reports/heterogeneous/validation_ap.svg)

| Track B milestone | Scientific status |
| --- | --- |
| [4.4.1 Heterogeneous GraphSAGE](notebooks/08_graphsage_public.ipynb) | ACCEPTED AND FROZEN |
| [4.4.2 R-GCN Corrective v2](notebooks/09_elliptic_pp_rgcn.ipynb) | ACCEPTED AND FROZEN |
| [4.4.3 HGT](notebooks/10_elliptic_pp_hgt.ipynb) | ACCEPTED AND FROZEN |
| [4.4.4 Directed structural encoding](notebooks/11_elliptic_pp_heterogeneous_dse.ipynb) | ACCEPTED AND FROZEN |
| [4.4.5 Multi-task learning](notebooks/12_elliptic_pp_multitask_gnn.ipynb) | ACCEPTED AND FROZEN |

This release provides research code and rounded validation summaries. It omits private evidence and cannot reproduce the full freeze byte for byte. Steps 35–49 remain sealed. See [Elmougy and Liu, KDD 2023](https://doi.org/10.1145/3580305.3599803) for Elliptic++.

Earlier milestones below retain their historical scope. References marked *archive only* are unavailable in this checkout.

Reproducible Graph Machine Learning research platform for explainable illicit Bitcoin transaction screening on the Elliptic dataset.

> **Status & Scope (through Milestone 4.4.5):** **Track A** (original Elliptic archival validation benchmark) is **FROZEN** (`160` unique validation runs recomputed; reports/track_a/benchmark_summary.md *(archive only)*). Under **Track B (Elliptic++)**, Milestones `4.1–4.3.2` are complete, with **Milestone 4.3.1** ([milestone_4_3_1_freeze_summary.md](reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md)) and **Milestone 4.3.2 — Structural & Positional Encoding** ([milestone_4_3_2_freeze_summary.md](reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md), [notebooks/07_elliptic_pp_structural_positional_encoding.ipynb](notebooks/07_elliptic_pp_structural_positional_encoding.ipynb)) **COMPLETE AND FROZEN**. Directed Structural Encoding (`DSE`, `src/cryptoguard/graph/encodings/directed_se.py`) is retained as an optional structural encoding module in the earlier homogeneous graph studies. Held-out test partitions (`steps 35–49`) have zero experimental participation across all completed milestones (`0` test evaluations).
>
> Neither Track A nor Track B is leakage-free; Track B evaluates heterogeneous, temporal, and geometric architectures on the official Elliptic++ archival release, while full point-in-time blockchain reconstruction is deferred to **Track C (Milestone 6)** ([docs/ROADMAP_DECISION_M4_1.md](docs/ROADMAP_DECISION_M4_1.md)).

## Documentation

| Document | Scope |
|---|---|
| docs/DATA_PROVENANCE.md *(archive only)* | Reconstructed Elliptic feature groups (`1–21`, `22–93` fixed block `575,059`, `94–129`, `130–165`), upstream z-scoring, label provenance, and `15` unresolved columns. |
| docs/BENCHMARK_LIMITATIONS.md *(archive only)* | Confirmed temporal leakage channels (`F1–F9`), permitted vs. prohibited claims, directional message-passing caveats, and open risks. |
| docs/RESEARCH_TRACKS.md *(archive only)* | Formal separation of Track A (active archival benchmark) and Track B (planned, unimplemented prospective benchmark). |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Binding v1.1 evaluation, isolation, and Track A / Track B protocol. |
| [docs/dataset.md](docs/dataset.md) | Elliptic dataset schema, labels, canonical feature sets (`local_only` / `local_plus_aggregated`), validation contract, and dataset limitations. |
| [docs/data_leakage.md](docs/data_leakage.md) | Application-side partition isolation (`F10`), train-only scaling, and dataset-inherent temporal leakage channels (`F1–F9`). |
| [docs/methodology.md](docs/methodology.md) | Problem formulation, mathematical definitions, preprocessing pipeline, and modeling/evaluation methodology. |
| [docs/architecture.md](docs/architecture.md) | Repository layout, module responsibilities, Mermaid data-flow diagram, dependency strategy, and key design trade-offs. |
| [docs/experiments.md](docs/experiments.md) | Verified split counts, preserved Milestone 2.2 & 3.1–3.8 validation summaries, configuration conventions, and verification commands. |
| [docs/milestone_1_report.md](docs/milestone_1_report.md) | Preserved Milestone 1 completion report (with Milestone 3.9.1 Historical Scope Addendum). |
| [docs/ROADMAP_DECISION_M4_1.md](docs/ROADMAP_DECISION_M4_1.md) | Active Track A / Track B / Track C roadmap decision record (Milestones `4–6`), M4.3.1 & M4.3.2 freeze addenda, and M4.4 handoff. |
| [reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md](reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md) | Milestone 4.3.1 freeze summary (`19` exploratory + `15` multi-seed A2 confirmation runs) and freeze manifest. |
| [reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md](reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md) | Milestone 4.3.2 freeze summary (`4` T4 pilot + `30` T4 confirmation + `9` A2 confirmation runs), cross-task DSE decision, and freeze manifest. |
| [notebooks/07_elliptic_pp_structural_positional_encoding.ipynb](notebooks/07_elliptic_pp_structural_positional_encoding.ipynb) | Executed Structural & Positional Encoding research notebook (`T4` pilot, `T4` confirmation, and `A2` confirmation; dynamically loaded, zero retraining). |
| reports/milestone_4_1/integration_summary.md *(archive only)* | Milestone 4.1 Elliptic++ integration summary, schema/alignment/temporal/split audits, leakage risk matrix, and resource usage. |
| notebooks/04_elliptic_pp_eda.ipynb *(archive only)* | Executed Elliptic++ EDA & temporal integrity notebook importing `cryptoguard.data.elliptic_pp` (zero training, held-out labels withheld). |
| reports/track_a/benchmark_summary.md *(archive only)* | Frozen Track A validation benchmark summary (`160` unique runs recomputed), canonical CSVs, 8 figures, and freeze_decision.md *(archive only)*. |
| notebooks/03_gnn_benchmarks.ipynb *(archive only)* | Finalized read-only Track A GNN research notebook executing from verified saved artifacts without retraining. |
| docs/TRACK_B_ROADMAP.md *(archive only)* | Planned (unimplemented) Track B temporal heterogeneous Elliptic++ roadmap (Milestones `4.1–5.3`) and rights/pilot gates. |
| reports/milestone_3_9_4/milestone_summary.md *(archive only)* | Milestone 3.9.4 freeze summary, verification report, storage inventory, Track B handoff, and remaining blockers. |
| reports/milestone_3_9/audit_summary.md *(archive only)* | Git-tracked Milestone 3.9 independent leakage audit summary (`F1–F11`), provenance tables, and SHA-256 references to local audit artifacts. |
| reports/milestone_3_9_1/protocol_correction_summary.md *(archive only)* | Milestone 3.9.1 protocol correction deliverables, documentation change log, and bit-for-bit archival integrity verification. |
| [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) | Research hypotheses, planned ablations, and paper outline. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branch workflow, research integrity rules, and PR checklist. |

## Quickstart

### 1. Dataset Setup

Download the [Elliptic Bitcoin Dataset (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and extract `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, and `elliptic_txs_classes.csv` into `cryptoguard/data/raw/elliptic/` (gitignored).

### 2. Installation

Run commands from `cryptoguard/` (Python 3.10+ required):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# Lightweight dev/CI install (NumPy + pytest + ruff)
python -m pip install -e ".[dev]"

# Tabular CPU install (adds pandas, scikit-learn, xgboost, joblib, pyyaml, matplotlib)
python -m pip install -e ".[dev,tabular]"

# Optional exact pinned Milestone 2 CPU reference environment:
python -m pip install -r configs/tabular/environment.cpu.lock.txt && python -m pip install --no-deps -e .

# Full ML install: install PyTorch for your CPU/CUDA platform first, then:
python -m pip install -e ".[ml,dev]"
```

Verified local environment: Python `3.13.6`, `numpy 2.5.5`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `torch`, `torch-geometric`, `pytest 9.2.0`. See [docs/architecture.md](docs/architecture.md) for the upstream PyG `torch.jit.script` `FutureWarning` note.

### 3. Canonical Partition-First Pipeline

```python
from cryptoguard.data import (
    load_elliptic,
    partition_graph_by_time,
    preprocess_graph_partitions,
    select_feature_set,
)
from cryptoguard.graph.build_graph import build_graph

dataset = load_elliptic("data/raw/elliptic")
graph = build_graph(dataset)

partitions = partition_graph_by_time(graph)
scaled = preprocess_graph_partitions(
    partitions,
    feature_set="local_plus_aggregated",  # or "local_only" (93 features)
    fit_on="train_time",                  # or "train_labeled"
)

# Unscaled copies for tree-based baselines (Random Forest / XGBoost)
raw_local = select_feature_set(dataset.x, "local_only")
```

### 4. Verification

```bash
python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning
python scripts/check_data.py
python scripts/check_graph.py
```

## Responsible Use

Predicted illicit probabilities under Track A are **release-era archival risk-screening signals** for controlled academic benchmarking on historical Elliptic data—not prospective real-time AML detection, not proof of wrongdoing, and not a production compliance system.
