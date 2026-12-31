# CryptoGuard++

**M4.11 · Controlled static versus temporal comparison · ACCEPTED AND FROZEN** · 225 unique validation experiments across 75 scientific configurations.

[Notebook 16](cryptoguard/notebooks/16_elliptic_pp_controlled_comparison.ipynb) · [Comparison guide](cryptoguard/docs/M411_COMPARISON.md) · [Combined benchmark](cryptoguard/reports/controlled_comparison/benchmark.csv)

[Notebook 15](cryptoguard/notebooks/15_elliptic_pp_temporal_gnn.ipynb) · [Temporal GNN study](cryptoguard/docs/M410_TEMPORAL.md) · [M4.10 benchmark](cryptoguard/reports/temporal_gnn/benchmark.csv) · [Notebook 14](cryptoguard/notebooks/14_elliptic_pp_temporal_stacking.ipynb) · [Temporal stacking study](cryptoguard/docs/M481_STACKING.md) · [M4.8.1 benchmark](cryptoguard/reports/temporal_stacking/benchmark.csv) · [Notebook 13](cryptoguard/notebooks/13_elliptic_pp_hybrid_models.ipynb) · [Hybrid methods](cryptoguard/docs/M48_HYBRID.md) · [Roadmap](cryptoguard/docs/TRACK_B_ROADMAP.md)

The primary comparison found no consistent AP advantage for observed gaps over permuted positive gaps. Equivalence remains unproven. The reuse-only control improved transaction AP over static at all three seeds.

**M4.4 scientifically complete · 43 configurations · 129 accepted runs** · [Synthesis](cryptoguard/docs/M44_SYNTHESIS.md) · [Notebook 12](cryptoguard/notebooks/12_elliptic_pp_multitask_gnn.ipynb) · [Benchmark](cryptoguard/reports/heterogeneous/mtl/benchmark.csv) · [Research roadmap](cryptoguard/docs/TRACK_B_ROADMAP.md)

## Elliptic++ heterogeneous models

**M4.4.5 Multi-task learning — ACCEPTED AND FROZEN.** All nine matched joint comparisons improved address AP and reduced transaction AP.

**M4.4.2 R-GCN Corrective v2 — ACCEPTED AND FROZEN under the approved empirical numerical protocol.**

The five studies comprise **129 accepted production runs** across 43 configurations (24 + 36 + 18 + 36 + 15). Validation only. The 36 corrected experiments passed 108 CUDA checkpoint reloads with zero native decision discrepancies. CPU FP64 changed 119 decisions. T2 versus T1 and formal numerical certification remain inconclusive. The original failed execution is excluded. [Numerical verification and reproduction](cryptoguard/docs/RGCN_CORRECTIVE_V2.md)

[Notebook index](cryptoguard/notebooks/README.md) | [Roadmap and reproduction guide](cryptoguard/docs/HETEROGENEOUS_RELEASE.md) · [M4.4.1–4 validation AP table](cryptoguard/reports/heterogeneous/validation_ap.csv) · [M4.4.1–4 comparison figure](cryptoguard/reports/heterogeneous/validation_ap.svg)

| Track B milestone | Scientific status |
| --- | --- |
| [4.4.1 Heterogeneous GraphSAGE](cryptoguard/notebooks/08_graphsage_public.ipynb) | ACCEPTED AND FROZEN |
| [4.4.2 R-GCN Corrective v2](cryptoguard/notebooks/09_elliptic_pp_rgcn.ipynb) | ACCEPTED AND FROZEN |
| [4.4.3 HGT](cryptoguard/notebooks/10_elliptic_pp_hgt.ipynb) | ACCEPTED AND FROZEN |
| [4.4.4 Directed structural encoding](cryptoguard/notebooks/11_elliptic_pp_heterogeneous_dse.ipynb) | ACCEPTED AND FROZEN |
| [4.4.5 Multi-task learning](cryptoguard/notebooks/12_elliptic_pp_multitask_gnn.ipynb) | ACCEPTED AND FROZEN |

This release provides research code and rounded validation summaries. It omits private evidence and cannot reproduce the full freeze byte for byte. Steps 35–49 remain sealed. See [Elmougy and Liu, KDD 2023](https://doi.org/10.1145/3580305.3599803) for Elliptic++.

Earlier milestones below retain their historical scope. References marked *archive only* are unavailable in this checkout.

Reproducible Graph Machine Learning research repository for illicit Bitcoin transaction screening on the Elliptic dataset.

The Python package, documentation, scripts, and test suite reside in [`cryptoguard/`](cryptoguard/README.md).

> **Research scope and historical roadmap (Milestone 4.1):** CryptoGuard++ separates its research into three non-interchangeable tracks ([`ROADMAP_DECISION_M4_1.md`](cryptoguard/docs/ROADMAP_DECISION_M4_1.md)):
> - **Track A — Original Elliptic Archival Validation Benchmark (FROZEN in Milestone 3.9.4):** Controlled comparison of tabular and GNN architectures on the original Elliptic CSVs (`160` unique validation runs recomputed with `0.000e+00` discrepancy; held-out test `35–49` reserved and unscored) under a release-era retrospective cutoff. See `cryptoguard/reports/track_a/benchmark_summary.md` *(archive only)* and `cryptoguard/reports/track_a/freeze_decision.md` *(archive only)*.
> - **Track B — Elliptic++ Architecture Development & Archival Evaluation (validation studies through M4.4.5):** Heterogeneous transaction + wallet-address graph learning on the official Elliptic++ release (`203,769` txs, `822,942` addresses, `4` relations; `cryptoguard/reports/milestone_4_1/integration_summary.md` *(archive only)*). **Track B is NOT leakage-free**: it inherits Track A transaction leakage (`F1–F3`), future-dependent `out_txs_degree`, static whole-window wallet features (`0 / 55` change across repeated time steps), and untimestamped `AddrAddr` projections. Directed Structural Encoding (`DSE`) is retained as an optional structural encoding module ([`milestone_4_3_2_freeze_summary.md`](cryptoguard/reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md)). Held-out `steps 35–49` have zero experimental participation across all completed milestones (`0` test evaluations).
> - **Track C — Leakage-Controlled Evaluation & Point-in-Time Reconstruction (DEFERRED to Milestone 6, Unimplemented):** Future point-in-time blockchain reconstruction and Liang-feature controlled evaluation (`TRACK_B_ROADMAP.md` *(archive only)* preserved as historical Milestone 3.9.4 record).

## Milestone Progress

| Milestone | Scope | Status |
|---|---|---|
| **Milestone 1** | Dataset loader, strict `int64` validation, directed PyG graph, chronological split (`1–29` / `30–34` / `35–49`), isolated partitioning, train-only scaling | **Complete** |
| **Milestone 2.1** | Shared model-agnostic evaluation framework (`cryptoguard.evaluation`: metrics, validation thresholding, temporal evaluation, plots, JSON/CSV serialization) | **Complete** |
| **Milestone 2.2** | Tabular baselines & controlled `93` vs. `165` feature ablation (validation split `30–34` only; held-out test `35–49` untouched) | **Complete (Validation Phase, Track A)** — All 5 models (Dummy, Logistic Regression, Random Forest, XGBoost, MLP) verified under pinned CPU reference environment (`17` schema `v2.2.2` bundles) |
| **Milestones 3.1–3.8** | Euclidean GNN training foundation, GCN, GraphSAGE (`mean`, `mlp_mean`, `pooling`, `lstm`), GAT architectural & capacity ablations, multi-seed robustness (M3.6), graph-structure ablation (M3.7), and direction-aware GraphSAGE ablation (M3.8) | **Complete (Validation Phase, Track A)** — `116` distinct GNN runs preserved on validation (`30–34`); held-out test `35–49` untouched |
| **Milestone 3.9** | Independent end-to-end data leakage, feature provenance, information-flow, and reproducibility audit (`F1–F11`) | **Complete** — Historical summary published in `cryptoguard/reports/milestone_3_9/audit_summary.md` *(archive only)* |
| **Milestone 3.9.1** | Benchmark protocol correction (`EXPERIMENT_PROTOCOL.md` v1.1), provenance & limitations documentation, Track A / Track B split, and bit-for-bit archival preservation | **Complete** — Deliverable summary in `cryptoguard/reports/milestone_3_9_1/protocol_correction_summary.md` *(archive only)* |
| **Milestone 3.9.2** | Track B feasibility study, Elliptic++ schema/mapping rights audit, Liang pipeline audit, and bounded 150-target pilot design | **Complete (Conditionally Feasible, Rights Blockers Identified)** — `cryptoguard/reports/milestone_3_9_2/feasibility_report.md` *(archive only)* |
| **Milestone 3.9.3** | Released-feature sensitivity analysis on Track A | **Explicitly Deferred** — Prioritizing leakage-resistant Track B reconstruction over further runs on leaked released features |
| **Milestone 3.9.4** | **Track A Archival Validation Benchmark Freeze** (`160` unique runs recomputed, `reports/track_a/`, finalized read-only `03_gnn_benchmarks.ipynb`, storage audit, Track B roadmap) | **Complete (Track A Frozen)** — `cryptoguard/reports/milestone_3_9_4/milestone_summary.md` *(archive only)* |
| **Milestone 4.1** | **Elliptic++ Integration & Temporal Data Audit (Track B)** (`src/cryptoguard/data/elliptic_pp/`, official 8-file acquisition & SHA-256 verification, temporal modes, PyG `Data`/`HeteroData`, `04_elliptic_pp_eda.ipynb`, 12 audit reports) | **Complete** — `cryptoguard/reports/milestone_4_1/integration_summary.md` *(archive only)* |
| **Milestone 4.2** | **Elliptic++ Transaction & Address Tabular Baselines (Track B)** (`T1–T4` transaction and `A1–A2` address baselines, `19` cutoff-consistent historical topology address features, `05_elliptic_pp_tabular_baselines.ipynb`) | **Complete** — `cryptoguard/reports/milestone_4_2/` |
| **Milestone 4.3** | **Elliptic++ Homogeneous GNN Baselines (Track B)** (GCN, GraphSAGE-Mean, Dir-GraphSAGE, Standard GAT, GAT-Root-Linear, Self-Only across `T4`/`A1`/`A2`; `06_elliptic_pp_homogeneous_gnn.ipynb`) | **Complete** — `cryptoguard/reports/milestone_4_3/` |
| **Milestone 4.3.1** | **Multi-Aggregator GraphSAGE Ablation & Multi-Seed Confirmation (Track B)** (`19` exploratory + `15` multi-seed A2 incoming confirmation runs, `15/15` replayed, Notebook 06 Section 22) | **Complete and Frozen** — [`cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md`](cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md) |
| **Milestone 4.3.2** | **Structural & Positional Encoding — Directed Structural Encoding (`DSE`) (Track B)** (`4` T4 pilot + `30` T4 confirmation + `9` A2 confirmation runs, `43/43` replayed, `07_elliptic_pp_structural_positional_encoding.ipynb`; `DSE` retained as an optional structural encoding module) | **Complete and Frozen** — [`cryptoguard/reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md`](cryptoguard/reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md) |
| **Milestone 4.4** | Heterogeneous graph models (129 accepted runs) | See individual acceptance decisions above |
| **Milestones 4.5–6** | Track B relational/heterogeneous/temporal/hyperbolic models (M4.5–M5.5) and Track C leakage-controlled evaluation & point-in-time reconstruction (M6) | **Planned** — [`cryptoguard/docs/ROADMAP_DECISION_M4_1.md`](cryptoguard/docs/ROADMAP_DECISION_M4_1.md) |

## Tabular Baseline Status & Canonical Benchmark (Track A Archival Scope)

All five Milestone 2.2 tabular model builders are implemented under `cryptoguard/src/cryptoguard/models/tabular/` and verified on the validation split (`30–34`; held-out test `35–49` remains strictly untouched). Note that **model implementation completion** (all 5 models integrated) is distinct from **final Track A benchmark freeze** (deferred to Milestone 3.9.4).

- **Canonical CPU reference environment:** [`cryptoguard/configs/tabular/environment.cpu.lock.txt`](cryptoguard/configs/tabular/environment.cpu.lock.txt) (Python `3.13.6`, `numpy==2.5.5`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `matplotlib==3.11.2`). Flexible lower bounds remain in [`cryptoguard/pyproject.toml`](cryptoguard/pyproject.toml) (`[project.optional-dependencies] tabular`).
- **Canonical benchmark manifest (Git-tracked):** [`cryptoguard/reports/milestone_2_2_canonical_manifest.json`](cryptoguard/reports/milestone_2_2_canonical_manifest.json) records exact runtime/BLAS metadata, dataset SHA-256 checksums, resolved configs (including explicit MLP `batch_size=256` across both controlled and tuned runs), validation metrics, and frozen thresholds.
- **Output isolation policy:** Only the complete canonical 5-model `--mode all` run publishes shared reports (`milestone_2_2_summary.json`, combined comparison CSVs, and figures) directly under `experiments/tabular/`; any partial `--models`, single-mode (`ablation`/`tune`), or custom YAML run writes to an isolated `experiments/tabular/partial_runs/<run_tag>/` directory without overwriting shared reports.

### 1. Implemented Files & Notebook Sections

- **Random Forest:**
  - Source module: [`cryptoguard/src/cryptoguard/models/tabular/random_forest.py`](cryptoguard/src/cryptoguard/models/tabular/random_forest.py)
  - Collaborative notebook: Section 8 (`8.1`–`8.4`) of [`cryptoguard/notebooks/02_tabular_baselines.ipynb`](cryptoguard/notebooks/02_tabular_baselines.ipynb)
- **Multi-Layer Perceptron (MLP):**
  - Source module: [`cryptoguard/src/cryptoguard/models/tabular/mlp.py`](cryptoguard/src/cryptoguard/models/tabular/mlp.py)
  - Collaborative notebook: Section 10 (`10.1`–`10.4`) of [`cryptoguard/notebooks/02_tabular_baselines.ipynb`](cryptoguard/notebooks/02_tabular_baselines.ipynb)

### 2. Implementation & Registration Summary

1. **Model builders:**
   - In `random_forest.py`, `get_default_params() -> dict[str, Any]` and `build_random_forest_model(seed=42, params=None)` return an unfitted `sklearn.ensemble.RandomForestClassifier`.
   - In `mlp.py`, `get_default_params() -> dict[str, Any]` and `build_mlp_model(seed=42, params=None)` return an unfitted `sklearn.neural_network.MLPClassifier` with `early_stopping=False` (and explicitly reject `early_stopping=True` under the temporal protocol).
2. **Registered in the shared factory:** Both builders are wired into [`cryptoguard/src/cryptoguard/models/tabular/__init__.py`](cryptoguard/src/cryptoguard/models/tabular/__init__.py) and [`cryptoguard/src/cryptoguard/models/__init__.py`](cryptoguard/src/cryptoguard/models/__init__.py) (`IMPLEMENTED_TABULAR_MODELS`, `get_default_hyperparams()`, `build_tabular_model()`).
3. **Protocol & scaling policies preserved:**
   - Scaling policy (`MODEL_REQUIRES_SCALING` in `models/tabular/__init__.py`): `random_forest -> False` (unscaled `select_feature_set`), `mlp -> True` (`TrainOnlyStandardScaler` fit on `train_time` `1–29`).
   - Uses the shared hyperparameters and validation tuning grids in [`cryptoguard/configs/tabular/baselines.yaml`](cryptoguard/configs/tabular/baselines.yaml) (held-out test split `35–49` remains untouched).
4. **Run CLI & verification commands (from `cryptoguard/`):**
   ```bash
   # Partial or single-model runs write into isolated experiments/tabular/partial_runs/<tag>/
   python scripts/train_tabular.py --models random_forest
   python scripts/train_tabular.py --models mlp

   # Complete canonical 5-model benchmark (publishes shared summary, CSVs, figures & optional manifest)
   python scripts/train_tabular.py --write-manifest reports/milestone_2_2_canonical_manifest.json

   # Lint, format, and run tests
   python -m ruff check src tests scripts notebooks/02_tabular_baselines.ipynb
   python -m ruff format --check src tests scripts notebooks/02_tabular_baselines.ipynb
   python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning
   ```

## Documentation Index

- **Package overview & quickstart:** [cryptoguard/README.md](cryptoguard/README.md)
- **Feature & label provenance (M3.9.1):** cryptoguard/docs/DATA_PROVENANCE.md *(archive only)*
- **Benchmark limitations (M3.9.1):** cryptoguard/docs/BENCHMARK_LIMITATIONS.md *(archive only)*
- **Track A & Track B definitions (M3.9.1):** cryptoguard/docs/RESEARCH_TRACKS.md *(archive only)*
- **Evaluation protocol (v1.1):** [cryptoguard/docs/EXPERIMENT_PROTOCOL.md](cryptoguard/docs/EXPERIMENT_PROTOCOL.md)
- **Dataset specification:** [cryptoguard/docs/dataset.md](cryptoguard/docs/dataset.md)
- **Data leakage & temporal framing:** [cryptoguard/docs/data_leakage.md](cryptoguard/docs/data_leakage.md)
- **Research methodology:** [cryptoguard/docs/methodology.md](cryptoguard/docs/methodology.md)
- **Technical architecture:** [cryptoguard/docs/architecture.md](cryptoguard/docs/architecture.md)
- **Experimental setup & preserved results:** [cryptoguard/docs/experiments.md](cryptoguard/docs/experiments.md)
- **Milestone 1 completion report (archived with M3.9.1 addendum):** [cryptoguard/docs/milestone_1_report.md](cryptoguard/docs/milestone_1_report.md)
- **Milestone 4.1 Elliptic++ Integration & Temporal Audit (Track B):** cryptoguard/reports/milestone_4_1/integration_summary.md *(archive only)*
- **Elliptic++ EDA Notebook:** cryptoguard/notebooks/04_elliptic_pp_eda.ipynb *(archive only)*
- **Milestone 4.3.1 Freeze Summary (Multi-Aggregator GraphSAGE):** [cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md](cryptoguard/reports/milestone_4_3_1_confirmation/milestone_4_3_1_freeze_summary.md)
- **Milestone 4.3.2 Freeze Summary (Structural & Positional Encoding / DSE):** [cryptoguard/reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md](cryptoguard/reports/milestone_4_3_2_a2/milestone_4_3_2_freeze_summary.md)
- **Structural & Positional Encoding Notebook (Read-Only Artifacts):** [cryptoguard/notebooks/07_elliptic_pp_structural_positional_encoding.ipynb](cryptoguard/notebooks/07_elliptic_pp_structural_positional_encoding.ipynb)
- **Active Roadmap Decision Record (Track A/B/C, M4–M6):** [cryptoguard/docs/ROADMAP_DECISION_M4_1.md](cryptoguard/docs/ROADMAP_DECISION_M4_1.md)
- **Track A Frozen Benchmark Summary (M3.9.4):** cryptoguard/reports/track_a/benchmark_summary.md *(archive only)*
- **Track A Freeze Decision (M3.9.4):** cryptoguard/reports/track_a/freeze_decision.md *(archive only)*
- **Finalized GNN Research Notebook (Read-Only):** cryptoguard/notebooks/03_gnn_benchmarks.ipynb *(archive only)*
- **Track B Transition Roadmap (Planned, Unimplemented):** cryptoguard/docs/TRACK_B_ROADMAP.md *(archive only)*
- **Milestone 3.9.4 Freeze Summary & Storage Audit:** cryptoguard/reports/milestone_3_9_4/milestone_summary.md *(archive only)*
- **Tracked Milestone 3.9 audit summary:** cryptoguard/reports/milestone_3_9/audit_summary.md *(archive only)*
- **Milestone 3.9.1 protocol correction summary:** cryptoguard/reports/milestone_3_9_1/protocol_correction_summary.md *(archive only)*
