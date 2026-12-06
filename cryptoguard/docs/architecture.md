# Technical Architecture

This document describes the repository layout, module responsibilities, data flow, public interfaces, and key engineering decisions for CryptoGuard++.

## Repository Organization

```text
CryptoGuard_GitHub_Starter/
├── .gitignore                         # Root Python, env, and OS hygiene ignores
├── .github/workflows/ci.yml           # Root CI: lightweight [dev] + tabular CPU [dev,tabular]
├── README.md                          # Top-level overview, milestone status & teammate handover
└── cryptoguard/
    ├── pyproject.toml                 # Package metadata, optional [dev]/[tabular]/[ml] extras
    ├── README.md                      # Project overview and documentation index
    ├── configs/
    │   ├── baseline.example.yaml      # Example experiment config
    │   └── tabular/
    │       ├── baselines.yaml         # Milestone 2.2 tabular ablation & explicit tuning config
    │       └── environment.cpu.lock.txt  # Pinned Milestone 2 canonical CPU reference stack
    ├── data/
    │   ├── raw/elliptic/              # Local Elliptic CSVs (gitignored)
    │   └── processed/                 # Derived artifacts (gitignored)
    ├── docs/                          # Technical documentation, frozen protocol, M1 report
    ├── experiments/tabular/           # Generated M2.2 tabular run artifacts (gitignored)
    ├── notebooks/
    │   ├── 01_elliptic_eda.ipynb
    │   └── 02_tabular_baselines.ipynb # Milestone 2.2 5-model tabular baselines & ablation walkthrough
    ├── reports/
    │   ├── milestone_2_2_canonical_manifest.json  # Git-tracked M2.2 canonical benchmark manifest
    │   └── figures/                   # Curated M1 EDA figures & summary (other outputs ignored)
    ├── scripts/
    │   ├── check_data.py              # Raw CSV schema/integrity check
    │   ├── check_graph.py             # End-to-end Elliptic PyG graph check
    │   ├── run_eda.py                 # Reproducible EDA summary & figure generator
    │   └── train_tabular.py           # Reproducible M2.2 tabular ablation & tuning CLI
    ├── src/cryptoguard/
    │   ├── data/
    │   │   ├── __init__.py            # Eager NumPy exports + lazy loader exports
    │   │   ├── validation.py          # Canonical constants + strict int64/array validators
    │   │   ├── elliptic_loader.py     # CSV ingestion and EllipticData builder
    │   │   ├── features.py            # Feature-set metadata, selection, and provenance
    │   │   ├── scaling.py             # Train-only StandardScaler (sklearn-equivalent)
    │   │   ├── temporal_split.py      # Chronological masks, labeled masks, split summaries
    │   │   ├── partitioning.py        # PyG graph partitioning, edge filtering, mask attachment
    │   │   └── preprocessing.py       # Pipeline orchestration + backward-compatible re-exports
    │   ├── evaluation/
    │   │   ├── __init__.py            # Eager NumPy evaluation exports + lazy plotting
    │   │   ├── metrics.py             # Input validation, metrics, and ranking budgets
    │   │   ├── thresholding.py        # Validation-only exact-boundary threshold selection
    │   │   ├── temporal.py            # Per-snapshot evaluation + pooled/macro summaries
    │   │   ├── evaluator.py           # Model-agnostic evaluate() + JSON/CSV serialization
    │   │   └── plotting.py            # Reusable Matplotlib curves and confusion matrices
    │   ├── graph/build_graph.py       # Directed PyG Data builder
    │   ├── models/
    │   │   ├── __init__.py            # Model package exports
    │   │   └── tabular/
    │   │       ├── __init__.py        # Shared tabular model factory, proba alignment & I/O
    │   │       ├── dummy.py           # Dummy Classifier no-skill baseline
    │   │       ├── logistic_regression.py  # Logistic Regression linear baseline
    │   │       ├── random_forest.py   # Random Forest tree ensemble baseline
    │   │       ├── xgboost.py         # XGBoost gradient-boosted tree baseline
    │   │       └── mlp.py             # MLP non-graph neural baseline (early_stopping=False)
    │   ├── training/
    │   │   ├── __init__.py            # Training package exports
    │   │   └── tabular_trainer.py     # Validation-only training, v2.2.2 artifact verification & tuning
    │   └── {features,explainability,inference}/  # Planned M3-M6
    └── tests/                         # Unit and regression test suite (168 passing tests)
```

## Implemented Data Flow (Milestone 1)

```mermaid
flowchart LR
    CSV["Raw Elliptic CSVs<br/>(data/raw/elliptic/)"] --> L["elliptic_loader.load_elliptic()<br/>+ validation.validate_strict_int64()"]
    L --> ED["EllipticData<br/>(owned NumPy arrays)"]
    ED --> BG["graph.build_graph()"]
    BG --> G["Directed PyG Data<br/>(203,769 nodes, 234,355 edges)"]
    G --> P["partitioning.partition_graph_by_time()"]
    P --> GP["GraphTemporalPartitions<br/>(train 1-29 | val 30-34 | test 35-49)"]
    GP --> PGP["preprocessing.preprocess_graph_partitions()<br/>(scaling.TrainOnlyStandardScaler on train)"]
    PGP --> OUT_G["PreprocessedGraphPartitions<br/>(scaled 93 or 165 features)"]
    ED --> TAB["features.select_feature_set()<br/>/ preprocessing.preprocess_features()"]
    TAB --> OUT_T["Tabular Arrays<br/>(unscaled for RF/XGB or scaled for LR)"]
```

Planned downstream stages (`features/`, `explainability/`, `inference/`, `api/`, `frontend/`) are currently placeholder directories (`.gitkeep`) for Milestones 3–6.

## Module Responsibilities and Interfaces

| Module | Dependencies at Import | Key Public Interfaces | Responsibility |
|---|---|---|---|
| `cryptoguard.data.validation` | Stdlib, NumPy (lazy `pandas` via `sys.modules`) | `validate_strict_int64`, canonical constants (`MIN_TIME_STEP`, `MAX_TIME_STEP`, `NUM_LOCAL_FEATURES`, `NUM_AGGREGATED_FEATURES`, `NUM_TOTAL_FEATURES`, `UNKNOWN_LABEL`, `LICIT_LABEL`, `ILLICIT_LABEL`, `LABEL_MAPPING`) | Single source of truth for schema constants, lossless `int64` validation, and shared array/label/mask/edge validators. |
| `cryptoguard.data.elliptic_loader` | NumPy, Pandas | `EllipticData`, `load_elliptic`, `validate_transaction_ids`, `validate_time_steps`, `validate_edge_indices`, `validate_temporal_edges` | String-first CSV loading, canonical ID merge, directed edge mapping, and temporal edge checks. |
| `cryptoguard.data.features` | Stdlib, NumPy | `FeatureSet`, `FEATURE_SET_DIMS`, `FEATURE_SET_NOTES`, `select_feature_set` | Feature-set metadata (`local_only` 93 vs. `local_plus_aggregated` 165), owned slicing, and provenance validation. |
| `cryptoguard.data.scaling` | Stdlib, NumPy | `TrainOnlyStandardScaler` | Train-only `float64`-accumulated standardization matching `sklearn.preprocessing.StandardScaler`. |
| `cryptoguard.data.temporal_split` | Stdlib, NumPy | `TemporalSplit`, `LabeledTemporalMasks`, `build_temporal_split`, `build_labeled_temporal_masks`, `summarize_split` | Disjoint chronological window masks (`1–29`, `30–34`, `35–49`), labeled-only evaluation masks, and split class summaries. |
| `cryptoguard.data.partitioning` | Stdlib, NumPy (lazy `torch`, `torch_geometric`) | `GraphTemporalPartitions`, `partition_graph_by_time`, `attach_masks_to_graph`, `filter_edges_by_mask`, `count_cross_timestep_edges` | Isolated PyG temporal graph partitioning, directed edge filtering, and verified mask/feature attachment. |
| `cryptoguard.data.preprocessing` | Stdlib, NumPy (lazy `torch`) | `FitScope`, `PreprocessedFeatures`, `PreprocessedGraphPartitions`, `preprocess_features`, `prepare_feature_sets`, `preprocess_graph_partitions` (plus explicit re-exports of relocated public symbols) | High-level orchestration of feature selection, train-only scaling, and partition scaling; preserves backward-compatible imports. |
| `cryptoguard.data` (`__init__.py`) | NumPy eager; `elliptic_loader` lazy (PEP 562 `__getattr__`) | Re-exports all public `data` symbols from canonical modules | Unified package interface without pulling `pandas` into lightweight CI. |
| `cryptoguard.graph.build_graph` | NumPy, PyTorch, PyG | `build_graph` | Builds validated, memory-isolated directed PyG `Data` objects from `EllipticData`. |
| `cryptoguard.evaluation.metrics` | Stdlib, NumPy (lazy `sklearn.metrics` with NumPy fallback) | `compute_metrics`, `compute_ranking_metrics`, `compute_confusion_matrix`, `filter_supervised_inputs`, `validate_evaluation_inputs`, `validate_threshold` | Input validation, binary classification/calibration metrics, and labeled-population ranking budgets (`Precision@K`, `Recall@K`, `Lift@K`). |
| `cryptoguard.evaluation.thresholding` | Stdlib, NumPy | `ThresholdSelectionResult`, `select_threshold` | Validation-only exact-boundary threshold selection (`fixed`, `f1`, `fbeta`, `recall_at_precision`) with higher-threshold tie-breaking. |
| `cryptoguard.evaluation.temporal` | Stdlib, NumPy | `TimestepMetrics`, `TemporalEvaluationResult`, `evaluate_by_timestep` | Chronological per-snapshot evaluation under a single frozen threshold, distinguishing pooled vs. macro-average metrics. |
| `cryptoguard.evaluation.evaluator` | Stdlib, NumPy | `EvaluationResult`, `evaluate`, `export_evaluation_json`, `export_temporal_metrics_csv`, `export_predictions_csv` | Model-agnostic evaluation orchestration and strict JSON/CSV serialization. |
| `cryptoguard.evaluation.plotting` | Lazy `matplotlib` | `plot_pr_curve`, `plot_roc_curve`, `plot_confusion_matrix`, `plot_threshold_curves`, `plot_temporal_metric` | Reusable publication-quality plots exposed lazily via `cryptoguard.evaluation.__getattr__`. |
| `cryptoguard.models.tabular` | Stdlib, NumPy (lazy `sklearn`, `xgboost`, `joblib`) | `build_tabular_model`, `extract_illicit_probabilities`, `requires_scaling`, `compute_train_scale_pos_weight`, `save_tabular_model`, `load_tabular_model` | Builders, `classes_`-aligned probability validation/extraction, and native/joblib persistence for all 5 tabular baselines (Dummy, LR, RF, XGBoost, MLP). |
| `cryptoguard.training.tabular_trainer` | Stdlib, NumPy (lazy `sklearn`, `xgboost`, `joblib`, `matplotlib`) | `prepare_tabular_train_val_data`, `train_and_validate_tabular`, `load_validated_tabular_artifact`, `run_controlled_ablation`, `tune_tabular_model`, `verify_saved_model_reload`, `collect_runtime_environment`, `sha256_text_normalized` | Validation-only tabular training, controlled 93 vs. 165 feature ablation, explicit-base validation AP tuning, and schema-versioned (`2.2.2`) feature-matrix/scaler data fingerprinting, CRLF/LF-normalized source/config identity, SHA-256 artifact hashes, and live probability + frozen classification decision verification. |

`summarize_split()` is retained in `temporal_split.py` rather than placed in a separate single-function `statistics.py` module to avoid unnecessary fragmentation. Lower-level modules (`validation`, `features`, `scaling`, `temporal_split`, `partitioning`) form a strict acyclic dependency graph and never import `preprocessing.py`.

## Key Implementation Decisions and Trade-Offs

### 1. Lightweight Dependency Strategy (`[dev]` vs. `[tabular]` vs. `[ml]`)

`pyproject.toml` keeps `numpy>=1.24` as the sole base runtime dependency, placing the complete CPU tabular/CSV stack (`pandas`, `scikit-learn`, `xgboost`, `joblib`, `pyyaml`, `matplotlib`) under `[project.optional-dependencies] tabular` and full graph ML (`torch-geometric`) under `ml`.

- **Mechanism:** `validation.py` inspects `sys.modules.get("pandas")` instead of importing `pandas`; `partitioning.py` and `preprocessing.py` import `torch` and `torch_geometric` lazily inside graph functions; `data/__init__.py` exposes `elliptic_loader` via PEP 562 `__getattr__`; `evaluation/metrics.py` imports `sklearn.metrics` lazily with exact NumPy fallbacks; `evaluation/__init__.py` exposes `plotting.py` lazily via PEP 562 `__getattr__`.
- **Trade-off:** Lightweight GitHub Actions CI (`pip install -e ".[dev]"`) runs in seconds without multi-gigabyte PyTorch wheels, while ML-dependent tests skip cleanly via `pytest.importorskip`.

### 2. Owned Tensor Memory Isolation

All NumPy-to-PyTorch conversions in `build_graph()`, `attach_masks_to_graph()`, and `partition_graph_by_time()` copy inputs into fresh C-contiguous, writable buffers (`np.array(..., copy=True, order="C")`) or `.detach().clone()` before wrapping as tensors.

- **Benefit:** Eliminates PyTorch non-writable NumPy `UserWarning`s and prevents mutating a PyG `Data` object from corrupting the source `EllipticData` or mask arrays.
- **Trade-off:** Extra memory copy during graph setup (~135 MB for a full `203,769 × 165` `float32` feature matrix), acceptable for offline snapshot pipelines.

### 3. String-First Integer Parsing and Exact Precision

CSV `txId` and `time_step` columns are parsed as `str` and validated through base-10 integer regex + exact `Decimal.as_tuple()` inspection (never `float64`).

- **Benefit:** Preserves arbitrary `int64` IDs above $2^{53}$, catches fractional tokens like `"29.0000000000000001"` that `float64` rounds away, and avoids NEP 50 `float16` scalar cast overflow warnings.

### 4. Partition-First Graph Isolation vs. Mask Attachment

`partition_graph_by_time()` excludes external `x_scaled` overrides so feature selection and train-only scaling always execute after split isolation (`preprocess_graph_partitions()`). `attach_masks_to_graph()` remains available for diagnostics and enforces mandatory `x_scaled_tx_ids` alignment when overriding features.

### 5. Third-Party Dependency Caveat

In the verified local environment (`torch 2.15.0+cpu`, `torch-geometric 2.8.1`), importing `torch_geometric` triggers an upstream `FutureWarning` (`torch/jit/_script.py:1491`: `` `torch.jit.script` is deprecated ``) from `torch_geometric/nn/pool/select/base.py:65`. CryptoGuard does not globally suppress warnings or patch third-party dependencies.
