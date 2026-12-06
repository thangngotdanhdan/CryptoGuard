# CryptoGuard++

Reproducible Graph Machine Learning research platform for explainable illicit Bitcoin transaction screening on the Elliptic dataset.

> **Status:** Milestone 1 (Data Foundation) and Milestone 2.1 (Shared Evaluation Framework) complete. Milestone 2.2 (Tabular Baselines) has all five models (Dummy, Logistic Regression, Random Forest, XGBoost, MLP) implemented and benchmarked on validation (`30–34`) under the canonical CPU reference environment ([configs/tabular/environment.cpu.lock.txt](configs/tabular/environment.cpu.lock.txt)); held-out test split (`35–49`) remains strictly untouched and Milestones 3–4 have not started.

## Documentation

| Document | Scope |
|---|---|
| [docs/dataset.md](docs/dataset.md) | Elliptic dataset schema, labels, feature sets (`local_only` / `local_plus_aggregated`), validation contract, and dataset limitations. |
| [docs/data_leakage.md](docs/data_leakage.md) | Chronological splitting, partition-first graph isolation, train-only scaling, retrospective snapshot framing, and unresolved leakage caveats. |
| [docs/methodology.md](docs/methodology.md) | Problem formulation, mathematical definitions, preprocessing pipeline, and planned modeling/evaluation methodology. |
| [docs/architecture.md](docs/architecture.md) | Repository layout, module responsibilities, Mermaid data-flow diagram, dependency strategy, and key design trade-offs. |
| [docs/experiments.md](docs/experiments.md) | Verified Milestone 1 split counts, configuration conventions, planned model comparisons, and verification commands. |
| [docs/milestone_1_report.md](docs/milestone_1_report.md) | Final Milestone 1 completion report, verified dataset/EDA statistics, blocked checks, and Milestone 2 readiness. |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Frozen v1.0 Milestone 1 evaluation and leakage-prevention protocol. |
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

Verified local environment: Python `3.13.6`, `numpy 2.5.5`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `torch 2.15.0+cpu`, `torch-geometric 2.8.1`, `pytest 9.2.0`. See [docs/architecture.md](docs/architecture.md) for the upstream PyG `torch.jit.script` `FutureWarning` note.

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

Predicted illicit probabilities are **risk-screening signals** for analyst triage on historical snapshots, not proof of wrongdoing or a production AML compliance system.
