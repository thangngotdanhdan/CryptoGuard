# CryptoGuard++

Reproducible Graph Machine Learning research repository for illicit Bitcoin transaction screening on the Elliptic dataset.

The Python package, documentation, scripts, and test suite reside in [`cryptoguard/`](cryptoguard/README.md).

## Milestone Progress

| Milestone | Scope | Status |
|---|---|---|
| **Milestone 1** | Dataset loader, strict `int64` validation, directed PyG graph, chronological split (`1–29` / `30–34` / `35–49`), isolated partitioning, train-only scaling | **Complete** |
| **Milestone 2.1** | Shared model-agnostic evaluation framework (`cryptoguard.evaluation`: metrics, validation thresholding, temporal evaluation, plots, JSON/CSV serialization) | **Complete** |
| **Milestone 2.2** | Tabular baselines & controlled `93` vs. `165` feature ablation (validation split `30–34` only; held-out test `35–49` strictly untouched) | **In Progress** — Dummy, Logistic Regression, and XGBoost complete on validation; **Random Forest** and **MLP** pending teammates |
| **Milestones 3–4** | Inductive GNNs (GCN, GraphSAGE, GAT) and hybrid GraphSAGE–GAT + XGBoost | **Not started** |

## Teammate Handover Guide (Random Forest & MLP)

Random Forest and MLP are reserved for teammates and intentionally left empty so multiple contributors can work without merge conflicts.

### 1. Reserved Files & Notebook Sections

- **Random Forest:**
  - Source module (currently empty): [`cryptoguard/src/cryptoguard/models/tabular/random_forest.py`](cryptoguard/src/cryptoguard/models/tabular/random_forest.py)
  - Collaborative notebook: Section 8 (`8.1`–`8.4`) of [`cryptoguard/notebooks/02_tabular_baselines.ipynb`](cryptoguard/notebooks/02_tabular_baselines.ipynb)
- **Multi-Layer Perceptron (MLP):**
  - Source module (currently empty): [`cryptoguard/src/cryptoguard/models/tabular/mlp.py`](cryptoguard/src/cryptoguard/models/tabular/mlp.py)
  - Collaborative notebook: Section 10 (`10.1`–`10.4`) of [`cryptoguard/notebooks/02_tabular_baselines.ipynb`](cryptoguard/notebooks/02_tabular_baselines.ipynb)

### 2. Implementation & Registration Checklist

1. **Implement model builders:**
   - In `random_forest.py`, expose `get_default_params() -> dict[str, Any]` and `build_random_forest_model(seed=42, params=None)` returning an unfitted `sklearn.ensemble.RandomForestClassifier`.
   - In `mlp.py`, expose `get_default_params() -> dict[str, Any]` and `build_mlp_model(seed=42, params=None)` returning an unfitted `sklearn.neural_network.MLPClassifier` with `early_stopping=False` (required by the temporal protocol so sklearn never creates an internal random validation split).
2. **Register in the shared factory:** Wire both builders into [`cryptoguard/src/cryptoguard/models/tabular/__init__.py`](cryptoguard/src/cryptoguard/models/tabular/__init__.py) (`IMPLEMENTED_TABULAR_MODELS`, `get_default_tabular_params()`, `build_tabular_model()`).
3. **Preserve protocol & scaling policies:**
   - Scaling policy (`MODEL_SCALING_POLICY` in `models/tabular/__init__.py`): `random_forest -> False` (unscaled `select_feature_set`), `mlp -> True` (`TrainOnlyStandardScaler` fit on `train_time` `1–29`).
   - Use the shared hyperparameters and validation tuning grids in [`cryptoguard/configs/tabular/baselines.yaml`](cryptoguard/configs/tabular/baselines.yaml) (select models by validation Average Precision; tune classification threshold on validation illicit F1; **never** evaluate the held-out test split `35–49`).
4. **Update notebook & tests:**
   - Populate Section 8 (Random Forest) or Section 10 (MLP) in `02_tabular_baselines.ipynb`, registering results into the shared `ablation_runs`, `tuned_runs`, and `ACTIVE_MODELS` containers so Sections 11–17 incorporate them automatically. Respect `RUN_TRAINING = False` (load verified artifacts without `.fit()`).
   - Un-skip and verify the corresponding pending tests in [`cryptoguard/tests/test_tabular_models.py`](cryptoguard/tests/test_tabular_models.py) and [`cryptoguard/tests/test_tabular_training.py`](cryptoguard/tests/test_tabular_training.py).
5. **Run CLI & verification commands (from `cryptoguard/`):**
   ```bash
   # Train & tune only your assigned model (writes per-model artifacts without clobbering others)
   python scripts/train_tabular.py --models random_forest
   python scripts/train_tabular.py --models mlp

   # Once all 5 models are implemented, regenerate combined full-roster summary & comparison CSVs:
   python scripts/train_tabular.py

   # Lint, format, and run tests
   python -m ruff check src tests scripts notebooks/02_tabular_baselines.ipynb
   python -m ruff format --check src tests scripts notebooks/02_tabular_baselines.ipynb
   python -m pytest tests -v -W error::RuntimeWarning -W error::UserWarning
   ```

## Documentation Index

- **Package overview & quickstart:** [cryptoguard/README.md](cryptoguard/README.md)
- **Dataset specification:** [cryptoguard/docs/dataset.md](cryptoguard/docs/dataset.md)
- **Data leakage & temporal framing:** [cryptoguard/docs/data_leakage.md](cryptoguard/docs/data_leakage.md)
- **Research methodology:** [cryptoguard/docs/methodology.md](cryptoguard/docs/methodology.md)
- **Technical architecture:** [cryptoguard/docs/architecture.md](cryptoguard/docs/architecture.md)
- **Experimental setup & commands:** [cryptoguard/docs/experiments.md](cryptoguard/docs/experiments.md)
- **Milestone 1 completion report:** [cryptoguard/docs/milestone_1_report.md](cryptoguard/docs/milestone_1_report.md)
- **Frozen Milestone 1 protocol:** [cryptoguard/docs/EXPERIMENT_PROTOCOL.md](cryptoguard/docs/EXPERIMENT_PROTOCOL.md)
