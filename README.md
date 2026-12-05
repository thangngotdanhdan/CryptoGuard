# CryptoGuard++

Reproducible Graph Machine Learning research repository for illicit Bitcoin transaction screening on the Elliptic dataset.

The Python package, documentation, scripts, and test suite reside in [`cryptoguard/`](cryptoguard/README.md).

## Milestone Progress

| Milestone | Scope | Status |
|---|---|---|
| **Milestone 1** | Dataset loader, strict `int64` validation, directed PyG graph, chronological split (`1–29` / `30–34` / `35–49`), isolated partitioning, train-only scaling | **Complete** |
| **Milestone 2.1** | Shared model-agnostic evaluation framework (`cryptoguard.evaluation`: metrics, validation thresholding, temporal evaluation, plots, JSON/CSV serialization) | **Complete** |
| **Milestone 2.2** | Tabular baselines & controlled `93` vs. `165` feature ablation (validation split `30–34` only; held-out test `35–49` strictly untouched) | **Complete (Validation Phase)** — All 5 models (Dummy, Logistic Regression, Random Forest, XGBoost, MLP) implemented, tested, and verified on validation |
| **Milestones 3–4** | Inductive GNNs (GCN, GraphSAGE, GAT) and hybrid GraphSAGE–GAT + XGBoost | **Not started** |

## Tabular Baseline Status (All 5 Milestone 2.2 Models Complete)

All five Milestone 2.2 tabular model builders are implemented under `cryptoguard/src/cryptoguard/models/tabular/` and verified on the validation split (`30–34`; held-out test `35–49` remains untouched).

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
4. **Notebook & tests updated:**
   - Populated Section 8 (Random Forest) and Section 10 (MLP) in `02_tabular_baselines.ipynb` using `ablation_runs` and `ACTIVE_MODELS`.
   - Un-skipped and verified the Random Forest and MLP tests in [`cryptoguard/tests/test_tabular_models.py`](cryptoguard/tests/test_tabular_models.py) and [`cryptoguard/tests/test_tabular_training.py`](cryptoguard/tests/test_tabular_training.py).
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
