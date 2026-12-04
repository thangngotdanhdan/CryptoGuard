"""Model builders for CryptoGuard++ (tabular baselines and future GNN/hybrid models)."""

from __future__ import annotations

from cryptoguard.models.tabular import (
    DEFAULT_SEED,
    IMPLEMENTED_TABULAR_MODELS,
    MODEL_REQUIRES_SCALING,
    RESERVED_TABULAR_MODELS,
    SUPPORTED_TABULAR_MODELS,
    TabularModelName,
    build_dummy_model,
    build_logistic_regression_model,
    build_mlp_model,
    build_random_forest_model,
    build_tabular_model,
    build_xgboost_model,
    compute_train_scale_pos_weight,
    extract_illicit_probabilities,
    get_default_hyperparams,
    is_tabular_model_implemented,
    load_tabular_model,
    requires_scaling,
    save_tabular_model,
)

__all__ = [
    "DEFAULT_SEED",
    "IMPLEMENTED_TABULAR_MODELS",
    "MODEL_REQUIRES_SCALING",
    "RESERVED_TABULAR_MODELS",
    "SUPPORTED_TABULAR_MODELS",
    "TabularModelName",
    "build_dummy_model",
    "build_logistic_regression_model",
    "build_mlp_model",
    "build_random_forest_model",
    "build_tabular_model",
    "build_xgboost_model",
    "compute_train_scale_pos_weight",
    "extract_illicit_probabilities",
    "get_default_hyperparams",
    "is_tabular_model_implemented",
    "load_tabular_model",
    "requires_scaling",
    "save_tabular_model",
]
