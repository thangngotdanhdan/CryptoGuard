"""Modular tabular baseline package with separated model ownership.

Implemented models: ``dummy``, ``logistic_regression``, ``random_forest``,
``xgboost``, and ``mlp``. Uses lazy ``scikit-learn``, ``xgboost``, and ``joblib``
imports to preserve lightweight NumPy-only CI compatibility.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    UNKNOWN_LABEL,
    validate_strict_int64,
)
from cryptoguard.models.tabular.dummy import (
    REQUIRES_SCALING as _DUMMY_SCALING,
)
from cryptoguard.models.tabular.dummy import (
    build_dummy_model,
)
from cryptoguard.models.tabular.dummy import (
    get_default_params as _dummy_defaults,
)
from cryptoguard.models.tabular.logistic_regression import (
    REQUIRES_SCALING as _LR_SCALING,
)
from cryptoguard.models.tabular.logistic_regression import (
    build_logistic_regression_model,
)
from cryptoguard.models.tabular.logistic_regression import (
    get_default_params as _lr_defaults,
)
from cryptoguard.models.tabular.mlp import (
    REQUIRES_SCALING as _MLP_SCALING,
)
from cryptoguard.models.tabular.mlp import (
    build_mlp_model,
)
from cryptoguard.models.tabular.mlp import (
    get_default_params as _mlp_defaults,
)
from cryptoguard.models.tabular.random_forest import (
    REQUIRES_SCALING as _RF_SCALING,
)
from cryptoguard.models.tabular.random_forest import (
    build_random_forest_model,
)
from cryptoguard.models.tabular.random_forest import (
    get_default_params as _rf_defaults,
)
from cryptoguard.models.tabular.xgboost import (
    REQUIRES_SCALING as _XGB_SCALING,
)
from cryptoguard.models.tabular.xgboost import (
    build_xgboost_model,
)
from cryptoguard.models.tabular.xgboost import (
    get_default_params as _xgb_defaults,
)

TabularModelName = Literal[
    "dummy",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
]

SUPPORTED_TABULAR_MODELS: tuple[TabularModelName, ...] = (
    "dummy",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
)

IMPLEMENTED_TABULAR_MODELS: tuple[TabularModelName, ...] = (
    "dummy",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
)

RESERVED_TABULAR_MODELS: tuple[TabularModelName, ...] = ()

DEFAULT_SEED = 42
PROBABILITY_BOUNDARY_TOL = 1e-6

# Unscaled features for tree/prior baselines; train-only standardized for linear/MLP models.
MODEL_REQUIRES_SCALING: dict[TabularModelName, bool] = {
    "dummy": _DUMMY_SCALING,
    "logistic_regression": _LR_SCALING,
    "random_forest": _RF_SCALING,
    "xgboost": _XGB_SCALING,
    "mlp": _MLP_SCALING,
}


def _validate_model_name(model_name: str) -> TabularModelName:
    if model_name not in MODEL_REQUIRES_SCALING:
        raise ValueError(
            f"Unsupported tabular model {model_name!r}; expected one of "
            f"{list(SUPPORTED_TABULAR_MODELS)}."
        )
    return model_name  # type: ignore[return-value]


def is_tabular_model_implemented(model_name: str) -> bool:
    """Return True if ``model_name`` has an active implementation module."""
    canonical = _validate_model_name(model_name)
    return canonical in IMPLEMENTED_TABULAR_MODELS


def requires_scaling(model_name: TabularModelName) -> bool:
    """Return whether ``model_name`` requires train-only feature standardization."""
    canonical = _validate_model_name(model_name)
    return MODEL_REQUIRES_SCALING[canonical]


def get_default_hyperparams(model_name: TabularModelName) -> dict[str, Any]:
    """Return a fresh copy of the default hyperparameters for ``model_name``."""
    canonical = _validate_model_name(model_name)
    defaults_map = {
        "dummy": _dummy_defaults,
        "logistic_regression": _lr_defaults,
        "random_forest": _rf_defaults,
        "xgboost": _xgb_defaults,
        "mlp": _mlp_defaults,
    }
    return defaults_map[canonical]()


def compute_train_scale_pos_weight(y_train_labeled: np.ndarray) -> float:
    """Compute ``n_licit / n_illicit`` strictly from labeled binary training targets."""
    labels = validate_strict_int64(
        y_train_labeled,
        name="y_train_labeled",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(labels) == 0:
        raise ValueError("y_train_labeled must not be empty.")
    if np.any(labels == UNKNOWN_LABEL):
        raise ValueError("y_train_labeled must not contain unknown (-1) labels.")
    allowed = np.array([LICIT_LABEL, ILLICIT_LABEL], dtype=np.int64)
    if not np.all(np.isin(labels, allowed)):
        raise ValueError("y_train_labeled must contain only binary labels [0, 1].")

    n_illicit = int(np.sum(labels == ILLICIT_LABEL))
    n_licit = int(np.sum(labels == LICIT_LABEL))
    if n_illicit == 0 or n_licit == 0:
        raise ValueError("Both licit (0) and illicit (1) samples are required for class weighting.")
    return float(n_licit / n_illicit)


def build_tabular_model(
    model_name: TabularModelName,
    *,
    seed: int = DEFAULT_SEED,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a configured tabular baseline via its dedicated model module."""
    canonical = _validate_model_name(model_name)
    builders = {
        "dummy": build_dummy_model,
        "logistic_regression": build_logistic_regression_model,
        "random_forest": build_random_forest_model,
        "xgboost": build_xgboost_model,
        "mlp": build_mlp_model,
    }
    return builders[canonical](seed=seed, params=params)


def extract_illicit_probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    """Extract positive-class (illicit ``1``) probabilities using ``model.classes_``."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ValueError("Fitted model does not expose 'classes_' for probability alignment.")
    classes_arr = np.asarray(classes)
    matches = np.flatnonzero(classes_arr == ILLICIT_LABEL)
    if len(matches) != 1:
        raise ValueError(
            f"Expected illicit label {ILLICIT_LABEL} exactly once in model.classes_ "
            f"(got {classes_arr.tolist()})."
        )

    proba = np.asarray(model.predict_proba(x), dtype=np.float64)
    if proba.ndim != 2 or proba.shape[1] != len(classes_arr):
        raise ValueError(
            f"Unexpected predict_proba shape {proba.shape} for {len(classes_arr)} classes."
        )

    pos_col = int(matches[0])
    out = np.array(proba[:, pos_col], dtype=np.float64, copy=True, order="C")
    if not np.isfinite(out).all():
        raise ValueError("Model produced non-finite (NaN or infinite) illicit probabilities.")

    min_val = float(np.min(out))
    max_val = float(np.max(out))
    if min_val < -PROBABILITY_BOUNDARY_TOL or max_val > 1.0 + PROBABILITY_BOUNDARY_TOL:
        raise ValueError(
            f"Model produced invalid probabilities outside [0, 1] beyond rounding tolerance "
            f"({PROBABILITY_BOUNDARY_TOL}): got range [{min_val}, {max_val}]."
        )

    # Clamp only tiny float32/float64 rounding noise within PROBABILITY_BOUNDARY_TOL.
    return np.clip(out, 0.0, 1.0)


def save_tabular_model(
    model: Any,
    model_name: TabularModelName,
    output_dir: str | Path,
) -> Path:
    """Save a fitted tabular model (native JSON for XGBoost; joblib for scikit-learn)."""
    canonical = _validate_model_name(model_name)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if canonical == "xgboost":
        model_path = out_root / "model.json"
        model.save_model(str(model_path))
        return model_path

    import joblib

    model_path = out_root / "model.joblib"
    joblib.dump(model, model_path)
    return model_path


def load_tabular_model(
    model_path: str | Path,
    model_name: TabularModelName,
) -> Any:
    """Reload a saved tabular model from disk."""
    canonical = _validate_model_name(model_name)
    path = Path(model_path)

    if canonical == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(str(path))
        return model

    import joblib

    return joblib.load(path)


__all__ = [
    "DEFAULT_SEED",
    "IMPLEMENTED_TABULAR_MODELS",
    "MODEL_REQUIRES_SCALING",
    "PROBABILITY_BOUNDARY_TOL",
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
