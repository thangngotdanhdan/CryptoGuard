"""Random Forest ensemble tabular baseline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": None,
    "n_jobs": -1,
}

REQUIRES_SCALING = False


def get_default_params() -> dict[str, Any]:
    """Return a fresh copy of the default Random Forest hyperparameters."""
    return dict(DEFAULT_PARAMS)


def build_random_forest_model(
    *,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a deterministic scikit-learn RandomForestClassifier baseline."""
    from sklearn.ensemble import RandomForestClassifier

    cfg = get_default_params()
    if params is not None:
        cfg.update(dict(params))
    return RandomForestClassifier(random_state=seed, **cfg)


__all__ = [
    "DEFAULT_PARAMS",
    "REQUIRES_SCALING",
    "build_random_forest_model",
    "get_default_params",
]
