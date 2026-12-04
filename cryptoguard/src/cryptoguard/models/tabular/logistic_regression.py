"""Logistic Regression linear tabular baseline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_PARAMS: dict[str, Any] = {
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": None,
}

REQUIRES_SCALING = True


def get_default_params() -> dict[str, Any]:
    """Return a fresh copy of the default Logistic Regression hyperparameters."""
    return dict(DEFAULT_PARAMS)


def build_logistic_regression_model(
    *,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a deterministic scikit-learn LogisticRegression baseline."""
    from sklearn.linear_model import LogisticRegression

    cfg = get_default_params()
    if params is not None:
        cfg.update(dict(params))
    return LogisticRegression(random_state=seed, **cfg)


__all__ = [
    "DEFAULT_PARAMS",
    "REQUIRES_SCALING",
    "build_logistic_regression_model",
    "get_default_params",
]
