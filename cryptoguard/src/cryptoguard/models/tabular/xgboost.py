"""XGBoost gradient-boosted decision tree tabular baseline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SUPPORTED_OBJECTIVES: frozenset[str] = frozenset({"binary:logistic"})

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "scale_pos_weight": 1.0,
    "n_jobs": -1,
}

REQUIRES_SCALING = False


def get_default_params() -> dict[str, Any]:
    """Return a fresh copy of the default XGBoost hyperparameters."""
    return dict(DEFAULT_PARAMS)


def build_xgboost_model(
    *,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a deterministic binary-probability XGBClassifier baseline.

    Rejects non-probability objectives (such as ``binary:logitraw``) so model
    outputs remain bounded logistic probabilities in ``[0, 1]``.
    """
    cfg = get_default_params()
    if params is not None:
        cfg.update(dict(params))

    objective = cfg.get("objective")
    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(
            f"Unsupported XGBoost objective {objective!r}; binary probability workflow "
            f"requires one of {sorted(SUPPORTED_OBJECTIVES)}."
        )

    from xgboost import XGBClassifier

    return XGBClassifier(random_state=seed, **cfg)


__all__ = [
    "DEFAULT_PARAMS",
    "REQUIRES_SCALING",
    "SUPPORTED_OBJECTIVES",
    "build_xgboost_model",
    "get_default_params",
]
