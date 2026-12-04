"""Dummy Classifier no-skill tabular baseline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_PARAMS: dict[str, Any] = {
    "strategy": "prior",
}

REQUIRES_SCALING = False


def get_default_params() -> dict[str, Any]:
    """Return a fresh copy of the default Dummy Classifier hyperparameters."""
    return dict(DEFAULT_PARAMS)


def build_dummy_model(
    *,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a scikit-learn DummyClassifier (``seed`` kept for uniform factory API)."""
    _ = seed
    from sklearn.dummy import DummyClassifier

    cfg = get_default_params()
    if params is not None:
        cfg.update(dict(params))
    return DummyClassifier(**cfg)


__all__ = ["DEFAULT_PARAMS", "REQUIRES_SCALING", "build_dummy_model", "get_default_params"]
