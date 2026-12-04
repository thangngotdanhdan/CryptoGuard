"""Multi-Layer Perceptron (MLP) neural tabular baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "solver": "adam",
    "learning_rate_init": 0.001,
    "alpha": 0.0001,
    "batch_size": "auto",
    "max_iter": 200,
    "early_stopping": False,
}

REQUIRES_SCALING = True


def get_default_params() -> dict[str, Any]:
    """Return a fresh copy of the default MLP hyperparameters."""
    cfg = dict(DEFAULT_PARAMS)
    cfg["hidden_layer_sizes"] = tuple(int(h) for h in cfg["hidden_layer_sizes"])
    return cfg


def build_mlp_model(
    *,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a deterministic scikit-learn MLPClassifier baseline.

    Rejects ``early_stopping=True`` so scikit-learn never creates an internal
    random validation split inside the chronological training window.
    """
    cfg = get_default_params()
    if params is not None:
        cfg.update(dict(params))

    if bool(cfg.get("early_stopping", False)):
        raise ValueError(
            "MLPClassifier early_stopping=True is disallowed under the chronological "
            "temporal protocol because sklearn splits an internal random validation subset."
        )
    cfg["early_stopping"] = False

    hidden = cfg.get("hidden_layer_sizes")
    if isinstance(hidden, Sequence) and not isinstance(hidden, (str, bytes)):
        cfg["hidden_layer_sizes"] = tuple(int(h) for h in hidden)

    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(random_state=seed, **cfg)


__all__ = [
    "DEFAULT_PARAMS",
    "REQUIRES_SCALING",
    "build_mlp_model",
    "get_default_params",
]
