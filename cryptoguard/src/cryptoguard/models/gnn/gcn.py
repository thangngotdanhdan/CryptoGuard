"""Minimal PyTorch Geometric GCN node classifier for illicit transaction screening."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

ActivationName = Literal["relu", "prelu"]
SUPPORTED_ACTIVATIONS: tuple[ActivationName, ...] = ("relu", "prelu")

DEFAULT_GCN_PARAMS: dict[str, Any] = {
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.3,
    "activation": "relu",
    "prelu_init": 0.25,
}


_ALLOWED_GCN_KEYS: frozenset[str] = frozenset(
    {"hidden_dim", "num_layers", "dropout", "activation", "prelu_init"}
)


def get_default_gcn_params() -> dict[str, Any]:
    """Return a fresh copy of the default Milestone 3.1 GCN hyperparameters."""
    return dict(DEFAULT_GCN_PARAMS)


def resolve_gcn_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and resolve GCN hyperparameters against defaults, rejecting unknown keys."""
    raw = dict(params) if params is not None else {}
    unknown = set(raw.keys()) - _ALLOWED_GCN_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported GCN parameter(s): {sorted(unknown)}. "
            f"Allowed keys: {sorted(_ALLOWED_GCN_KEYS)}."
        )
    merged = get_default_gcn_params()
    merged.update(raw)
    cfg = _validate_gcn_config(1, merged)
    cfg.pop("in_channels")
    return cfg


def _validate_gcn_config(in_channels: int, cfg: Mapping[str, Any]) -> dict[str, Any]:
    if int(in_channels) <= 0:
        raise ValueError(f"in_channels must be a positive integer, got {in_channels!r}.")
    hidden_dim = int(cfg["hidden_dim"])
    num_layers = int(cfg["num_layers"])
    dropout = float(cfg["dropout"])
    activation = str(cfg["activation"]).lower()
    prelu_init = float(cfg.get("prelu_init", 0.25))

    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {list(SUPPORTED_ACTIVATIONS)}."
        )
    return {
        "in_channels": int(in_channels),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "activation": activation,
        "prelu_init": prelu_init,
    }


def build_gcn_model(
    in_channels: int,
    *,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Build a GCN classifier returning one raw logit per node."""
    import torch
    from torch import nn
    from torch_geometric.nn import GCNConv

    resolved = resolve_gcn_params(params)
    cfg = _validate_gcn_config(in_channels, resolved)

    class GCNNodeClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels: int = cfg["in_channels"]
            self.hidden_dim: int = cfg["hidden_dim"]
            self.num_layers: int = cfg["num_layers"]
            self.dropout_p: float = cfg["dropout"]
            self.activation_name: str = cfg["activation"]
            self.prelu_init: float = cfg["prelu_init"]

            convs = []
            activations = []
            for layer_idx in range(self.num_layers):
                layer_in = self.in_channels if layer_idx == 0 else self.hidden_dim
                convs.append(
                    GCNConv(
                        in_channels=layer_in,
                        out_channels=self.hidden_dim,
                        cached=False,
                        add_self_loops=True,
                        normalize=True,
                    )
                )
                if self.activation_name == "prelu":
                    activations.append(
                        nn.PReLU(num_parameters=self.hidden_dim, init=self.prelu_init)
                    )
                else:
                    activations.append(nn.ReLU())

            self.convs = nn.ModuleList(convs)
            self.activations = nn.ModuleList(activations)
            self.dropout = nn.Dropout(p=self.dropout_p)
            self.head = nn.Linear(self.hidden_dim, 1)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            h = x
            for conv, act in zip(self.convs, self.activations, strict=True):
                h = conv(h, edge_index)
                h = act(h)
                h = self.dropout(h)
            return self.head(h).squeeze(-1)

    return GCNNodeClassifier()


__all__ = [
    "DEFAULT_GCN_PARAMS",
    "SUPPORTED_ACTIVATIONS",
    "ActivationName",
    "build_gcn_model",
    "get_default_gcn_params",
    "resolve_gcn_params",
]
