"""PyTorch Geometric Graph Attention Network (GAT) variants and attention diagnostics.

Implements four controlled multi-head GAT architectural variants (Milestone 3.3 & 3.4)
on top of PyG's built-in ``GATConv`` (Veličković et al., ICLR 2018):

- **Variant A (Standard GAT):** ``classifier_head="attention"``, ``root_connection="none"``
  (``add_self_loops=True``; scalar final ``GATConv(64, 1)``).
- **Variant B (GAT-Linear):** ``classifier_head="linear"``, ``root_connection="none"``
  (``add_self_loops=True``; all ``num_layers`` GAT layers operate at ``hidden_dim`` with
  ``concat=True``, followed by activation, dropout, and a node-wise ``Linear(64, 1)`` head).
- **Variant C (GAT-Root):** ``classifier_head="attention"``, ``root_connection="separate"``
  (``add_self_loops=False``; bias-free ``W_root(h)`` added to every GAT layer; changes both
  root pathway and self-loop policy simultaneously).
- **Variant D (GAT-Root-Linear):** ``classifier_head="linear"``, ``root_connection="separate"``
  (combines hidden-dimensional GAT layers, node-wise ``Linear(64, 1)`` head, separate
  bias-free root projections, and ``add_self_loops=False``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from cryptoguard.models.gnn.gcn import SUPPORTED_ACTIVATIONS

GATClassifierHead = Literal["attention", "linear"]
GATRootConnection = Literal["none", "separate"]

SUPPORTED_GAT_CLASSIFIER_HEADS: tuple[GATClassifierHead, ...] = ("attention", "linear")
SUPPORTED_GAT_ROOT_CONNECTIONS: tuple[GATRootConnection, ...] = ("none", "separate")

DEFAULT_GAT_PARAMS: dict[str, Any] = {
    "hidden_dim": 64,
    "num_layers": 2,
    "heads": 4,
    "out_heads": 1,
    "dropout": 0.3,
    "attention_dropout": 0.0,
    "negative_slope": 0.2,
    "activation": "relu",
    "prelu_init": 0.25,
    "add_self_loops": True,
    "classifier_head": "attention",
    "root_connection": "none",
}

_ALLOWED_GAT_KEYS: frozenset[str] = frozenset(DEFAULT_GAT_PARAMS.keys())


def get_default_gat_params() -> dict[str, Any]:
    """Return a fresh copy of the default Standard GAT hyperparameters."""
    return dict(DEFAULT_GAT_PARAMS)


def resolve_gat_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and resolve GAT hyperparameters across all four architectural variants."""
    raw = dict(params) if params is not None else {}
    unknown = set(raw.keys()) - _ALLOWED_GAT_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported GAT parameter(s): {sorted(unknown)}. "
            f"Allowed keys: {sorted(_ALLOWED_GAT_KEYS)}."
        )

    merged = get_default_gat_params()
    merged.update(raw)

    classifier_head = str(merged["classifier_head"]).lower()
    root_connection = str(merged["root_connection"]).lower()
    if classifier_head not in SUPPORTED_GAT_CLASSIFIER_HEADS:
        raise ValueError(
            f"Unsupported classifier_head {classifier_head!r}; "
            f"expected one of {list(SUPPORTED_GAT_CLASSIFIER_HEADS)}."
        )
    if root_connection not in SUPPORTED_GAT_ROOT_CONNECTIONS:
        raise ValueError(
            f"Unsupported root_connection {root_connection!r}; "
            f"expected one of {list(SUPPORTED_GAT_ROOT_CONNECTIONS)}."
        )

    # Separate root connection disables attention self-loops to isolate root vs. neighbor paths.
    if root_connection == "separate":
        if "add_self_loops" in raw and bool(raw["add_self_loops"]):
            raise ValueError(
                "add_self_loops=True is incompatible with root_connection='separate'; "
                "attention self-loops must be disabled when using a separate root projection."
            )
        add_self_loops = False
    else:
        add_self_loops = bool(merged.get("add_self_loops", True))

    hidden_dim = int(merged["hidden_dim"])
    num_layers = int(merged["num_layers"])
    heads = int(merged["heads"])
    out_heads = int(merged["out_heads"])
    dropout = float(merged["dropout"])
    attention_dropout = float(merged["attention_dropout"])
    negative_slope = float(merged["negative_slope"])
    activation = str(merged["activation"]).lower()
    prelu_init = float(merged.get("prelu_init", 0.25))

    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if heads < 1:
        raise ValueError(f"heads must be >= 1, got {heads}.")
    if out_heads < 1:
        raise ValueError(f"out_heads must be >= 1, got {out_heads}.")
    if classifier_head == "linear" and "out_heads" in raw and out_heads != 1:
        raise ValueError(
            "out_heads is only applicable when classifier_head='attention', not 'linear'."
        )

    has_hidden_gat_layers = (classifier_head == "linear") or (num_layers > 1)
    if has_hidden_gat_layers and hidden_dim % heads != 0:
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}) "
            f"so concatenated output equals hidden_dim."
        )
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
    if not (0.0 <= attention_dropout < 1.0):
        raise ValueError(f"attention_dropout must be in [0.0, 1.0), got {attention_dropout}.")
    if not math.isfinite(negative_slope) or negative_slope <= 0.0:
        raise ValueError(f"negative_slope must be finite and > 0, got {negative_slope}.")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {list(SUPPORTED_ACTIVATIONS)}."
        )

    return {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "heads": heads,
        "out_heads": out_heads,
        "dropout": dropout,
        "attention_dropout": attention_dropout,
        "negative_slope": negative_slope,
        "activation": activation,
        "prelu_init": prelu_init,
        "add_self_loops": add_self_loops,
        "classifier_head": classifier_head,
        "root_connection": root_connection,
    }


def _make_activation(activation: str, channels: int, prelu_init: float) -> Any:
    """Create an independent ReLU or channel-wise PReLU module for hidden GAT layers."""
    from torch import nn

    if activation == "prelu":
        return nn.PReLU(num_parameters=channels, init=prelu_init)
    return nn.ReLU()


def build_gat_model(
    in_channels: int,
    *,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Build a multi-head GAT node classifier returning one raw binary logit per node."""
    import torch
    from torch import nn
    from torch_geometric.nn import GATConv

    if int(in_channels) <= 0:
        raise ValueError(f"in_channels must be a positive integer, got {in_channels!r}.")
    cfg = resolve_gat_params(params)
    in_dim = int(in_channels)

    class GATNodeClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels: int = in_dim
            self.hidden_dim: int = cfg["hidden_dim"]
            self.num_layers: int = cfg["num_layers"]
            self.heads: int = cfg["heads"]
            self.out_heads: int = cfg["out_heads"]
            self.classifier_head: str = cfg["classifier_head"]
            self.root_connection: str = cfg["root_connection"]
            self.has_hidden_gat: bool = (self.classifier_head == "linear") or (self.num_layers > 1)
            self.head_dim: int | None = (
                self.hidden_dim // self.heads if self.has_hidden_gat else None
            )
            self.dropout_p: float = cfg["dropout"]
            self.attention_dropout_p: float = cfg["attention_dropout"]
            self.negative_slope: float = cfg["negative_slope"]
            self.activation_name: str = cfg["activation"]
            self.prelu_init: float = cfg["prelu_init"]
            self.add_self_loops: bool = cfg["add_self_loops"]

            convs = []
            activations = []
            root_lins: list[nn.Module] = []

            if self.classifier_head == "attention":
                num_hidden_layers = self.num_layers - 1
                for layer_idx in range(num_hidden_layers):
                    layer_in = self.in_channels if layer_idx == 0 else self.hidden_dim
                    assert self.head_dim is not None
                    convs.append(
                        GATConv(
                            in_channels=layer_in,
                            out_channels=self.head_dim,
                            heads=self.heads,
                            concat=True,
                            negative_slope=self.negative_slope,
                            dropout=self.attention_dropout_p,
                            add_self_loops=self.add_self_loops,
                            bias=True,
                            residual=False,
                        )
                    )
                    activations.append(
                        _make_activation(self.activation_name, self.hidden_dim, self.prelu_init)
                    )
                    if self.root_connection == "separate":
                        root_lins.append(nn.Linear(layer_in, self.hidden_dim, bias=False))

                final_in = self.in_channels if num_hidden_layers == 0 else self.hidden_dim
                convs.append(
                    GATConv(
                        in_channels=final_in,
                        out_channels=1,
                        heads=self.out_heads,
                        concat=False,
                        negative_slope=self.negative_slope,
                        dropout=self.attention_dropout_p,
                        add_self_loops=self.add_self_loops,
                        bias=True,
                        residual=False,
                    )
                )
                if self.root_connection == "separate":
                    root_lins.append(nn.Linear(final_in, 1, bias=False))
                self.head: nn.Linear | None = None
            else:
                # Linear classifier head: all num_layers GATConv layers operate at hidden_dim.
                assert self.head_dim is not None
                for layer_idx in range(self.num_layers):
                    layer_in = self.in_channels if layer_idx == 0 else self.hidden_dim
                    convs.append(
                        GATConv(
                            in_channels=layer_in,
                            out_channels=self.head_dim,
                            heads=self.heads,
                            concat=True,
                            negative_slope=self.negative_slope,
                            dropout=self.attention_dropout_p,
                            add_self_loops=self.add_self_loops,
                            bias=True,
                            residual=False,
                        )
                    )
                    activations.append(
                        _make_activation(self.activation_name, self.hidden_dim, self.prelu_init)
                    )
                    if self.root_connection == "separate":
                        root_lins.append(nn.Linear(layer_in, self.hidden_dim, bias=False))
                self.head = nn.Linear(self.hidden_dim, 1)

            self.convs = nn.ModuleList(convs)
            self.activations = nn.ModuleList(activations)
            if self.root_connection == "separate":
                self.root_lins: nn.ModuleList | None = nn.ModuleList(root_lins)
            else:
                # Keep attribute absent from state_dict for backward compatibility with Standard GAT.
                self.root_lins = None
            self.dropout = nn.Dropout(p=self.dropout_p)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            h = x
            if self.classifier_head == "attention":
                for idx, (conv, act) in enumerate(
                    zip(self.convs[:-1], self.activations, strict=True)
                ):
                    out = conv(h, edge_index)
                    if self.root_lins is not None:
                        out = out + self.root_lins[idx](h)
                    h = self.dropout(act(out))
                logits = self.convs[-1](h, edge_index)
                if self.root_lins is not None:
                    logits = logits + self.root_lins[-1](h)
                return logits.squeeze(-1)

            for idx, (conv, act) in enumerate(zip(self.convs, self.activations, strict=True)):
                out = conv(h, edge_index)
                if self.root_lins is not None:
                    out = out + self.root_lins[idx](h)
                h = self.dropout(act(out))
            assert self.head is not None
            return self.head(h).squeeze(-1)

        def forward_with_attention(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
        ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
            """Evaluation-only forward pass returning raw logits, attention weights, and root norms."""
            attention_layers: list[dict[str, Any]] = []
            h = x

            def _record_layer(
                layer_idx: int,
                is_final_mp: bool,
                att_ei: torch.Tensor,
                alpha: torch.Tensor,
                neigh_out: torch.Tensor,
                root_out: torch.Tensor | None,
            ) -> None:
                entry: dict[str, Any] = {
                    "layer_index": layer_idx,
                    "is_final_mp_layer": is_final_mp,
                    "edge_index": att_ei.detach().cpu(),
                    "alpha": alpha.detach().cpu(),
                    "num_heads": int(alpha.shape[1]),
                    "num_edges": int(att_ei.shape[1]),
                    "output_dim": int(neigh_out.shape[-1]),
                }
                if root_out is not None:
                    root_norm = torch.linalg.vector_norm(root_out.detach(), dim=-1).cpu()
                    neigh_norm = torch.linalg.vector_norm(neigh_out.detach(), dim=-1).cpu()
                    entry["root_norm"] = root_norm
                    entry["neigh_norm"] = neigh_norm
                attention_layers.append(entry)

            if self.classifier_head == "attention":
                for idx, (conv, act) in enumerate(
                    zip(self.convs[:-1], self.activations, strict=True)
                ):
                    neigh_out, (att_ei, alpha) = conv(h, edge_index, return_attention_weights=True)
                    root_out = self.root_lins[idx](h) if self.root_lins is not None else None
                    _record_layer(idx, False, att_ei, alpha, neigh_out, root_out)
                    combined = neigh_out + root_out if root_out is not None else neigh_out
                    h = self.dropout(act(combined))

                neigh_out, (att_ei, alpha) = self.convs[-1](
                    h, edge_index, return_attention_weights=True
                )
                root_out = self.root_lins[-1](h) if self.root_lins is not None else None
                _record_layer(len(self.convs) - 1, True, att_ei, alpha, neigh_out, root_out)
                logits = neigh_out + root_out if root_out is not None else neigh_out
                return logits.squeeze(-1), attention_layers

            for idx, (conv, act) in enumerate(zip(self.convs, self.activations, strict=True)):
                neigh_out, (att_ei, alpha) = conv(h, edge_index, return_attention_weights=True)
                root_out = self.root_lins[idx](h) if self.root_lins is not None else None
                _record_layer(idx, idx == len(self.convs) - 1, att_ei, alpha, neigh_out, root_out)
                combined = neigh_out + root_out if root_out is not None else neigh_out
                h = self.dropout(act(combined))
            assert self.head is not None
            return self.head(h).squeeze(-1), attention_layers

    return GATNodeClassifier()


def extract_gat_attention(
    model: Any,
    x: Any,
    edge_index: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    """Extract evaluation-mode raw logits and per-layer attention / root-norm diagnostics."""
    import torch

    if not hasattr(model, "forward_with_attention"):
        raise ValueError("extract_gat_attention requires a GAT model built by build_gat_model().")

    was_training = bool(model.training)
    model.eval()
    with torch.inference_mode():
        logits, layers = model.forward_with_attention(x, edge_index)
    if was_training:
        model.train()

    for layer in layers:
        layer["is_final_layer"] = layer["is_final_mp_layer"]
    return logits.detach().cpu(), layers


def summarize_gat_layer_attention(
    edge_index: Any,
    alpha: Any,
    num_nodes: int,
    *,
    root_norm: Any | None = None,
    neigh_norm: Any | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics for one GAT layer's attention coefficients and root norms.

    Explicitly accounts for self-loops (present vs. absent) and neighborhood size:
    normalized entropy ``H(v, h) / log(k_v)`` is computed strictly on nodes with
    ``k_v = deg_total(v) >= 2`` so zero-degree and single-incoming-edge nodes do not
    produce undefined ``0 / log(1)`` values. Attention weights and root contribution
    norms are descriptive aggregation diagnostics, not causal feature importance.
    """
    src = np.asarray(edge_index[0].detach().cpu().numpy(), dtype=np.int64)
    dst = np.asarray(edge_index[1].detach().cpu().numpy(), dtype=np.int64)
    a = np.asarray(alpha.detach().cpu().numpy(), dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"alpha must have shape (num_edges, num_heads), got {a.shape}.")

    num_heads = int(a.shape[1])
    is_self = src == dst
    has_self_loops = bool(np.any(is_self))
    deg_total = np.bincount(dst, minlength=num_nodes)
    deg_neigh = np.bincount(dst[~is_self], minlength=num_nodes)
    active_dst = deg_total > 0
    multi_mask = deg_total >= 2

    dst_sums = np.zeros((num_nodes, num_heads), dtype=np.float64)
    for h in range(num_heads):
        np.add.at(dst_sums[:, h], dst, a[:, h])
    max_norm_err = float(np.max(np.abs(dst_sums[active_dst] - 1.0))) if np.any(active_dst) else 0.0

    eps = 1e-12
    ent = np.zeros((num_nodes, num_heads), dtype=np.float64)
    max_all = np.zeros((num_nodes, num_heads), dtype=np.float64)
    self_w = np.zeros((num_nodes, num_heads), dtype=np.float64)
    max_neigh = np.zeros((num_nodes, num_heads), dtype=np.float64)

    for h in range(num_heads):
        col = a[:, h]
        np.add.at(ent[:, h], dst, -col * np.log(np.clip(col, eps, 1.0)))
        np.maximum.at(max_all[:, h], dst, col)
        if has_self_loops:
            np.add.at(self_w[:, h], dst[is_self], col[is_self])
        if np.any(~is_self):
            np.maximum.at(max_neigh[:, h], dst[~is_self], col[~is_self])

    norm_ent = np.full((num_nodes, num_heads), np.nan, dtype=np.float64)
    if np.any(multi_mask):
        log_k = np.log(deg_total[multi_mask].astype(np.float64))[:, None]
        norm_ent[multi_mask] = ent[multi_mask] / log_k

    head_summaries: list[dict[str, float | None]] = []
    for h in range(num_heads):
        col = a[:, h]
        head_summaries.append(
            {
                "head": h,
                "alpha_mean": float(np.mean(col)) if col.size > 0 else None,
                "alpha_std": float(np.std(col)) if col.size > 0 else None,
                "alpha_median": float(np.median(col)) if col.size > 0 else None,
                "alpha_p90": float(np.quantile(col, 0.90)) if col.size > 0 else None,
                "self_loop_mean_all": (
                    float(np.mean(self_w[active_dst, h]))
                    if (has_self_loops and np.any(active_dst))
                    else None
                ),
                "self_loop_mean_multi": (
                    float(np.mean(self_w[multi_mask, h]))
                    if (has_self_loops and np.any(multi_mask))
                    else None
                ),
                "neighbor_sum_mean_multi": (
                    float(np.mean(1.0 - self_w[multi_mask, h])) if np.any(multi_mask) else None
                ),
                "norm_entropy_mean_multi": (
                    float(np.mean(norm_ent[multi_mask, h])) if np.any(multi_mask) else None
                ),
                "norm_entropy_median_multi": (
                    float(np.median(norm_ent[multi_mask, h])) if np.any(multi_mask) else None
                ),
                "max_weight_mean_multi": (
                    float(np.mean(max_all[multi_mask, h])) if np.any(multi_mask) else None
                ),
                "max_neighbor_weight_mean_multi": (
                    float(np.mean(max_neigh[multi_mask, h])) if np.any(multi_mask) else None
                ),
            }
        )

    head_pairwise: list[dict[str, Any]] = []
    if num_heads > 1 and a.shape[0] > 0:
        for i in range(num_heads):
            for j in range(i + 1, num_heads):
                mad = float(np.mean(np.abs(a[:, i] - a[:, j])))
                corr_mat = np.corrcoef(a[:, i], a[:, j])
                corr = float(corr_mat[0, 1]) if np.isfinite(corr_mat[0, 1]) else 0.0
                head_pairwise.append(
                    {"head_a": i, "head_b": j, "mean_abs_diff": mad, "pearson_corr": corr}
                )

    deg_bins = [
        ("1", 1, 1),
        ("2", 2, 2),
        ("3-4", 3, 4),
        ("5-9", 5, 9),
        ("10+", 10, int(deg_neigh.max()) if deg_neigh.size else 10),
    ]
    degree_stats: list[dict[str, Any]] = []
    mean_ent_node = np.full(num_nodes, np.nan, dtype=np.float64)
    if np.any(multi_mask):
        mean_ent_node[multi_mask] = np.mean(norm_ent[multi_mask], axis=1)
    mean_max_node = np.mean(max_all, axis=1)
    mean_self_node = np.mean(self_w, axis=1)
    mean_max_neigh_node = np.mean(max_neigh, axis=1)

    for label, lo, hi in deg_bins:
        mask = (deg_neigh >= lo) & (deg_neigh <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        ent_vals = mean_ent_node[mask & multi_mask]
        degree_stats.append(
            {
                "neighbor_degree_bin": label,
                "num_nodes": count,
                "num_multi_incoming": int(ent_vals.size),
                "mean_norm_entropy": float(np.mean(ent_vals)) if ent_vals.size > 0 else None,
                "mean_max_weight": float(np.mean(mean_max_node[mask])),
                "mean_self_loop_weight": (
                    float(np.mean(mean_self_node[mask])) if has_self_loops else None
                ),
                "mean_max_neighbor_weight": float(np.mean(mean_max_neigh_node[mask])),
            }
        )

    root_summary: dict[str, float] | None = None
    if root_norm is not None and neigh_norm is not None:
        rn = np.asarray(root_norm.detach().cpu().numpy(), dtype=np.float64)
        nn_arr = np.asarray(neigh_norm.detach().cpu().numpy(), dtype=np.float64)
        share = rn / np.maximum(rn + nn_arr, eps)
        ratio = rn / np.maximum(nn_arr, eps)
        root_summary = {
            "root_l2_norm_mean": float(np.mean(rn)),
            "root_l2_norm_median": float(np.median(rn)),
            "neigh_l2_norm_mean": float(np.mean(nn_arr)),
            "neigh_l2_norm_median": float(np.median(nn_arr)),
            "root_norm_share_mean": float(np.mean(share)),
            "root_norm_share_median": float(np.median(share)),
            "root_to_neigh_norm_ratio_median": float(np.median(ratio)),
        }

    return {
        "num_nodes": int(num_nodes),
        "num_edges_with_self": len(src),
        "has_self_loops": has_self_loops,
        "num_self_loops": int(np.sum(is_self)),
        "num_non_self_edges": int(np.sum(~is_self)),
        "num_zero_incoming_nodes": int(np.sum(deg_total == 0)),
        "num_single_incoming_nodes": int(np.sum(deg_total == 1)),
        "num_multi_incoming_nodes": int(np.sum(multi_mask)),
        "num_heads": num_heads,
        "max_normalization_error": max_norm_err,
        "head_summaries": head_summaries,
        "head_pairwise_differences": head_pairwise,
        "degree_binned_stats": degree_stats,
        "root_contribution": root_summary,
        "node_arrays": {
            "deg_total": deg_total,
            "deg_neigh": deg_neigh,
            "norm_entropy": norm_ent,
            "max_weight": max_all,
            "self_weight": self_w,
            "max_neighbor_weight": max_neigh,
        },
    }


__all__ = [
    "DEFAULT_GAT_PARAMS",
    "SUPPORTED_GAT_CLASSIFIER_HEADS",
    "SUPPORTED_GAT_ROOT_CONNECTIONS",
    "GATClassifierHead",
    "GATRootConnection",
    "build_gat_model",
    "extract_gat_attention",
    "get_default_gat_params",
    "resolve_gat_params",
    "summarize_gat_layer_attention",
]
