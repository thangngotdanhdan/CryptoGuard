"""Euclidean Graph Neural Network model builders and shared optimizer utilities.

Implements GCN (Milestone 3.1), GraphSAGE (Mean, MLP-Mean, MLP-Max, LSTM;
Milestone 3.2), and multi-head GAT (Milestone 3.3), all with configurable ReLU
and independent channel-wise PReLU activations (excluding PReLU slope parameters
from weight decay).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from cryptoguard.models.gnn.gat import (
    DEFAULT_GAT_PARAMS,
    SUPPORTED_GAT_CLASSIFIER_HEADS,
    SUPPORTED_GAT_ROOT_CONNECTIONS,
    GATClassifierHead,
    GATRootConnection,
    build_gat_model,
    extract_gat_attention,
    get_default_gat_params,
    resolve_gat_params,
    summarize_gat_layer_attention,
)
from cryptoguard.models.gnn.gcn import (
    DEFAULT_GCN_PARAMS,
    SUPPORTED_ACTIVATIONS,
    ActivationName,
    build_gcn_model,
    get_default_gcn_params,
    resolve_gcn_params,
)
from cryptoguard.models.gnn.graphsage import (
    DEFAULT_GRAPHSAGE_PARAMS,
    DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM,
    DUAL_DIRECTION_MODES,
    LSTM_NEIGHBOR_ORDERING_POLICY,
    MLP_GRAPHSAGE_AGGREGATIONS,
    SUPPORTED_DIRECTION_MODES,
    SUPPORTED_GRAPHSAGE_AGGREGATIONS,
    DirectionMode,
    GraphSAGEAggregation,
    build_graphsage_model,
    diagnose_lstm_neighbor_ordering,
    extract_directional_contribution_norms,
    get_default_graphsage_params,
    resolve_graphsage_params,
    sort_edges_for_lstm,
)
from cryptoguard.models.gnn.multi_aggr_graphsage import (
    SUPPORTED_MULTI_AGGR_DIRECTIONS,
    SUPPORTED_MULTI_AGGREGATORS,
    SUPPORTED_SUM_SCALINGS,
    AggregatorName,
    MultiAggrDirectionMode,
    SumScalingMode,
    build_multi_aggr_graphsage_model,
    canonicalize_aggregators,
    extract_multi_aggr_contribution_norms,
)

GNNModelName = Literal["gcn", "graphsage", "gat"]
SUPPORTED_GNN_MODELS: tuple[GNNModelName, ...] = ("gcn", "graphsage", "gat")


def get_default_gnn_params(model_name: GNNModelName) -> dict[str, Any]:
    """Return a fresh copy of the default hyperparameters for a supported GNN model."""
    if model_name == "gcn":
        return get_default_gcn_params()
    if model_name == "graphsage":
        return get_default_graphsage_params()
    if model_name == "gat":
        return get_default_gat_params()
    raise ValueError(
        f"Unsupported GNN model {model_name!r}; supported models: {list(SUPPORTED_GNN_MODELS)}."
    )


def resolve_gnn_model_params(
    model_name: GNNModelName,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and resolve hyperparameters for a supported GNN model."""
    if model_name == "gcn":
        return resolve_gcn_params(params)
    if model_name == "graphsage":
        return resolve_graphsage_params(params)
    if model_name == "gat":
        return resolve_gat_params(params)
    raise ValueError(
        f"Unsupported GNN model {model_name!r}; supported models: {list(SUPPORTED_GNN_MODELS)}."
    )


def build_gnn_model(
    model_name: GNNModelName,
    in_channels: int,
    *,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a supported GNN node classifier returning raw binary logits."""
    if model_name == "gcn":
        return build_gcn_model(in_channels, params=params)
    if model_name == "graphsage":
        return build_graphsage_model(in_channels, params=params)
    if model_name == "gat":
        return build_gat_model(in_channels, params=params)
    raise ValueError(
        f"Unsupported GNN model {model_name!r}; supported models: {list(SUPPORTED_GNN_MODELS)}."
    )


def build_gnn_optimizer_param_groups(
    model: Any,
    *,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups that exclude ``nn.PReLU`` slope parameters from weight decay."""
    from torch import nn

    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}.")

    prelu_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.PReLU):
            for param in module.parameters(recurse=False):
                prelu_param_ids.add(id(param))

    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    seen_ids: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if id(param) in prelu_param_ids:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def count_model_parameters(model: Any) -> dict[str, int]:
    """Return total, trainable, and PReLU slope parameter counts for a PyTorch model."""
    from torch import nn

    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    prelu_slopes = sum(
        int(p.numel())
        for m in model.modules()
        if isinstance(m, nn.PReLU)
        for p in m.parameters(recurse=False)
    )
    return {
        "total": total,
        "trainable": trainable,
        "prelu_slopes": prelu_slopes,
    }


__all__ = [
    "DEFAULT_GAT_PARAMS",
    "DEFAULT_GCN_PARAMS",
    "DEFAULT_GRAPHSAGE_PARAMS",
    "DEFAULT_GRAPHSAGE_POOL_HIDDEN_DIM",
    "DUAL_DIRECTION_MODES",
    "LSTM_NEIGHBOR_ORDERING_POLICY",
    "MLP_GRAPHSAGE_AGGREGATIONS",
    "SUPPORTED_ACTIVATIONS",
    "SUPPORTED_DIRECTION_MODES",
    "SUPPORTED_GAT_CLASSIFIER_HEADS",
    "SUPPORTED_GAT_ROOT_CONNECTIONS",
    "SUPPORTED_GNN_MODELS",
    "SUPPORTED_GRAPHSAGE_AGGREGATIONS",
    "SUPPORTED_MULTI_AGGREGATORS",
    "SUPPORTED_MULTI_AGGR_DIRECTIONS",
    "SUPPORTED_SUM_SCALINGS",
    "ActivationName",
    "AggregatorName",
    "DirectionMode",
    "GATClassifierHead",
    "GATRootConnection",
    "GNNModelName",
    "GraphSAGEAggregation",
    "MultiAggrDirectionMode",
    "SumScalingMode",
    "build_gat_model",
    "build_gcn_model",
    "build_gnn_model",
    "build_gnn_optimizer_param_groups",
    "build_graphsage_model",
    "build_multi_aggr_graphsage_model",
    "canonicalize_aggregators",
    "count_model_parameters",
    "diagnose_lstm_neighbor_ordering",
    "extract_directional_contribution_norms",
    "extract_gat_attention",
    "extract_multi_aggr_contribution_norms",
    "get_default_gat_params",
    "get_default_gcn_params",
    "get_default_gnn_params",
    "get_default_graphsage_params",
    "resolve_gat_params",
    "resolve_gcn_params",
    "resolve_gnn_model_params",
    "resolve_graphsage_params",
    "sort_edges_for_lstm",
    "summarize_gat_layer_attention",
]
