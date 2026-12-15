"""PyTorch Geometric graph construction and GNN data-preparation utilities."""

from __future__ import annotations

from typing import Any

from cryptoguard.graph.structure_ablation import (
    DEFAULT_MAX_ATTEMPT_MULTIPLIER,
    DEFAULT_SWAPS_PER_EDGE,
    SUPPORTED_GRAPH_STRUCTURES,
    GraphStructurePolicy,
    GraphStructureResult,
    apply_graph_structure_policy,
    compute_graph_fingerprint,
    compute_graph_structure_diagnostics,
    extract_unique_undirected_edges,
    undirected_pairs_to_bidirectional_edge_index,
)
from cryptoguard.graph.transforms import (
    DUAL_DIRECTION_MODES,
    LSTM_NEIGHBOR_ORDERING_POLICY,
    SUPPORTED_DIRECTION_MODES,
    SUPPORTED_EDGE_DIRECTIONS,
    DirectionMode,
    EdgeDirectionPolicy,
    GNNTrainValData,
    apply_edge_direction_policy,
    prepare_directed_incoming_outgoing_edges,
    prepare_gnn_train_val_data,
    prepare_message_passing_edges,
    resolve_direction_policy,
    sort_edges_for_lstm,
)

__all__ = [
    "DEFAULT_MAX_ATTEMPT_MULTIPLIER",
    "DEFAULT_SWAPS_PER_EDGE",
    "DUAL_DIRECTION_MODES",
    "LSTM_NEIGHBOR_ORDERING_POLICY",
    "SUPPORTED_DIRECTION_MODES",
    "SUPPORTED_EDGE_DIRECTIONS",
    "SUPPORTED_GRAPH_STRUCTURES",
    "DirectionMode",
    "EdgeDirectionPolicy",
    "GNNTrainValData",
    "GraphStructurePolicy",
    "GraphStructureResult",
    "apply_edge_direction_policy",
    "apply_graph_structure_policy",
    "build_graph",
    "compute_graph_fingerprint",
    "compute_graph_structure_diagnostics",
    "extract_unique_undirected_edges",
    "prepare_directed_incoming_outgoing_edges",
    "prepare_gnn_train_val_data",
    "prepare_message_passing_edges",
    "resolve_direction_policy",
    "sort_edges_for_lstm",
    "undirected_pairs_to_bidirectional_edge_index",
]


def __getattr__(name: str) -> Any:
    if name == "build_graph":
        from cryptoguard.graph.build_graph import build_graph

        return build_graph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
