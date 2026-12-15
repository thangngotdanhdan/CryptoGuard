"""Graph preparation and explicit edge-direction transformations for GNN training.

Reuses Milestone 1 graph construction (``build_graph``), chronological partitioning
(``partition_graph_by_time``), and train-only scaling (``preprocess_graph_partitions``)
while preserving original directed Bitcoin edges separately from transformed
message-passing edges and physically isolating held-out test partitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from cryptoguard.data.features import FEATURE_SET_DIMS, FeatureSet
from cryptoguard.data.partitioning import GraphTemporalPartitions, partition_graph_by_time
from cryptoguard.data.preprocessing import FitScope, preprocess_graph_partitions
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.graph.structure_ablation import (
    DEFAULT_SWAPS_PER_EDGE,
    SUPPORTED_GRAPH_STRUCTURES,
    GraphStructurePolicy,
    apply_graph_structure_policy,
)

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import Data

    from cryptoguard.data.elliptic_loader import EllipticData

EdgeDirectionPolicy = Literal["undirected", "directed"]
SUPPORTED_EDGE_DIRECTIONS: tuple[EdgeDirectionPolicy, ...] = ("undirected", "directed")
DirectionMode = Literal["undirected", "incoming", "outgoing", "balanced_shared", "separate"]
SUPPORTED_DIRECTION_MODES: tuple[DirectionMode, ...] = (
    "undirected",
    "incoming",
    "outgoing",
    "balanced_shared",
    "separate",
)
DUAL_DIRECTION_MODES: tuple[DirectionMode, ...] = ("balanced_shared", "separate")
LSTM_NEIGHBOR_ORDERING_POLICY = "dst_asc_neighbor_id_asc_non_chronological"


def resolve_direction_policy(
    *,
    edge_direction: EdgeDirectionPolicy | None = None,
    direction_mode: DirectionMode | None = None,
) -> tuple[EdgeDirectionPolicy, DirectionMode]:
    """Resolve backward-compatible ``edge_direction`` and explicit ``direction_mode``.

    Rejects conflicting settings rather than silently overriding them:
    - ``edge_direction='undirected'`` is compatible only with ``direction_mode='undirected'``.
    - ``edge_direction='directed'`` is compatible only with ``direction_mode='incoming'``.
    """
    if edge_direction is not None and edge_direction not in SUPPORTED_EDGE_DIRECTIONS:
        raise ValueError(
            f"Unsupported edge_direction {edge_direction!r}; "
            f"expected one of {list(SUPPORTED_EDGE_DIRECTIONS)}."
        )
    if direction_mode is not None and direction_mode not in SUPPORTED_DIRECTION_MODES:
        raise ValueError(
            f"Unsupported direction_mode {direction_mode!r}; "
            f"expected one of {list(SUPPORTED_DIRECTION_MODES)}."
        )

    if direction_mode is None:
        resolved_edge: EdgeDirectionPolicy = edge_direction or "undirected"
        resolved_mode: DirectionMode = (
            "undirected" if resolved_edge == "undirected" else "incoming"
        )
        return resolved_edge, resolved_mode

    if edge_direction is not None:
        if edge_direction == "undirected" and direction_mode != "undirected":
            raise ValueError(
                f"Conflicting direction settings: edge_direction={edge_direction!r} "
                f"is incompatible with direction_mode={direction_mode!r}."
            )
        if edge_direction == "directed" and direction_mode != "incoming":
            raise ValueError(
                f"Conflicting direction settings: edge_direction={edge_direction!r} "
                f"is only compatible with direction_mode='incoming', got {direction_mode!r}. "
                "Omit --edge-direction when using --direction-mode."
            )

    derived_edge: EdgeDirectionPolicy = (
        "undirected" if direction_mode == "undirected" else "directed"
    )
    return derived_edge, direction_mode


@dataclass(frozen=True)
class GNNTrainValData:
    """Isolated train/validation PyG graphs for inductive GNN model development.

    Held-out test graphs (time steps 35-49) are intentionally excluded from this
    container so GNN training, checkpoint selection, and threshold tuning cannot
    access held-out test nodes or edges.
    """

    train_graph: Data
    val_graph: Data
    feature_set: FeatureSet
    feature_dim: int
    edge_direction: EdgeDirectionPolicy
    scaler: TrainOnlyStandardScaler
    fit_scope: FitScope
    train_end: int = 29
    val_end: int = 34
    test_end: int = 49
    graph_structure: GraphStructurePolicy = "original"
    graph_seed: int | None = None
    train_structure_metadata: dict[str, Any] | None = None
    val_structure_metadata: dict[str, Any] | None = None
    direction_mode: DirectionMode = "undirected"


def sort_edges_for_lstm(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    node_ids: torch.Tensor | None = None,
    order: Literal["asc", "desc"] = "asc",
) -> torch.Tensor:
    """Sort edges by destination node, then deterministically by stable neighbor ID.

    LSTM neighborhood aggregation is order-sensitive (not permutation invariant).
    This helper establishes a reproducible within-neighborhood sequence by sorting
    primarily on destination index ``edge_index[1]`` (ascending) and secondarily on
    ``node_ids[src]`` (when provided, e.g., stable Bitcoin ``tx_id``) or local
    source index ``src``.

    Note
    ----
    Neither Bitcoin ``tx_id`` nor dataset row indices represent verified
    chronological order within a snapshot. This ordering is strictly a reproducible
    experimental convention, not a temporal sequence across or within snapshots.
    """
    import torch

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}."
        )
    if order not in ("asc", "desc"):
        raise ValueError(f"Unsupported neighbor sort order {order!r}; use 'asc' or 'desc'.")
    if edge_index.shape[1] == 0:
        return edge_index.detach().clone().to(dtype=torch.long).contiguous()

    src = edge_index[0]
    if node_ids is not None:
        if node_ids.ndim != 1 or int(node_ids.shape[0]) != int(num_nodes):
            raise ValueError(
                f"node_ids must have shape ({num_nodes},), got {tuple(node_ids.shape)}."
            )
        neighbor_key = node_ids.to(device=edge_index.device)[src]
    else:
        neighbor_key = src

    # Two-pass stable radix sort: secondary key (neighbor ID) first, then primary key (dst).
    perm_neighbor = torch.argsort(neighbor_key, descending=(order == "desc"), stable=True)
    ei_step = edge_index[:, perm_neighbor]
    perm_dst = torch.argsort(ei_step[1], descending=False, stable=True)
    return ei_step[:, perm_dst].contiguous()


def prepare_message_passing_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    direction: EdgeDirectionPolicy = "undirected",
    remove_existing_self_loops: bool = True,
) -> torch.Tensor:
    """Derive clean, coalesced message-passing edges without mutating the original edges.

    Parameters
    ----------
    edge_index:
        Directed edge index tensor of shape ``(2, num_edges)``.
    num_nodes:
        Number of nodes in the local graph partition.
    direction:
        ``"undirected"`` symmetrizes edges for conventional GCN message passing;
        ``"directed"`` preserves original edge orientation.
    remove_existing_self_loops:
        When True (default), strips any pre-existing self-loops so layers such as
        ``GCNConv(add_self_loops=True)`` add exactly one self-loop per node without
        duplicating self-loops.
    """
    import torch
    from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

    if direction not in SUPPORTED_EDGE_DIRECTIONS:
        raise ValueError(
            f"Unsupported edge direction policy {direction!r}; "
            f"expected one of {list(SUPPORTED_EDGE_DIRECTIONS)}."
        )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}."
        )

    mp_edges = edge_index.detach().clone().to(dtype=torch.long)
    if mp_edges.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    if direction == "undirected":
        mp_edges = to_undirected(mp_edges, num_nodes=num_nodes)
    mp_edges = coalesce(mp_edges, num_nodes=num_nodes)
    if remove_existing_self_loops:
        mp_edges, _ = remove_self_loops(mp_edges)
    return mp_edges.contiguous()


def prepare_directed_incoming_outgoing_edges(
    directed_edge_index: torch.Tensor,
    num_nodes: int,
    *,
    remove_existing_self_loops: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute coalesced incoming (u -> v) and outgoing (v -> u) message-passing edges.

    Constructed directly from the original directed edge index (never from a symmetrized
    graph) so reciprocal edges and duplicate edges are handled consistently without
    reversing edges during model forward passes.
    """
    import torch

    in_edges = prepare_message_passing_edges(
        directed_edge_index,
        num_nodes=num_nodes,
        direction="directed",
        remove_existing_self_loops=remove_existing_self_loops,
    )
    if directed_edge_index.numel() == 0:
        out_edges = torch.empty((2, 0), dtype=torch.long)
    else:
        reversed_orig = torch.stack([directed_edge_index[1], directed_edge_index[0]], dim=0)
        out_edges = prepare_message_passing_edges(
            reversed_orig,
            num_nodes=num_nodes,
            direction="directed",
            remove_existing_self_loops=remove_existing_self_loops,
        )
    return in_edges, out_edges


def apply_edge_direction_policy(
    graph: Data,
    *,
    direction: EdgeDirectionPolicy = "undirected",
    direction_mode: DirectionMode | None = None,
    remove_existing_self_loops: bool = True,
) -> Data:
    """Clone a PyG partition, keep ``directed_edge_index``, and attach message-passing edges."""
    if direction_mode is not None:
        resolved_edge, resolved_mode = resolve_direction_policy(direction_mode=direction_mode)
    else:
        resolved_edge, resolved_mode = resolve_direction_policy(edge_direction=direction)

    cloned = graph.clone()
    orig_edges = getattr(cloned, "directed_edge_index", cloned.edge_index).detach().clone()
    num_nodes = int(cloned.num_nodes)

    cloned.directed_edge_index = orig_edges
    in_edges, out_edges = prepare_directed_incoming_outgoing_edges(
        orig_edges,
        num_nodes=num_nodes,
        remove_existing_self_loops=remove_existing_self_loops,
    )
    cloned.edge_index_in = in_edges
    cloned.edge_index_out = out_edges

    if resolved_mode == "undirected":
        cloned.edge_index = prepare_message_passing_edges(
            orig_edges,
            num_nodes=num_nodes,
            direction="undirected",
            remove_existing_self_loops=remove_existing_self_loops,
        )
    elif resolved_mode == "outgoing":
        cloned.edge_index = out_edges
    else:
        # 'incoming', 'balanced_shared', and 'separate' use incoming u -> v as primary edge_index.
        cloned.edge_index = in_edges

    cloned.edge_direction_policy = resolved_edge
    cloned.direction_mode = resolved_mode
    cloned.validate(raise_on_error=True)
    return cloned


def prepare_gnn_train_val_data(
    source: EllipticData | GraphTemporalPartitions,
    *,
    feature_set: FeatureSet = "local_only",
    fit_on: FitScope = "train_time",
    edge_direction: EdgeDirectionPolicy = "undirected",
    direction_mode: DirectionMode | None = None,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    graph_structure: GraphStructurePolicy = "original",
    graph_seed: int | None = None,
    swaps_per_edge: int = DEFAULT_SWAPS_PER_EDGE,
) -> GNNTrainValData:
    """Build train-only standardized, edge-transformed train and validation PyG graphs.

    Reuses ``build_graph()``, ``partition_graph_by_time()``, and
    ``preprocess_graph_partitions()``. Applies optional directional and graph-structure
    policies independently to train and validation partitions. Never exposes the held-out
    test partition to downstream GNN training or validation.
    """
    if feature_set not in FEATURE_SET_DIMS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of {list(FEATURE_SET_DIMS)}."
        )
    if direction_mode is not None:
        resolved_edge, resolved_mode = resolve_direction_policy(direction_mode=direction_mode)
    else:
        resolved_edge, resolved_mode = resolve_direction_policy(edge_direction=edge_direction)

    if graph_structure not in SUPPORTED_GRAPH_STRUCTURES:
        raise ValueError(
            f"Unsupported graph_structure {graph_structure!r}; "
            f"expected one of {list(SUPPORTED_GRAPH_STRUCTURES)}."
        )

    if isinstance(source, GraphTemporalPartitions):
        partitions = source
        train_end = partitions.masks.train_end
        val_end = partitions.masks.val_end
        test_end = partitions.masks.test_end
    else:
        from cryptoguard.graph.build_graph import build_graph

        full_graph = build_graph(source)
        partitions = partition_graph_by_time(
            full_graph,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )

    preprocessed = preprocess_graph_partitions(
        partitions,
        feature_set=feature_set,
        fit_on=fit_on,
    )
    train_base = apply_edge_direction_policy(
        preprocessed.train, direction=resolved_edge, direction_mode=resolved_mode
    )
    val_base = apply_edge_direction_policy(
        preprocessed.val, direction=resolved_edge, direction_mode=resolved_mode
    )

    train_res = apply_graph_structure_policy(
        train_base,
        policy=graph_structure,
        graph_seed=graph_seed,
        partition_name="train",
        swaps_per_edge=swaps_per_edge,
    )
    val_res = apply_graph_structure_policy(
        val_base,
        policy=graph_structure,
        graph_seed=graph_seed,
        partition_name="val",
        swaps_per_edge=swaps_per_edge,
    )
    train_graph = train_res.graph
    val_graph = val_res.graph

    if int(train_graph.supervised_mask.sum().item()) == 0:
        raise ValueError("Training graph partition contains zero labeled transactions.")
    if int(val_graph.supervised_mask.sum().item()) == 0:
        raise ValueError("Validation graph partition contains zero labeled transactions.")

    return GNNTrainValData(
        train_graph=train_graph,
        val_graph=val_graph,
        feature_set=feature_set,
        feature_dim=FEATURE_SET_DIMS[feature_set],
        edge_direction=resolved_edge,
        scaler=preprocessed.scaler,
        fit_scope=fit_on,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
        graph_structure=graph_structure,
        graph_seed=graph_seed,
        train_structure_metadata=train_res.metadata,
        val_structure_metadata=val_res.metadata,
        direction_mode=resolved_mode,
    )


__all__ = [
    "DUAL_DIRECTION_MODES",
    "LSTM_NEIGHBOR_ORDERING_POLICY",
    "SUPPORTED_DIRECTION_MODES",
    "SUPPORTED_EDGE_DIRECTIONS",
    "DirectionMode",
    "EdgeDirectionPolicy",
    "GNNTrainValData",
    "apply_edge_direction_policy",
    "prepare_directed_incoming_outgoing_edges",
    "prepare_gnn_train_val_data",
    "prepare_message_passing_edges",
    "resolve_direction_policy",
    "sort_edges_for_lstm",
]
