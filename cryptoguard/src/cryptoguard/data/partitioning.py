"""Temporal graph partitioning, edge filtering, and mask attachment for PyG graphs.

Constructs isolated train/val/test PyG ``Data`` subgraphs while keeping
``torch`` and ``torch_geometric`` imports lazy. See docs/data_leakage.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from cryptoguard.data.features import _validate_feature_set_provenance
from cryptoguard.data.temporal_split import (
    LabeledTemporalMasks,
    build_labeled_temporal_masks,
    build_temporal_split,
)
from cryptoguard.data.validation import (
    UNKNOWN_LABEL,
    _as_valid_labels,
    _validate_edge_endpoints,
    _validate_feature_matrix,
    validate_strict_int64,
)

if TYPE_CHECKING:
    from torch_geometric.data import Data


def _validate_graph_mask_alignment(graph: Data, masks: LabeledTemporalMasks) -> None:
    num_nodes = int(graph.num_nodes)
    if num_nodes != len(masks.train_time):
        raise ValueError(f"Graph has {num_nodes} nodes, but masks expect {len(masks.train_time)}")

    graph_time = getattr(graph, "time_step", None)
    graph_y = getattr(graph, "y", None)

    if graph_time is not None:
        expected_split = build_temporal_split(
            graph_time.detach().cpu().numpy(),
            train_end=masks.train_end,
            val_end=masks.val_end,
            test_end=masks.test_end,
        )
        if not (
            np.array_equal(expected_split.train, masks.train_time)
            and np.array_equal(expected_split.val, masks.val_time)
            and np.array_equal(expected_split.test, masks.test_time)
        ):
            raise ValueError("Provided temporal masks do not align with graph.time_step.")

    if graph_y is not None:
        labels = _as_valid_labels(
            graph_y.detach().cpu().numpy(),
            expected_len=num_nodes,
            unknown_label=masks.unknown_label,
        )
        labeled = labels != masks.unknown_label
        if not (
            np.array_equal(masks.train_time & labeled, masks.train_labeled)
            and np.array_equal(masks.val_time & labeled, masks.val_labeled)
            and np.array_equal(masks.test_time & labeled, masks.test_labeled)
        ):
            raise ValueError(
                "Provided supervised masks do not align with graph.y and unknown_label."
            )


def count_cross_timestep_edges(
    src: Iterable[int],
    dst: Iterable[int],
    time_step: Iterable[int],
) -> int:
    """Count directed edges whose endpoints belong to different time steps."""
    times = validate_strict_int64(
        time_step,
        name="time_step",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(times) == 0:
        raise ValueError("time_step must be a non-empty 1D array")

    src_arr, dst_arr = _validate_edge_endpoints(src, dst, num_nodes=len(times))
    if len(src_arr) == 0:
        return 0
    return int(np.sum(times[src_arr] != times[dst_arr]))


def filter_edges_by_mask(
    src: Iterable[int],
    dst: Iterable[int],
    node_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return directed edges whose source and destination both satisfy ``node_mask``."""
    if np.ma.isMaskedArray(node_mask):
        if np.ma.is_masked(node_mask):
            raise ValueError("node_mask contains masked/missing value(s)")
        mask = np.asarray(node_mask.data)
    else:
        mask = np.asarray(node_mask)

    if mask.ndim != 1 or len(mask) == 0 or mask.dtype != np.bool_:
        raise ValueError("node_mask must be a non-empty 1D boolean array")

    src_arr, dst_arr = _validate_edge_endpoints(src, dst, num_nodes=len(mask))
    keep = mask[src_arr] & mask[dst_arr]
    return src_arr[keep].copy(), dst_arr[keep].copy()


def _validate_external_feature_alignment(
    graph: Data,
    x_scaled: np.ndarray,
    x_scaled_tx_ids: Iterable[int] | None,
) -> np.ndarray:
    num_nodes = int(graph.num_nodes)
    arr = _validate_feature_matrix(x_scaled)
    if arr.shape[0] != num_nodes:
        raise ValueError(f"x_scaled has {arr.shape[0]} rows, expected {num_nodes}")

    if x_scaled_tx_ids is None:
        raise ValueError(
            "x_scaled_tx_ids is required when providing external x_scaled features so "
            "transaction-ID alignment against graph.tx_id can be verified."
        )

    graph_tx_id_tensor = getattr(graph, "tx_id", None)
    if graph_tx_id_tensor is None:
        raise ValueError(
            "Graph must define 'tx_id' to verify external x_scaled transaction alignment."
        )

    graph_tx_ids = validate_strict_int64(
        graph_tx_id_tensor.detach().cpu().numpy(),
        name="graph.tx_id",
        allow_integral_floats=False,
        allow_strings=False,
    )
    ext_tx_ids = validate_strict_int64(
        x_scaled_tx_ids,
        name="x_scaled_tx_ids",
        allow_integral_floats=False,
        allow_strings=False,
    )

    if len(ext_tx_ids) != num_nodes:
        raise ValueError(
            f"x_scaled_tx_ids length ({len(ext_tx_ids)}) must match graph nodes ({num_nodes})."
        )
    if len(ext_tx_ids) > 1 and len(np.unique(ext_tx_ids)) != len(ext_tx_ids):
        raise ValueError("x_scaled_tx_ids contains duplicate transaction IDs.")
    if not np.array_equal(np.sort(ext_tx_ids), np.sort(graph_tx_ids)):
        raise ValueError(
            "x_scaled_tx_ids does not match the exact set of transaction IDs in graph.tx_id."
        )
    if not np.array_equal(ext_tx_ids, graph_tx_ids):
        first_mismatch = int(np.flatnonzero(ext_tx_ids != graph_tx_ids)[0])
        raise ValueError(
            f"x_scaled_tx_ids is misaligned with graph.tx_id order at row {first_mismatch}: "
            f"got txId {int(ext_tx_ids[first_mismatch])}, "
            f"expected txId {int(graph_tx_ids[first_mismatch])}."
        )

    return arr


def attach_masks_to_graph(
    graph: Data,
    masks: LabeledTemporalMasks,
    *,
    x_scaled: np.ndarray | None = None,
    x_scaled_tx_ids: Iterable[int] | None = None,
    feature_set: str | None = None,
) -> Data:
    """Clone a PyG Data object and attach owned mask tensors and optional features.

    External ``x_scaled`` overrides require ``x_scaled_tx_ids`` aligned with
    ``graph.tx_id``; identity checks verify row order only and do not prove
    leakage-free computation. Prefer ``partition_graph_by_time()`` followed by
    ``preprocess_graph_partitions()`` for training (see docs/data_leakage.md).
    """
    import torch

    if x_scaled is None and x_scaled_tx_ids is not None:
        raise ValueError("x_scaled_tx_ids cannot be provided without x_scaled.")

    _validate_graph_mask_alignment(graph, masks)
    new_graph = graph.clone()
    existing_feature_set = getattr(new_graph, "feature_set", None)

    if x_scaled is not None:
        arr = _validate_external_feature_alignment(new_graph, x_scaled, x_scaled_tx_ids)
        declared_feature_set = feature_set if feature_set is not None else existing_feature_set
        _validate_feature_set_provenance(int(arr.shape[1]), declared_feature_set)
        owned_x = np.array(arr, dtype=np.float32, copy=True, order="C")
        new_graph.x = torch.from_numpy(owned_x)
    else:
        if getattr(new_graph, "x", None) is None:
            raise ValueError("Graph is missing node feature matrix 'x'.")
        raw_cols = int(new_graph.x.shape[1])
        declared_feature_set = feature_set if feature_set is not None else existing_feature_set
        _validate_feature_set_provenance(raw_cols, declared_feature_set)

    new_graph.train_mask = torch.from_numpy(
        np.array(masks.train_labeled, dtype=bool, copy=True, order="C")
    )
    new_graph.val_mask = torch.from_numpy(
        np.array(masks.val_labeled, dtype=bool, copy=True, order="C")
    )
    new_graph.test_mask = torch.from_numpy(
        np.array(masks.test_labeled, dtype=bool, copy=True, order="C")
    )

    new_graph.train_time_mask = torch.from_numpy(
        np.array(masks.train_time, dtype=bool, copy=True, order="C")
    )
    new_graph.val_time_mask = torch.from_numpy(
        np.array(masks.val_time, dtype=bool, copy=True, order="C")
    )
    new_graph.test_time_mask = torch.from_numpy(
        np.array(masks.test_time, dtype=bool, copy=True, order="C")
    )

    if feature_set is not None:
        new_graph.feature_set = feature_set

    new_graph.validate(raise_on_error=True)
    return new_graph


@dataclass(frozen=True)
class GraphTemporalPartitions:
    """Strictly separated PyG graph partitions for inductive temporal evaluation."""

    train: Data
    val: Data
    test: Data
    masks: LabeledTemporalMasks


def _extract_graph_partition(
    graph: Data,
    node_mask: np.ndarray,
    *,
    split_name: str,
    unknown_label: int,
    feature_set: str | None = None,
) -> Data:
    import torch
    from torch_geometric.data import Data

    num_nodes = int(graph.num_nodes)
    mask_copy = np.array(node_mask, dtype=bool, copy=True, order="C")
    mask_tensor = torch.from_numpy(mask_copy)
    orig_node_idx = torch.nonzero(mask_tensor, as_tuple=False).view(-1).to(dtype=torch.long)

    global_to_local = torch.full((num_nodes,), -1, dtype=torch.long)
    global_to_local[orig_node_idx] = torch.arange(orig_node_idx.numel(), dtype=torch.long)

    edge_index = graph.edge_index
    if edge_index.numel() > 0:
        edge_mask = mask_tensor[edge_index[0]] & mask_tensor[edge_index[1]]
        local_src = global_to_local[edge_index[0, edge_mask]]
        local_dst = global_to_local[edge_index[1, edge_mask]]
        local_edge_index = torch.stack([local_src, local_dst], dim=0).contiguous()
    else:
        local_edge_index = torch.empty((2, 0), dtype=torch.long)

    part_x = graph.x[orig_node_idx].detach().clone()
    part_y = graph.y[orig_node_idx].detach().clone()
    part_time_step = graph.time_step[orig_node_idx].detach().clone()
    part_tx_id = graph.tx_id[orig_node_idx].detach().clone()

    unlabeled_mask = part_y == unknown_label
    supervised_mask = ~unlabeled_mask

    partition = Data(
        x=part_x,
        edge_index=local_edge_index,
        y=part_y,
        time_step=part_time_step,
        tx_id=part_tx_id,
        orig_node_idx=orig_node_idx.clone(),
        supervised_mask=supervised_mask,
        unlabeled_mask=unlabeled_mask,
        num_nodes=int(orig_node_idx.numel()),
    )
    partition.split_name = split_name
    if feature_set is not None:
        partition.feature_set = feature_set
    partition.validate(raise_on_error=True)
    return partition


def partition_graph_by_time(
    graph: Data,
    masks: LabeledTemporalMasks | None = None,
    *,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    unknown_label: int = UNKNOWN_LABEL,
) -> GraphTemporalPartitions:
    """Split a directed PyG graph into isolated train/val/test ``Data`` subgraphs.

    Preserves isolated/unlabeled nodes, directed edge order, ``tx_id``, and
    ``orig_node_idx`` with locally remapped edge indices. Rejects cross-time-step
    edges. Call ``preprocess_graph_partitions()`` afterward for train-only
    scaling (see docs/data_leakage.md).
    """
    required_attrs = ("x", "edge_index", "y", "time_step", "tx_id")
    missing = [attr for attr in required_attrs if getattr(graph, attr, None) is None]
    if missing:
        raise ValueError(f"Graph is missing required attribute(s): {missing}")

    graph.validate(raise_on_error=True)
    existing_feature_set = _validate_feature_set_provenance(
        int(graph.x.shape[1]),
        getattr(graph, "feature_set", None),
    )

    time_steps_np = graph.time_step.detach().cpu().numpy()
    labels_np = graph.y.detach().cpu().numpy()

    if masks is None:
        resolved_masks = build_labeled_temporal_masks(
            time_steps_np,
            labels_np,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            unknown_label=unknown_label,
        )
    else:
        _validate_graph_mask_alignment(graph, masks)
        resolved_masks = masks

    edge_index = graph.edge_index
    if edge_index.numel() > 0:
        src_steps = graph.time_step[edge_index[0]]
        dst_steps = graph.time_step[edge_index[1]]
        cross_time = src_steps != dst_steps
        if bool(cross_time.any()):
            bad_count = int(cross_time.sum().item())
            raise ValueError(
                f"Cannot partition graph with cross-time-step edges: "
                f"found {bad_count} invalid edge(s)."
            )

    train_graph = _extract_graph_partition(
        graph,
        resolved_masks.train_time,
        split_name="train",
        unknown_label=resolved_masks.unknown_label,
        feature_set=existing_feature_set,
    )
    val_graph = _extract_graph_partition(
        graph,
        resolved_masks.val_time,
        split_name="val",
        unknown_label=resolved_masks.unknown_label,
        feature_set=existing_feature_set,
    )
    test_graph = _extract_graph_partition(
        graph,
        resolved_masks.test_time,
        split_name="test",
        unknown_label=resolved_masks.unknown_label,
        feature_set=existing_feature_set,
    )

    return GraphTemporalPartitions(
        train=train_graph,
        val=val_graph,
        test=test_graph,
        masks=resolved_masks,
    )


__all__ = [
    "GraphTemporalPartitions",
    "attach_masks_to_graph",
    "count_cross_timestep_edges",
    "filter_edges_by_mask",
    "partition_graph_by_time",
]
