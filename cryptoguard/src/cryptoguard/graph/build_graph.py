"""PyTorch Geometric directed graph builder for the Elliptic dataset."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from cryptoguard.data.elliptic_loader import (
    EllipticData,
    validate_edge_indices,
    validate_temporal_edges,
    validate_time_steps,
    validate_transaction_ids,
)
from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    UNKNOWN_LABEL,
    validate_strict_int64,
)


def build_graph(dataset: EllipticData) -> Data:
    """Construct and validate a memory-isolated directed PyG graph from ``EllipticData``."""
    if np.ma.isMaskedArray(dataset.x):
        if np.ma.is_masked(dataset.x):
            masked_count = int(np.sum(np.ma.getmaskarray(dataset.x)))
            raise ValueError(
                f"Invalid node feature matrix 'x': found {masked_count} masked/missing value(s)."
            )
        x_source = np.asarray(dataset.x.data)
    else:
        x_source = dataset.x

    # Copy into owned writable buffers to avoid shared memory and PyTorch read-only warnings.
    x_np = np.array(x_source, dtype=np.float32, copy=True, order="C")
    if x_np.ndim != 2:
        raise ValueError(f"Expected 2D node feature matrix, got shape {x_np.shape}.")
    if not np.isfinite(x_np).all():
        raise ValueError("Non-finite feature values detected")

    num_nodes = int(x_np.shape[0])

    validated_time_step = validate_time_steps(dataset.time_step)
    validated_y = validate_strict_int64(dataset.y, name="y", allow_integral_floats=False)
    allowed_labels = np.array([UNKNOWN_LABEL, LICIT_LABEL, ILLICIT_LABEL], dtype=np.int64)
    if len(validated_y) > 0 and not np.all(np.isin(validated_y, allowed_labels)):
        bad_labels = np.unique(validated_y[~np.isin(validated_y, allowed_labels)])[:5].tolist()
        raise ValueError(
            f"Invalid graph labels in 'y': {bad_labels}. Expected only {allowed_labels.tolist()}."
        )
    validated_tx_ids = validate_transaction_ids(dataset.tx_ids, name="tx_id")

    for name, arr in (
        ("y", validated_y),
        ("time_step", validated_time_step),
        ("tx_id", validated_tx_ids),
    ):
        if arr.ndim != 1 or len(arr) != num_nodes:
            raise ValueError(
                f"Node attribute '{name}' must have shape ({num_nodes},), got {arr.shape}."
            )

    if len(validated_tx_ids) > 1 and len(np.unique(validated_tx_ids)) != len(validated_tx_ids):
        unique_ids, counts = np.unique(validated_tx_ids, return_counts=True)
        dup_mask = counts > 1
        dup_values = unique_ids[dup_mask][:5].tolist()
        raise ValueError(
            f"Duplicate tx_id values are not permitted: found {int(np.sum(dup_mask))} "
            f"duplicate ID(s); examples: {dup_values}."
        )

    src_np, dst_np = validate_edge_indices(dataset.src, dataset.dst, num_nodes=num_nodes)
    validate_temporal_edges(src_np, dst_np, validated_time_step, tx_ids=validated_tx_ids)

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(validated_y)
    time_step = torch.from_numpy(validated_time_step)
    tx_id = torch.from_numpy(validated_tx_ids)
    edge_index_np = np.ascontiguousarray(np.stack([src_np, dst_np], axis=0), dtype=np.int64)
    edge_index = torch.from_numpy(edge_index_np)

    graph = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        time_step=time_step,
        tx_id=tx_id,
        num_nodes=num_nodes,
    )
    graph.validate(raise_on_error=True)

    return graph
