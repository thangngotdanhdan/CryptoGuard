"""PyTorch Geometric homogeneous and heterogeneous graph builders for Elliptic++.

Keeps ``torch`` and ``torch_geometric`` imports strictly lazy so lightweight
NumPy/pandas workflows and CPU-only unit tests do not require PyG at import time.
Does not implement neural network architectures or require GPU memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from cryptoguard.data.elliptic_pp.schema import (
    REL_TX_SPENDS_TO_TX,
    AddressTable,
    AddressTimeTable,
    EdgeType,
    RelationTable,
    TransactionTable,
)
from cryptoguard.data.elliptic_pp.splits import (
    AddressSplitProtocol,
    build_address_split,
    build_transaction_split,
)
from cryptoguard.data.elliptic_pp.temporal import TemporalGraphView

if TYPE_CHECKING:
    from torch_geometric.data import Data, HeteroData

AddressObservationMode = Literal["latest_as_of", "address_time_nodes"]


def _aggregate_latest_as_of_address_features(
    addresses: AddressTable,
    address_time: AddressTimeTable,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select each active address's latest observation inside the current view.

    Because ``address_time`` in a ``TemporalGraphView`` contains ONLY observations
    with ``time_step <= end_step``, selecting the latest row per address inside the
    view never pulls future observations beyond ``end_step``. Addresses with zero
    feature rows in ``address_time`` receive NaN rows and ``has_obs = False``.
    """
    n_addr = addresses.num_nodes
    d_addr = address_time.num_features
    x_out = np.full((n_addr, d_addr), np.nan, dtype=np.float32)
    obs_step = np.full(n_addr, -1, dtype=np.int16)
    has_obs = np.zeros(n_addr, dtype=bool)

    if address_time.num_observations == 0 or n_addr == 0:
        return x_out, obs_step, has_obs

    # Sort observations by (address_idx, time_step) stably so the last entry for each
    # address_idx has the maximum time_step present in this view.
    order = np.lexsort((address_time.time_step, address_time.address_idx))
    sorted_idx = address_time.address_idx[order]
    # Pick last occurrence of each unique address_idx
    last_mask = np.ones(len(sorted_idx), dtype=bool)
    if len(sorted_idx) > 1:
        last_mask[:-1] = sorted_idx[:-1] != sorted_idx[1:]
    chosen_obs = order[last_mask]
    chosen_addr = address_time.address_idx[chosen_obs]

    x_out[chosen_addr] = address_time.x[chosen_obs]
    obs_step[chosen_addr] = address_time.time_step[chosen_obs]
    has_obs[chosen_addr] = True
    return x_out, obs_step, has_obs


def _extract_tables(
    source: TemporalGraphView | object,
) -> tuple[
    TransactionTable,
    AddressTable,
    AddressTimeTable,
    dict[EdgeType, RelationTable],
]:
    return (
        source.transactions,  # type: ignore[attr-defined]
        source.addresses,  # type: ignore[attr-defined]
        source.address_time,  # type: ignore[attr-defined]
        source.relations,  # type: ignore[attr-defined]
    )


def build_homogeneous_tx_graph(
    source: TemporalGraphView | object,
    *,
    tx_x: np.ndarray | None = None,
    attach_masks: bool = True,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
) -> Data:
    """Convert transaction table and tx->tx edges into a PyG ``Data`` graph."""
    import torch
    from torch_geometric.data import Data

    tx_table, _addr, _atime, relations = _extract_tables(source)
    x_np = np.array(
        tx_table.x if tx_x is None else tx_x,
        dtype=np.float32,
        copy=True,
        order="C",
    )
    if x_np.ndim != 2 or x_np.shape[0] != tx_table.num_nodes:
        raise ValueError(
            f"tx_x shape {x_np.shape} does not match {tx_table.num_nodes} transactions."
        )

    rel_tx = relations.get(REL_TX_SPENDS_TO_TX)
    if rel_tx is not None and rel_tx.num_edges > 0:
        edge_index_np = np.ascontiguousarray(
            np.stack([rel_tx.src, rel_tx.dst], axis=0),
            dtype=np.int64,
        )
    else:
        edge_index_np = np.empty((2, 0), dtype=np.int64)

    data = Data(
        x=torch.from_numpy(x_np),
        edge_index=torch.from_numpy(edge_index_np),
        y=torch.from_numpy(tx_table.y.astype(np.int64, copy=True)),
        time_step=torch.from_numpy(tx_table.time_step.astype(np.int64, copy=True)),
        tx_id=torch.from_numpy(tx_table.tx_ids.astype(np.int64, copy=True)),
        num_nodes=tx_table.num_nodes,
    )

    if attach_masks and tx_table.num_nodes > 0:
        masks = build_transaction_split(
            tx_table,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )
        data.train_mask = torch.from_numpy(masks.train_labeled.copy())
        data.val_mask = torch.from_numpy(masks.val_labeled.copy())
        data.test_mask = torch.from_numpy(masks.test_labeled.copy())
        data.train_time_mask = torch.from_numpy(masks.train_time.copy())
        data.val_time_mask = torch.from_numpy(masks.val_time.copy())
        data.test_time_mask = torch.from_numpy(masks.test_time.copy())

    data.validate(raise_on_error=True)
    return data


def build_hetero_graph(
    source: TemporalGraphView | object,
    *,
    tx_x: np.ndarray | None = None,
    addr_x: np.ndarray | None = None,
    address_observation_mode: AddressObservationMode = "latest_as_of",
    address_split_protocol: AddressSplitProtocol = "first_appearance_cohort",
    attach_masks: bool = True,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
) -> HeteroData:
    """Convert Elliptic++ dataset or ``TemporalGraphView`` into a PyG ``HeteroData``.

    Address node representation modes:
    - ``"latest_as_of"`` (default): one node per unique active address in the view,
      carrying its latest observation within the view (never future observations).
      All canonical relations (``tx->tx``, ``addr->tx``, ``tx->addr``, and permitted
      ``addr->addr``) connect directly to unique address indices.
    - ``"address_time_nodes"``: one node per ``(address, time_step)`` observation row
      with persistent ``address_idx`` preserved as a tensor attribute; transaction-to-address
      and address-to-transaction edges are matched by ``(address_idx, tx_time_step)``.
    """
    import torch
    from torch_geometric.data import HeteroData

    tx_table, addr_table, atime_table, relations = _extract_tables(source)

    tx_feat = np.array(
        tx_table.x if tx_x is None else tx_x,
        dtype=np.float32,
        copy=True,
        order="C",
    )
    if tx_feat.ndim != 2 or tx_feat.shape[0] != tx_table.num_nodes:
        raise ValueError(
            f"tx_x shape {tx_feat.shape} does not match {tx_table.num_nodes} transactions."
        )

    data = HeteroData()
    data["transaction"].x = torch.from_numpy(tx_feat)
    data["transaction"].y = torch.from_numpy(tx_table.y.astype(np.int64, copy=True))
    data["transaction"].time_step = torch.from_numpy(tx_table.time_step.astype(np.int64, copy=True))
    data["transaction"].tx_id = torch.from_numpy(tx_table.tx_ids.astype(np.int64, copy=True))
    data["transaction"].num_nodes = tx_table.num_nodes

    if attach_masks and tx_table.num_nodes > 0:
        tx_masks = build_transaction_split(
            tx_table,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )
        data["transaction"].train_mask = torch.from_numpy(tx_masks.train_labeled.copy())
        data["transaction"].val_mask = torch.from_numpy(tx_masks.val_labeled.copy())
        data["transaction"].test_mask = torch.from_numpy(tx_masks.test_labeled.copy())
        data["transaction"].train_time_mask = torch.from_numpy(tx_masks.train_time.copy())
        data["transaction"].val_time_mask = torch.from_numpy(tx_masks.val_time.copy())
        data["transaction"].test_time_mask = torch.from_numpy(tx_masks.test_time.copy())

    if address_observation_mode == "latest_as_of":
        if addr_x is None:
            addr_feat, obs_step, has_obs = _aggregate_latest_as_of_address_features(
                addr_table, atime_table
            )
        else:
            addr_feat = np.array(addr_x, dtype=np.float32, copy=True, order="C")
            if addr_feat.ndim != 2 or addr_feat.shape[0] != addr_table.num_nodes:
                raise ValueError(
                    f"addr_x shape {addr_feat.shape} does not match "
                    f"{addr_table.num_nodes} unique addresses."
                )
            obs_step = addr_table.last_seen_step.copy()
            has_obs = addr_table.observation_count > 0

        data["address"].x = torch.from_numpy(addr_feat)
        data["address"].y = torch.from_numpy(addr_table.y.astype(np.int64, copy=True))
        data["address"].first_seen_step = torch.from_numpy(
            addr_table.first_seen_step.astype(np.int64, copy=True)
        )
        data["address"].last_seen_step = torch.from_numpy(
            addr_table.last_seen_step.astype(np.int64, copy=True)
        )
        data["address"].obs_time_step = torch.from_numpy(obs_step.astype(np.int64, copy=True))
        data["address"].has_observation = torch.from_numpy(has_obs.copy())
        data["address"].num_nodes = addr_table.num_nodes

        if attach_masks and addr_table.num_nodes > 0:
            proto = (
                "first_appearance_cohort"
                if address_split_protocol == "temporal_observation"
                else address_split_protocol
            )
            addr_split = build_address_split(
                addr_table,
                atime_table,
                protocol=proto,
                train_end=train_end,
                val_end=val_end,
                test_end=test_end,
            )
            data["address"].train_mask = torch.from_numpy(addr_split.masks.train_labeled.copy())
            data["address"].val_mask = torch.from_numpy(addr_split.masks.val_labeled.copy())
            data["address"].test_mask = torch.from_numpy(addr_split.masks.test_labeled.copy())
            data["address"].train_time_mask = torch.from_numpy(addr_split.masks.train_time.copy())
            data["address"].val_time_mask = torch.from_numpy(addr_split.masks.val_time.copy())
            data["address"].test_time_mask = torch.from_numpy(addr_split.masks.test_time.copy())

        for etype, rel in relations.items():
            if rel.num_edges > 0:
                ei = np.ascontiguousarray(np.stack([rel.src, rel.dst], axis=0), dtype=np.int64)
            else:
                ei = np.empty((2, 0), dtype=np.int64)
            data[etype].edge_index = torch.from_numpy(ei)
            if rel.time_step is not None:
                data[etype].time_step = torch.from_numpy(rel.time_step.astype(np.int64, copy=True))

    elif address_observation_mode == "address_time_nodes":
        addr_feat = np.array(
            atime_table.x if addr_x is None else addr_x,
            dtype=np.float32,
            copy=True,
            order="C",
        )
        if addr_feat.ndim != 2 or addr_feat.shape[0] != atime_table.num_observations:
            raise ValueError(
                f"addr_x shape {addr_feat.shape} does not match "
                f"{atime_table.num_observations} address-time observations."
            )

        data["address"].x = torch.from_numpy(addr_feat)
        data["address"].y = torch.from_numpy(atime_table.y.astype(np.int64, copy=True))
        data["address"].time_step = torch.from_numpy(
            atime_table.time_step.astype(np.int64, copy=True)
        )
        data["address"].persistent_address_idx = torch.from_numpy(
            atime_table.address_idx.astype(np.int64, copy=True)
        )
        data["address"].num_nodes = atime_table.num_observations

        if attach_masks and atime_table.num_observations > 0:
            obs_split = build_address_split(
                addr_table,
                atime_table,
                protocol="temporal_observation",
                train_end=train_end,
                val_end=val_end,
                test_end=test_end,
            )
            data["address"].train_mask = torch.from_numpy(obs_split.masks.train_labeled.copy())
            data["address"].val_mask = torch.from_numpy(obs_split.masks.val_labeled.copy())
            data["address"].test_mask = torch.from_numpy(obs_split.masks.test_labeled.copy())

        # Vectorized lookup from (address_idx, time_step) -> observation row index
        obs_keys = (atime_table.address_idx.astype(np.int64) << 16) | (
            atime_table.time_step.astype(np.int64) & 0xFFFF
        )
        obs_order = np.argsort(obs_keys, kind="mergesort")
        obs_sorted = obs_keys[obs_order]

        def _map_addr_time(addr_idx_arr: np.ndarray, ts_arr: np.ndarray) -> np.ndarray:
            if len(addr_idx_arr) == 0 or len(obs_sorted) == 0:
                return np.full(len(addr_idx_arr), -1, dtype=np.int64)
            q = (addr_idx_arr.astype(np.int64) << 16) | (ts_arr.astype(np.int64) & 0xFFFF)
            pos = np.searchsorted(obs_sorted, q)
            ok = pos < len(obs_sorted)
            safe = np.where(ok, pos, 0)
            found = ok & (obs_sorted[safe] == q)
            return np.where(found, obs_order[safe], -1).astype(np.int64)

        for etype, rel in relations.items():
            src_type, _, dst_type = etype
            if src_type == "transaction" and dst_type == "transaction":
                ei = (
                    np.ascontiguousarray(np.stack([rel.src, rel.dst], axis=0), dtype=np.int64)
                    if rel.num_edges > 0
                    else np.empty((2, 0), dtype=np.int64)
                )
                data[etype].edge_index = torch.from_numpy(ei)
                if rel.time_step is not None:
                    data[etype].time_step = torch.from_numpy(
                        rel.time_step.astype(np.int64, copy=True)
                    )
            elif src_type == "address" and dst_type == "transaction" and rel.time_step is not None:
                mapped_src = _map_addr_time(rel.src, rel.time_step)
                keep = mapped_src >= 0
                ei = np.ascontiguousarray(
                    np.stack([mapped_src[keep], rel.dst[keep].astype(np.int64)], axis=0),
                    dtype=np.int64,
                )
                data[etype].edge_index = torch.from_numpy(ei)
                data[etype].time_step = torch.from_numpy(
                    rel.time_step[keep].astype(np.int64, copy=True)
                )
            elif src_type == "transaction" and dst_type == "address" and rel.time_step is not None:
                mapped_dst = _map_addr_time(rel.dst, rel.time_step)
                keep = mapped_dst >= 0
                ei = np.ascontiguousarray(
                    np.stack([rel.src[keep].astype(np.int64), mapped_dst[keep]], axis=0),
                    dtype=np.int64,
                )
                data[etype].edge_index = torch.from_numpy(ei)
                data[etype].time_step = torch.from_numpy(
                    rel.time_step[keep].astype(np.int64, copy=True)
                )
            # Untimestamped addr->addr cannot be assigned unambiguously to address-time nodes
    else:
        raise ValueError(f"Unsupported address_observation_mode: {address_observation_mode!r}")

    data.validate(raise_on_error=True)
    return data


__all__ = [
    "AddressObservationMode",
    "build_hetero_graph",
    "build_homogeneous_tx_graph",
]
