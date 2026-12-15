"""Temporal data model and cutoff-enforced graph views for Elliptic++.

Supports three graph access modes over discrete Elliptic++ time steps (1..49):
- Mode A (Snapshot): ``get_snapshot(time_step=t)``
- Mode B (Historical): ``get_historical_graph(cutoff=t)``
- Mode C (Temporal Sequence): ``get_temporal_sequence(start=1, end=29)``

Strict integrity rules:
- Edges with ``TIMESTAMP_UNAVAILABLE`` (such as projected ``AddrAddr_edgelist.csv``)
  are excluded by default from cutoff-restricted views and permitted ONLY when
  ``include_untimestamped_archival_edges=True`` is explicitly requested.
- Historical queries never expose future transaction nodes, future edges, future
  address observations, or global future node indices.
- Structural prefix invariance is explicitly distinguished from feature-level
  temporal validity (``features_temporally_certified=False`` for original released CSVs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from cryptoguard.data.elliptic_pp.schema import (
    MAX_TIME_STEP,
    MIN_TIME_STEP,
    TIMESTAMP_UNAVAILABLE,
    AddressTable,
    AddressTimeTable,
    EdgeType,
    RelationTable,
    TransactionTable,
)

TemporalAccessMode = Literal["snapshot", "historical", "archival_full"]


@dataclass
class TemporalIndex:
    """Discrete time-step index over transactions and address-time observations."""

    time_steps: tuple[int, ...]
    tx_counts_by_step: dict[int, int]
    addr_obs_counts_by_step: dict[int, int]
    unique_addr_counts_by_step: dict[int, int]

    @classmethod
    def build(
        cls,
        transactions: TransactionTable,
        address_time: AddressTimeTable,
    ) -> TemporalIndex:
        tx_steps = transactions.time_step
        obs_steps = address_time.time_step
        all_steps = sorted(set(np.unique(tx_steps).tolist()) | set(np.unique(obs_steps).tolist()))
        tx_counts: dict[int, int] = {}
        obs_counts: dict[int, int] = {}
        uniq_addr_counts: dict[int, int] = {}
        for t in all_steps:
            t_int = int(t)
            tx_counts[t_int] = int(np.sum(tx_steps == t_int))
            obs_mask = obs_steps == t_int
            obs_counts[t_int] = int(np.sum(obs_mask))
            if obs_counts[t_int] > 0:
                uniq_addr_counts[t_int] = len(np.unique(address_time.address_idx[obs_mask]))
            else:
                uniq_addr_counts[t_int] = 0
        return cls(
            time_steps=tuple(int(s) for s in all_steps),
            tx_counts_by_step=tx_counts,
            addr_obs_counts_by_step=obs_counts,
            unique_addr_counts_by_step=uniq_addr_counts,
        )


@dataclass
class TemporalGraphView:
    """Locally indexed, cutoff-consistent view of an Elliptic++ graph."""

    mode: TemporalAccessMode
    start_step: int
    end_step: int
    transactions: TransactionTable
    addresses: AddressTable
    address_time: AddressTimeTable
    relations: dict[EdgeType, RelationTable]
    orig_tx_indices: np.ndarray  # int32 indices into full TransactionTable
    orig_addr_indices: np.ndarray  # int32 indices into full AddressTable
    excluded_relations: dict[EdgeType, str] = field(default_factory=dict)
    features_temporally_certified: bool = False
    provenance_note: str = (
        "Structural cutoff enforced on nodes, observations, and timestamped edges. "
        "Original released numerical features remain uncertified for point-in-time "
        "causality (Track B archival benchmark)."
    )


def _remap_subset_indices(
    global_indices: np.ndarray,
    active_global: np.ndarray,
    total_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map global indices in ``global_indices`` to local [0..len(active_global)-1].

    Uses an O(total_size) int32 lookup table for vectorized remapping without leaking
    global future index positions.
    """
    lut = np.full(total_size, -1, dtype=np.int32)
    if len(active_global) > 0:
        lut[active_global] = np.arange(len(active_global), dtype=np.int32)
    mapped = lut[global_indices] if len(global_indices) > 0 else np.empty(0, dtype=np.int32)
    return mapped, mapped >= 0


def materialize_temporal_view(
    *,
    transactions: TransactionTable,
    addresses: AddressTable,
    address_time: AddressTimeTable,
    relations: dict[EdgeType, RelationTable],
    mode: TemporalAccessMode,
    start_step: int,
    end_step: int,
    include_untimestamped_archival_edges: bool = False,
) -> TemporalGraphView:
    """Materialize a locally re-indexed temporal view over ``[start_step, end_step]``.

    Guarantees:
    - No transaction with ``time_step < start_step`` or ``> end_step``.
    - No address observation with ``time_step < start_step`` or ``> end_step``.
    - Active addresses are strictly those observed in ``address_time`` within the window
      or referenced by permitted timestamped ``AddrTx`` / ``TxAddr`` edges within the window.
    - Relations with ``timestamp_provenance == TIMESTAMP_UNAVAILABLE`` are excluded unless
      ``include_untimestamped_archival_edges=True`` (explicit archival override).
    - Local node indices are assigned strictly from active nodes (deterministic order by
      original ID, independent of any future nodes beyond ``end_step``).
    """
    if not (MIN_TIME_STEP <= start_step <= end_step <= MAX_TIME_STEP):
        raise ValueError(
            f"Expected {MIN_TIME_STEP} <= start_step <= end_step <= {MAX_TIME_STEP}, "
            f"got [{start_step}, {end_step}]."
        )

    # 1. Select transactions inside [start_step, end_step]
    tx_mask = (transactions.time_step >= start_step) & (transactions.time_step <= end_step)
    active_tx_global = np.flatnonzero(tx_mask).astype(np.int32)
    tx_lut = np.full(transactions.num_nodes, -1, dtype=np.int32)
    tx_lut[active_tx_global] = np.arange(len(active_tx_global), dtype=np.int32)

    # 2. Select address-time observations inside [start_step, end_step]
    obs_mask = (address_time.time_step >= start_step) & (address_time.time_step <= end_step)
    active_obs_global = np.flatnonzero(obs_mask).astype(np.int32)
    obs_addr_global = address_time.address_idx[active_obs_global]

    # 3. Also gather addresses referenced by permitted timestamped relations in window
    addr_candidates = [obs_addr_global]
    for etype, rel in relations.items():
        if rel.timestamp_provenance == TIMESTAMP_UNAVAILABLE:
            continue
        if rel.time_step is None:
            continue
        src_type, _, dst_type = etype
        in_win = (rel.time_step >= start_step) & (rel.time_step <= end_step)
        if src_type == "transaction":
            in_win &= tx_lut[rel.src] >= 0
        if dst_type == "transaction":
            in_win &= tx_lut[rel.dst] >= 0
        if src_type == "address" and np.any(in_win):
            addr_candidates.append(rel.src[in_win])
        if dst_type == "address" and np.any(in_win):
            addr_candidates.append(rel.dst[in_win])

    if any(len(a) > 0 for a in addr_candidates):
        active_addr_global = np.unique(np.concatenate(addr_candidates)).astype(np.int32)
    else:
        active_addr_global = np.empty(0, dtype=np.int32)

    # 4. Build locally remapped TransactionTable
    sub_tx = TransactionTable(
        tx_ids=transactions.tx_ids[active_tx_global].copy(),
        time_step=transactions.time_step[active_tx_global].copy(),
        y=transactions.y[active_tx_global].copy(),
        x=transactions.x[active_tx_global].copy(),
        feature_names=transactions.feature_names,
    )

    # 5. Build locally remapped AddressTimeTable & AddressTable (strictly computed from window!)
    local_obs_addr_idx, _ = _remap_subset_indices(
        obs_addr_global, active_addr_global, addresses.num_nodes
    )
    sub_addr_time = AddressTimeTable(
        address_idx=local_obs_addr_idx,
        time_step=address_time.time_step[active_obs_global].copy(),
        y=address_time.y[active_obs_global].copy(),
        x=address_time.x[active_obs_global].copy(),
        feature_names=address_time.feature_names,
    )

    # Recompute first_seen_step, last_seen_step, and observation_count strictly within window
    # so historical views never leak future last_seen_step or future observation counts!
    n_active_addr = len(active_addr_global)
    win_first = np.full(n_active_addr, -1, dtype=np.int16)
    win_last = np.full(n_active_addr, -1, dtype=np.int16)
    win_cnt = np.zeros(n_active_addr, dtype=np.int32)
    if len(local_obs_addr_idx) > 0:
        np.add.at(win_cnt, local_obs_addr_idx, 1)
        win_first_init = np.full(n_active_addr, np.iinfo(np.int16).max, dtype=np.int16)
        np.minimum.at(win_first_init, local_obs_addr_idx, sub_addr_time.time_step)
        win_first = np.where(win_cnt > 0, win_first_init, -1).astype(np.int16)
        win_last_init = np.full(n_active_addr, -1, dtype=np.int16)
        np.maximum.at(win_last_init, local_obs_addr_idx, sub_addr_time.time_step)
        win_last = win_last_init

    sub_addresses = AddressTable(
        addresses=addresses.addresses[active_addr_global].copy(),
        y=addresses.y[active_addr_global].copy(),
        first_seen_step=win_first,
        last_seen_step=win_last,
        observation_count=win_cnt,
    )

    # 6. Filter and locally remap relations
    addr_lut = np.full(addresses.num_nodes, -1, dtype=np.int32)
    addr_lut[active_addr_global] = np.arange(n_active_addr, dtype=np.int32)

    sub_relations: dict[EdgeType, RelationTable] = {}
    excluded_relations: dict[EdgeType, str] = {}

    for etype, rel in relations.items():
        if (
            rel.timestamp_provenance == TIMESTAMP_UNAVAILABLE
            and not include_untimestamped_archival_edges
        ):
            excluded_relations[etype] = (
                f"Excluded from {mode} view [{start_step}, {end_step}]: "
                "relation has unavailable timestamps (TIMESTAMP_UNAVAILABLE). "
                "Pass include_untimestamped_archival_edges=True only for archival views."
            )
            continue

        src_type, _, dst_type = etype
        src_lut = tx_lut if src_type == "transaction" else addr_lut
        dst_lut = tx_lut if dst_type == "transaction" else addr_lut

        local_src = src_lut[rel.src] if rel.num_edges > 0 else np.empty(0, dtype=np.int32)
        local_dst = dst_lut[rel.dst] if rel.num_edges > 0 else np.empty(0, dtype=np.int32)
        keep = (local_src >= 0) & (local_dst >= 0)
        if rel.time_step is not None:
            keep &= (rel.time_step >= start_step) & (rel.time_step <= end_step)

        kept_src = local_src[keep].copy()
        kept_dst = local_dst[keep].copy()
        kept_ts = rel.time_step[keep].copy() if rel.time_step is not None else None

        sub_relations[etype] = RelationTable(
            edge_type=etype,
            src=kept_src,
            dst=kept_dst,
            time_step=kept_ts,
            timestamp_provenance=rel.timestamp_provenance,
            source_file=rel.source_file,
            semantics_note=rel.semantics_note,
        )

    return TemporalGraphView(
        mode=mode,
        start_step=start_step,
        end_step=end_step,
        transactions=sub_tx,
        addresses=sub_addresses,
        address_time=sub_addr_time,
        relations=sub_relations,
        orig_tx_indices=active_tx_global,
        orig_addr_indices=active_addr_global,
        excluded_relations=excluded_relations,
        features_temporally_certified=False,
    )


__all__ = [
    "TemporalAccessMode",
    "TemporalGraphView",
    "TemporalIndex",
    "materialize_temporal_view",
]
