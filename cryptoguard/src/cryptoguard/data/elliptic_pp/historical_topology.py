"""Historical topology-derived address feature extractor for Elliptic++ (Feature Set A2).

Computes strictly cutoff-respecting numerical address features EXCLUSIVELY from:
- ``AddrTx_edgelist.csv`` (``address -> input_to -> transaction``)
- ``TxAddr_edgelist.csv`` (``transaction -> output_to -> address``)
- Verified discrete transaction time steps (``TIMESTAMP_DERIVED_TX``)

Strict prohibitions enforced:
- Never reads the 55 released static wallet features (``wallets_features.csv``).
- Never uses untimestamped ``AddrAddr_edgelist.csv`` relations (``TIMESTAMP_UNAVAILABLE``).
- Never uses interactions with ``edge_time_step > cutoff``.
- Never uses neighbour labels, whole-release statistics, or assumed intra-step ordering.

Prediction cutoff note:
For Milestone 4.2 Protocol A (``first_appearance_cohort``), features are materialized at
the close of each address's first observed time step (step-close classification, NOT
transaction-arrival classification). Strictly previous-step history features are honestly
empty/constant at first appearance and become active when evaluated at later cutoffs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    TIMESTAMP_DERIVED_TX,
    TIMESTAMP_DIRECT,
    TIMESTAMP_UNAVAILABLE,
    RelationTable,
)

HISTORICAL_TOPOLOGY_FEATURE_SPECS: tuple[tuple[str, str, str], ...] = (
    # (name, group, description)
    (
        "hist_tx_distinct_count",
        "historical_activity",
        "Distinct transactions involving the address at time_step <= cutoff.",
    ),
    (
        "hist_tx_as_input_count",
        "historical_activity",
        "Distinct transactions where address appears as input (AddrTx) at time_step <= cutoff.",
    ),
    (
        "hist_tx_as_output_count",
        "historical_activity",
        "Distinct transactions where address appears as output (TxAddr) at time_step <= cutoff.",
    ),
    (
        "hist_tx_both_roles_count",
        "historical_activity",
        "Distinct transactions where address appears as both input and output at time_step <= cutoff.",
    ),
    (
        "hist_active_steps_count",
        "historical_activity",
        "Distinct discrete time steps with >=1 observed incidence in [1, cutoff].",
    ),
    (
        "hist_prev_active_steps_count",
        "historical_activity",
        "Distinct discrete time steps with >=1 observed incidence strictly before cutoff (< cutoff).",
    ),
    (
        "hist_input_incidence_degree",
        "historical_graph_structure",
        "Cumulative AddrTx incidence edges for the address at time_step <= cutoff.",
    ),
    (
        "hist_output_incidence_degree",
        "historical_graph_structure",
        "Cumulative TxAddr incidence edges for the address at time_step <= cutoff.",
    ),
    (
        "hist_total_incidence_degree",
        "historical_graph_structure",
        "Total cumulative incidence edges (input + output) at time_step <= cutoff.",
    ),
    (
        "hist_repeated_interaction_count",
        "historical_graph_structure",
        "Excess incidence edges beyond distinct tx neighbours (total_incidence - tx_distinct).",
    ),
    (
        "hist_input_role_ratio",
        "historical_graph_structure",
        "Share of cumulative incidence edges in input role (0.0 when empty history).",
    ),
    (
        "hist_prev_input_incidence_count",
        "historical_graph_structure",
        "Cumulative AddrTx incidence edges strictly before cutoff (< cutoff).",
    ),
    (
        "hist_prev_output_incidence_count",
        "historical_graph_structure",
        "Cumulative TxAddr incidence edges strictly before cutoff (< cutoff).",
    ),
    (
        "hist_has_previous_history",
        "temporal_behaviour",
        "Indicator (1.0 if >=1 incidence at step < cutoff else 0.0); separates empty history.",
    ),
    (
        "hist_cutoff_step_span",
        "temporal_behaviour",
        "Discrete step span (cutoff - earliest_active_step_le_cutoff); 0.0 when empty or single step.",
    ),
    (
        "hist_steps_since_prev_active",
        "temporal_behaviour",
        "Discrete steps since most recent step < cutoff (-1.0 sentinel when no previous history).",
    ),
    (
        "hist_activity_freq_per_step",
        "temporal_behaviour",
        "Active steps divided by (hist_cutoff_step_span + 1.0) over observed discrete steps.",
    ),
    (
        "hist_recent_3step_interactions",
        "temporal_behaviour",
        "Total incidence edges in recent discrete window [max(1, cutoff - 2), cutoff].",
    ),
    (
        "hist_delta_interactions_vs_prev_active",
        "temporal_behaviour",
        "Change in incidence count: count(cutoff) - count(most_recent_prev_active_step); 0.0 if no prev.",
    ),
)

HISTORICAL_TOPOLOGY_FEATURE_NAMES: tuple[str, ...] = tuple(
    spec[0] for spec in HISTORICAL_TOPOLOGY_FEATURE_SPECS
)


@dataclass(frozen=True)
class HistoricalTopologyFeatures:
    """Extracted cutoff-consistent topology features for target (address, cutoff) pairs."""

    feature_set_name: str
    target_addr_indices: np.ndarray  # int32, shape (M,)
    target_cutoffs: np.ndarray  # int16, shape (M,)
    x: np.ndarray  # float32, shape (M, 19)
    feature_names: tuple[str, ...]
    cutoff_policy: str
    active_feature_names: tuple[str, ...]
    constant_feature_names: tuple[str, ...]
    empty_previous_history_count: int
    empty_total_history_count: int


def _validate_timestamped_incidence(
    rel: RelationTable, expected_type: tuple[str, str, str]
) -> None:
    if rel.edge_type != expected_type:
        raise ValueError(
            f"Expected relation {expected_type}, got {rel.edge_type}. "
            "Untimestamped or mismatched relations are forbidden."
        )
    if rel.timestamp_provenance == TIMESTAMP_UNAVAILABLE or rel.time_step is None:
        raise ValueError(
            f"Relation {rel.edge_type} lacks verified timestamps "
            f"(provenance={rel.timestamp_provenance!r}); cannot be used for historical topology."
        )
    if rel.timestamp_provenance not in {TIMESTAMP_DERIVED_TX, TIMESTAMP_DIRECT}:
        raise ValueError(
            f"Relation {rel.edge_type} has unverified timestamp provenance "
            f"{rel.timestamp_provenance!r}."
        )


def _count_unique_pairs_per_target(
    target_ids: np.ndarray,
    item_ids: np.ndarray,
    num_targets: int,
) -> np.ndarray:
    """Count distinct ``item_ids`` per ``target_ids`` via vectorized sorting (O(E log E))."""
    if len(target_ids) == 0 or num_targets == 0:
        return np.zeros(num_targets, dtype=np.int32)
    keys = (target_ids.astype(np.int64) << 32) | (item_ids.astype(np.int64) & 0xFFFFFFFF)
    keys_sorted = np.sort(keys)
    uniq_mask = np.ones(len(keys_sorted), dtype=bool)
    if len(keys_sorted) > 1:
        uniq_mask[1:] = keys_sorted[1:] != keys_sorted[:-1]
    uniq_targets = (keys_sorted[uniq_mask] >> 32).astype(np.int32)
    return np.bincount(uniq_targets, minlength=num_targets).astype(np.int32, copy=False)


def extract_historical_topology_features(
    *,
    addr_tx: RelationTable,
    tx_addr: RelationTable,
    num_addresses: int,
    target_addr_indices: np.ndarray,
    target_cutoffs: np.ndarray,
    cutoff_policy: str = "step_close_at_target_cutoff",
) -> HistoricalTopologyFeatures:
    """Compute strictly cutoff-consistent topology features for ``(address_idx, cutoff)`` targets.

    Works for both:
    - First-appearance address classification (one target per unique address with
      ``target_cutoffs = first_seen_step`` — fast O(E log E) fully vectorized).
    - Arbitrary future ``(address_idx, cutoff)`` observation queries (including repeated
      addresses queried at multiple cutoffs).
    """
    _validate_timestamped_incidence(addr_tx, REL_ADDR_INPUT_TO_TX)
    _validate_timestamped_incidence(tx_addr, REL_TX_OUTPUT_TO_ADDR)

    t_addr = np.asarray(target_addr_indices, dtype=np.int32)
    t_cut = np.asarray(target_cutoffs, dtype=np.int16)
    if t_addr.ndim != 1 or t_cut.ndim != 1 or len(t_addr) != len(t_cut):
        raise ValueError(
            "target_addr_indices and target_cutoffs must be 1D arrays of equal length."
        )
    n_targets = len(t_addr)
    n_feats = len(HISTORICAL_TOPOLOGY_FEATURE_NAMES)

    if n_targets == 0:
        return HistoricalTopologyFeatures(
            feature_set_name="address_historical_topology",
            target_addr_indices=t_addr.copy(),
            target_cutoffs=t_cut.copy(),
            x=np.empty((0, n_feats), dtype=np.float32),
            feature_names=HISTORICAL_TOPOLOGY_FEATURE_NAMES,
            cutoff_policy=cutoff_policy,
            active_feature_names=(),
            constant_feature_names=HISTORICAL_TOPOLOGY_FEATURE_NAMES,
            empty_previous_history_count=0,
            empty_total_history_count=0,
        )

    if np.any((t_addr < 0) | (t_addr >= num_addresses)):
        raise ValueError(f"target_addr_indices out of bounds [0, {num_addresses - 1}].")

    # Fast vectorized path when each target address appears at most once (includes Protocol A!)
    uniq_targets = len(np.unique(t_addr)) == n_targets

    if uniq_targets:
        # Map global address_idx -> target row index (-1 if not queried)
        addr_to_target = np.full(num_addresses, -1, dtype=np.int32)
        addr_to_target[t_addr] = np.arange(n_targets, dtype=np.int32)

        # Filter AddrTx edges strictly to target addresses AND edge_ts <= target_cutoff
        in_t = addr_to_target[addr_tx.src] if addr_tx.num_edges > 0 else np.empty(0, dtype=np.int32)
        in_ts_all = addr_tx.time_step
        assert in_ts_all is not None
        in_valid = in_t >= 0
        if np.any(in_valid):
            in_valid_idx = np.flatnonzero(in_valid)
            in_t_sub = in_t[in_valid_idx]
            in_ts_sub = in_ts_all[in_valid_idx]
            keep_in = in_ts_sub <= t_cut[in_t_sub]
            in_t_kept = in_t_sub[keep_in]
            in_tx_kept = addr_tx.dst[in_valid_idx[keep_in]]
            in_ts_kept = in_ts_sub[keep_in]
        else:
            in_t_kept = np.empty(0, dtype=np.int32)
            in_tx_kept = np.empty(0, dtype=np.int32)
            in_ts_kept = np.empty(0, dtype=np.int16)

        # Filter TxAddr edges strictly to target addresses AND edge_ts <= target_cutoff
        out_t = (
            addr_to_target[tx_addr.dst] if tx_addr.num_edges > 0 else np.empty(0, dtype=np.int32)
        )
        out_ts_all = tx_addr.time_step
        assert out_ts_all is not None
        out_valid = out_t >= 0
        if np.any(out_valid):
            out_valid_idx = np.flatnonzero(out_valid)
            out_t_sub = out_t[out_valid_idx]
            out_ts_sub = out_ts_all[out_valid_idx]
            keep_out = out_ts_sub <= t_cut[out_t_sub]
            out_t_kept = out_t_sub[keep_out]
            out_tx_kept = tx_addr.src[out_valid_idx[keep_out]]
            out_ts_kept = out_ts_sub[keep_out]
        else:
            out_t_kept = np.empty(0, dtype=np.int32)
            out_tx_kept = np.empty(0, dtype=np.int32)
            out_ts_kept = np.empty(0, dtype=np.int16)

        x = _compute_features_from_filtered_incidences(
            n_targets=n_targets,
            t_cut=t_cut,
            in_t=in_t_kept,
            in_tx=in_tx_kept,
            in_ts=in_ts_kept,
            out_t=out_t_kept,
            out_tx=out_tx_kept,
            out_ts=out_ts_kept,
        )
    else:
        # General path for repeated addresses queried at multiple cutoffs:
        # group targets by distinct cutoff value so each cutoff slice stays vectorized!
        x = np.zeros((n_targets, n_feats), dtype=np.float32)
        for cutoff_val in np.unique(t_cut):
            sub_rows = np.flatnonzero(t_cut == cutoff_val)
            sub_res = extract_historical_topology_features(
                addr_tx=addr_tx,
                tx_addr=tx_addr,
                num_addresses=num_addresses,
                target_addr_indices=t_addr[sub_rows],
                target_cutoffs=t_cut[sub_rows],
                cutoff_policy=cutoff_policy,
            )
            x[sub_rows] = sub_res.x

    # Audit effective dimensionality (non-constant vs constant columns)
    active_cols: list[str] = []
    const_cols: list[str] = []
    for j, name in enumerate(HISTORICAL_TOPOLOGY_FEATURE_NAMES):
        col = x[:, j]
        if float(np.min(col)) == float(np.max(col)):
            const_cols.append(name)
        else:
            active_cols.append(name)

    empty_prev = int(np.sum(x[:, 13] == 0.0))  # hist_has_previous_history == 0
    empty_total = int(np.sum(x[:, 8] == 0.0))  # hist_total_incidence_degree == 0

    return HistoricalTopologyFeatures(
        feature_set_name="address_historical_topology",
        target_addr_indices=t_addr.copy(),
        target_cutoffs=t_cut.copy(),
        x=x,
        feature_names=HISTORICAL_TOPOLOGY_FEATURE_NAMES,
        cutoff_policy=cutoff_policy,
        active_feature_names=tuple(active_cols),
        constant_feature_names=tuple(const_cols),
        empty_previous_history_count=empty_prev,
        empty_total_history_count=empty_total,
    )


def _compute_features_from_filtered_incidences(
    *,
    n_targets: int,
    t_cut: np.ndarray,
    in_t: np.ndarray,
    in_tx: np.ndarray,
    in_ts: np.ndarray,
    out_t: np.ndarray,
    out_tx: np.ndarray,
    out_ts: np.ndarray,
) -> np.ndarray:
    """Vectorized computation of all 19 historical topology features from <=cutoff edges."""
    all_t = np.concatenate([in_t, out_t])
    all_tx = np.concatenate([in_tx, out_tx])
    all_ts = np.concatenate([in_ts, out_ts])

    # 1. Historical activity
    tx_distinct = _count_unique_pairs_per_target(all_t, all_tx, n_targets)
    tx_as_input = _count_unique_pairs_per_target(in_t, in_tx, n_targets)
    tx_as_output = _count_unique_pairs_per_target(out_t, out_tx, n_targets)
    # Inclusion-exclusion: |A ∩ B| = |A| + |B| - |A ∪ B|
    tx_both_roles = (tx_as_input + tx_as_output - tx_distinct).astype(np.int32)

    active_steps = _count_unique_pairs_per_target(all_t, all_ts.astype(np.int32), n_targets)

    prev_all_mask = all_ts < t_cut[all_t] if len(all_t) > 0 else np.empty(0, dtype=bool)
    prev_t = all_t[prev_all_mask]
    prev_ts = all_ts[prev_all_mask]
    prev_active_steps = _count_unique_pairs_per_target(prev_t, prev_ts.astype(np.int32), n_targets)

    # 2. Historical graph structure
    in_deg = np.bincount(in_t, minlength=n_targets).astype(np.int32)
    out_deg = np.bincount(out_t, minlength=n_targets).astype(np.int32)
    tot_deg = (in_deg + out_deg).astype(np.int32)
    repeated_interactions = np.maximum(tot_deg - tx_distinct, 0).astype(np.int32)
    input_ratio = np.where(tot_deg > 0, in_deg / np.maximum(tot_deg, 1), 0.0).astype(np.float32)

    prev_in_mask = in_ts < t_cut[in_t] if len(in_t) > 0 else np.empty(0, dtype=bool)
    prev_out_mask = out_ts < t_cut[out_t] if len(out_t) > 0 else np.empty(0, dtype=bool)
    prev_in_deg = np.bincount(in_t[prev_in_mask], minlength=n_targets).astype(np.int32)
    prev_out_deg = np.bincount(out_t[prev_out_mask], minlength=n_targets).astype(np.int32)

    # 3. Temporal behaviour (strictly discrete time-step units)
    has_prev = (prev_active_steps > 0).astype(np.float32)

    earliest_step = np.full(n_targets, np.iinfo(np.int16).max, dtype=np.int16)
    if len(all_t) > 0:
        np.minimum.at(earliest_step, all_t, all_ts)
    step_span = np.where(tot_deg > 0, t_cut - earliest_step, 0).astype(np.float32)

    most_recent_prev = np.full(n_targets, -1, dtype=np.int16)
    if len(prev_t) > 0:
        np.maximum.at(most_recent_prev, prev_t, prev_ts)
    steps_since_prev = np.where(has_prev > 0, t_cut - most_recent_prev, -1).astype(np.float32)

    activity_freq = (active_steps.astype(np.float32) / (step_span + 1.0)).astype(np.float32)

    # Recent 3-step window [max(1, cutoff - 2), cutoff]
    if len(all_t) > 0:
        recent_mask = all_ts >= (t_cut[all_t] - 2)
        recent_3step = np.bincount(all_t[recent_mask], minlength=n_targets).astype(np.int32)
        at_cut_mask = all_ts == t_cut[all_t]
        at_cut_cnt = np.bincount(all_t[at_cut_mask], minlength=n_targets).astype(np.int32)
        at_prev_mask = prev_all_mask & (all_ts == most_recent_prev[all_t])
        at_prev_cnt = np.bincount(all_t[at_prev_mask], minlength=n_targets).astype(np.int32)
    else:
        recent_3step = np.zeros(n_targets, dtype=np.int32)
        at_cut_cnt = np.zeros(n_targets, dtype=np.int32)
        at_prev_cnt = np.zeros(n_targets, dtype=np.int32)

    delta_vs_prev = np.where(has_prev > 0, at_cut_cnt - at_prev_cnt, 0).astype(np.float32)

    x = np.column_stack(
        [
            tx_distinct.astype(np.float32),
            tx_as_input.astype(np.float32),
            tx_as_output.astype(np.float32),
            tx_both_roles.astype(np.float32),
            active_steps.astype(np.float32),
            prev_active_steps.astype(np.float32),
            in_deg.astype(np.float32),
            out_deg.astype(np.float32),
            tot_deg.astype(np.float32),
            repeated_interactions.astype(np.float32),
            input_ratio.astype(np.float32),
            prev_in_deg.astype(np.float32),
            prev_out_deg.astype(np.float32),
            has_prev.astype(np.float32),
            step_span.astype(np.float32),
            steps_since_prev.astype(np.float32),
            activity_freq.astype(np.float32),
            recent_3step.astype(np.float32),
            delta_vs_prev.astype(np.float32),
        ]
    ).astype(np.float32, copy=False)
    return np.ascontiguousarray(x, dtype=np.float32)


def extract_first_appearance_topology_features(
    dataset: object,
) -> HistoricalTopologyFeatures:
    """Materialize Feature Set A2 at the close of each address's first observed time step."""
    addresses = dataset.addresses  # type: ignore[attr-defined]
    relations = dataset.relations  # type: ignore[attr-defined]
    if REL_ADDR_INPUT_TO_TX not in relations or REL_TX_OUTPUT_TO_ADDR not in relations:
        raise ValueError(
            "Dataset must include both AddrTx (input_to) and TxAddr (output_to) relations."
        )
    return extract_historical_topology_features(
        addr_tx=relations[REL_ADDR_INPUT_TO_TX],
        tx_addr=relations[REL_TX_OUTPUT_TO_ADDR],
        num_addresses=addresses.num_nodes,
        target_addr_indices=np.arange(addresses.num_nodes, dtype=np.int32),
        target_cutoffs=addresses.first_seen_step,
        cutoff_policy="first_appearance_step_close",
    )


__all__ = [
    "HISTORICAL_TOPOLOGY_FEATURE_NAMES",
    "HISTORICAL_TOPOLOGY_FEATURE_SPECS",
    "HistoricalTopologyFeatures",
    "extract_first_appearance_topology_features",
    "extract_historical_topology_features",
]
