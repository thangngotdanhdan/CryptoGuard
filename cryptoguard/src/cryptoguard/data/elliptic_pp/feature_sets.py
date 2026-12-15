"""Canonical tabular feature-set definitions and selectors for Elliptic++ (Track B).

Separates:
- Transaction feature sets:
  * T1 (``tx_original_local_93``): 93 original features (compatible with frozen Track A).
  * T2 (``tx_original_full_165``): 165 original features (compatible with frozen Track A).
  * T3 (``tx_extended_dedup_181``): 182 released features minus exact duplicate ``out_BTC_total``.
  * T4 (``tx_provenance_restricted_18``): 18 independently recovered transaction-scoped
    columns (``Local_feature_1..21`` excluding unresolved ``3, 7, 15``); explicitly
    labeled provenance-restricted, NOT leakage-free (upstream whole-release z-scoring F3).
- Address feature sets:
  * A1 (``address_released_static_55``): 55 released static wallet features (1 row per
    unique address; whole-window retrospective aggregation, NOT point-in-time).
  * A2 (``address_historical_topology``): topology-derived features computed strictly from
    timestamped ``AddrTx`` / ``TxAddr`` edges at step-close cutoff (see ``historical_topology.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from cryptoguard.data.elliptic_pp.schema import AddressTable, AddressTimeTable, TransactionTable

TxFeatureSetName = Literal[
    "tx_original_local_93",
    "tx_original_full_165",
    "tx_extended_dedup_181",
    "tx_provenance_restricted_18",
]

AddressFeatureSetName = Literal[
    "address_released_static_55",
    "address_historical_topology",
]

# Exact duplicate pair verified in Milestone 4.1 / 4.2 preflight:
# total_BTC == out_BTC_total across all 203,769 rows (including identical 965 NaN rows).
REMOVED_DUPLICATE_TX_COLUMN = "out_BTC_total"
RETAINED_DUPLICATE_TX_COLUMN = "total_BTC"

# Unresolved original columns within Local_feature_1..21 (Milestone 3.9 Finding F6)
UNRESOLVED_LOCAL_TX_INDICES_1BASED: frozenset[int] = frozenset({3, 7, 15})


@dataclass(frozen=True)
class SelectedFeatureMatrix:
    """Selected numerical feature matrix paired with column provenance metadata."""

    feature_set_name: str
    task: Literal["transaction", "address"]
    x: np.ndarray  # float32, shape (N, D)
    feature_names: tuple[str, ...]
    excluded_columns: tuple[str, ...]
    provenance_status: str
    notes: str


def select_transaction_feature_set(
    tx_table: TransactionTable,
    feature_set: TxFeatureSetName,
) -> SelectedFeatureMatrix:
    """Select one of the canonical Milestone 4.2 transaction feature sets (T1..T4)."""
    all_names = list(tx_table.feature_names)
    if len(all_names) < 165 and feature_set in {
        "tx_original_local_93",
        "tx_original_full_165",
        "tx_extended_dedup_181",
    }:
        raise ValueError(
            f"TransactionTable has only {len(all_names)} features, insufficient for {feature_set!r}."
        )

    if feature_set == "tx_original_local_93":
        chosen_idx = list(range(93))
        status = "archival_known_leakage_F1_F3_reusable_track_a"
        notes = (
            "T1: Original 93 local numerical features (Local_feature_1..93). "
            "Includes fixed-block 575,059 address stats (22..93, F1) and upstream "
            "whole-release standardization (F3). Compatible with frozen Track A local_only."
        )
    elif feature_set == "tx_original_full_165":
        chosen_idx = list(range(165))
        status = "archival_known_leakage_F1_F2_F3_reusable_track_a"
        notes = (
            "T2: Original 165 numerical features (Local_feature_1..93 + Aggregate_feature_1..72). "
            "Includes F1, F2 (successor aggregates), and F3. Compatible with Track A "
            "local_plus_aggregated."
        )
    elif feature_set == "tx_extended_dedup_181":
        chosen_idx = [i for i, name in enumerate(all_names) if name != REMOVED_DUPLICATE_TX_COLUMN]
        status = "archival_known_leakage_F1_F2_F3_EPPL3_EPPL5"
        notes = (
            f"T3: All {len(chosen_idx)} deduplicated released Elliptic++ transaction features "
            f"(removed exact duplicate column {REMOVED_DUPLICATE_TX_COLUMN!r}, retaining "
            f"{RETAINED_DUPLICATE_TX_COLUMN!r}). Contains known/suspected temporal leakage "
            "(F1, F2, F3, out_txs_degree, and 965 NaNs across the 16 remaining extensions)."
        )
    elif feature_set == "tx_provenance_restricted_18":
        # Strictest provenance-restricted variant:
        # Select Local_feature_1..21 excluding unresolved indices {3, 7, 15}.
        # Supports both official "Local_feature_k" names and synthetic prefix fallback.
        named_matches = [
            i
            for i, name in enumerate(all_names)
            if name.startswith("Local_feature_")
            and name.removeprefix("Local_feature_").isdigit()
            and 1 <= int(name.removeprefix("Local_feature_")) <= 21
            and int(name.removeprefix("Local_feature_")) not in UNRESOLVED_LOCAL_TX_INDICES_1BASED
        ]
        if named_matches:
            chosen_idx = named_matches
        else:
            # Fallback for compact synthetic fixtures without full 182-col naming
            max_idx = min(21, len(all_names))
            chosen_idx = [
                i for i in range(max_idx) if (i + 1) not in UNRESOLVED_LOCAL_TX_INDICES_1BASED
            ]
        if not chosen_idx:
            raise ValueError("Provenance-restricted transaction feature set resolved to 0 columns.")
        status = "provenance_restricted_NOT_leakage_free_F3_F6"
        notes = (
            "T4 (Provenance-Restricted, NOT leakage-free): Excludes fixed-block 575,059 "
            "address stats (22..93, F1), all 1-hop predecessor/successor aggregates (94..165, F2), "
            "future-dependent out_txs_degree, duplicate out_BTC_total, 15 extended columns with "
            "unverified extraction clocks, and unresolved Local_feature_{3,7,15}. Retains the "
            "18 independently recovered transaction-scoped candidates; still subject to upstream "
            "whole-release z-scoring (F3) and uncertified external dictionary recovery (F6)."
        )
    else:
        raise ValueError(f"Unsupported transaction feature set: {feature_set!r}")

    chosen_set = set(chosen_idx)
    chosen_names = tuple(all_names[i] for i in chosen_idx)
    excluded_names = tuple(all_names[i] for i in range(len(all_names)) if i not in chosen_set)
    x_sel = np.array(tx_table.x[:, chosen_idx], dtype=np.float32, copy=True, order="C")

    return SelectedFeatureMatrix(
        feature_set_name=feature_set,
        task="transaction",
        x=x_sel,
        feature_names=chosen_names,
        excluded_columns=excluded_names,
        provenance_status=status,
        notes=notes,
    )


def extract_address_released_static_55(
    addresses: AddressTable,
    address_time: AddressTimeTable,
    *,
    verify_static_consistency: bool = True,
) -> SelectedFeatureMatrix:
    """Build Feature Set A1 (``address_released_static_55``): 1 row per unique address.

    Deduplicates ``wallets_features.csv`` to match ``AddressTable`` (unique addresses)
    so repeated rows are never weighted as independent samples. Optionally verifies that
    repeated occurrences of the same address carry identical feature vectors.
    """
    n_addr = addresses.num_nodes
    d_feat = address_time.num_features
    if n_addr == 0 or address_time.num_observations == 0:
        raise ValueError("Cannot extract address_released_static_55 from empty tables.")

    order = np.argsort(address_time.address_idx, kind="mergesort")
    s_idx = address_time.address_idx[order]
    s_x = address_time.x[order]

    if verify_static_consistency and len(s_idx) > 1:
        same_addr = s_idx[1:] == s_idx[:-1]
        if np.any(same_addr):
            xa = s_x[:-1][same_addr]
            xb = s_x[1:][same_addr]
            eq = (xa == xb) | (np.isnan(xa) & np.isnan(xb))
            if not bool(np.all(eq)):
                raise ValueError(
                    "Repeated rows for the same address contain differing feature vectors; "
                    "cannot collapse via static deduplication."
                )

    first_mask = np.ones(len(s_idx), dtype=bool)
    if len(s_idx) > 1:
        first_mask[1:] = s_idx[1:] != s_idx[:-1]
    first_addr_idx = s_idx[first_mask]
    first_x = s_x[first_mask]

    if len(first_addr_idx) != n_addr:
        missing_count = n_addr - len(first_addr_idx)
        raise ValueError(
            f"{missing_count} unique address(es) in AddressTable have no rows in AddressTimeTable."
        )

    out_x = np.empty((n_addr, d_feat), dtype=np.float32)
    out_x[first_addr_idx] = first_x

    return SelectedFeatureMatrix(
        feature_set_name="address_released_static_55",
        task="address",
        x=out_x,
        feature_names=address_time.feature_names,
        excluded_columns=(),
        provenance_status="archival_whole_window_static_NOT_point_in_time",
        notes=(
            "A1 (address_released_static_55): 55 released numerical wallet features "
            "deduplicated to exactly 1 row per unique address. Verified 0/55 features vary "
            "across repeated (address, Time step) rows; reflects whole-window retrospective "
            "aggregation rather than point-in-time address state."
        ),
    )


__all__ = [
    "REMOVED_DUPLICATE_TX_COLUMN",
    "RETAINED_DUPLICATE_TX_COLUMN",
    "UNRESOLVED_LOCAL_TX_INDICES_1BASED",
    "AddressFeatureSetName",
    "SelectedFeatureMatrix",
    "TxFeatureSetName",
    "extract_address_released_static_55",
    "select_transaction_feature_set",
]
