"""Deterministic, vectorized ID indexing for Elliptic++ transactions and addresses.

Uses sorted NumPy arrays and ``np.searchsorted`` rather than multi-million-entry
Python dicts to keep memory low and mapping fast on 16 GiB laptops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TransactionIndexer:
    """Deterministic mapping between canonical int64 txIds and dense indices [0..N-1]."""

    tx_ids: np.ndarray  # int64, shape (N,), unique
    _sorted_ids: np.ndarray  # int64, sorted ascending
    _sorted_order: np.ndarray  # int32, original dense index for each sorted position

    @classmethod
    def from_tx_ids(cls, tx_ids: np.ndarray) -> TransactionIndexer:
        ids = np.asarray(tx_ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError(f"Expected 1D tx_ids array, got shape {ids.shape}.")
        order = np.argsort(ids, kind="mergesort")
        sorted_ids = ids[order]
        if len(sorted_ids) > 1 and np.any(sorted_ids[1:] == sorted_ids[:-1]):
            dup_mask = sorted_ids[1:] == sorted_ids[:-1]
            dups = np.unique(sorted_ids[1:][dup_mask])[:5].tolist()
            raise ValueError(f"Duplicate transaction IDs detected; examples: {dups}")
        return cls(
            tx_ids=ids.copy(),
            _sorted_ids=sorted_ids,
            _sorted_order=order.astype(np.int32, copy=False),
        )

    @property
    def num_transactions(self) -> int:
        return len(self.tx_ids)

    def map_ids(self, query_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map query int64 txIds to dense int32 indices.

        Returns ``(indices, found_mask)`` where missing entries have index ``-1``.
        """
        q = np.asarray(query_ids, dtype=np.int64)
        if len(q) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
        if len(self._sorted_ids) == 0:
            return np.full(len(q), -1, dtype=np.int32), np.zeros(len(q), dtype=bool)

        pos = np.searchsorted(self._sorted_ids, q)
        in_bounds = pos < len(self._sorted_ids)
        safe_pos = np.where(in_bounds, pos, 0)
        found = in_bounds & (self._sorted_ids[safe_pos] == q)
        indices = np.where(found, self._sorted_order[safe_pos], -1).astype(np.int32, copy=False)
        return indices, found


@dataclass(frozen=True)
class AddressIndexer:
    """Deterministic lexicographical mapping between Bitcoin address strings and int32 indices."""

    addresses: np.ndarray  # sorted unique address strings (dtype=object)

    @classmethod
    def from_addresses(cls, addresses: np.ndarray) -> AddressIndexer:
        arr = np.asarray(addresses, dtype=object)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D addresses array, got shape {arr.shape}.")
        if len(arr) == 0:
            return cls(addresses=np.empty(0, dtype=object))
        # Sort deterministically and verify uniqueness
        order = np.argsort(arr, kind="mergesort")
        sorted_addrs = arr[order]
        if len(sorted_addrs) > 1 and np.any(sorted_addrs[1:] == sorted_addrs[:-1]):
            dup_mask = sorted_addrs[1:] == sorted_addrs[:-1]
            dups = sorted_addrs[1:][dup_mask][:5].tolist()
            raise ValueError(f"Duplicate addresses detected; examples: {dups}")
        return cls(addresses=sorted_addrs.copy())

    @property
    def num_addresses(self) -> int:
        return len(self.addresses)

    def map_addresses(self, query_addresses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map query address strings to dense int32 indices via O(N) hash-table lookup.

        Returns ``(indices, found_mask)`` where missing entries have index ``-1``.
        """
        import pandas as pd

        q = np.asarray(query_addresses, dtype=object)
        if len(q) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
        if len(self.addresses) == 0:
            return np.full(len(q), -1, dtype=np.int32), np.zeros(len(q), dtype=bool)

        idx_obj = pd.Index(self.addresses)
        mapped = idx_obj.get_indexer(q)
        indices = mapped.astype(np.int32, copy=False)
        found = indices >= 0
        return indices, found


__all__ = ["AddressIndexer", "TransactionIndexer"]
