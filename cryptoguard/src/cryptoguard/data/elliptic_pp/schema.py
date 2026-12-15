"""Canonical schema, constants, path resolution, and data containers for Elliptic++.

This module defines explicit node types, relation types, timestamp provenance
classifications, and typed in-memory tables for the official Elliptic++ release
(Elmougy & Liu, KDD 2023; https://github.com/git-disl/EllipticPlusPlus).

All released Elliptic++ numerical features belong to Track B (archival architecture
development) and must NOT be assumed temporally leakage-free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    MAX_TIME_STEP,
    MIN_TIME_STEP,
    UNKNOWN_LABEL,
)

DATASET_ID = "elliptic_pp"
OFFICIAL_REPO_URL = "https://github.com/git-disl/EllipticPlusPlus"
OFFICIAL_COMMIT_SHA = "08fe6aded83afb97bf5a79a71130f542ca783c2e"

# Canonical filenames in data/raw/elliptic_pp/
TX_FEATURES_FILE = "txs_features.csv"
TX_CLASSES_FILE = "txs_classes.csv"
TX_EDGELIST_FILE = "txs_edgelist.csv"
WALLETS_FEATURES_FILE = "wallets_features.csv"
WALLETS_CLASSES_FILE = "wallets_classes.csv"
WALLETS_COMBINED_FILE = "wallets_features_classes_combined.csv"
ADDR_TX_EDGELIST_FILE = "AddrTx_edgelist.csv"
TX_ADDR_EDGELIST_FILE = "TxAddr_edgelist.csv"
ADDR_ADDR_EDGELIST_FILE = "AddrAddr_edgelist.csv"

REQUIRED_TX_FILES: tuple[str, ...] = (
    TX_FEATURES_FILE,
    TX_CLASSES_FILE,
    TX_EDGELIST_FILE,
)
REQUIRED_ACTOR_EDGE_FILES: tuple[str, ...] = (
    ADDR_TX_EDGELIST_FILE,
    TX_ADDR_EDGELIST_FILE,
    ADDR_ADDR_EDGELIST_FILE,
)

# Canonical label mapping matching CryptoGuard Track A convention:
# raw "1" -> 1 (illicit), raw "2" -> 0 (licit), raw "3" / "unknown" -> -1 (unknown).
ELLIPTIC_PP_LABEL_MAPPING: dict[str, int] = {
    "1": ILLICIT_LABEL,
    "2": LICIT_LABEL,
    "3": UNKNOWN_LABEL,
    "unknown": UNKNOWN_LABEL,
}

# Node types and canonical directed relation types (src_type, relation, dst_type)
NodeType = Literal["transaction", "address"]
NODE_TYPES: tuple[NodeType, ...] = ("transaction", "address")

EdgeType = tuple[NodeType, str, NodeType]
REL_TX_SPENDS_TO_TX: EdgeType = ("transaction", "spends_to", "transaction")
REL_ADDR_INPUT_TO_TX: EdgeType = ("address", "input_to", "transaction")
REL_TX_OUTPUT_TO_ADDR: EdgeType = ("transaction", "output_to", "address")
# AddrAddr_edgelist.csv is an input/output co-occurrence projection with no txId,
# amount, outpoint, or timestamp; it must not be described as a direct payment edge.
REL_ADDR_INTERACTS_ADDR: EdgeType = ("address", "interacts_to", "address")

CANONICAL_EDGE_TYPES: tuple[EdgeType, ...] = (
    REL_TX_SPENDS_TO_TX,
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    REL_ADDR_INTERACTS_ADDR,
)

# Timestamp provenance classification (Section 10)
TimestampProvenance = Literal[
    "directly_observed",
    "derived_from_tx_time_step",
    "ambiguous",
    "unavailable",
]

TIMESTAMP_DIRECT: TimestampProvenance = "directly_observed"
TIMESTAMP_DERIVED_TX: TimestampProvenance = "derived_from_tx_time_step"
TIMESTAMP_AMBIGUOUS: TimestampProvenance = "ambiguous"
TIMESTAMP_UNAVAILABLE: TimestampProvenance = "unavailable"

# Default chronological split boundaries (steps 1..49)
DEFAULT_TRAIN_END = 29
DEFAULT_VAL_END = 34
DEFAULT_TEST_END = MAX_TIME_STEP


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve the configurable data root (explicit arg > env var > repo default)."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()

    env_dir = os.environ.get("CRYPTOGUARD_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    # Walk upward from package directory to locate cryptoguard/data (not src/cryptoguard/data)
    pkg_dir = Path(__file__).resolve()
    for parent in pkg_dir.parents:
        candidate = parent / "data"
        if candidate.is_dir() and not (candidate / "__init__.py").exists():
            return candidate
    return Path.cwd() / "data"


def resolve_elliptic_pp_dir(
    data_dir: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
) -> Path:
    """Resolve the raw Elliptic++ directory while keeping Track A paths untouched."""
    if data_dir is not None:
        return Path(data_dir).expanduser().resolve()
    return resolve_data_root(data_root) / "raw" / DATASET_ID


def resolve_processed_dir(
    dataset_id: str = DATASET_ID,
    *,
    data_root: str | Path | None = None,
) -> Path:
    """Resolve the processed cache directory for a given dataset identifier."""
    return resolve_data_root(data_root) / "processed" / dataset_id


@dataclass
class TransactionTable:
    """Validated transaction node table indexed deterministically 0..N_tx-1."""

    tx_ids: np.ndarray  # int64, shape (N_tx,), unique
    time_step: np.ndarray  # int16/int64, shape (N_tx,), values in [1, 49]
    y: np.ndarray  # int8/int64, shape (N_tx,), values in {-1, 0, 1}
    x: np.ndarray  # float32, shape (N_tx, D_tx)
    feature_names: tuple[str, ...]
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    infinite_value_counts: dict[str, int] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.tx_ids)

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])


@dataclass
class AddressTable:
    """Unique Bitcoin address entity table indexed deterministically 0..N_addr-1."""

    addresses: np.ndarray  # object/str array sorted lexicographically, shape (N_addr,)
    y: np.ndarray  # int8/int64, shape (N_addr,), values in {-1, 0, 1}
    first_seen_step: np.ndarray  # int16, shape (N_addr,), -1 if unobserved in wallets_features
    last_seen_step: np.ndarray  # int16, shape (N_addr,), -1 if unobserved in wallets_features
    observation_count: np.ndarray  # int32, shape (N_addr,)

    @property
    def num_nodes(self) -> int:
        return len(self.addresses)


@dataclass
class AddressTimeTable:
    """Address-time observation rows from wallets_features.csv (1 row per address-step)."""

    address_idx: np.ndarray  # int32, shape (N_obs,), indices into AddressTable
    time_step: np.ndarray  # int16, shape (N_obs,), values in [1, 49]
    y: np.ndarray  # int8, shape (N_obs,), inherited from wallets_classes / combined
    x: np.ndarray  # float32, shape (N_obs, D_addr)
    feature_names: tuple[str, ...]
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    infinite_value_counts: dict[str, int] = field(default_factory=dict)

    @property
    def num_observations(self) -> int:
        return len(self.address_idx)

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])


@dataclass
class RelationTable:
    """Directed sparse relation edge table with explicit temporal provenance."""

    edge_type: EdgeType
    src: np.ndarray  # int32, shape (E,), dense indices into source node table
    dst: np.ndarray  # int32, shape (E,), dense indices into destination node table
    time_step: np.ndarray | None  # int16, shape (E,) or None if unavailable
    timestamp_provenance: TimestampProvenance
    source_file: str
    dropped_missing_endpoints: int = 0
    duplicate_edge_count: int = 0
    self_loop_count: int = 0
    cross_timestep_count: int = 0
    semantics_note: str = ""

    @property
    def num_edges(self) -> int:
        return len(self.src)


@dataclass
class DatasetManifest:
    """Structured provenance and file integrity manifest for an Elliptic++ instance."""

    dataset_id: str
    source_url: str
    commit_sha: str
    data_dir: str
    files: dict[str, dict[str, Any]]
    summary_counts: dict[str, Any]
    usage_terms: str
    temporal_limitations: list[str]
    preprocessing_version: str = "4.1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_url": self.source_url,
            "commit_sha": self.commit_sha,
            "data_dir": self.data_dir,
            "preprocessing_version": self.preprocessing_version,
            "usage_terms": self.usage_terms,
            "temporal_limitations": self.temporal_limitations,
            "summary_counts": self.summary_counts,
            "files": self.files,
        }


__all__ = [
    "ADDR_ADDR_EDGELIST_FILE",
    "ADDR_TX_EDGELIST_FILE",
    "CANONICAL_EDGE_TYPES",
    "DATASET_ID",
    "DEFAULT_TEST_END",
    "DEFAULT_TRAIN_END",
    "DEFAULT_VAL_END",
    "ELLIPTIC_PP_LABEL_MAPPING",
    "ILLICIT_LABEL",
    "LICIT_LABEL",
    "MAX_TIME_STEP",
    "MIN_TIME_STEP",
    "NODE_TYPES",
    "OFFICIAL_COMMIT_SHA",
    "OFFICIAL_REPO_URL",
    "REL_ADDR_INPUT_TO_TX",
    "REL_ADDR_INTERACTS_ADDR",
    "REL_TX_OUTPUT_TO_ADDR",
    "REL_TX_SPENDS_TO_TX",
    "REQUIRED_ACTOR_EDGE_FILES",
    "REQUIRED_TX_FILES",
    "TIMESTAMP_AMBIGUOUS",
    "TIMESTAMP_DERIVED_TX",
    "TIMESTAMP_DIRECT",
    "TIMESTAMP_UNAVAILABLE",
    "TX_ADDR_EDGELIST_FILE",
    "TX_CLASSES_FILE",
    "TX_EDGELIST_FILE",
    "TX_FEATURES_FILE",
    "UNKNOWN_LABEL",
    "WALLETS_CLASSES_FILE",
    "WALLETS_COMBINED_FILE",
    "WALLETS_FEATURES_FILE",
    "AddressTable",
    "AddressTimeTable",
    "DatasetManifest",
    "EdgeType",
    "NodeType",
    "RelationTable",
    "TimestampProvenance",
    "TransactionTable",
    "resolve_data_root",
    "resolve_elliptic_pp_dir",
    "resolve_processed_dir",
]
