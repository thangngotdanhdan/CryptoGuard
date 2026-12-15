"""Memory-efficient, schema-validated loader and temporal dataset API for Elliptic++.

Reuses CryptoGuard's strict int64 transaction validation while adding vectorized
address/relation loading, temporal access modes (snapshot, historical, sequence),
and optional verified Parquet caching without requiring heavy extra dependencies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from cryptoguard.data.elliptic_pp.graph_builder import (
    AddressObservationMode,
    build_hetero_graph,
    build_homogeneous_tx_graph,
)
from cryptoguard.data.elliptic_pp.indexing import AddressIndexer, TransactionIndexer
from cryptoguard.data.elliptic_pp.schema import (
    ADDR_ADDR_EDGELIST_FILE,
    ADDR_TX_EDGELIST_FILE,
    DATASET_ID,
    OFFICIAL_COMMIT_SHA,
    OFFICIAL_REPO_URL,
    REL_ADDR_INPUT_TO_TX,
    REL_ADDR_INTERACTS_ADDR,
    REL_TX_OUTPUT_TO_ADDR,
    REL_TX_SPENDS_TO_TX,
    TIMESTAMP_DERIVED_TX,
    TIMESTAMP_UNAVAILABLE,
    TX_ADDR_EDGELIST_FILE,
    TX_CLASSES_FILE,
    TX_EDGELIST_FILE,
    TX_FEATURES_FILE,
    UNKNOWN_LABEL,
    WALLETS_CLASSES_FILE,
    WALLETS_COMBINED_FILE,
    WALLETS_FEATURES_FILE,
    AddressTable,
    AddressTimeTable,
    DatasetManifest,
    EdgeType,
    RelationTable,
    TransactionTable,
    resolve_elliptic_pp_dir,
)
from cryptoguard.data.elliptic_pp.splits import AddressSplitProtocol
from cryptoguard.data.elliptic_pp.temporal import (
    TemporalGraphView,
    TemporalIndex,
    materialize_temporal_view,
)
from cryptoguard.data.elliptic_pp.validation import (
    count_duplicate_directed_edges,
    inspect_feature_matrix_health,
    parse_elliptic_pp_labels,
    require_columns,
    require_file_exists,
    validate_elliptic_pp_time_steps,
    validate_elliptic_pp_tx_ids,
    validate_nonempty_addresses,
)

if TYPE_CHECKING:
    from torch_geometric.data import Data, HeteroData


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class EllipticPlusPlusDataset:
    """In-memory temporal-ready container for the Elliptic++ heterogeneous graph."""

    transactions: TransactionTable
    addresses: AddressTable
    address_time: AddressTimeTable
    relations: dict[EdgeType, RelationTable]
    tx_indexer: TransactionIndexer
    addr_indexer: AddressIndexer
    temporal_index: TemporalIndex
    data_dir: Path
    source_files: dict[str, Path] = field(default_factory=dict)

    def get_snapshot(
        self,
        *,
        time_step: int,
        include_untimestamped_archival_edges: bool = False,
    ) -> TemporalGraphView:
        """Mode A: return nodes and timestamped relations observable at ``time_step``."""
        return materialize_temporal_view(
            transactions=self.transactions,
            addresses=self.addresses,
            address_time=self.address_time,
            relations=self.relations,
            mode="snapshot",
            start_step=time_step,
            end_step=time_step,
            include_untimestamped_archival_edges=include_untimestamped_archival_edges,
        )

    def get_historical_graph(
        self,
        *,
        cutoff: int,
        include_untimestamped_archival_edges: bool = False,
    ) -> TemporalGraphView:
        """Mode B: return cumulative released graph observable up to ``cutoff`` (1..cutoff)."""
        return materialize_temporal_view(
            transactions=self.transactions,
            addresses=self.addresses,
            address_time=self.address_time,
            relations=self.relations,
            mode="historical",
            start_step=1,
            end_step=cutoff,
            include_untimestamped_archival_edges=include_untimestamped_archival_edges,
        )

    def get_temporal_sequence(
        self,
        *,
        start: int = 1,
        end: int = 29,
        include_untimestamped_archival_edges: bool = False,
    ) -> list[TemporalGraphView]:
        """Mode C: return ordered sequence of per-step snapshot views over ``[start, end]``."""
        if start > end:
            raise ValueError(f"Expected start <= end, got start={start}, end={end}.")
        return [
            self.get_snapshot(
                time_step=t,
                include_untimestamped_archival_edges=include_untimestamped_archival_edges,
            )
            for t in range(start, end + 1)
        ]

    def to_pyg_homogeneous(
        self,
        *,
        tx_x: np.ndarray | None = None,
        attach_masks: bool = True,
        train_end: int = 29,
        val_end: int = 34,
        test_end: int = 49,
    ) -> Data:
        """Build a homogeneous PyG ``Data`` graph over transactions and ``spends_to`` edges."""
        return build_homogeneous_tx_graph(
            self,
            tx_x=tx_x,
            attach_masks=attach_masks,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )

    def to_pyg_hetero(
        self,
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
        """Build a heterogeneous PyG ``HeteroData`` graph over transactions and addresses."""
        return build_hetero_graph(
            self,
            tx_x=tx_x,
            addr_x=addr_x,
            address_observation_mode=address_observation_mode,
            address_split_protocol=address_split_protocol,
            attach_masks=attach_masks,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )

    def build_manifest(self, *, compute_hashes: bool = True) -> DatasetManifest:
        """Generate a structured DatasetManifest for this loaded Elliptic++ release."""
        file_meta: dict[str, dict[str, Any]] = {}
        for key, path in sorted(self.source_files.items()):
            entry: dict[str, Any] = {
                "filename": path.name,
                "size_bytes": path.stat().st_size if path.exists() else None,
            }
            if compute_hashes and path.exists():
                entry["sha256"] = _sha256_file(path)
            file_meta[key] = entry

        rel_counts = {
            f"{et[0]}__{et[1]}__{et[2]}": {
                "num_edges": r.num_edges,
                "timestamp_provenance": r.timestamp_provenance,
                "duplicate_edge_count": r.duplicate_edge_count,
                "self_loop_count": r.self_loop_count,
                "cross_timestep_count": r.cross_timestep_count,
                "dropped_missing_endpoints": r.dropped_missing_endpoints,
            }
            for et, r in self.relations.items()
        }

        summary = {
            "num_transactions": self.transactions.num_nodes,
            "num_tx_features": self.transactions.num_features,
            "num_unique_addresses": self.addresses.num_nodes,
            "num_address_time_observations": self.address_time.num_observations,
            "num_address_features": self.address_time.num_features,
            "num_time_steps": len(self.temporal_index.time_steps),
            "relations": rel_counts,
        }

        return DatasetManifest(
            dataset_id=DATASET_ID,
            source_url=OFFICIAL_REPO_URL,
            commit_sha=OFFICIAL_COMMIT_SHA,
            data_dir=str(self.data_dir),
            files=file_meta,
            summary_counts=summary,
            usage_terms=(
                "Official KDD '23 public academic release by Elmougy & Liu (Georgia Tech). "
                "No formal GitHub LICENSE file verified; citation requested; local "
                "noncommercial academic research use only; raw files and labels are "
                "strictly gitignored and never redistributed."
            ),
            temporal_limitations=[
                (
                    "Released transaction features include fixed-block (575,059) address "
                    "statistics (Local_feature_22..93), successor aggregates "
                    "(Aggregate_feature_37..72), whole-release standardization, and unverified "
                    "extraction clocks on the 17 additional transaction columns (Track B "
                    "archival scope, not leakage-free)."
                ),
                (
                    "Released 55 wallet/address features reflect whole-window or unverified "
                    "retrospective aggregation and are NOT certified point-in-time."
                ),
                (
                    "AddrAddr_edgelist.csv provides projected input/output co-occurrence edges "
                    "without txId, amount, outpoint, or timestamp (TIMESTAMP_UNAVAILABLE)."
                ),
                (
                    "Discrete time steps (1..49) are spaced ~2 weeks apart with <3-hour sampled "
                    "windows; no verified intra-step chronological ordering is provided."
                ),
            ],
        )


class EllipticPlusPlusLoader:
    """Configurable, memory-conscious loader for the official Elliptic++ CSV release."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        data_root: str | Path | None = None,
    ) -> None:
        self.data_dir = resolve_elliptic_pp_dir(data_dir, data_root=data_root)

    def _resolve_file(self, filename: str, *, subdir_hint: str | None = None) -> Path:
        direct = self.data_dir / filename
        if direct.exists():
            return direct
        if subdir_hint is not None:
            nested = self.data_dir / subdir_hint / filename
            if nested.exists():
                return nested
        return direct

    def load_transactions(
        self,
        *,
        feature_columns: list[str] | None = None,
    ) -> tuple[TransactionTable, TransactionIndexer, dict[str, Path]]:
        """Load and validate ``txs_features.csv`` and ``txs_classes.csv``."""
        feat_path = require_file_exists(
            self._resolve_file(TX_FEATURES_FILE, subdir_hint="Transactions Dataset"),
            description="transaction features CSV",
        )
        cls_path = require_file_exists(
            self._resolve_file(TX_CLASSES_FILE, subdir_hint="Transactions Dataset"),
            description="transaction classes CSV",
        )

        # Read header first to validate schema and build compact dtype map
        header_cols = pd.read_csv(feat_path, nrows=0).columns.tolist()
        require_columns(header_cols, ["txId", "Time step"], source_name=feat_path.name)
        all_feat_cols = [c for c in header_cols if c not in ("txId", "Time step")]
        if feature_columns is not None:
            missing = [c for c in feature_columns if c not in all_feat_cols]
            if missing:
                raise ValueError(f"Requested unknown transaction feature column(s): {missing}")
            selected_cols = list(feature_columns)
        else:
            selected_cols = all_feat_cols

        usecols = ["txId", "Time step", *selected_cols]
        dtype_map: dict[str, Any] = {"txId": str, "Time step": str}
        for col in selected_cols:
            dtype_map[col] = np.float32

        feat_df = pd.read_csv(feat_path, usecols=usecols, dtype=dtype_map)
        cls_df = pd.read_csv(cls_path, dtype=str)
        require_columns(cls_df.columns.tolist(), ["txId", "class"], source_name=cls_path.name)

        feat_tx_ids = validate_elliptic_pp_tx_ids(feat_df["txId"], source_name="txs_features.txId")
        cls_tx_ids = validate_elliptic_pp_tx_ids(cls_df["txId"], source_name="txs_classes.txId")
        time_step = validate_elliptic_pp_time_steps(
            feat_df["Time step"].to_numpy(), source_name="txs_features.Time step"
        )
        cls_labels = parse_elliptic_pp_labels(
            cls_df["class"].to_numpy(), source_name="txs_classes.class"
        )

        tx_indexer = TransactionIndexer.from_tx_ids(feat_tx_ids)
        cls_indexer = TransactionIndexer.from_tx_ids(cls_tx_ids)

        if tx_indexer.num_transactions != cls_indexer.num_transactions:
            raise ValueError(
                f"Transaction count mismatch: txs_features has {tx_indexer.num_transactions}, "
                f"txs_classes has {cls_indexer.num_transactions}."
            )

        # Align classes to feature row order via vectorized searchsorted
        mapped_cls_idx, found = cls_indexer.map_ids(feat_tx_ids)
        if not np.all(found):
            missing_ids = feat_tx_ids[~found][:5].tolist()
            raise ValueError(
                f"txs_classes is missing {int(np.sum(~found))} txId(s) present in txs_features; "
                f"examples: {missing_ids}."
            )
        y = cls_labels[mapped_cls_idx].copy()

        x = feat_df[selected_cols].to_numpy(dtype=np.float32, copy=True)
        nan_counts, inf_counts, _ = inspect_feature_matrix_health(x, selected_cols)

        table = TransactionTable(
            tx_ids=feat_tx_ids.copy(),
            time_step=time_step.copy(),
            y=y,
            x=x,
            feature_names=tuple(selected_cols),
            missing_value_counts=nan_counts,
            infinite_value_counts=inf_counts,
        )
        return table, tx_indexer, {"tx_features": feat_path, "tx_classes": cls_path}

    def load_addresses(
        self,
        *,
        feature_columns: list[str] | None = None,
    ) -> tuple[AddressTable, AddressTimeTable, AddressIndexer, dict[str, Path]]:
        """Load unique addresses and address-time observations.

        Prefers ``wallets_features.csv`` + ``wallets_classes.csv`` when present, and
        falls back cleanly to ``wallets_features_classes_combined.csv`` if only the
        combined file exists.
        """
        wfeat_path = self._resolve_file(WALLETS_FEATURES_FILE, subdir_hint="Actors Dataset")
        wcls_path = self._resolve_file(WALLETS_CLASSES_FILE, subdir_hint="Actors Dataset")
        wcomb_path = self._resolve_file(WALLETS_COMBINED_FILE, subdir_hint="Actors Dataset")

        sources: dict[str, Path] = {}
        use_separate = wfeat_path.exists() and wcls_path.exists()
        if not use_separate and not wcomb_path.exists():
            raise FileNotFoundError(
                f"Missing required wallet CSVs in {self.data_dir}: expected either "
                f"({WALLETS_FEATURES_FILE}, {WALLETS_CLASSES_FILE}) or {WALLETS_COMBINED_FILE}."
            )

        feat_src = wfeat_path if use_separate else wcomb_path
        require_file_exists(feat_src, description="wallet features CSV")
        header_cols = pd.read_csv(feat_src, nrows=0).columns.tolist()
        req_cols = ["address", "Time step"] if use_separate else ["address", "Time step", "class"]
        require_columns(header_cols, req_cols, source_name=feat_src.name)

        non_feat = {"address", "Time step", "class"}
        all_feat_cols = [c for c in header_cols if c not in non_feat]
        if feature_columns is not None:
            missing = [c for c in feature_columns if c not in all_feat_cols]
            if missing:
                raise ValueError(f"Requested unknown address feature column(s): {missing}")
            selected_cols = list(feature_columns)
        else:
            selected_cols = all_feat_cols

        usecols = (
            ["address", "Time step", *selected_cols]
            if use_separate
            else ["address", "Time step", "class", *selected_cols]
        )
        dtype_map: dict[str, Any] = {"address": str, "Time step": str}
        if not use_separate:
            dtype_map["class"] = str
        for col in selected_cols:
            dtype_map[col] = np.float32

        wfeat_df = pd.read_csv(feat_src, usecols=usecols, dtype=dtype_map)
        obs_addresses = validate_nonempty_addresses(
            wfeat_df["address"].to_numpy(), source_name=f"{feat_src.name}.address"
        )
        obs_steps = validate_elliptic_pp_time_steps(
            wfeat_df["Time step"].to_numpy(), source_name=f"{feat_src.name}.Time step"
        )

        if use_separate:
            require_file_exists(wcls_path, description="wallet classes CSV")
            wcls_df = pd.read_csv(wcls_path, dtype=str)
            require_columns(
                wcls_df.columns.tolist(), ["address", "class"], source_name=wcls_path.name
            )
            cls_addrs = validate_nonempty_addresses(
                wcls_df["address"].to_numpy(), source_name=f"{wcls_path.name}.address"
            )
            cls_labels = parse_elliptic_pp_labels(
                wcls_df["class"].to_numpy(), source_name=f"{wcls_path.name}.class"
            )
            # Build unique deterministic AddressIndexer from union of classes + observations
            cls_indexer = AddressIndexer.from_addresses(cls_addrs)
            # Re-align cls_labels to sorted cls_indexer.addresses
            cls_order = np.argsort(cls_addrs, kind="mergesort")
            cls_labels_sorted = cls_labels[cls_order]

            obs_in_cls, found_in_cls = cls_indexer.map_addresses(obs_addresses)
            if np.all(found_in_cls):
                addr_indexer = cls_indexer
                unique_y = cls_labels_sorted.copy()
                obs_addr_idx = obs_in_cls
            else:
                all_unique = np.unique(np.concatenate([cls_indexer.addresses, obs_addresses]))
                addr_indexer = AddressIndexer.from_addresses(all_unique)
                unique_y = np.full(addr_indexer.num_addresses, UNKNOWN_LABEL, dtype=np.int8)
                mapped_cls, _ = addr_indexer.map_addresses(cls_indexer.addresses)
                unique_y[mapped_cls] = cls_labels_sorted
                obs_addr_idx, _ = addr_indexer.map_addresses(obs_addresses)
            obs_y = unique_y[obs_addr_idx].copy()
            sources["wallets_features"] = wfeat_path
            sources["wallets_classes"] = wcls_path
        else:
            obs_y = parse_elliptic_pp_labels(
                wfeat_df["class"].to_numpy(), source_name=f"{wcomb_path.name}.class"
            )
            all_unique = np.unique(obs_addresses)
            addr_indexer = AddressIndexer.from_addresses(all_unique)
            obs_addr_idx, _ = addr_indexer.map_addresses(obs_addresses)
            unique_y = np.full(addr_indexer.num_addresses, UNKNOWN_LABEL, dtype=np.int8)
            # Verify label consistency across repeated address observations
            order = np.argsort(obs_addr_idx, kind="mergesort")
            s_idx = obs_addr_idx[order]
            s_y = obs_y[order]
            if len(s_idx) > 1:
                same_addr = s_idx[1:] == s_idx[:-1]
                diff_lbl = s_y[1:] != s_y[:-1]
                if np.any(same_addr & diff_lbl):
                    raise ValueError(
                        "Conflicting class labels detected across repeated rows for the same address."
                    )
            unique_y[s_idx] = s_y
            sources["wallets_combined"] = wcomb_path

        # Compute first_seen_step, last_seen_step, observation_count vectorized
        n_addr = addr_indexer.num_addresses
        obs_cnt = np.zeros(n_addr, dtype=np.int32)
        first_seen = np.full(n_addr, np.iinfo(np.int16).max, dtype=np.int16)
        last_seen = np.full(n_addr, -1, dtype=np.int16)
        if len(obs_addr_idx) > 0:
            np.add.at(obs_cnt, obs_addr_idx, 1)
            np.minimum.at(first_seen, obs_addr_idx, obs_steps)
            np.maximum.at(last_seen, obs_addr_idx, obs_steps)
        first_seen = np.where(obs_cnt > 0, first_seen, -1).astype(np.int16)

        x_obs = wfeat_df[selected_cols].to_numpy(dtype=np.float32, copy=True)
        nan_counts, inf_counts, _ = inspect_feature_matrix_health(x_obs, selected_cols)

        addr_table = AddressTable(
            addresses=addr_indexer.addresses.copy(),
            y=unique_y,
            first_seen_step=first_seen,
            last_seen_step=last_seen,
            observation_count=obs_cnt,
        )
        atime_table = AddressTimeTable(
            address_idx=obs_addr_idx,
            time_step=obs_steps,
            y=obs_y,
            x=x_obs,
            feature_names=tuple(selected_cols),
            missing_value_counts=nan_counts,
            infinite_value_counts=inf_counts,
        )
        return addr_table, atime_table, addr_indexer, sources

    def _load_tx_tx_relation(
        self,
        tx_table: TransactionTable,
        tx_indexer: TransactionIndexer,
        *,
        strict_endpoints: bool,
    ) -> tuple[RelationTable, Path]:
        path = require_file_exists(
            self._resolve_file(TX_EDGELIST_FILE, subdir_hint="Transactions Dataset"),
            description="tx-tx edgelist CSV",
        )
        df = pd.read_csv(path, dtype=str)
        require_columns(df.columns.tolist(), ["txId1", "txId2"], source_name=path.name)
        src_ids = validate_elliptic_pp_tx_ids(df["txId1"], source_name="txs_edgelist.txId1")
        dst_ids = validate_elliptic_pp_tx_ids(df["txId2"], source_name="txs_edgelist.txId2")
        src_idx, found_s = tx_indexer.map_ids(src_ids)
        dst_idx, found_d = tx_indexer.map_ids(dst_ids)
        valid = found_s & found_d
        dropped = int(np.sum(~valid))
        if dropped > 0 and strict_endpoints:
            raise ValueError(f"{path.name} contains {dropped} edge(s) with unknown txId endpoints.")

        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]
        src_ts = tx_table.time_step[src_idx]
        dst_ts = tx_table.time_step[dst_idx]
        cross = int(np.sum(src_ts != dst_ts))
        # Edge time step is derived from destination (spending) transaction time step
        edge_ts = dst_ts.copy()
        self_loops = int(np.sum(src_idx == dst_idx))
        dups = count_duplicate_directed_edges(src_idx, dst_idx)

        rel = RelationTable(
            edge_type=REL_TX_SPENDS_TO_TX,
            src=src_idx,
            dst=dst_idx,
            time_step=edge_ts,
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file=path.name,
            dropped_missing_endpoints=dropped,
            duplicate_edge_count=dups,
            self_loop_count=self_loops,
            cross_timestep_count=cross,
            semantics_note="Directed UTXO spend flow txId1 -> txId2 (funding to spending transaction).",
        )
        return rel, path

    def _load_addr_tx_relation(
        self,
        tx_table: TransactionTable,
        tx_indexer: TransactionIndexer,
        addr_indexer: AddressIndexer,
        *,
        strict_endpoints: bool,
    ) -> tuple[RelationTable, Path]:
        path = require_file_exists(
            self._resolve_file(ADDR_TX_EDGELIST_FILE, subdir_hint="Actors Dataset"),
            description="AddrTx edgelist CSV",
        )
        df = pd.read_csv(path, dtype=str)
        require_columns(df.columns.tolist(), ["input_address", "txId"], source_name=path.name)
        src_addrs = validate_nonempty_addresses(
            df["input_address"].to_numpy(), source_name=f"{path.name}.input_address"
        )
        dst_ids = validate_elliptic_pp_tx_ids(df["txId"], source_name=f"{path.name}.txId")
        src_idx, found_s = addr_indexer.map_addresses(src_addrs)
        dst_idx, found_d = tx_indexer.map_ids(dst_ids)
        valid = found_s & found_d
        dropped = int(np.sum(~valid))
        if dropped > 0 and strict_endpoints:
            raise ValueError(f"{path.name} contains {dropped} edge(s) with missing endpoints.")

        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]
        edge_ts = tx_table.time_step[dst_idx].copy()
        dups = count_duplicate_directed_edges(src_idx, dst_idx)

        rel = RelationTable(
            edge_type=REL_ADDR_INPUT_TO_TX,
            src=src_idx,
            dst=dst_idx,
            time_step=edge_ts,
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file=path.name,
            dropped_missing_endpoints=dropped,
            duplicate_edge_count=dups,
            self_loop_count=0,
            cross_timestep_count=0,
            semantics_note="Directed incidence input_address -> txId; timestamp derived from txId.",
        )
        return rel, path

    def _load_tx_addr_relation(
        self,
        tx_table: TransactionTable,
        tx_indexer: TransactionIndexer,
        addr_indexer: AddressIndexer,
        *,
        strict_endpoints: bool,
    ) -> tuple[RelationTable, Path]:
        path = require_file_exists(
            self._resolve_file(TX_ADDR_EDGELIST_FILE, subdir_hint="Actors Dataset"),
            description="TxAddr edgelist CSV",
        )
        df = pd.read_csv(path, dtype=str)
        require_columns(df.columns.tolist(), ["txId", "output_address"], source_name=path.name)
        src_ids = validate_elliptic_pp_tx_ids(df["txId"], source_name=f"{path.name}.txId")
        dst_addrs = validate_nonempty_addresses(
            df["output_address"].to_numpy(), source_name=f"{path.name}.output_address"
        )
        src_idx, found_s = tx_indexer.map_ids(src_ids)
        dst_idx, found_d = addr_indexer.map_addresses(dst_addrs)
        valid = found_s & found_d
        dropped = int(np.sum(~valid))
        if dropped > 0 and strict_endpoints:
            raise ValueError(f"{path.name} contains {dropped} edge(s) with missing endpoints.")

        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]
        edge_ts = tx_table.time_step[src_idx].copy()
        dups = count_duplicate_directed_edges(src_idx, dst_idx)

        rel = RelationTable(
            edge_type=REL_TX_OUTPUT_TO_ADDR,
            src=src_idx,
            dst=dst_idx,
            time_step=edge_ts,
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file=path.name,
            dropped_missing_endpoints=dropped,
            duplicate_edge_count=dups,
            self_loop_count=0,
            cross_timestep_count=0,
            semantics_note="Directed incidence txId -> output_address; timestamp derived from txId.",
        )
        return rel, path

    def _load_addr_addr_relation(
        self,
        addr_indexer: AddressIndexer,
        *,
        strict_endpoints: bool,
    ) -> tuple[RelationTable, Path]:
        path = require_file_exists(
            self._resolve_file(ADDR_ADDR_EDGELIST_FILE, subdir_hint="Actors Dataset"),
            description="AddrAddr edgelist CSV",
        )
        df = pd.read_csv(path, dtype=str)
        require_columns(
            df.columns.tolist(), ["input_address", "output_address"], source_name=path.name
        )
        src_addrs = validate_nonempty_addresses(
            df["input_address"].to_numpy(), source_name=f"{path.name}.input_address"
        )
        dst_addrs = validate_nonempty_addresses(
            df["output_address"].to_numpy(), source_name=f"{path.name}.output_address"
        )
        src_idx, found_s = addr_indexer.map_addresses(src_addrs)
        dst_idx, found_d = addr_indexer.map_addresses(dst_addrs)
        valid = found_s & found_d
        dropped = int(np.sum(~valid))
        if dropped > 0 and strict_endpoints:
            raise ValueError(f"{path.name} contains {dropped} edge(s) with missing endpoints.")

        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]
        self_loops = int(np.sum(src_idx == dst_idx))
        dups = count_duplicate_directed_edges(src_idx, dst_idx)

        rel = RelationTable(
            edge_type=REL_ADDR_INTERACTS_ADDR,
            src=src_idx,
            dst=dst_idx,
            time_step=None,
            timestamp_provenance=TIMESTAMP_UNAVAILABLE,
            source_file=path.name,
            dropped_missing_endpoints=dropped,
            duplicate_edge_count=dups,
            self_loop_count=self_loops,
            cross_timestep_count=0,
            semantics_note=(
                "Projected input_address -> output_address co-occurrence relation without "
                "txId, amount, outpoint, or timestamp (TIMESTAMP_UNAVAILABLE). Not an exact "
                "payment relationship; excluded from cutoff-restricted views by default."
            ),
        )
        return rel, path

    def load(
        self,
        *,
        load_addr_addr: bool = True,
        strict_endpoints: bool = False,
        tx_feature_columns: list[str] | None = None,
        addr_feature_columns: list[str] | None = None,
    ) -> EllipticPlusPlusDataset:
        """Load the full Elliptic++ heterogeneous dataset into compact NumPy tables."""
        tx_table, tx_indexer, tx_sources = self.load_transactions(
            feature_columns=tx_feature_columns
        )
        addr_table, atime_table, addr_indexer, addr_sources = self.load_addresses(
            feature_columns=addr_feature_columns
        )

        sources: dict[str, Path] = {**tx_sources, **addr_sources}
        relations: dict[EdgeType, RelationTable] = {}

        rel_tx, p_tx = self._load_tx_tx_relation(
            tx_table, tx_indexer, strict_endpoints=strict_endpoints
        )
        relations[REL_TX_SPENDS_TO_TX] = rel_tx
        sources["tx_edgelist"] = p_tx

        rel_at, p_at = self._load_addr_tx_relation(
            tx_table, tx_indexer, addr_indexer, strict_endpoints=strict_endpoints
        )
        relations[REL_ADDR_INPUT_TO_TX] = rel_at
        sources["addr_tx_edgelist"] = p_at

        rel_ta, p_ta = self._load_tx_addr_relation(
            tx_table, tx_indexer, addr_indexer, strict_endpoints=strict_endpoints
        )
        relations[REL_TX_OUTPUT_TO_ADDR] = rel_ta
        sources["tx_addr_edgelist"] = p_ta

        if load_addr_addr:
            rel_aa, p_aa = self._load_addr_addr_relation(
                addr_indexer, strict_endpoints=strict_endpoints
            )
            relations[REL_ADDR_INTERACTS_ADDR] = rel_aa
            sources["addr_addr_edgelist"] = p_aa

        temporal_index = TemporalIndex.build(tx_table, atime_table)
        return EllipticPlusPlusDataset(
            transactions=tx_table,
            addresses=addr_table,
            address_time=atime_table,
            relations=relations,
            tx_indexer=tx_indexer,
            addr_indexer=addr_indexer,
            temporal_index=temporal_index,
            data_dir=self.data_dir,
            source_files=sources,
        )


__all__ = ["EllipticPlusPlusDataset", "EllipticPlusPlusLoader"]
