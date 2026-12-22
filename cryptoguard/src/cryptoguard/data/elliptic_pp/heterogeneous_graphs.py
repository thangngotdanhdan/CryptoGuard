"""Typed temporal heterogeneous graph storage and prefix-invariant sampler (Milestone 4.4.1).

Constructs a compact, single-copy sparse typed temporal CSR graph over ``steps 1..val_end``
(excluding held-out ``steps 35..49`` from all experimental graph structures, preprocessing,
sampling, training, and evaluation, while explicitly distinguishing physical CSV loading by
the shared ``EllipticPlusPlusLoader``).

Relations supported:
- Base directed relations:
  * ``("transaction", "spends_to", "transaction")``
  * ``("address", "input_to", "transaction")``
  * ``("transaction", "output_to", "address")``
- Separate reverse relations (inheriting exact base edge timestamp eligibility):
  * ``("transaction", "rev_spends_to", "transaction")``
  * ``("transaction", "rev_input_to", "address")``
  * ``("address", "rev_output_to", "transaction")``
- Optional projected control relations (reconstructed exclusively from eligible timestamped
  incidence edges via ``project_timestamped_addr_edges``, NEVER from untimestamped
  ``AddrAddr_edgelist.csv``):
  * ``("address", "proj_interacts_to", "address")``
  * ``("address", "rev_proj_interacts_to", "address")``

Duplicate ``(src, dst)`` edges within a relation are collapsed deterministically to their
earliest observed time step ``min(t)`` so every cutoff prefix ``G_{<= c}`` is strictly
prefix-invariant under appended future transactions, addresses, and edges.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cryptoguard.data.elliptic_pp.homogeneous_graphs import (
    ProjectedAddressGraph,
    project_timestamped_addr_edges,
)
from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset
from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    REL_TX_SPENDS_TO_TX,
    TIMESTAMP_UNAVAILABLE,
    EdgeType,
    NodeType,
)
from cryptoguard.models.gnn.hetero_graphsage import (
    ALL_HETERO_RELATIONS,
    PROJECTED_ADDR_RELATIONS,
    REL_ADDR_PROJ_INTERACTS_TO_ADDR,
    REL_ADDR_REV_OUTPUT_TO_TX,
    REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR,
    REL_TX_REV_INPUT_TO_ADDR,
    REL_TX_REV_SPENDS_TO_TX,
)

if TYPE_CHECKING:
    from torch_geometric.data import HeteroData

TemporalMode = Literal["cumulative_prefix", "snapshot_isolated"]
FanoutPolicy = Literal["total_budget_waterfill", "per_relation"]

SUPPORTED_TEMPORAL_MODES: tuple[TemporalMode, ...] = ("cumulative_prefix", "snapshot_isolated")
SUPPORTED_FANOUT_POLICIES: tuple[FanoutPolicy, ...] = ("total_budget_waterfill", "per_relation")


def _hash_typed_edges(src: np.ndarray, dst: np.ndarray, ts: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(src, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(dst, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(ts, dtype=np.int16).tobytes())
    return h.hexdigest()


def _deduplicate_earliest_directed_edges(
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    *,
    remove_self_loops: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Deterministically remove self-loops (if same node type) and collapse duplicate pairs to min(t)."""
    s = np.asarray(src, dtype=np.int32)
    d = np.asarray(dst, dtype=np.int32)
    t = np.asarray(ts, dtype=np.int16)

    self_loops_removed = 0
    if remove_self_loops and len(s) > 0:
        non_self = s != d
        self_loops_removed = int(len(s) - int(np.sum(non_self)))
        s = s[non_self]
        d = d[non_self]
        t = t[non_self]

    if len(s) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int16),
            self_loops_removed,
            0,
        )

    # Sort by (src, dst, ts) so first occurrence of each (src, dst) carries earliest ts
    order = np.lexsort((t, d, s))
    s_ord = s[order]
    d_ord = d[order]
    t_ord = t[order]

    keep = np.ones(len(s_ord), dtype=bool)
    if len(s_ord) > 1:
        keep[1:] = (s_ord[1:] != s_ord[:-1]) | (d_ord[1:] != d_ord[:-1])
    duplicates_collapsed = int(len(s_ord) - int(np.sum(keep)))
    return (
        np.ascontiguousarray(s_ord[keep], dtype=np.int32),
        np.ascontiguousarray(d_ord[keep], dtype=np.int32),
        np.ascontiguousarray(t_ord[keep], dtype=np.int16),
        self_loops_removed,
        duplicates_collapsed,
    )


@dataclass(frozen=True)
class TypedTemporalCSR:
    """CSR adjacency for one typed directed relation ``(src_type, rel, dst_type)``.

    Keyed by destination node ``dst_idx in [0..num_dst-1]`` and sorted ascending by
    ``(dst_idx, edge_ts, src_idx)`` for O(log deg) prefix-invariant slicing.
    """

    edge_type: EdgeType
    num_src: int
    num_dst: int
    indptr: np.ndarray  # int64, shape (num_dst + 1,)
    src_neighbors: np.ndarray  # int32, shape (E,)
    edge_ts: np.ndarray  # int16, shape (E,)
    raw_edge_count_le_max: int
    self_loops_removed: int
    duplicates_collapsed: int
    edge_sha256: str
    causal_endpoints_verified: bool = False

    @property
    def src_type(self) -> NodeType:
        return self.edge_type[0]

    @property
    def rel_name(self) -> str:
        return self.edge_type[1]

    @property
    def dst_type(self) -> NodeType:
        return self.edge_type[2]

    @property
    def num_edges(self) -> int:
        return len(self.src_neighbors)

    @property
    def storage_bytes(self) -> int:
        return int(self.indptr.nbytes + self.src_neighbors.nbytes + self.edge_ts.nbytes)

    @classmethod
    def from_edges(
        cls,
        *,
        edge_type: EdgeType,
        num_src: int,
        num_dst: int,
        src: np.ndarray,
        dst: np.ndarray,
        edge_ts: np.ndarray,
        causal_endpoints_verified: bool = False,
    ) -> TypedTemporalCSR:
        s = np.asarray(src, dtype=np.int32)
        d = np.asarray(dst, dtype=np.int32)
        t = np.asarray(edge_ts, dtype=np.int16)

        if len(s) > 0:
            if int(np.min(s)) < 0 or int(np.max(s)) >= num_src:
                raise IndexError(f"Source index out of bounds for {edge_type}: num_src={num_src}.")
            if int(np.min(d)) < 0 or int(np.max(d)) >= num_dst:
                raise IndexError(
                    f"Destination index out of bounds for {edge_type}: num_dst={num_dst}."
                )

        raw_cnt = len(s)
        s_clean, d_clean, t_clean, sl_rem, dup_col = _deduplicate_earliest_directed_edges(
            s, d, t, remove_self_loops=(edge_type[0] == edge_type[2])
        )
        edge_sha = _hash_typed_edges(s_clean, d_clean, t_clean)

        if len(s_clean) == 0:
            return cls(
                edge_type=edge_type,
                num_src=num_src,
                num_dst=num_dst,
                indptr=np.zeros(num_dst + 1, dtype=np.int64),
                src_neighbors=np.empty(0, dtype=np.int32),
                edge_ts=np.empty(0, dtype=np.int16),
                raw_edge_count_le_max=raw_cnt,
                self_loops_removed=sl_rem,
                duplicates_collapsed=dup_col,
                edge_sha256=edge_sha,
                causal_endpoints_verified=causal_endpoints_verified,
            )

        # Sort by (dst, edge_ts, src) for deterministic O(log deg) cutoff binary search
        order = np.lexsort((s_clean, t_clean, d_clean))
        d_sorted = d_clean[order]
        s_sorted = s_clean[order]
        t_sorted = t_clean[order]

        counts = np.bincount(d_sorted, minlength=num_dst).astype(np.int64)
        indptr = np.zeros(num_dst + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])

        return cls(
            edge_type=edge_type,
            num_src=num_src,
            num_dst=num_dst,
            indptr=indptr,
            src_neighbors=np.ascontiguousarray(s_sorted, dtype=np.int32),
            edge_ts=np.ascontiguousarray(t_sorted, dtype=np.int16),
            raw_edge_count_le_max=raw_cnt,
            self_loops_removed=sl_rem,
            duplicates_collapsed=dup_col,
            edge_sha256=edge_sha,
            causal_endpoints_verified=causal_endpoints_verified,
        )

    def slice_eligible_neighbors(
        self,
        dst_node: int,
        *,
        cutoff: int,
        temporal_mode: TemporalMode,
        src_first_step: np.ndarray,
    ) -> np.ndarray:
        """Return deterministic eligible source neighbors of ``dst_node`` at ``cutoff``."""
        lo = int(self.indptr[dst_node])
        hi = int(self.indptr[dst_node + 1])
        if lo == hi:
            return np.empty(0, dtype=np.int32)

        if temporal_mode == "cumulative_prefix":
            if self.edge_ts[lo] > cutoff:
                return np.empty(0, dtype=np.int32)
            if self.edge_ts[hi - 1] <= cutoff:
                cand = self.src_neighbors[lo:hi]
            else:
                end_rel = int(np.searchsorted(self.edge_ts[lo:hi], cutoff, side="right"))
                if end_rel == 0:
                    return np.empty(0, dtype=np.int32)
                cand = self.src_neighbors[lo : lo + end_rel]
            if not self.causal_endpoints_verified and np.any(src_first_step[cand] > cutoff):
                cand = cand[src_first_step[cand] <= cutoff]
            return cand

        if temporal_mode == "snapshot_isolated":
            ts_slice = self.edge_ts[lo:hi]
            if ts_slice[0] > cutoff or ts_slice[-1] < cutoff:
                return np.empty(0, dtype=np.int32)
            start_rel = int(np.searchsorted(ts_slice, cutoff, side="left"))
            end_rel = int(np.searchsorted(ts_slice, cutoff, side="right"))
            if start_rel >= end_rel:
                return np.empty(0, dtype=np.int32)
            cand = self.src_neighbors[lo + start_rel : lo + end_rel]
            if self.src_type == "transaction":
                if np.any(src_first_step[cand] != cutoff):
                    cand = cand[src_first_step[cand] == cutoff]
            else:
                if np.any(src_first_step[cand] > cutoff):
                    cand = cand[src_first_step[cand] <= cutoff]
            return cand

        raise ValueError(f"Unsupported temporal_mode: {temporal_mode!r}")


@dataclass(frozen=True)
class HeteroTemporalGraphStore:
    """Single-copy sparse typed temporal graph over ``steps 1..max_time_step``.

    Holds global node metadata (for ``transaction`` and ``address``) and per-relation
    ``TypedTemporalCSR`` tables strictly restricted to ``edge_ts <= max_time_step``.
    Never includes untimestamped ``AddrAddr_edgelist.csv``.
    """

    num_nodes_by_type: dict[NodeType, int]
    node_first_step_by_type: dict[NodeType, np.ndarray]
    relations: dict[EdgeType, TypedTemporalCSR]
    max_time_step: int
    build_duration_sec: float
    projected_graph_manifest: dict[str, Any] | None
    relation_audit_rows: tuple[dict[str, Any], ...]

    @property
    def storage_mb(self) -> float:
        total = sum(r.storage_bytes for r in self.relations.values())
        return float(total / (1024 * 1024))

    def relation_fingerprints(
        self, edge_types: tuple[EdgeType, ...] | None = None
    ) -> dict[str, str]:
        chosen = sorted(self.relations.keys()) if edge_types is None else sorted(set(edge_types))
        return {f"{e[0]}:{e[1]}:{e[2]}": self.relations[e].edge_sha256 for e in chosen}

    def combined_graph_sha256(self, edge_types: tuple[EdgeType, ...] | None = None) -> str:
        fps = self.relation_fingerprints(edge_types)
        h = hashlib.sha256()
        for k, v in sorted(fps.items()):
            h.update(f"{k}={v}\n".encode())
        return h.hexdigest()

    def materialize_cutoff_edge_index_dict(
        self,
        *,
        cutoff: int,
        edge_types: tuple[EdgeType, ...],
        temporal_mode: TemporalMode = "cumulative_prefix",
    ) -> dict[EdgeType, np.ndarray]:
        """Materialize full global-indexed ``edge_index`` arrays at ``cutoff`` (no sampling).

        Primarily intended for exact full-graph vs. dependency-subgraph parity testing and
        small/synthetic PyG ``HeteroData`` materialization.
        """
        if cutoff > self.max_time_step:
            raise ValueError(
                f"Requested cutoff={cutoff} exceeds max_time_step={self.max_time_step} "
                "(held-out steps are excluded from experimental graph construction)."
            )
        out: dict[EdgeType, np.ndarray] = {}
        for etype in sorted(set(edge_types)):
            csr = self.relations[etype]
            if csr.num_edges == 0:
                out[etype] = np.empty((2, 0), dtype=np.int64)
                continue
            deg = np.diff(csr.indptr)
            dsts = np.repeat(np.arange(csr.num_dst, dtype=np.int32), deg)
            srcs = csr.src_neighbors
            ts = csr.edge_ts
            src_fs = self.node_first_step_by_type[csr.src_type]
            dst_fs = self.node_first_step_by_type[csr.dst_type]

            if temporal_mode == "cumulative_prefix":
                mask = (ts <= cutoff) & (src_fs[srcs] <= cutoff) & (dst_fs[dsts] <= cutoff)
            elif temporal_mode == "snapshot_isolated":
                mask = ts == cutoff
                mask &= (
                    (src_fs[srcs] == cutoff)
                    if csr.src_type == "transaction"
                    else (src_fs[srcs] <= cutoff)
                )
                mask &= (
                    (dst_fs[dsts] == cutoff)
                    if csr.dst_type == "transaction"
                    else (dst_fs[dsts] <= cutoff)
                )
            else:
                raise ValueError(f"Unsupported temporal_mode: {temporal_mode!r}")

            if np.any(mask):
                out[etype] = np.vstack([srcs[mask].astype(np.int64), dsts[mask].astype(np.int64)])
            else:
                out[etype] = np.empty((2, 0), dtype=np.int64)
        return out

    def materialize_cutoff_hetero_data(
        self,
        *,
        cutoff: int,
        edge_types: tuple[EdgeType, ...],
        x_by_type: dict[NodeType, np.ndarray],
        y_by_type: dict[NodeType, np.ndarray] | None = None,
        temporal_mode: TemporalMode = "cumulative_prefix",
    ) -> tuple[HeteroData, dict[NodeType, np.ndarray]]:
        """Build a locally reindexed PyG ``HeteroData`` strictly for nodes/edges eligible at ``cutoff``."""
        import torch
        from torch_geometric.data import HeteroData

        if cutoff > self.max_time_step:
            raise ValueError(
                f"Requested cutoff={cutoff} exceeds max_time_step={self.max_time_step}."
            )
        data = HeteroData()
        active_global: dict[NodeType, np.ndarray] = {}
        luts: dict[NodeType, np.ndarray] = {}

        # Determine active nodes strictly by temporal_mode
        tx_fs = self.node_first_step_by_type["transaction"]
        addr_fs = self.node_first_step_by_type["address"]
        if temporal_mode == "cumulative_prefix":
            active_tx = np.flatnonzero((tx_fs > 0) & (tx_fs <= cutoff)).astype(np.int32)
            active_addr = np.flatnonzero((addr_fs > 0) & (addr_fs <= cutoff)).astype(np.int32)
        else:
            active_tx = np.flatnonzero(tx_fs == cutoff).astype(np.int32)
            # In snapshot_isolated, retain addresses active in snapshot cutoff via edges or first_step
            ei_tmp = self.materialize_cutoff_edge_index_dict(
                cutoff=cutoff, edge_types=edge_types, temporal_mode=temporal_mode
            )
            addr_parts = [np.flatnonzero(addr_fs == cutoff).astype(np.int32)]
            for etype, ei in ei_tmp.items():
                if ei.shape[1] == 0:
                    continue
                if etype[0] == "address":
                    addr_parts.append(ei[0].astype(np.int32))
                if etype[2] == "address":
                    addr_parts.append(ei[1].astype(np.int32))
            active_addr = np.unique(np.concatenate(addr_parts)).astype(np.int32)

        active_global["transaction"] = active_tx
        active_global["address"] = active_addr

        for nt in ("transaction", "address"):
            nt_typed: NodeType = nt  # type: ignore[assignment]
            ag = active_global[nt_typed]
            lut = np.full(self.num_nodes_by_type[nt_typed], -1, dtype=np.int32)
            lut[ag] = np.arange(len(ag), dtype=np.int32)
            luts[nt_typed] = lut
            data[nt_typed].x = torch.from_numpy(
                np.ascontiguousarray(x_by_type[nt_typed][ag], dtype=np.float32)
            )
            data[nt_typed].num_nodes = len(ag)
            data[nt_typed].global_node_id = torch.from_numpy(ag.astype(np.int64))
            if y_by_type is not None and nt_typed in y_by_type:
                data[nt_typed].y = torch.from_numpy(y_by_type[nt_typed][ag].astype(np.int64))

        global_ei = self.materialize_cutoff_edge_index_dict(
            cutoff=cutoff, edge_types=edge_types, temporal_mode=temporal_mode
        )
        for etype, ei in global_ei.items():
            if ei.shape[1] == 0:
                data[etype].edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                ls = luts[etype[0]][ei[0]]
                ld = luts[etype[2]][ei[1]]
                keep = (ls >= 0) & (ld >= 0)
                data[etype].edge_index = torch.from_numpy(
                    np.vstack([ls[keep].astype(np.int64), ld[keep].astype(np.int64)])
                )

        data.validate(raise_on_error=True)
        return data, active_global


def build_hetero_temporal_graph_store(
    dataset: EllipticPlusPlusDataset,
    *,
    max_time_step: int = 34,
    include_projected_addr_control: bool = True,
    projection_seed: int = 42,
) -> HeteroTemporalGraphStore:
    """Build the single-copy typed temporal CSR store strictly for ``steps 1..max_time_step``.

    Guarantees:
    - Excludes untimestamped ``AddrAddr_edgelist.csv`` (``TIMESTAMP_UNAVAILABLE``) unconditionally.
    - Excludes every transaction and edge with ``time_step > max_time_step``.
    - Derives incidence-edge eligibility from the verified transaction time step.
    - Constructs reverse relations separately, inheriting exact base edge eligibility.
    - Optionally reconstructs ``proj_interacts_to`` / ``rev_proj_interacts_to`` strictly from
      eligible timestamped ``AddrTx``/``TxAddr`` via ``project_timestamped_addr_edges``.
    """
    t0 = time.perf_counter()
    tx = dataset.transactions
    addr = dataset.addresses
    tx_steps = tx.time_step.astype(np.int16)
    addr_first = addr.first_seen_step.astype(np.int16)

    num_tx = tx.num_nodes
    num_addr = addr.num_nodes

    # Extract and validate strictly timestamped base relations (never AddrAddr_edgelist.csv!)
    base_specs: list[tuple[EdgeType, EdgeType, int, int, str]] = [
        (REL_TX_SPENDS_TO_TX, REL_TX_REV_SPENDS_TO_TX, num_tx, num_tx, "txs_edgelist.csv"),
        (REL_ADDR_INPUT_TO_TX, REL_TX_REV_INPUT_TO_ADDR, num_addr, num_tx, "AddrTx_edgelist.csv"),
        (REL_TX_OUTPUT_TO_ADDR, REL_ADDR_REV_OUTPUT_TO_TX, num_tx, num_addr, "TxAddr_edgelist.csv"),
    ]

    relations: dict[EdgeType, TypedTemporalCSR] = {}
    audit_rows: list[dict[str, Any]] = []

    for base_et, rev_et, n_src, n_dst, src_file in base_specs:
        rel_tbl = dataset.relations.get(base_et)
        if rel_tbl is None:
            s_elig = np.empty(0, dtype=np.int32)
            d_elig = np.empty(0, dtype=np.int32)
            t_elig = np.empty(0, dtype=np.int16)
            ts_prov = "missing"
        else:
            if rel_tbl.timestamp_provenance == TIMESTAMP_UNAVAILABLE or rel_tbl.time_step is None:
                raise ValueError(
                    f"Relation {base_et} lacks valid timestamps ({rel_tbl.timestamp_provenance})."
                )
            ts_prov = rel_tbl.timestamp_provenance
            # Derive / verify edge eligibility from transaction time step and <= max_time_step
            raw_s = rel_tbl.src.astype(np.int32, copy=False)
            raw_d = rel_tbl.dst.astype(np.int32, copy=False)
            raw_t = rel_tbl.time_step.astype(np.int16, copy=False)
            src_fs = tx_steps if base_et[0] == "transaction" else addr_first
            dst_fs = tx_steps if base_et[2] == "transaction" else addr_first

            keep = (raw_t > 0) & (raw_t <= max_time_step)
            keep &= (src_fs[raw_s] > 0) & (src_fs[raw_s] <= max_time_step)
            keep &= (dst_fs[raw_d] > 0) & (dst_fs[raw_d] <= max_time_step)
            # Enforce endpoint causal eligibility: neither endpoint may first appear after edge_ts
            keep &= (src_fs[raw_s] <= raw_t) & (dst_fs[raw_d] <= raw_t)

            s_elig = raw_s[keep]
            d_elig = raw_d[keep]
            t_elig = raw_t[keep]

        base_csr = TypedTemporalCSR.from_edges(
            edge_type=base_et,
            num_src=n_src,
            num_dst=n_dst,
            src=s_elig,
            dst=d_elig,
            edge_ts=t_elig,
            causal_endpoints_verified=True,
        )
        # Reverse relation inherits exact cleaned (dst -> src, ts) eligibility from base
        deg_b = np.diff(base_csr.indptr)
        dst_b = np.repeat(np.arange(base_csr.num_dst, dtype=np.int32), deg_b)
        rev_csr = TypedTemporalCSR.from_edges(
            edge_type=rev_et,
            num_src=n_dst,
            num_dst=n_src,
            src=dst_b,
            dst=base_csr.src_neighbors,
            edge_ts=base_csr.edge_ts,
            causal_endpoints_verified=True,
        )
        relations[base_et] = base_csr
        relations[rev_et] = rev_csr

        for csr_obj, role in [(base_csr, "forward"), (rev_csr, "reverse")]:
            et = csr_obj.edge_type
            edges_train = int(np.sum(csr_obj.edge_ts <= 29)) if csr_obj.num_edges > 0 else 0
            edges_val = (
                int(np.sum((csr_obj.edge_ts >= 30) & (csr_obj.edge_ts <= max_time_step)))
                if csr_obj.num_edges > 0
                else 0
            )
            audit_rows.append(
                {
                    "src_type": et[0],
                    "relation": et[1],
                    "dst_type": et[2],
                    "direction_role": role,
                    "source_file": src_file,
                    "timestamp_provenance": ts_prov,
                    "raw_edges_le_cutoff": csr_obj.raw_edge_count_le_max,
                    "self_loops_removed": csr_obj.self_loops_removed,
                    "duplicates_collapsed": csr_obj.duplicates_collapsed,
                    "effective_edges_le_cutoff": csr_obj.num_edges,
                    "edges_steps_1_29": edges_train,
                    "edges_steps_30_34": edges_val,
                    "storage_mb": float(csr_obj.storage_bytes / (1024 * 1024)),
                    "edge_sha256": csr_obj.edge_sha256,
                }
            )

    proj_manifest: dict[str, Any] | None = None
    if include_projected_addr_control:
        proj: ProjectedAddressGraph = project_timestamped_addr_edges(
            dataset,
            max_time_step=max_time_step,
            max_edges_per_tx=None,
            seed=projection_seed,
        )
        proj_manifest = dict(proj.manifest)
        proj_fwd = TypedTemporalCSR.from_edges(
            edge_type=REL_ADDR_PROJ_INTERACTS_TO_ADDR,
            num_src=num_addr,
            num_dst=num_addr,
            src=proj.edge_src,
            dst=proj.edge_dst,
            edge_ts=proj.edge_first_step,
            causal_endpoints_verified=True,
        )
        proj_rev = TypedTemporalCSR.from_edges(
            edge_type=REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR,
            num_src=num_addr,
            num_dst=num_addr,
            src=proj.edge_dst,
            dst=proj.edge_src,
            edge_ts=proj.edge_first_step,
            causal_endpoints_verified=True,
        )
        relations[REL_ADDR_PROJ_INTERACTS_TO_ADDR] = proj_fwd
        relations[REL_ADDR_REV_PROJ_INTERACTS_TO_ADDR] = proj_rev

        for csr_obj, role in [
            (proj_fwd, "projected_forward_control"),
            (proj_rev, "projected_reverse_control"),
        ]:
            et = csr_obj.edge_type
            edges_train = int(np.sum(csr_obj.edge_ts <= 29)) if csr_obj.num_edges > 0 else 0
            edges_val = (
                int(np.sum((csr_obj.edge_ts >= 30) & (csr_obj.edge_ts <= max_time_step)))
                if csr_obj.num_edges > 0
                else 0
            )
            audit_rows.append(
                {
                    "src_type": et[0],
                    "relation": et[1],
                    "dst_type": et[2],
                    "direction_role": role,
                    "source_file": "reconstructed_from_AddrTx_TxAddr",
                    "timestamp_provenance": "derived_from_tx_time_step_projected",
                    "raw_edges_le_cutoff": int(proj.manifest["total_raw_projected_pairs"]),
                    "self_loops_removed": int(proj.manifest["self_loops_removed"]),
                    "duplicates_collapsed": int(
                        proj.manifest["duplicate_pairs_collapsed_to_earliest_step"]
                    ),
                    "effective_edges_le_cutoff": csr_obj.num_edges,
                    "edges_steps_1_29": edges_train,
                    "edges_steps_30_34": edges_val,
                    "storage_mb": float(csr_obj.storage_bytes / (1024 * 1024)),
                    "edge_sha256": csr_obj.edge_sha256,
                }
            )

    build_sec = float(time.perf_counter() - t0)
    return HeteroTemporalGraphStore(
        num_nodes_by_type={"transaction": num_tx, "address": num_addr},
        node_first_step_by_type={"transaction": tx_steps.copy(), "address": addr_first.copy()},
        relations=relations,
        max_time_step=max_time_step,
        build_duration_sec=build_sec,
        projected_graph_manifest=proj_manifest,
        relation_audit_rows=tuple(audit_rows),
    )


def _waterfill_relation_quotas(degs: list[int], total_budget: int) -> list[int]:
    """Allocate integer sampling quotas across relations summing to ``<= total_budget``.

    Balances quotas equally across nonempty relations, capping each relation at its actual
    degree and redistributing unused capacity deterministically. Remainder ``1``-slot ties
    are assigned in canonical sorted relation order so results are strictly invariant to
    caller-supplied relation list permutations.
    """
    m = len(degs)
    if m == 0 or total_budget <= 0:
        return [0] * m
    total_deg = sum(degs)
    if total_deg <= total_budget:
        return list(degs)

    quotas = [0] * m
    remaining_budget = total_budget
    active = [i for i in range(m) if degs[i] > 0]

    while active and remaining_budget > 0:
        share = remaining_budget // len(active)
        if share == 0:
            # Assign remaining 1-unit slots in canonical order to active relations
            for idx in active[:remaining_budget]:
                quotas[idx] += 1
            remaining_budget = 0
            break
        next_active: list[int] = []
        used = 0
        for idx in active:
            cap_left = degs[idx] - quotas[idx]
            give = min(cap_left, share)
            quotas[idx] += give
            used += give
            if quotas[idx] < degs[idx]:
                next_active.append(idx)
        remaining_budget -= used
        if used == 0:
            break
        active = next_active

    return quotas


def _stable_relation_tag(etype: EdgeType) -> int:
    """Deterministic positive 31-bit tag for an edge type, independent of Python hash seed."""
    digest = hashlib.sha256(f"{etype[0]}:{etype[1]}:{etype[2]}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _gather_csr_ranges(
    src_neighbors: np.ndarray,
    dst_nodes: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized gather of contiguous CSR slices ``[starts[i] : starts[i] + counts[i]]``."""
    tot = int(np.sum(counts))
    if tot == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    cum = np.cumsum(counts, dtype=np.int64)
    offsets = np.arange(tot, dtype=np.int64) - np.repeat(cum - counts, counts)
    gather_idx = np.repeat(starts, counts) + offsets
    return src_neighbors[gather_idx], np.repeat(dst_nodes, counts)


def _compute_cumulative_csr_bounds(
    csr: TypedTemporalCSR,
    f_nodes: np.ndarray,
    cutoff: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact ``(lo, end, deg)`` CSR slice bounds for ``cumulative_prefix``."""
    lo = csr.indptr[f_nodes].astype(np.int64, copy=False)
    hi = csr.indptr[f_nodes + 1].astype(np.int64, copy=False)
    end = lo.copy()

    nonempty_pos = np.flatnonzero(hi > lo)
    if len(nonempty_pos) == 0:
        return lo, end, np.zeros(len(f_nodes), dtype=np.int64)

    lo_ne = lo[nonempty_pos]
    hi_ne = hi[nonempty_pos]
    first_ts = csr.edge_ts[lo_ne]
    last_ts = csr.edge_ts[hi_ne - 1]

    # Case 1: entire adjacency list is <= cutoff (common fast path)
    all_elig = last_ts <= cutoff
    end[nonempty_pos[all_elig]] = hi_ne[all_elig]

    # Case 2: partial prefix (first_ts <= cutoff < last_ts) requires binary search
    partial_mask = (~all_elig) & (first_ts <= cutoff)
    if np.any(partial_mask):
        p_pos = nonempty_pos[partial_mask]
        p_lo = lo_ne[partial_mask]
        p_hi = hi_ne[partial_mask]
        ts_arr = csr.edge_ts
        for idx_i, lo_i, hi_i in zip(p_pos.tolist(), p_lo.tolist(), p_hi.tolist(), strict=True):
            end[idx_i] = lo_i + int(np.searchsorted(ts_arr[lo_i:hi_i], cutoff, side="right"))

    return lo, end, end - lo


@dataclass(frozen=True)
class SampledHeteroSubgraph:
    """Compact locally-indexed k-hop heterogeneous subgraph strictly respecting ``cutoff``.

    For ``target_node_type``, the requested ``seed_targets`` always occupy local indices
    ``0 .. num_seed_targets - 1``.
    """

    target_node_type: NodeType
    num_seed_targets: int
    global_node_ids_by_type: dict[NodeType, np.ndarray]
    edge_index_dict: dict[EdgeType, np.ndarray]
    cutoff: int
    temporal_mode: TemporalMode
    fanout_policy: FanoutPolicy
    per_relation_sampled_counts: dict[EdgeType, int]


def sample_k_hop_hetero_subgraph(
    *,
    store: HeteroTemporalGraphStore,
    target_node_type: NodeType,
    seed_targets: np.ndarray,
    edge_types: tuple[EdgeType, ...],
    cutoff: int,
    fanouts: tuple[int, ...] = (15, 10),
    fanout_policy: FanoutPolicy = "total_budget_waterfill",
    temporal_mode: TemporalMode = "cumulative_prefix",
    seed: int = 42,
    epoch: int = 0,
) -> SampledHeteroSubgraph:
    """Deterministically sample a k-hop typed historical subgraph strictly within ``cutoff``.

    Prefix-invariance guarantees:
    - Every candidate neighbor list is sliced strictly by ``cutoff`` and ``temporal_mode``
      BEFORE sampling.
    - Under ``fanout_policy="total_budget_waterfill"`` (default), each expanded node samples
      at most ``fanouts[hop]`` TOTAL neighbors across all active incoming relations into that
      node's type—preventing silent sampling-budget inflation when adding relation types.
    - Under ``fanout_policy="per_relation"``, each active incoming relation independently
      samples up to ``fanouts[hop]`` neighbors.
    - When ``fanouts=(10**9, 10**9)``, zero truncation occurs and the returned subgraph is
      the exact 2-hop dependency graph yielding mathematically identical 2-layer logits to
      full-graph cutoff inference.
    """
    if cutoff > store.max_time_step:
        raise ValueError(
            f"Requested cutoff={cutoff} exceeds store.max_time_step={store.max_time_step}."
        )
    if fanout_policy not in SUPPORTED_FANOUT_POLICIES:
        raise ValueError(f"Unsupported fanout_policy: {fanout_policy!r}")

    canonical_rels = tuple(sorted(set(edge_types)))
    rels_by_dst: dict[NodeType, tuple[EdgeType, ...]] = {
        "transaction": tuple(r for r in canonical_rels if r[2] == "transaction"),
        "address": tuple(r for r in canonical_rels if r[2] == "address"),
    }

    seeds = np.asarray(seed_targets, dtype=np.int32)
    n_seeds = len(seeds)
    if n_seeds == 0:
        return SampledHeteroSubgraph(
            target_node_type=target_node_type,
            num_seed_targets=0,
            global_node_ids_by_type={
                "transaction": np.empty(0, dtype=np.int32),
                "address": np.empty(0, dtype=np.int32),
            },
            edge_index_dict={r: np.empty((2, 0), dtype=np.int64) for r in canonical_rels},
            cutoff=cutoff,
            temporal_mode=temporal_mode,
            fanout_policy=fanout_policy,
            per_relation_sampled_counts={r: 0 for r in canonical_rels},
        )

    # Track discovered global node IDs per type (seeds fixed at local 0..n_seeds-1)
    node_chunks: dict[NodeType, list[np.ndarray]] = {"transaction": [], "address": []}
    seen_sets: dict[NodeType, set[int]] = {"transaction": set(), "address": set()}
    node_chunks[target_node_type].append(seeds)
    seen_sets[target_node_type].update(seeds.tolist())
    if len(seen_sets[target_node_type]) != n_seeds:
        raise ValueError("seed_targets must contain unique node indices.")

    frontier_by_type: dict[NodeType, np.ndarray] = {
        "transaction": np.empty(0, dtype=np.int32),
        "address": np.empty(0, dtype=np.int32),
    }
    frontier_by_type[target_node_type] = seeds

    rel_src_parts: dict[EdgeType, list[np.ndarray]] = {r: [] for r in canonical_rels}
    rel_dst_parts: dict[EdgeType, list[np.ndarray]] = {r: [] for r in canonical_rels}

    for hop_idx, budget in enumerate(fanouts):
        if budget <= 0:
            break
        discovered_by_type: dict[NodeType, list[np.ndarray]] = {"transaction": [], "address": []}

        for dst_t in ("transaction", "address"):
            dst_typed: NodeType = dst_t  # type: ignore[assignment]
            f_nodes = frontier_by_type[dst_typed]
            dst_rels = rels_by_dst[dst_typed]
            if len(f_nodes) == 0 or not dst_rels:
                continue

            csrs = [store.relations[r] for r in dst_rels]
            can_fast_vectorize = temporal_mode == "cumulative_prefix" and all(
                c.causal_endpoints_verified for c in csrs
            )

            if can_fast_vectorize:
                # Vectorized exact CSR bounds for all relations into dst_t (10x faster, identical semantics)
                bounds = [_compute_cumulative_csr_bounds(c, f_nodes, cutoff) for c in csrs]
                r_tags = [_stable_relation_tag(r) for r in dst_rels]
                n_f = len(f_nodes)

                if fanout_policy == "per_relation" or budget >= 10**8:
                    for r_i, (etype, csr, (lo_r, end_r, deg_r)) in enumerate(
                        zip(dst_rels, csrs, bounds, strict=True)
                    ):
                        if csr.num_edges == 0:
                            continue
                        low_m = (deg_r > 0) & (deg_r <= budget)
                        if np.any(low_m):
                            s_low, d_low = _gather_csr_ranges(
                                csr.src_neighbors, f_nodes[low_m], lo_r[low_m], deg_r[low_m]
                            )
                            rel_src_parts[etype].append(s_low)
                            rel_dst_parts[etype].append(d_low)
                            discovered_by_type[csr.src_type].append(s_low)

                        high_pos = np.flatnonzero(deg_r > budget)
                        if len(high_pos) > 0:
                            s_hi_parts: list[np.ndarray] = []
                            d_hi_nodes: list[int] = []
                            d_hi_cnts: list[int] = []
                            r_tag = r_tags[r_i]
                            for k in high_pos.tolist():
                                u_int = int(f_nodes[k])
                                cand = csr.src_neighbors[int(lo_r[k]) : int(end_r[k])]
                                rng = np.random.Generator(
                                    np.random.PCG64([seed, epoch, hop_idx, u_int, cutoff, r_tag])
                                )
                                picks = rng.choice(len(cand), size=int(budget), replace=False)
                                picks.sort()
                                chosen = cand[picks]
                                s_hi_parts.append(chosen)
                                d_hi_nodes.append(u_int)
                                d_hi_cnts.append(len(chosen))
                            s_hi = np.concatenate(s_hi_parts)
                            d_hi = np.repeat(
                                np.asarray(d_hi_nodes, dtype=np.int32),
                                np.asarray(d_hi_cnts, dtype=np.int64),
                            )
                            rel_src_parts[etype].append(s_hi)
                            rel_dst_parts[etype].append(d_hi)
                            discovered_by_type[csr.src_type].append(s_hi)
                else:
                    total_deg = np.zeros(n_f, dtype=np.int64)
                    for _, _, deg_r in bounds:
                        total_deg += deg_r

                    # Fast vectorized path for all nodes with total_deg <= budget (~93-98% of frontier)
                    low_all = (total_deg > 0) & (total_deg <= budget)
                    if np.any(low_all):
                        for etype, csr, (lo_r, _, deg_r) in zip(
                            dst_rels, csrs, bounds, strict=True
                        ):
                            sel = low_all & (deg_r > 0)
                            if np.any(sel):
                                s_low, d_low = _gather_csr_ranges(
                                    csr.src_neighbors, f_nodes[sel], lo_r[sel], deg_r[sel]
                                )
                                rel_src_parts[etype].append(s_low)
                                rel_dst_parts[etype].append(d_low)
                                discovered_by_type[csr.src_type].append(s_low)

                    # Exact waterfill path ONLY for high-degree hub nodes (total_deg > budget)
                    high_pos = np.flatnonzero(total_deg > budget)
                    if len(high_pos) > 0:
                        per_rel_s: list[list[np.ndarray]] = [[] for _ in dst_rels]
                        per_rel_d_nodes: list[list[int]] = [[] for _ in dst_rels]
                        per_rel_d_cnts: list[list[int]] = [[] for _ in dst_rels]
                        for k in high_pos.tolist():
                            u_int = int(f_nodes[k])
                            degs_k = [int(b[2][k]) for b in bounds]
                            quotas = _waterfill_relation_quotas(degs_k, int(budget))
                            for r_i, q in enumerate(quotas):
                                if q <= 0:
                                    continue
                                csr = csrs[r_i]
                                lo_i = int(bounds[r_i][0][k])
                                end_i = int(bounds[r_i][1][k])
                                cand = csr.src_neighbors[lo_i:end_i]
                                if len(cand) <= q:
                                    chosen = cand
                                else:
                                    rng = np.random.Generator(
                                        np.random.PCG64(
                                            [seed, epoch, hop_idx, u_int, cutoff, r_tags[r_i]]
                                        )
                                    )
                                    picks = rng.choice(len(cand), size=q, replace=False)
                                    picks.sort()
                                    chosen = cand[picks]
                                per_rel_s[r_i].append(chosen)
                                per_rel_d_nodes[r_i].append(u_int)
                                per_rel_d_cnts[r_i].append(len(chosen))
                        for r_i, etype in enumerate(dst_rels):
                            if per_rel_s[r_i]:
                                s_cat = np.concatenate(per_rel_s[r_i])
                                d_cat = np.repeat(
                                    np.asarray(per_rel_d_nodes[r_i], dtype=np.int32),
                                    np.asarray(per_rel_d_cnts[r_i], dtype=np.int64),
                                )
                                rel_src_parts[etype].append(s_cat)
                                rel_dst_parts[etype].append(d_cat)
                                discovered_by_type[etype[0]].append(s_cat)
            elif fanout_policy == "per_relation" or budget >= 10**8:
                # Fallback path for snapshot_isolated or unverified custom CSRs
                for etype in dst_rels:
                    csr = store.relations[etype]
                    if csr.num_edges == 0:
                        continue
                    src_fs = store.node_first_step_by_type[csr.src_type]
                    r_tag = _stable_relation_tag(etype)
                    s_list: list[np.ndarray] = []
                    d_nodes: list[int] = []
                    d_cnts: list[int] = []
                    for u_int in f_nodes.tolist():
                        cand = csr.slice_eligible_neighbors(
                            u_int,
                            cutoff=cutoff,
                            temporal_mode=temporal_mode,
                            src_first_step=src_fs,
                        )
                        deg_u = len(cand)
                        if deg_u == 0:
                            continue
                        if deg_u <= budget:
                            chosen = cand
                        else:
                            rng = np.random.Generator(
                                np.random.PCG64([seed, epoch, hop_idx, u_int, cutoff, r_tag])
                            )
                            picks = rng.choice(deg_u, size=budget, replace=False)
                            picks.sort()
                            chosen = cand[picks]
                        s_list.append(chosen)
                        d_nodes.append(u_int)
                        d_cnts.append(len(chosen))
                    if s_list:
                        s_cat = np.concatenate(s_list)
                        d_cat = np.repeat(
                            np.asarray(d_nodes, dtype=np.int32),
                            np.asarray(d_cnts, dtype=np.int64),
                        )
                        rel_src_parts[etype].append(s_cat)
                        rel_dst_parts[etype].append(d_cat)
                        discovered_by_type[csr.src_type].append(s_cat)
            else:
                src_fs_list = [store.node_first_step_by_type[c.src_type] for c in csrs]
                r_tags = [_stable_relation_tag(r) for r in dst_rels]
                per_rel_s_fb: list[list[np.ndarray]] = [[] for _ in dst_rels]
                per_rel_dn_fb: list[list[int]] = [[] for _ in dst_rels]
                per_rel_dc_fb: list[list[int]] = [[] for _ in dst_rels]

                for u_int in f_nodes.tolist():
                    cands = [
                        c.slice_eligible_neighbors(
                            u_int,
                            cutoff=cutoff,
                            temporal_mode=temporal_mode,
                            src_first_step=s_fs,
                        )
                        for c, s_fs in zip(csrs, src_fs_list, strict=True)
                    ]
                    degs = [len(arr) for arr in cands]
                    if sum(degs) == 0:
                        continue
                    quotas = _waterfill_relation_quotas(degs, int(budget))
                    for r_i, (cand, q) in enumerate(zip(cands, quotas, strict=True)):
                        if q <= 0:
                            continue
                        if len(cand) <= q:
                            chosen = cand
                        else:
                            rng = np.random.Generator(
                                np.random.PCG64([seed, epoch, hop_idx, u_int, cutoff, r_tags[r_i]])
                            )
                            picks = rng.choice(len(cand), size=q, replace=False)
                            picks.sort()
                            chosen = cand[picks]
                        per_rel_s_fb[r_i].append(chosen)
                        per_rel_dn_fb[r_i].append(u_int)
                        per_rel_dc_fb[r_i].append(len(chosen))

                for r_i, etype in enumerate(dst_rels):
                    if per_rel_s_fb[r_i]:
                        s_cat = np.concatenate(per_rel_s_fb[r_i])
                        d_cat = np.repeat(
                            np.asarray(per_rel_dn_fb[r_i], dtype=np.int32),
                            np.asarray(per_rel_dc_fb[r_i], dtype=np.int64),
                        )
                        rel_src_parts[etype].append(s_cat)
                        rel_dst_parts[etype].append(d_cat)
                        discovered_by_type[etype[0]].append(s_cat)

        next_frontier: dict[NodeType, np.ndarray] = {}
        any_new = False
        for nt in ("transaction", "address"):
            nt_typed: NodeType = nt  # type: ignore[assignment]
            if not discovered_by_type[nt_typed]:
                next_frontier[nt_typed] = np.empty(0, dtype=np.int32)
                continue
            cand_all = np.unique(np.concatenate(discovered_by_type[nt_typed]))
            seen_nt = seen_sets[nt_typed]
            new_arr = np.array([x for x in cand_all.tolist() if x not in seen_nt], dtype=np.int32)
            if len(new_arr) > 0:
                node_chunks[nt_typed].append(new_arr)
                seen_nt.update(new_arr.tolist())
                any_new = True
            next_frontier[nt_typed] = new_arr
        frontier_by_type = next_frontier
        if not any_new:
            break

    # Remap global node IDs per type to compact local indices (seeds remain 0..n_seeds-1)
    global_ids_by_type: dict[NodeType, np.ndarray] = {}
    sorted_g_by_type: dict[NodeType, tuple[np.ndarray, np.ndarray]] = {}
    for nt in ("transaction", "address"):
        nt_typed: NodeType = nt  # type: ignore[assignment]
        g_arr = (
            np.concatenate(node_chunks[nt_typed])
            if node_chunks[nt_typed]
            else np.empty(0, dtype=np.int32)
        )
        global_ids_by_type[nt_typed] = g_arr
        ord_g = np.argsort(g_arr)
        sorted_g_by_type[nt_typed] = (g_arr[ord_g], ord_g)

    edge_index_dict: dict[EdgeType, np.ndarray] = {}
    sampled_counts: dict[EdgeType, int] = {}
    for etype in canonical_rels:
        if not rel_src_parts[etype]:
            edge_index_dict[etype] = np.empty((2, 0), dtype=np.int64)
            sampled_counts[etype] = 0
            continue
        gs = np.concatenate(rel_src_parts[etype])
        gd = np.concatenate(rel_dst_parts[etype])
        # Deduplicate (gs, gd) in case overlapping hops expanded the same pair
        keys = (gs.astype(np.int64) << 32) | (gd.astype(np.int64) & 0xFFFFFFFF)
        _, uidx = np.unique(keys, return_index=True)
        gs = gs[uidx]
        gd = gd[uidx]
        s_sorted, s_ord = sorted_g_by_type[etype[0]]
        d_sorted, d_ord = sorted_g_by_type[etype[2]]
        ls = s_ord[np.searchsorted(s_sorted, gs)].astype(np.int64)
        ld = d_ord[np.searchsorted(d_sorted, gd)].astype(np.int64)
        edge_index_dict[etype] = np.vstack([ls, ld])
        sampled_counts[etype] = len(ls)

    return SampledHeteroSubgraph(
        target_node_type=target_node_type,
        num_seed_targets=n_seeds,
        global_node_ids_by_type=global_ids_by_type,
        edge_index_dict=edge_index_dict,
        cutoff=cutoff,
        temporal_mode=temporal_mode,
        fanout_policy=fanout_policy,
        per_relation_sampled_counts=sampled_counts,
    )


def prebuild_exact_hetero_val_subgraphs(
    *,
    store: HeteroTemporalGraphStore,
    target_node_type: NodeType,
    val_labeled_mask: np.ndarray,
    edge_types: tuple[EdgeType, ...],
    train_end: int = 29,
    val_end: int = 34,
    temporal_mode: TemporalMode = "cumulative_prefix",
) -> dict[int, tuple[np.ndarray, SampledHeteroSubgraph]]:
    """Prebuild exact untruncated 2-hop validation dependency subgraphs for steps ``30..34``."""
    nfs = store.node_first_step_by_type[target_node_type]
    unbounded = (10**9, 10**9)
    out: dict[int, tuple[np.ndarray, SampledHeteroSubgraph]] = {}
    for cutoff in range(train_end + 1, val_end + 1):
        step_targets = np.flatnonzero(val_labeled_mask & (nfs == cutoff)).astype(np.int32)
        if len(step_targets) == 0:
            continue
        sub = sample_k_hop_hetero_subgraph(
            store=store,
            target_node_type=target_node_type,
            seed_targets=step_targets,
            edge_types=edge_types,
            cutoff=cutoff,
            fanouts=unbounded,
            fanout_policy="per_relation",
            temporal_mode=temporal_mode,
            seed=0,
            epoch=0,
        )
        out[cutoff] = (step_targets, sub)
    return out


__all__ = [
    "ALL_HETERO_RELATIONS",
    "PROJECTED_ADDR_RELATIONS",
    "SUPPORTED_FANOUT_POLICIES",
    "SUPPORTED_TEMPORAL_MODES",
    "FanoutPolicy",
    "HeteroTemporalGraphStore",
    "SampledHeteroSubgraph",
    "TemporalMode",
    "TypedTemporalCSR",
    "build_hetero_temporal_graph_store",
    "prebuild_exact_hetero_val_subgraphs",
    "sample_k_hop_hetero_subgraph",
]
