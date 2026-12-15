"""Homogeneous transaction & address graph builders and prefix-invariant temporal sampler (Milestone 4.3).

Supports three explicitly separated graph construction policies:
1. ``transaction_step_close``: Original directed ``txs_edgelist.csv`` partition-isolated into
   Train (``1..29``) and Validation (``30..34``) with zero cross-step edges.
2. ``released_addr_addr_archival`` (Policy A for A1): Deduplicated, self-loop-removed,
   partition-isolated induced subgraphs of untimestamped ``AddrAddr_edgelist.csv``.
   Explicitly archival (NOT a temporal graph).
3. ``timestamped_addr_projection`` (Policy B for A2): Directed ``input_address -> output_address``
   projection derived strictly from ``AddrTx_edgelist.csv``, ``TxAddr_edgelist.csv``, and
   verified transaction ``Time step``. Collapses duplicate directed pairs to their earliest
   observed time step ``first_edge_step = min(t)`` so every cutoff view ``G_{<= c}`` is
   mathematically prefix-invariant under appended future transactions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset
from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_ADDR_INTERACTS_ADDR,
    REL_TX_OUTPUT_TO_ADDR,
    REL_TX_SPENDS_TO_TX,
)
from cryptoguard.data.elliptic_pp.splits import build_address_split, build_transaction_split


def _hash_edge_arrays(src: np.ndarray, dst: np.ndarray, ts: np.ndarray | None = None) -> str:
    """Deterministic SHA-256 fingerprint of canonical sorted edge arrays."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(src, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(dst, dtype=np.int32).tobytes())
    if ts is not None:
        h.update(np.ascontiguousarray(ts, dtype=np.int16).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class TemporalCSRGraph:
    """CPU CSR adjacency grouped by target node and sorted ascending by ``(edge_ts, neighbor)``.

    For an edge ``u -> v`` at time ``t``, storing ``u`` in target ``v``'s row enables O(log deg)
    prefix-invariant slicing ``edge_ts <= cutoff`` for incoming message passing.
    """

    num_nodes: int
    indptr: np.ndarray  # int64, shape (num_nodes + 1,)
    neighbors: np.ndarray  # int32, shape (E,)
    edge_ts: np.ndarray  # int16, shape (E,)
    node_first_step: np.ndarray  # int16, shape (num_nodes,)
    direction: str  # "incoming" or "outgoing"

    @property
    def num_edges(self) -> int:
        return len(self.neighbors)

    @classmethod
    def from_directed_edges(
        cls,
        *,
        num_nodes: int,
        src: np.ndarray,
        dst: np.ndarray,
        edge_ts: np.ndarray,
        node_first_step: np.ndarray,
        direction: str = "incoming",
    ) -> TemporalCSRGraph:
        """Build a CSR keyed by destination node (``incoming``) or source node (``outgoing``).

        In both cases, ``neighbors`` holds the message sender node ID for the keyed target node,
        sorted lexicographically by ``(target, edge_ts, sender)`` for strict determinism and
        prefix invariance.
        """
        s = np.asarray(src, dtype=np.int32)
        d = np.asarray(dst, dtype=np.int32)
        t = np.asarray(edge_ts, dtype=np.int16)
        nfs = np.asarray(node_first_step, dtype=np.int16)

        if direction == "incoming":
            target, sender = d, s
        elif direction == "outgoing":
            # Outgoing neighborhood of u consists of v where original edge is u -> v
            target, sender = s, d
        else:
            raise ValueError(
                f"Unsupported CSR direction {direction!r}; expected incoming/outgoing."
            )

        if len(target) == 0:
            return cls(
                num_nodes=num_nodes,
                indptr=np.zeros(num_nodes + 1, dtype=np.int64),
                neighbors=np.empty(0, dtype=np.int32),
                edge_ts=np.empty(0, dtype=np.int16),
                node_first_step=nfs.copy(),
                direction=direction,
            )

        # Sort by (target, edge_ts, sender) using lexsort (last key is primary)
        order = np.lexsort((sender, t, target))
        t_sorted = target[order]
        n_sorted = sender[order]
        ts_sorted = t[order]

        counts = np.bincount(t_sorted, minlength=num_nodes).astype(np.int64)
        indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])

        return cls(
            num_nodes=num_nodes,
            indptr=indptr,
            neighbors=np.ascontiguousarray(n_sorted, dtype=np.int32),
            edge_ts=np.ascontiguousarray(ts_sorted, dtype=np.int16),
            node_first_step=nfs.copy(),
            direction=direction,
        )

    def materialize_cutoff_edge_index(self, cutoff: int) -> np.ndarray:
        """Return exact ``(2, E_c)`` ``int64`` PyG ``[sender, target]`` edges with ``ts <= cutoff``."""
        if self.num_edges == 0:
            return np.empty((2, 0), dtype=np.int64)
        # Reconstruct target array from indptr
        deg = np.diff(self.indptr)
        targets = np.repeat(np.arange(self.num_nodes, dtype=np.int32), deg)
        mask = (
            (self.edge_ts <= cutoff)
            & (self.node_first_step[targets] <= cutoff)
            & (self.node_first_step[self.neighbors] <= cutoff)
        )
        senders = self.neighbors[mask].astype(np.int64, copy=False)
        dsts = targets[mask].astype(np.int64, copy=False)
        return np.vstack([senders, dsts])


@dataclass(frozen=True)
class SampledSubgraph:
    """Compact remapped 2-hop subgraph for mini-batch GNN training/inference.

    The seed targets always occupy local indices ``0 .. num_seed_targets - 1``.
    """

    global_node_ids: np.ndarray  # int32, shape (N_sub,)
    num_seed_targets: int
    edge_index_in: np.ndarray  # int64, shape (2, E_in_sub), [sender_local, target_local]
    edge_index_out: np.ndarray | None  # int64, shape (2, E_out_sub) if dual-direction
    cutoff: int


def _sample_one_hop_from_csr(
    csr: TemporalCSRGraph,
    frontier: np.ndarray,
    *,
    cutoff: int,
    fanout: int,
    seed: int,
    epoch: int,
    layer: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to ``fanout`` historical neighbors per node in ``frontier`` at ``ts <= cutoff``.

    Guaranteed sampling-prefix-invariant:
    - Each node's permitted slice ``[lo : hi]`` contains ONLY edges with ``edge_ts <= cutoff``
      sorted deterministically by ``(edge_ts, neighbor_id)``.
    - If ``deg <= fanout``, all ``deg`` neighbors are kept deterministically (zero RNG).
    - If ``deg > fanout``, sampling uses a per-node ``PCG64`` generator seeded purely by
      ``(seed, epoch, layer, int(node_id), cutoff, direction_tag)``, completely independent of
      any future nodes/edges (``ts > cutoff``) or other batch elements.
    """
    if len(frontier) == 0 or fanout <= 0 or csr.num_edges == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    dir_tag = 1 if csr.direction == "incoming" else 2
    indptr = csr.indptr
    neighbors = csr.neighbors
    edge_ts = csr.edge_ts
    nfs = csr.node_first_step

    f_arr = np.asarray(frontier, dtype=np.int32)
    los = indptr[f_arr]
    his_all = indptr[f_arr + 1]
    nonempty = his_all > los
    if not np.any(nonempty):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    f_ne = f_arr[nonempty]
    los_ne = los[nonempty]
    his_all_ne = his_all[nonempty]

    # Fast vectorized cutoff upper-bound: only search rows whose last edge exceeds cutoff
    his_ne = his_all_ne.copy()
    needs_bsearch = edge_ts[his_all_ne - 1] > cutoff
    if np.any(needs_bsearch):
        bs_idx = np.flatnonzero(needs_bsearch)
        for idx in bs_idx.tolist():
            lo_i = int(los_ne[idx])
            hi_i = int(his_all_ne[idx])
            his_ne[idx] = lo_i + int(np.searchsorted(edge_ts[lo_i:hi_i], cutoff, side="right"))

    degs = his_ne - los_ne
    valid = degs > 0
    if not np.any(valid):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    f_v = f_ne[valid]
    los_v = los_ne[valid]
    degs_v = degs[valid]

    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []

    # 1. Fully vectorized exact gather for all nodes with 0 < deg <= fanout (>95% of nodes!)
    small_mask = degs_v <= fanout
    if np.any(small_mask):
        f_sm = f_v[small_mask]
        los_sm = los_v[small_mask]
        degs_sm = degs_v[small_mask]
        total_sm = int(np.sum(degs_sm))
        # Build flat CSR positions in O(total_sm) vectorized NumPy
        starts_rep = np.repeat(los_sm, degs_sm)
        cum = np.cumsum(degs_sm)
        group_offsets = np.repeat(cum - degs_sm, degs_sm)
        flat_pos = starts_rep + (np.arange(total_sm, dtype=np.int64) - group_offsets)
        s_sm = neighbors[flat_pos]
        d_sm = np.repeat(f_sm, degs_sm)
        # Defensive check for context node first_seen_step <= cutoff
        if np.any(nfs[s_sm] > cutoff):
            keep_sm = nfs[s_sm] <= cutoff
            s_sm = s_sm[keep_sm]
            d_sm = d_sm[keep_sm]
        if len(s_sm) > 0:
            src_chunks.append(s_sm)
            dst_chunks.append(d_sm)

    # 2. Deterministic per-node prefix-invariant sampling ONLY for high-degree nodes (deg > fanout)
    if not np.all(small_mask):
        big_idx = np.flatnonzero(~small_mask)
        for idx in big_idx.tolist():
            u = int(f_v[idx])
            lo_i = int(los_v[idx])
            deg_i = int(degs_v[idx])
            cand = neighbors[lo_i : lo_i + deg_i]
            if np.any(nfs[cand] > cutoff):
                cand = cand[nfs[cand] <= cutoff]
            deg_eff = len(cand)
            if deg_eff == 0:
                continue
            if deg_eff <= fanout:
                chosen = cand
            else:
                rng = np.random.Generator(np.random.PCG64([seed, epoch, layer, u, cutoff, dir_tag]))
                picks = rng.choice(deg_eff, size=fanout, replace=False)
                picks.sort()
                chosen = cand[picks]
            src_chunks.append(chosen)
            dst_chunks.append(np.full(len(chosen), u, dtype=np.int32))

    if not src_chunks:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(src_chunks), np.concatenate(dst_chunks)


def sample_k_hop_temporal_subgraph(
    *,
    seed_targets: np.ndarray,
    cutoff: int,
    csr_in: TemporalCSRGraph,
    csr_out: TemporalCSRGraph | None = None,
    fanouts: tuple[int, ...] = (15, 10),
    seed: int = 42,
    epoch: int = 0,
) -> SampledSubgraph:
    """Deterministically sample a k-hop historical subgraph strictly respecting ``cutoff``.

    For 2-layer GNNs (``fanouts=(f1, f2)``):
    - Hop 0 samples ``f1`` historical neighbors of ``seed_targets``.
    - Hop 1 samples ``f2`` historical neighbors of all newly discovered 1-hop nodes
      (and ``seed_targets`` if needed by layer-1 message passing).
    - All sampled edges from both hops are included in the compact remapped subgraph so
      standard 2-layer PyG ``forward(x_sub, edge_index_sub)`` computes exact 2-hop messages
      strictly inside ``G_{<= cutoff}``.
    """
    seeds = np.asarray(seed_targets, dtype=np.int32)
    n_seeds = len(seeds)
    if n_seeds == 0:
        empty_ei = np.empty((2, 0), dtype=np.int64)
        return SampledSubgraph(
            global_node_ids=np.empty(0, dtype=np.int32),
            num_seed_targets=0,
            edge_index_in=empty_ei,
            edge_index_out=empty_ei if csr_out is not None else None,
            cutoff=cutoff,
        )

    # Preserve seed ordering at local positions 0..n_seeds-1
    node_list: list[np.ndarray] = [seeds]
    seen_set = set(seeds.tolist())
    frontier = seeds

    in_src_all: list[np.ndarray] = []
    in_dst_all: list[np.ndarray] = []
    out_src_all: list[np.ndarray] = []
    out_dst_all: list[np.ndarray] = []

    for layer_idx, fanout in enumerate(fanouts):
        # Deduplicate frontier in deterministic order while preserving order
        s_in, d_in = _sample_one_hop_from_csr(
            csr_in,
            frontier,
            cutoff=cutoff,
            fanout=fanout,
            seed=seed,
            epoch=epoch,
            layer=layer_idx,
        )
        if len(s_in) > 0:
            in_src_all.append(s_in)
            in_dst_all.append(d_in)

        new_candidates = [s_in] if len(s_in) > 0 else []
        if csr_out is not None:
            s_out, d_out = _sample_one_hop_from_csr(
                csr_out,
                frontier,
                cutoff=cutoff,
                fanout=fanout,
                seed=seed,
                epoch=epoch,
                layer=layer_idx,
            )
            if len(s_out) > 0:
                out_src_all.append(s_out)
                out_dst_all.append(d_out)
                new_candidates.append(s_out)

        if not new_candidates:
            break
        cand_concat = np.unique(np.concatenate(new_candidates))
        next_new = np.array([n for n in cand_concat.tolist() if n not in seen_set], dtype=np.int32)
        if len(next_new) > 0:
            node_list.append(next_new)
            seen_set.update(next_new.tolist())
        # Next layer expands newly discovered neighbors (seeds already expanded in hop 0)
        frontier = next_new
        if len(frontier) == 0:
            break

    global_nodes = np.concatenate(node_list)
    # Build fast global -> local mapping via sorted searchsorted
    sort_ord = np.argsort(global_nodes)
    sorted_globals = global_nodes[sort_ord]

    def _remap(src_parts: list[np.ndarray], dst_parts: list[np.ndarray]) -> np.ndarray:
        if not src_parts:
            return np.empty((2, 0), dtype=np.int64)
        gs = np.concatenate(src_parts)
        gd = np.concatenate(dst_parts)
        # Deduplicate (gs, gd) in case multiple hops touched the same pair
        keys = (gs.astype(np.int64) << 32) | (gd.astype(np.int64) & 0xFFFFFFFF)
        _, uidx = np.unique(keys, return_index=True)
        gs = gs[uidx]
        gd = gd[uidx]
        ls = sort_ord[np.searchsorted(sorted_globals, gs)].astype(np.int64)
        ld = sort_ord[np.searchsorted(sorted_globals, gd)].astype(np.int64)
        return np.vstack([ls, ld])

    ei_in = _remap(in_src_all, in_dst_all)
    ei_out = _remap(out_src_all, out_dst_all) if csr_out is not None else None

    return SampledSubgraph(
        global_node_ids=global_nodes,
        num_seed_targets=n_seeds,
        edge_index_in=ei_in,
        edge_index_out=ei_out,
        cutoff=cutoff,
    )


@dataclass(frozen=True)
class PartitionedHomogeneousGraph:
    """Partition-isolated Train (1..29) and Validation (30..34) homogeneous graphs (T4 or A1)."""

    graph_policy: str
    num_total_nodes: int
    train_node_indices: np.ndarray  # global indices of train partition nodes
    val_node_indices: np.ndarray  # global indices of val partition nodes
    train_edge_index_in: np.ndarray  # local 0..N_tr-1, [src, dst]
    train_edge_index_out: np.ndarray  # local 0..N_tr-1, [dst, src]
    val_edge_index_in: np.ndarray  # local 0..N_va-1, [src, dst]
    val_edge_index_out: np.ndarray  # local 0..N_va-1, [dst, src]
    train_csr_in: TemporalCSRGraph | None
    train_csr_out: TemporalCSRGraph | None
    manifest: dict[str, Any]


def build_tx_homogeneous_graphs(
    dataset: EllipticPlusPlusDataset,
    *,
    train_end: int = 29,
    val_end: int = 34,
) -> PartitionedHomogeneousGraph:
    """Build partition-isolated transaction homogeneous graphs (``transaction_step_close``)."""
    tx = dataset.transactions
    rel = dataset.relations[REL_TX_SPENDS_TO_TX]
    split = build_transaction_split(tx, train_end=train_end, val_end=val_end)

    src_t = tx.time_step[rel.src]
    dst_t = tx.time_step[rel.dst]
    cross_step = int(np.sum(src_t != dst_t))
    if cross_step != 0:
        raise ValueError(f"Expected 0 cross-time-step tx edges, found {cross_step}.")

    def _induce(node_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_nodes = np.flatnonzero(node_mask).astype(np.int32)
        g2l = np.full(tx.num_nodes, -1, dtype=np.int32)
        g2l[g_nodes] = np.arange(len(g_nodes), dtype=np.int32)
        keep = node_mask[rel.src] & node_mask[rel.dst] & (rel.src != rel.dst)
        ls = g2l[rel.src[keep]].astype(np.int64)
        ld = g2l[rel.dst[keep]].astype(np.int64)
        ei_in = np.vstack([ls, ld])
        ei_out = np.vstack([ld, ls])
        return g_nodes, ei_in, ei_out

    tr_nodes, tr_in, tr_out = _induce(split.train_time)
    va_nodes, va_in, va_out = _induce(split.val_time)

    manifest = {
        "graph_policy": "transaction_step_close",
        "source_relation": "transaction__spends_to__transaction",
        "total_nodes": tx.num_nodes,
        "total_raw_edges": rel.num_edges,
        "cross_step_edges": cross_step,
        "self_loops_removed": int(np.sum(rel.src == rel.dst)),
        "train_nodes": len(tr_nodes),
        "train_edges": int(tr_in.shape[1]),
        "val_nodes": len(va_nodes),
        "val_edges": int(va_in.shape[1]),
        "train_edge_sha256": _hash_edge_arrays(tr_in[0], tr_in[1]),
        "val_edge_sha256": _hash_edge_arrays(va_in[0], va_in[1]),
        "temporal_semantics": "step_close_partition_isolated_no_within_step_order",
    }

    return PartitionedHomogeneousGraph(
        graph_policy="transaction_step_close",
        num_total_nodes=tx.num_nodes,
        train_node_indices=tr_nodes,
        val_node_indices=va_nodes,
        train_edge_index_in=tr_in,
        train_edge_index_out=tr_out,
        val_edge_index_in=va_in,
        val_edge_index_out=va_out,
        train_csr_in=None,
        train_csr_out=None,
        manifest=manifest,
    )


def build_addr_archival_graphs(
    dataset: EllipticPlusPlusDataset,
    *,
    train_end: int = 29,
    val_end: int = 34,
) -> PartitionedHomogeneousGraph:
    """Build Policy A (``released_addr_addr_archival``): partition-isolated induced subgraphs.

    Deduplicates directed edges, removes raw self-loops, and strictly isolates Train (``1..29``)
    from Validation (``30..34``) and Held-out (``35..49``). Explicitly archival (NOT temporal).
    """
    if REL_ADDR_INTERACTS_ADDR not in dataset.relations:
        raise ValueError(
            "REL_ADDR_INTERACTS_ADDR is required for released_addr_addr_archival; "
            "load dataset with load_addr_addr=True."
        )
    addr = dataset.addresses
    aa = dataset.relations[REL_ADDR_INTERACTS_ADDR]
    split = build_address_split(
        addr,
        dataset.address_time,
        protocol="first_appearance_cohort",
        train_end=train_end,
        val_end=val_end,
    )

    raw_edges = aa.num_edges
    raw_self_loops = int(np.sum(aa.src == aa.dst))
    # Deduplicate directed pairs (src, dst) and remove self-loops
    keys = (aa.src.astype(np.int64) << 32) | (aa.dst.astype(np.int64) & 0xFFFFFFFF)
    _, uidx = np.unique(keys, return_index=True)
    raw_dups = int(raw_edges - len(uidx))
    u_src = aa.src[uidx]
    u_dst = aa.dst[uidx]
    no_sl = u_src != u_dst
    c_src = u_src[no_sl]
    c_dst = u_dst[no_sl]

    tr_mask = split.masks.train_time
    va_mask = split.masks.val_time

    def _induce(node_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_nodes = np.flatnonzero(node_mask).astype(np.int32)
        g2l = np.full(addr.num_nodes, -1, dtype=np.int32)
        g2l[g_nodes] = np.arange(len(g_nodes), dtype=np.int32)
        keep = node_mask[c_src] & node_mask[c_dst]
        ls = g2l[c_src[keep]].astype(np.int64)
        ld = g2l[c_dst[keep]].astype(np.int64)
        return g_nodes, np.vstack([ls, ld]), np.vstack([ld, ls])

    tr_nodes, tr_in, tr_out = _induce(tr_mask)
    va_nodes, va_in, va_out = _induce(va_mask)

    # Build CPU CSR on Train induced subgraph for deterministic mini-batch neighbor sampling
    # Assign uniform dummy timestamp 1 inside train induced subgraph (archival untimestamped)
    tr_ts_dummy = np.ones(tr_in.shape[1], dtype=np.int16)
    tr_nfs_dummy = np.ones(len(tr_nodes), dtype=np.int16)
    tr_csr_in = TemporalCSRGraph.from_directed_edges(
        num_nodes=len(tr_nodes),
        src=tr_in[0].astype(np.int32),
        dst=tr_in[1].astype(np.int32),
        edge_ts=tr_ts_dummy,
        node_first_step=tr_nfs_dummy,
        direction="incoming",
    )
    tr_csr_out = TemporalCSRGraph.from_directed_edges(
        num_nodes=len(tr_nodes),
        src=tr_in[0].astype(np.int32),
        dst=tr_in[1].astype(np.int32),
        edge_ts=tr_ts_dummy,
        node_first_step=tr_nfs_dummy,
        direction="outgoing",
    )

    cross_tr_va = int(np.sum((tr_mask[c_src] & va_mask[c_dst]) | (va_mask[c_src] & tr_mask[c_dst])))
    manifest = {
        "graph_policy": "released_addr_addr_archival",
        "source_relation": "address__interacts_with__address",
        "is_temporal_graph": False,
        "total_unique_addresses": addr.num_nodes,
        "raw_edges": raw_edges,
        "raw_self_loops": raw_self_loops,
        "raw_duplicate_directed_edges": raw_dups,
        "clean_unique_no_selfloop_edges": len(c_src),
        "train_induced_nodes": len(tr_nodes),
        "train_induced_edges": int(tr_in.shape[1]),
        "val_induced_nodes": len(va_nodes),
        "val_induced_edges": int(va_in.shape[1]),
        "dropped_train_val_cross_edges": cross_tr_va,
        "duplicate_policy": "collapsed_unique_directed_pairs",
        "self_loop_policy": "raw_self_loops_removed_model_adds_architectural_loops_if_applicable",
        "train_edge_sha256": _hash_edge_arrays(tr_in[0], tr_in[1]),
        "val_edge_sha256": _hash_edge_arrays(va_in[0], va_in[1]),
        "caveat": (
            "Partition isolation prevents train->val message passing, but released AddrAddr "
            "edges lack timestamps and reflect whole-window archival interactions."
        ),
    }

    return PartitionedHomogeneousGraph(
        graph_policy="released_addr_addr_archival",
        num_total_nodes=addr.num_nodes,
        train_node_indices=tr_nodes,
        val_node_indices=va_nodes,
        train_edge_index_in=tr_in,
        train_edge_index_out=tr_out,
        val_edge_index_in=va_in,
        val_edge_index_out=va_out,
        train_csr_in=tr_csr_in,
        train_csr_out=tr_csr_out,
        manifest=manifest,
    )


@dataclass(frozen=True)
class ProjectedAddressGraph:
    """Policy B (``timestamped_addr_projection``): cutoff-consistent directed address graph."""

    graph_policy: str
    num_addresses: int
    csr_in: TemporalCSRGraph
    csr_out: TemporalCSRGraph
    edge_src: np.ndarray  # int32, deduplicated (src, dst) with earliest timestamp
    edge_dst: np.ndarray  # int32
    edge_first_step: np.ndarray  # int16
    manifest: dict[str, Any]


def project_timestamped_addr_edges(
    dataset: EllipticPlusPlusDataset,
    *,
    max_time_step: int = 34,
    max_edges_per_tx: int | None = None,
    seed: int = 42,
) -> ProjectedAddressGraph:
    """Project directed ``input_address -> output_address`` edges from ``AddrTx`` & ``TxAddr``.

    Strict temporal & prefix-invariance guarantees:
    1. Strictly excludes untimestamped ``AddrAddr_edgelist.csv``.
    2. Only processes transactions with ``tx_time_step <= max_time_step`` (held-out ``>= 35``
       is never materialized when ``max_time_step=34``).
    3. For each transaction ``t``:
       - Takes unique sorted ``in_addrs`` (from ``AddrTx``) and unique sorted ``out_addrs``
         (from ``TxAddr``).
       - If ``max_edges_per_tx is None`` or ``n_in * n_out <= max_edges_per_tx``, emits the
         full Cartesian product ``in_addrs x out_addrs`` tagged with ``tx_time_step[t]``.
       - If bounded (``max_edges_per_tx`` exceeded), deterministically samples
         ``max_edges_per_tx`` pairs without replacement using ``PCG64([seed, int(tx_id)])``,
         depending ONLY on transaction ``t``'s own sorted addresses (100% prefix-invariant,
         zero label usage, zero future-dependent probabilities).
    4. Removes self-loops (``u == v``) and collapses duplicate directed pairs ``(u, v)`` across
       transactions to their **earliest** observed time step ``first_edge_step = min(t)``.
       Mathematical guarantee: ``(u, v)`` appears in ``G_{<= c}`` iff ``min(t) <= c``, making
       every cutoff graph ``G_{<= c}`` strictly invariant to appended future transactions.
    """
    tx = dataset.transactions
    addr = dataset.addresses
    at_rel = dataset.relations[REL_ADDR_INPUT_TO_TX]  # src=addr, dst=tx
    ta_rel = dataset.relations[REL_TX_OUTPUT_TO_ADDR]  # src=tx, dst=addr

    if at_rel.time_step is None or ta_rel.time_step is None:
        raise ValueError("AddrTx and TxAddr must carry verified transaction timestamps.")

    # Filter incidence edges strictly to tx_time_step <= max_time_step
    at_keep = at_rel.time_step <= max_time_step
    ta_keep = ta_rel.time_step <= max_time_step

    # Group unique input addresses per tx and unique output addresses per tx
    at_tx = at_rel.dst[at_keep].astype(np.int32, copy=False)
    at_ad = at_rel.src[at_keep].astype(np.int32, copy=False)
    ta_tx = ta_rel.src[ta_keep].astype(np.int32, copy=False)
    ta_ad = ta_rel.dst[ta_keep].astype(np.int32, copy=False)

    # Deduplicate (tx, addr) pairs sorted by (tx, addr)
    if len(at_tx) > 0:
        k_in = (at_tx.astype(np.int64) << 32) | (at_ad.astype(np.int64) & 0xFFFFFFFF)
        k_in = np.unique(k_in)
        at_tx_u = (k_in >> 32).astype(np.int32)
        at_ad_u = (k_in & 0xFFFFFFFF).astype(np.int32)
    else:
        at_tx_u = np.empty(0, dtype=np.int32)
        at_ad_u = np.empty(0, dtype=np.int32)

    if len(ta_tx) > 0:
        k_out = (ta_tx.astype(np.int64) << 32) | (ta_ad.astype(np.int64) & 0xFFFFFFFF)
        k_out = np.unique(k_out)
        ta_tx_u = (k_out >> 32).astype(np.int32)
        ta_ad_u = (k_out & 0xFFFFFFFF).astype(np.int32)
    else:
        ta_tx_u = np.empty(0, dtype=np.int32)
        ta_ad_u = np.empty(0, dtype=np.int32)

    n_tx = tx.num_nodes
    in_counts = np.bincount(at_tx_u, minlength=n_tx).astype(np.int64)
    out_counts = np.bincount(ta_tx_u, minlength=n_tx).astype(np.int64)
    in_ptr = np.zeros(n_tx + 1, dtype=np.int64)
    out_ptr = np.zeros(n_tx + 1, dtype=np.int64)
    np.cumsum(in_counts, out=in_ptr[1:])
    np.cumsum(out_counts, out=out_ptr[1:])

    e_prod = in_counts * out_counts
    active_txs = np.flatnonzero(e_prod > 0)
    total_raw_projected_pairs = int(np.sum(e_prod[active_txs]))

    # Fast vectorized path for transactions not exceeding max_edges_per_tx
    if max_edges_per_tx is None:
        small_txs = active_txs
        capped_txs = np.empty(0, dtype=np.int64)
    else:
        small_mask = e_prod[active_txs] <= max_edges_per_tx
        small_txs = active_txs[small_mask]
        capped_txs = active_txs[~small_mask]

    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []

    # Vectorized expansion for uncapped transactions (grouped cleanly in chunks)
    if len(small_txs) > 0:
        # Build flat pairs for small_txs using repeat/tile per tx
        # For 200k txs with small degrees, a tight preallocated buffer is ~0.15s in NumPy!
        n_small_edges = int(np.sum(e_prod[small_txs]))
        s_buf = np.empty(n_small_edges, dtype=np.int32)
        d_buf = np.empty(n_small_edges, dtype=np.int32)
        t_buf = np.empty(n_small_edges, dtype=np.int16)
        pos = 0
        tx_ts_arr = tx.time_step
        for t_idx in small_txs.tolist():
            a_in = at_ad_u[in_ptr[t_idx] : in_ptr[t_idx + 1]]
            a_out = ta_ad_u[out_ptr[t_idx] : out_ptr[t_idx + 1]]
            ni = len(a_in)
            no = len(a_out)
            k = ni * no
            if ni == 1:
                s_buf[pos : pos + k] = a_in[0]
                d_buf[pos : pos + k] = a_out
            elif no == 1:
                s_buf[pos : pos + k] = a_in
                d_buf[pos : pos + k] = a_out[0]
            else:
                s_buf[pos : pos + k] = np.repeat(a_in, no)
                d_buf[pos : pos + k] = np.tile(a_out, ni)
            t_buf[pos : pos + k] = tx_ts_arr[t_idx]
            pos += k
        src_chunks.append(s_buf)
        dst_chunks.append(d_buf)
        ts_chunks.append(t_buf)

    discarded_pairs = 0
    if len(capped_txs) > 0:
        assert max_edges_per_tx is not None
        tx_ids_arr = tx.tx_ids
        tx_ts_arr = tx.time_step
        for t_idx in capped_txs.tolist():
            a_in = at_ad_u[in_ptr[t_idx] : in_ptr[t_idx + 1]]
            a_out = ta_ad_u[out_ptr[t_idx] : out_ptr[t_idx + 1]]
            ni = len(a_in)
            no = len(a_out)
            total_k = ni * no
            discarded_pairs += total_k - max_edges_per_tx
            # Deterministic per-tx seed using stable original txId (100% prefix invariant!)
            rng = np.random.Generator(np.random.PCG64([seed, int(tx_ids_arr[t_idx])]))
            flat_picks = rng.choice(total_k, size=max_edges_per_tx, replace=False)
            flat_picks.sort()
            src_chunks.append(a_in[flat_picks // no])
            dst_chunks.append(a_out[flat_picks % no])
            ts_chunks.append(np.full(max_edges_per_tx, tx_ts_arr[t_idx], dtype=np.int16))

    if src_chunks:
        raw_s = np.concatenate(src_chunks)
        raw_d = np.concatenate(dst_chunks)
        raw_t = np.concatenate(ts_chunks)
    else:
        raw_s = np.empty(0, dtype=np.int32)
        raw_d = np.empty(0, dtype=np.int32)
        raw_t = np.empty(0, dtype=np.int16)

    # Remove self-loops (u == v)
    non_sl = raw_s != raw_d
    self_loops_removed = int(len(raw_s) - np.sum(non_sl))
    raw_s = raw_s[non_sl]
    raw_d = raw_d[non_sl]
    raw_t = raw_t[non_sl]

    # Collapse duplicate directed pairs (u, v) to their EARLIEST observed time step min(t)
    if len(raw_s) > 0:
        # Sort by (pair_key, raw_t) so first occurrence of each pair_key has min(t)!
        pair_keys = (raw_s.astype(np.int64) << 32) | (raw_d.astype(np.int64) & 0xFFFFFFFF)
        ord_pt = np.lexsort((raw_t, pair_keys))
        pk_sorted = pair_keys[ord_pt]
        first_mask = np.ones(len(pk_sorted), dtype=bool)
        if len(pk_sorted) > 1:
            first_mask[1:] = pk_sorted[1:] != pk_sorted[:-1]
        keep_ord = ord_pt[first_mask]
        c_src = raw_s[keep_ord]
        c_dst = raw_d[keep_ord]
        c_ts = raw_t[keep_ord]
        duplicate_pairs_collapsed = int(len(raw_s) - len(c_src))
    else:
        c_src = np.empty(0, dtype=np.int32)
        c_dst = np.empty(0, dtype=np.int32)
        c_ts = np.empty(0, dtype=np.int16)
        duplicate_pairs_collapsed = 0

    # Defensive check: every projected edge's endpoints must have first_seen_step <= edge_ts
    if len(c_src) > 0 and (
        np.any(addr.first_seen_step[c_src] > c_ts) or np.any(addr.first_seen_step[c_dst] > c_ts)
    ):
        raise ValueError(
            "Temporal consistency violation: projected edge timestamp precedes endpoint first_seen_step."
        )

    csr_in = TemporalCSRGraph.from_directed_edges(
        num_nodes=addr.num_nodes,
        src=c_src,
        dst=c_dst,
        edge_ts=c_ts,
        node_first_step=addr.first_seen_step,
        direction="incoming",
    )
    csr_out = TemporalCSRGraph.from_directed_edges(
        num_nodes=addr.num_nodes,
        src=c_src,
        dst=c_dst,
        edge_ts=c_ts,
        node_first_step=addr.first_seen_step,
        direction="outgoing",
    )

    manifest = {
        "graph_policy": "timestamped_addr_projection",
        "max_time_step_materialized": int(max_time_step),
        "max_edges_per_tx": max_edges_per_tx,
        "projection_seed": int(seed),
        "active_transactions": len(active_txs),
        "capped_transactions": len(capped_txs),
        "total_raw_projected_pairs": total_raw_projected_pairs,
        "discarded_pairs_due_to_cap": int(discarded_pairs),
        "self_loops_removed": self_loops_removed,
        "duplicate_pairs_collapsed_to_earliest_step": duplicate_pairs_collapsed,
        "effective_unique_directed_edges": len(c_src),
        "edges_train_1_29": int(np.sum(c_ts <= 29)) if len(c_ts) > 0 else 0,
        "edges_val_30_34": int(np.sum((c_ts >= 30) & (c_ts <= 34))) if len(c_ts) > 0 else 0,
        "edge_sha256": _hash_edge_arrays(c_src, c_dst, c_ts),
        "caveat": (
            "Projected input_address -> output_address co-occurrence relationships tagged with "
            "discrete transaction Time step; NOT verified pairwise Bitcoin value flows and NOT "
            "transaction-arrival timestamps."
        ),
    }

    return ProjectedAddressGraph(
        graph_policy="timestamped_addr_projection",
        num_addresses=addr.num_nodes,
        csr_in=csr_in,
        csr_out=csr_out,
        edge_src=c_src,
        edge_dst=c_dst,
        edge_first_step=c_ts,
        manifest=manifest,
    )


__all__ = [
    "PartitionedHomogeneousGraph",
    "ProjectedAddressGraph",
    "SampledSubgraph",
    "TemporalCSRGraph",
    "build_addr_archival_graphs",
    "build_tx_homogeneous_graphs",
    "project_timestamped_addr_edges",
    "sample_k_hop_temporal_subgraph",
]
