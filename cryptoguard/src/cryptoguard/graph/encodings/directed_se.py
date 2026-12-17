"""Directed Structural Encoding (DSE) via iterative sparse walk counts (Milestone 4.3.2).

Standard closed-walk structural encoding uses ``diag(A^k)`` (CS224W Lecture 07), which is
identically zero for every ``k >= 1`` on a directed acyclic graph (DAG) such as the Bitcoin
transaction spend graph. Directed Structural Encoding replaces degenerate closed-walk counts
with directional k-hop walk counts computed via iterative sparse matrix-vector multiplication:

For adjacency convention ``A[u, v] = 1`` when directed edge ``u -> v`` exists:
- Incoming walks of length ``k`` ending at ``v``:   ``(A^T)^k @ 1``
- Outgoing walks of length ``k`` starting at ``u``: ``A^k @ 1``

Complexity is strictly ``O(k * (|V| + |E|))`` without ever materializing dense matrices or
explicit adjacency powers ``A^k``.

Conceptual distinction:
- **Walk counts** count every distinct directed sequence of ``k`` edges ``v_0 -> ... -> v_k``.
  On a DAG (no directed cycles), every directed walk is automatically a simple path, yet
  multiple distinct directed paths may share the same start and end vertices (so walk counts
  can exceed the number of unique ``k``-hop reachable nodes).
- **Simple-path counts** forbid repeated vertices (identical to walk counts on a DAG, smaller
  on cyclic graphs).
- **Unique reachable-node counts** count each ancestor/descendant at most once regardless of
  path multiplicity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class DirectedSEConfig:
    """Configuration for Directed Structural Encoding (DSE)."""

    max_hops: int = 3
    apply_log1p: bool = True
    remove_self_loops: bool = True
    deduplicate_edges: bool = True
    check_closed_walks: bool = True

    def __post_init__(self) -> None:
        if self.max_hops < 1:
            raise ValueError(f"max_hops must be >= 1, got {self.max_hops}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_hops": int(self.max_hops),
            "apply_log1p": bool(self.apply_log1p),
            "remove_self_loops": bool(self.remove_self_loops),
            "deduplicate_edges": bool(self.deduplicate_edges),
            "check_closed_walks": bool(self.check_closed_walks),
        }


@dataclass(frozen=True)
class DirectedSEResult:
    """Computed Directed Structural Encoding matrix and numerical/DAG diagnostics."""

    features: np.ndarray  # float32, shape (N, 2 * max_hops)
    feature_names: tuple[str, ...]
    raw_walk_counts: np.ndarray  # float64, shape (N, 2 * max_hops)
    dag_audit: dict[str, Any]
    diagnostics: dict[str, Any]


def _build_clean_directed_csr(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    remove_self_loops: bool = True,
    deduplicate_edges: bool = True,
) -> tuple[sp.csr_matrix, dict[str, int]]:
    """Build sparse binary CSR adjacency ``A`` where ``A[u, v] = 1`` for edge ``u -> v``."""
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}.")
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    if len(s) != len(d):
        raise ValueError(f"src and dst length mismatch: {len(s)} vs {len(d)}.")
    if len(s) > 0 and (
        int(s.min()) < 0
        or int(d.min()) < 0
        or int(s.max()) >= num_nodes
        or int(d.max()) >= num_nodes
    ):
        raise ValueError(f"Edge indices out of bounds for num_nodes={num_nodes}.")

    raw_edge_count = len(s)
    self_loops_removed = 0
    if remove_self_loops and len(s) > 0:
        keep = s != d
        self_loops_removed = int(len(s) - np.sum(keep))
        s = s[keep]
        d = d[keep]

    duplicates_removed = 0
    if deduplicate_edges and len(s) > 0:
        keys = (s << 32) | (d & 0xFFFFFFFF)
        _, uidx = np.unique(keys, return_index=True)
        duplicates_removed = int(len(s) - len(uidx))
        s = s[uidx]
        d = d[uidx]

    if len(s) == 0 or num_nodes == 0:
        adj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    else:
        data = np.ones(len(s), dtype=np.float64)
        adj = sp.csr_matrix((data, (s, d)), shape=(num_nodes, num_nodes), dtype=np.float64)
        if deduplicate_edges:
            adj.data[:] = 1.0

    edge_stats = {
        "raw_edges": raw_edge_count,
        "clean_edges": int(adj.nnz),
        "self_loops_removed": self_loops_removed,
        "duplicates_removed": duplicates_removed,
    }
    return adj, edge_stats


def _kahn_cycle_count(adj: sp.csr_matrix) -> tuple[bool, int]:
    """Verify DAG acyclicity via Kahn's algorithm in strict ``O(|V| + |E|)`` without matmuls."""
    num_nodes = int(adj.shape[0])
    if num_nodes == 0:
        return True, 0
    indeg = np.asarray(adj.sum(axis=0)).ravel().astype(np.int64)
    queue: deque[int] = deque(np.flatnonzero(indeg == 0).tolist())
    visited = 0
    indptr = adj.indptr
    indices = adj.indices
    while queue:
        u = queue.popleft()
        visited += 1
        for pos in range(indptr[u], indptr[u + 1]):
            v = int(indices[pos])
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    cycle_nodes = int(num_nodes - visited)
    return cycle_nodes == 0, cycle_nodes


def verify_dag_and_closed_walks(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    max_hops: int = 3,
    remove_self_loops: bool = False,
    compute_closed_walk_k3: bool = True,
) -> dict[str, Any]:
    """Verify DAG acyclicity via Kahn's algorithm in ``O(|V| + |E|)`` and check closed walks.

    On a verified DAG (``is_dag == True``), every positive-length closed-walk diagonal
    ``diag(A^k)`` (``k >= 1``) is mathematically guaranteed to be identically zero. On cyclic
    graphs, optional sparse ``k = 3`` closed-walk checking is guarded by
    ``compute_closed_walk_k3`` so production cumulative-graph paths never materialize ``A @ A``.
    """
    adj, edge_stats = _build_clean_directed_csr(
        num_nodes,
        src,
        dst,
        remove_self_loops=remove_self_loops,
        deduplicate_edges=True,
    )
    if num_nodes == 0:
        return {
            "num_nodes": 0,
            "num_edges": 0,
            "is_dag": True,
            "cycle_node_count": 0,
            "closed_walk_diagnostic_enabled": True,
            "closed_walk_nonzero_by_k": {k: 0 for k in range(1, max_hops + 1)},
            "closed_walk_sum_by_k": {k: 0.0 for k in range(1, max_hops + 1)},
            "edge_stats": edge_stats,
        }

    is_dag, cycle_nodes = _kahn_cycle_count(adj)

    closed_nonzero: dict[int, int] = {}
    closed_sum: dict[int, float] = {}
    if is_dag:
        # Mathematically exact proof: a DAG contains zero closed walks of any length k >= 1.
        for k in range(1, max_hops + 1):
            closed_nonzero[k] = 0
            closed_sum[k] = 0.0
    else:
        # Sparse diagonal checks for k = 1, 2 (and optional small-graph k = 3)
        if max_hops >= 1:
            d1 = adj.diagonal()
            closed_nonzero[1] = int(np.sum(d1 > 0))
            closed_sum[1] = float(np.sum(d1))
        if max_hops >= 2:
            d2 = np.asarray(adj.multiply(adj.T).sum(axis=1)).ravel()
            closed_nonzero[2] = int(np.sum(d2 > 0))
            closed_sum[2] = float(np.sum(d2))
        if max_hops >= 3 and compute_closed_walk_k3 and adj.nnz <= 200_000:
            a2 = adj @ adj
            d3 = np.asarray(adj.multiply(a2.T).sum(axis=1)).ravel()
            closed_nonzero[3] = int(np.sum(d3 > 0))
            closed_sum[3] = float(np.sum(d3))
        elif max_hops >= 3:
            closed_nonzero[3] = -1
            closed_sum[3] = float("nan")

    return {
        "num_nodes": int(num_nodes),
        "num_edges": int(adj.nnz),
        "is_dag": is_dag,
        "cycle_node_count": cycle_nodes,
        "closed_walk_diagnostic_enabled": True,
        "closed_walk_nonzero_by_k": closed_nonzero,
        "closed_walk_sum_by_k": closed_sum,
        "edge_stats": edge_stats,
    }


def compute_directed_structural_encoding(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    config: DirectedSEConfig | None = None,
) -> DirectedSEResult:
    """Compute Directed Structural Encoding via iterative sparse matvecs in ``O(k(|V| + |E|))``.

    Returns columns in canonical order:
    ``[in_walk_1, ..., in_walk_k, out_walk_1, ..., out_walk_k]`` (with ``log1p`` applied when
    ``config.apply_log1p=True``).
    """
    cfg = config if config is not None else DirectedSEConfig()
    adj, edge_stats = _build_clean_directed_csr(
        num_nodes,
        src,
        dst,
        remove_self_loops=cfg.remove_self_loops,
        deduplicate_edges=cfg.deduplicate_edges,
    )
    adj_t = adj.T.tocsr()

    suffix = "_log1p" if cfg.apply_log1p else ""
    in_names = tuple(f"dse_in_walk_{k}{suffix}" for k in range(1, cfg.max_hops + 1))
    out_names = tuple(f"dse_out_walk_{k}{suffix}" for k in range(1, cfg.max_hops + 1))
    feature_names = in_names + out_names
    dim = 2 * cfg.max_hops

    if num_nodes == 0:
        empty_raw = np.empty((0, dim), dtype=np.float64)
        empty_feat = np.empty((0, dim), dtype=np.float32)
        dag_audit = verify_dag_and_closed_walks(
            0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), max_hops=cfg.max_hops
        )
        return DirectedSEResult(
            features=empty_feat,
            feature_names=feature_names,
            raw_walk_counts=empty_raw,
            dag_audit=dag_audit,
            diagnostics={
                "num_nodes": 0,
                "num_edges": 0,
                "output_dim": dim,
                "edge_stats": edge_stats,
                "nonfinite_count": 0,
                "max_raw_walk_count": 0.0,
                "exceeds_float64_exact_int_limit": False,
                "zero_in_degree_nodes": 0,
                "zero_out_degree_nodes": 0,
                "isolated_nodes": 0,
            },
        )

    raw_counts = np.empty((num_nodes, dim), dtype=np.float64)

    # Iterative incoming walks: w_in^(k) = (A^T)^k @ 1
    w_in = np.ones(num_nodes, dtype=np.float64)
    for hop in range(cfg.max_hops):
        w_in = np.asarray(adj_t @ w_in, dtype=np.float64).ravel()
        raw_counts[:, hop] = w_in

    # Iterative outgoing walks: w_out^(k) = A^k @ 1
    w_out = np.ones(num_nodes, dtype=np.float64)
    for hop in range(cfg.max_hops):
        w_out = np.asarray(adj @ w_out, dtype=np.float64).ravel()
        raw_counts[:, cfg.max_hops + hop] = w_out

    if not np.all(np.isfinite(raw_counts)):
        raise FloatingPointError("Overflow or nonfinite walk count encountered in DSE.")
    if float(np.min(raw_counts)) < 0.0:
        raise ValueError("Negative walk count encountered in DSE.")

    encoded_f64 = np.log1p(raw_counts) if cfg.apply_log1p else raw_counts.copy()
    if not np.all(np.isfinite(encoded_f64)):
        raise FloatingPointError("Nonfinite value encountered after log1p in DSE.")
    features = encoded_f64.astype(np.float32, copy=False)

    if cfg.check_closed_walks:
        dag_audit = verify_dag_and_closed_walks(
            num_nodes,
            src,
            dst,
            max_hops=cfg.max_hops,
            remove_self_loops=cfg.remove_self_loops,
        )
    else:
        # Strict O(|V| + |E|) Kahn cycle check directly on the already-built CSR;
        # never constructs explicit adjacency powers (e.g. A @ A).
        is_dag, cycle_nodes = _kahn_cycle_count(adj)
        dag_audit = {
            "num_nodes": int(num_nodes),
            "num_edges": int(adj.nnz),
            "is_dag": is_dag,
            "cycle_node_count": cycle_nodes,
            "closed_walk_diagnostic_enabled": False,
            "closed_walk_nonzero_by_k": {},
            "closed_walk_sum_by_k": {},
            "edge_stats": edge_stats,
        }

    in_deg = raw_counts[:, 0]
    out_deg = raw_counts[:, cfg.max_hops]
    max_raw = float(np.max(raw_counts))
    diagnostics = {
        "num_nodes": int(num_nodes),
        "num_edges": int(adj.nnz),
        "output_dim": dim,
        "edge_stats": edge_stats,
        "nonfinite_count": int(np.sum(~np.isfinite(features))),
        "max_raw_walk_count": max_raw,
        "min_raw_walk_count_by_col": {
            feature_names[j]: float(np.min(raw_counts[:, j])) for j in range(dim)
        },
        "max_raw_walk_count_by_col": {
            feature_names[j]: float(np.max(raw_counts[:, j])) for j in range(dim)
        },
        "float64_exact_int_limit": float(2**53),
        "exceeds_float64_exact_int_limit": bool(max_raw > float(2**53)),
        "zero_in_degree_nodes": int(np.sum(in_deg == 0)),
        "zero_out_degree_nodes": int(np.sum(out_deg == 0)),
        "isolated_nodes": int(np.sum((in_deg == 0) & (out_deg == 0))),
        "is_dag": bool(dag_audit["is_dag"]),
        "cycle_node_count": int(dag_audit["cycle_node_count"]),
        "closed_walk_diagnostic_enabled": bool(cfg.check_closed_walks),
    }

    return DirectedSEResult(
        features=features,
        feature_names=feature_names,
        raw_walk_counts=raw_counts,
        dag_audit=dag_audit,
        diagnostics=diagnostics,
    )


__all__ = [
    "DirectedSEConfig",
    "DirectedSEResult",
    "compute_directed_structural_encoding",
    "verify_dag_and_closed_walks",
]
