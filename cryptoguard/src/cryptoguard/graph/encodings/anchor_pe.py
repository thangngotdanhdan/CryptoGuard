"""Anchor-based Positional Encoding (AnchorPE) via multi-source BFS (Milestone 4.3.2).

Computes shortest-path distances from each node ``v`` to ``m`` deterministic, label-independent
anchor sets ``S_1, ..., S_m`` on an undirected view of the eligible graph:

    d(v, S_i) = min_{u in S_i} dist_undir(v, u)

Distance encoding policy:
- Reachable nodes (finite ``d >= 0``): ``1 / (1 + d(v, S_i)) in (0, 1]`` (``d = 0 -> 1.0``,
  ``d = 1 -> 0.5``, strictly monotone decreasing in distance).
- Unreachable nodes (``d = inf``, e.g., different connected component or isolated node not in
  ``S_i``): encoded as ``0.0``, strictly separated from ``d = 0`` (``1.0``) without introducing
  graph-diameter-dependent sentinel distortions.

Anchor-set sizing policy (prespecified before training, inspired by You et al., ICML 2019):
- ``m = 16`` anchor sets arranged into ``4`` logarithmic size tiers (``4`` sets per tier):
  tier ``r in {0, 1, 2, 3}`` draws size ``min(N, max(1, floor(N^(r / 4))))`` without replacement
  from nodes ordered canonically by stable ``entity_ids`` using ``PCG64([seed, snapshot_key, 4321])``.
- Ordering by stable ``entity_ids`` guarantees exact permutation equivariance under arbitrary
  reordering of internal node indices (provided ``entity_ids`` and edges are permuted consistently).

Architectural distinction from full P-GNN (You et al., ICML 2019):
- This encoder concatenates ``m`` scalar anchor-proximity features directly onto node input
  features fed into an unmodified GNN backbone (Directional GraphSAGE MEAN).
- It does **not** implement the full Position-aware Graph Neural Network (P-GNN) message-passing
  layer, which aggregates anchor-node hidden representations weighted by shortest-path proximity
  and applies an order-invariant readout across anchor sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

_ANCHOR_SALT = 4321


@dataclass(frozen=True)
class AnchorPEConfig:
    """Configuration for deterministic Anchor-based Positional Encoding."""

    num_anchor_sets: int = 16
    num_tiers: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_anchor_sets < 1:
            raise ValueError(f"num_anchor_sets must be >= 1, got {self.num_anchor_sets}.")
        if self.num_tiers < 1 or self.num_tiers > self.num_anchor_sets:
            raise ValueError(
                f"num_tiers must satisfy 1 <= num_tiers <= num_anchor_sets, "
                f"got num_tiers={self.num_tiers}, num_anchor_sets={self.num_anchor_sets}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_anchor_sets": int(self.num_anchor_sets),
            "num_tiers": int(self.num_tiers),
            "seed": int(self.seed),
            "distance_transform": "inverse_one_plus_d_unreachable_zero",
            "sizing_policy": "logarithmic_power_tiers_floor_N_pow_r_over_T",
        }


@dataclass(frozen=True)
class AnchorPEResult:
    """Computed AnchorPE matrix, raw BFS distances, selected anchor sets, and diagnostics."""

    features: np.ndarray  # float32, shape (N, num_anchor_sets)
    feature_names: tuple[str, ...]
    raw_distances: np.ndarray  # int32, shape (N, num_anchor_sets); -1 denotes unreachable
    anchor_sets: tuple[np.ndarray, ...]  # local node indices per anchor set
    unreachable_mask: np.ndarray  # bool, shape (N, num_anchor_sets)
    diagnostics: dict[str, Any]


def _compute_tier_sizes(num_nodes: int, num_anchor_sets: int, num_tiers: int) -> list[int]:
    """Deterministic scale-consistent logarithmic anchor-set sizes for a graph of ``N`` nodes."""
    if num_nodes <= 0:
        return [0] * num_anchor_sets
    sizes: list[int] = []
    for i in range(num_anchor_sets):
        tier = (i * num_tiers) // num_anchor_sets
        if tier == 0:
            sz = 1
        else:
            sz = int(np.floor(float(num_nodes) ** (float(tier) / float(num_tiers))))
        sizes.append(min(num_nodes, max(1, sz)))
    return sizes


def select_deterministic_anchor_sets(
    entity_ids: np.ndarray,
    *,
    num_anchor_sets: int = 16,
    num_tiers: int = 4,
    seed: int = 42,
    snapshot_key: int = 0,
) -> tuple[tuple[np.ndarray, ...], list[int]]:
    """Deterministically select anchor sets using stable ``entity_ids`` (permutation-equivariant).

    Returns ``(anchor_sets_local_indices, requested_sizes)``. Selection depends strictly on
    sorted ``entity_ids``, ``seed``, and ``snapshot_key`` — never on node labels, internal row
    order, or future snapshots.
    """
    eids = np.asarray(entity_ids)
    if eids.ndim != 1:
        raise ValueError(f"entity_ids must be 1D, got shape {eids.shape}.")
    num_nodes = len(eids)
    if num_nodes > 1 and len(np.unique(eids)) != num_nodes:
        raise ValueError("entity_ids must contain unique values for permutation equivariance.")
    sizes = _compute_tier_sizes(num_nodes, num_anchor_sets, num_tiers)
    if num_nodes == 0:
        return tuple(np.empty(0, dtype=np.int32) for _ in range(num_anchor_sets)), sizes

    # Canonical order by stable entity identity guarantees exact permutation equivariance
    canon_to_local = np.argsort(eids, kind="mergesort").astype(np.int32)
    rng = np.random.Generator(np.random.PCG64([int(seed), int(snapshot_key), _ANCHOR_SALT]))

    anchor_sets: list[np.ndarray] = []
    for sz in sizes:
        chosen_canon = rng.choice(num_nodes, size=sz, replace=False)
        chosen_canon.sort()
        local_idx = canon_to_local[chosen_canon].astype(np.int32, copy=False)
        local_idx.sort()
        anchor_sets.append(local_idx)

    return tuple(anchor_sets), sizes


def _build_undirected_csr(num_nodes: int, src: np.ndarray, dst: np.ndarray) -> sp.csr_matrix:
    """Build unweighted, self-loop-free, deduplicated undirected CSR adjacency."""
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
    if num_nodes == 0 or len(s) == 0:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)

    keep = s != d
    s = s[keep]
    d = d[keep]
    if len(s) == 0:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)

    u = np.concatenate([s, d])
    v = np.concatenate([d, s])
    keys = (u << 32) | (v & 0xFFFFFFFF)
    _, uidx = np.unique(keys, return_index=True)
    u = u[uidx]
    v = v[uidx]
    data = np.ones(len(u), dtype=np.float64)
    return sp.csr_matrix((data, (u, v)), shape=(num_nodes, num_nodes), dtype=np.float64)


def compute_anchor_positional_encoding(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    entity_ids: np.ndarray | None = None,
    snapshot_key: int = 0,
    config: AnchorPEConfig | None = None,
) -> AnchorPEResult:
    """Compute AnchorPE via multi-source BFS on an undirected view in ``O(m(|V| + |E|))``.

    Unreachable distances are explicitly encoded as ``0.0`` (distinct from ``d = 0 -> 1.0``)
    and tracked in ``unreachable_mask`` and ``raw_distances == -1``.
    """
    cfg = config if config is not None else AnchorPEConfig()
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}.")

    if entity_ids is None:
        eids = np.arange(num_nodes, dtype=np.int64)
    else:
        eids = np.asarray(entity_ids)
        if len(eids) != num_nodes:
            raise ValueError(
                f"entity_ids length ({len(eids)}) does not match num_nodes ({num_nodes})."
            )

    m = cfg.num_anchor_sets
    feature_names = tuple(f"anchor_pe_t{(i * cfg.num_tiers) // m}_s{i:02d}" for i in range(m))

    if num_nodes == 0:
        empty_sets = tuple(np.empty(0, dtype=np.int32) for _ in range(m))
        return AnchorPEResult(
            features=np.empty((0, m), dtype=np.float32),
            feature_names=feature_names,
            raw_distances=np.empty((0, m), dtype=np.int32),
            anchor_sets=empty_sets,
            unreachable_mask=np.empty((0, m), dtype=bool),
            diagnostics={
                "num_nodes": 0,
                "num_undirected_edges": 0,
                "num_anchor_sets": m,
                "anchor_set_sizes": [0] * m,
                "unique_anchor_nodes": 0,
                "anchor_node_coverage_fraction": 0.0,
                "unreachable_entries": 0,
                "total_entries": 0,
                "unreachable_fraction": 0.0,
                "max_finite_distance": 0,
                "mean_finite_distance": 0.0,
                "per_dim_variance": {},
            },
        )

    anchor_sets, sizes = select_deterministic_anchor_sets(
        eids,
        num_anchor_sets=m,
        num_tiers=cfg.num_tiers,
        seed=cfg.seed,
        snapshot_key=snapshot_key,
    )
    adj_undir = _build_undirected_csr(num_nodes, src, dst)

    raw_dists = np.full((num_nodes, m), -1, dtype=np.int32)
    encoded = np.zeros((num_nodes, m), dtype=np.float32)
    unreach = np.ones((num_nodes, m), dtype=bool)

    for i, a_set in enumerate(anchor_sets):
        if len(a_set) == 0:
            continue
        # Exact C-compiled multi-source BFS in O(|V| + |E|); never builds dense N x N matrix
        dist_f64 = dijkstra(
            adj_undir,
            directed=False,
            indices=a_set,
            unweighted=True,
            min_only=True,
        )
        finite = np.isfinite(dist_f64)
        unreach[:, i] = ~finite
        if np.any(finite):
            d_int = np.rint(dist_f64[finite]).astype(np.int32)
            raw_dists[finite, i] = d_int
            encoded[finite, i] = (1.0 / (1.0 + d_int.astype(np.float64))).astype(np.float32)

    if not np.all(np.isfinite(encoded)):
        raise FloatingPointError("Nonfinite value encountered in AnchorPE.")

    all_anchors = (
        np.unique(np.concatenate([a for a in anchor_sets if len(a) > 0]))
        if any(len(a) > 0 for a in anchor_sets)
        else np.empty(0, dtype=np.int32)
    )
    finite_vals = raw_dists[~unreach]
    total_entries = int(num_nodes * m)
    unreachable_entries = int(np.sum(unreach))

    diagnostics = {
        "num_nodes": int(num_nodes),
        "num_undirected_edges": int(adj_undir.nnz // 2),
        "num_anchor_sets": m,
        "anchor_set_sizes": sizes,
        "unique_anchor_nodes": len(all_anchors),
        "anchor_node_coverage_fraction": float(len(all_anchors) / num_nodes),
        "unreachable_entries": unreachable_entries,
        "total_entries": total_entries,
        "unreachable_fraction": float(unreachable_entries / total_entries),
        "max_finite_distance": int(np.max(finite_vals)) if len(finite_vals) > 0 else 0,
        "mean_finite_distance": float(np.mean(finite_vals)) if len(finite_vals) > 0 else 0.0,
        "per_dim_variance": {
            feature_names[j]: float(np.var(encoded[:, j].astype(np.float64))) for j in range(m)
        },
        "zero_variance_dims": int(
            sum(float(np.var(encoded[:, j].astype(np.float64))) == 0.0 for j in range(m))
        ),
    }

    return AnchorPEResult(
        features=encoded,
        feature_names=feature_names,
        raw_distances=raw_dists,
        anchor_sets=anchor_sets,
        unreachable_mask=unreach,
        diagnostics=diagnostics,
    )


__all__ = [
    "AnchorPEConfig",
    "AnchorPEResult",
    "compute_anchor_positional_encoding",
    "select_deterministic_anchor_sets",
]
