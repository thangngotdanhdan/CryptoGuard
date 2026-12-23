"""Modular graph-structure ablation transforms and post-hoc diagnostics (Milestone 3.7).

Supports three explicit graph-structure policies applied independently to train and
validation partitions without mutating original graphs or touching held-out test data:

- ``original``: Preserves original transaction connectivity unchanged.
- ``self_only``: Removes all message-passing edges (``edge_index`` shape ``(2, 0)``)
  without adding artificial self-loops, isolating node-feature pathways.
- ``degree_shuffled``: Performs within-snapshot degree-preserving double-edge swaps on
  unique undirected edge pairs ``(a, b), (c, d) -> (a, d), (c, b)`` (or symmetric
  pairing ``(a, c), (b, d)``) with strict rejection of self-loops, duplicate edges,
  and cross-timestep edges, then reconstructs clean bidirectional message-passing edges.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cryptoguard.data.validation import ILLICIT_LABEL, LICIT_LABEL

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import Data

GraphStructurePolicy = Literal["original", "self_only", "degree_shuffled"]
SUPPORTED_GRAPH_STRUCTURES: tuple[GraphStructurePolicy, ...] = (
    "original",
    "self_only",
    "degree_shuffled",
)

DEFAULT_SWAPS_PER_EDGE = 10
DEFAULT_MAX_ATTEMPT_MULTIPLIER = 20

_PARTITION_SEED_TAGS: dict[str, int] = {
    "train": 101,
    "val": 202,
    "custom": 303,
}


@dataclass(frozen=True)
class GraphStructureResult:
    """Transformed PyG graph paired with complete rewiring and integrity metadata."""

    graph: Data
    metadata: dict[str, Any]


def extract_unique_undirected_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> list[tuple[int, int]]:
    """Extract sorted canonical unique undirected edge pairs ``(u, v)`` with ``u < v``.

    Rejects self-loops if present by raising a ``ValueError`` so callers are alerted
    if uncleaned edges are passed into structure ablation.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}."
        )
    if edge_index.shape[1] == 0:
        return []

    src = edge_index[0].detach().cpu().numpy().astype(np.int64, copy=False)
    dst = edge_index[1].detach().cpu().numpy().astype(np.int64, copy=False)
    if np.any(src < 0) or np.any(dst < 0) or np.any(src >= num_nodes) or np.any(dst >= num_nodes):
        raise ValueError(f"Edge index contains out-of-range node IDs for num_nodes={num_nodes}.")
    if np.any(src == dst):
        raise ValueError("Undirected message-passing edges must not contain self-loops.")

    u = np.minimum(src, dst)
    v = np.maximum(src, dst)
    pairs = np.stack([u, v], axis=1)
    unique_pairs = np.unique(pairs, axis=0)
    return [(int(a), int(b)) for a, b in unique_pairs]


def undirected_pairs_to_bidirectional_edge_index(
    edges: list[tuple[int, int]],
    num_nodes: int,
) -> torch.Tensor:
    """Reconstruct coalesced, sorted bidirectional message-passing edges from unique pairs."""
    import torch
    from torch_geometric.utils import coalesce

    if not edges:
        return torch.empty((2, 0), dtype=torch.long)

    arr = np.asarray(edges, dtype=np.int64)
    u = arr[:, 0]
    v = arr[:, 1]
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).to(dtype=torch.long)
    return coalesce(edge_index, num_nodes=num_nodes).contiguous()


def compute_graph_fingerprint(edge_index: torch.Tensor, num_nodes: int) -> str:
    """Compute a deterministic SHA-256 fingerprint of ``(num_nodes, sorted edge_index)``."""
    hasher = hashlib.sha256()
    hasher.update(int(num_nodes).to_bytes(8, byteorder="little", signed=False))
    num_edges = int(edge_index.shape[1])
    hasher.update(num_edges.to_bytes(8, byteorder="little", signed=False))
    if num_edges > 0:
        arr = edge_index.detach().cpu().numpy().astype(np.int64, copy=False)
        order = np.lexsort((arr[1], arr[0]))
        sorted_arr = np.ascontiguousarray(arr[:, order], dtype="<i8")
        hasher.update(sorted_arr.tobytes())
    return hasher.hexdigest()


def _node_degrees(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    if edge_index.shape[1] == 0:
        return np.zeros(num_nodes, dtype=np.int64)
    dst = edge_index[1].detach().cpu().numpy().astype(np.int64, copy=False)
    return np.bincount(dst, minlength=num_nodes).astype(np.int64, copy=False)


def _derive_partition_rng(graph_seed: int, partition_name: str) -> np.random.Generator:
    """Create an isolated RNG independent of global Python/NumPy/PyTorch RNG state."""
    tag = _PARTITION_SEED_TAGS.get(partition_name, _PARTITION_SEED_TAGS["custom"])
    seq = np.random.SeedSequence([int(graph_seed), int(tag)])
    return np.random.Generator(np.random.PCG64(seq))


def _shuffle_snapshot_edges(
    edges: list[tuple[int, int]],
    *,
    rng: np.random.Generator,
    swaps_per_edge: int,
    max_attempt_multiplier: int,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Perform exact degree-preserving double-edge swaps on one snapshot's unique edges."""
    m = len(edges)
    orig_set = set(edges)
    if m < 2 or swaps_per_edge <= 0:
        return list(edges), {
            "num_undirected_edges": m,
            "target_swaps": 0,
            "attempted_swaps": 0,
            "successful_swaps": 0,
            "acceptance_rate": 0.0,
            "swaps_per_edge_achieved": 0.0,
            "overlap_count": m,
            "overlap_ratio": 1.0 if m > 0 else 0.0,
            "rewirable": False,
        }

    # A snapshot with < 4 distinct incident nodes cannot have two vertex-disjoint edges.
    incident_nodes = {u for e in edges for u in e}
    if len(incident_nodes) < 4:
        return list(edges), {
            "num_undirected_edges": m,
            "target_swaps": swaps_per_edge * m,
            "attempted_swaps": 0,
            "successful_swaps": 0,
            "acceptance_rate": 0.0,
            "swaps_per_edge_achieved": 0.0,
            "overlap_count": m,
            "overlap_ratio": 1.0,
            "rewirable": False,
        }

    target_swaps = swaps_per_edge * m
    max_attempts = max(100, max_attempt_multiplier * target_swaps)

    work_edges = list(edges)
    edge_set = set(work_edges)
    successful = 0
    attempted = 0
    chunk_size = 4096

    while successful < target_swaps and attempted < max_attempts:
        batch = min(chunk_size, max_attempts - attempted)
        idx_i = rng.integers(0, m, size=batch)
        idx_j = rng.integers(0, m, size=batch)
        flips = rng.integers(0, 2, size=batch)

        for k in range(batch):
            attempted += 1
            i = int(idx_i[k])
            j = int(idx_j[k])
            if i == j:
                continue

            e_i = work_edges[i]
            e_j = work_edges[j]
            a, b = e_i
            c, d = e_j

            # Reject if endpoints are not four distinct nodes (prevents self-loops & no-ops).
            if a == c or a == d or b == c or b == d:
                continue

            if flips[k] == 0:
                u1, v1 = (a, d) if a < d else (d, a)
                u2, v2 = (c, b) if c < b else (b, c)
            else:
                u1, v1 = (a, c) if a < c else (c, a)
                u2, v2 = (b, d) if b < d else (d, b)

            new_i = (u1, v1)
            new_j = (u2, v2)
            if new_i in edge_set or new_j in edge_set:
                continue

            edge_set.remove(e_i)
            edge_set.remove(e_j)
            edge_set.add(new_i)
            edge_set.add(new_j)
            work_edges[i] = new_i
            work_edges[j] = new_j
            successful += 1
            if successful >= target_swaps:
                break

    overlap_count = len(edge_set & orig_set)
    stats = {
        "num_undirected_edges": m,
        "target_swaps": target_swaps,
        "attempted_swaps": attempted,
        "successful_swaps": successful,
        "acceptance_rate": float(successful / attempted) if attempted > 0 else 0.0,
        "swaps_per_edge_achieved": float(successful / m) if m > 0 else 0.0,
        "overlap_count": overlap_count,
        "overlap_ratio": float(overlap_count / m) if m > 0 else 0.0,
        "rewirable": successful > 0,
    }
    return work_edges, stats


def apply_graph_structure_policy(
    graph: Data,
    *,
    policy: GraphStructurePolicy = "original",
    graph_seed: int | None = None,
    partition_name: str = "custom",
    swaps_per_edge: int = DEFAULT_SWAPS_PER_EDGE,
    max_attempt_multiplier: int = DEFAULT_MAX_ATTEMPT_MULTIPLIER,
) -> GraphStructureResult:
    """Apply a graph-structure ablation policy without mutating ``graph`` in place."""
    import torch

    if policy not in SUPPORTED_GRAPH_STRUCTURES:
        raise ValueError(
            f"Unsupported graph_structure policy {policy!r}; "
            f"expected one of {list(SUPPORTED_GRAPH_STRUCTURES)}."
        )

    num_nodes = int(graph.num_nodes)
    orig_mp_edges = graph.edge_index.detach().clone().to(dtype=torch.long)
    orig_fp = compute_graph_fingerprint(orig_mp_edges, num_nodes)
    orig_deg = _node_degrees(orig_mp_edges, num_nodes)
    orig_undir_edges = extract_unique_undirected_edges(orig_mp_edges, num_nodes)
    num_orig_undir = len(orig_undir_edges)
    num_orig_mp = int(orig_mp_edges.shape[1])

    cloned = graph.clone()
    # Preserve original directed edges attribute without mutation.
    if hasattr(graph, "directed_edge_index"):
        cloned.directed_edge_index = graph.directed_edge_index.detach().clone()

    if policy == "original":
        cloned.graph_structure_policy = policy
        cloned.graph_seed = graph_seed
        cloned.validate(raise_on_error=True)
        meta: dict[str, Any] = {
            "partition": partition_name,
            "graph_structure_policy": policy,
            "graph_seed": graph_seed,
            "num_nodes": num_nodes,
            "original_undirected_edges": num_orig_undir,
            "transformed_undirected_edges": num_orig_undir,
            "original_message_passing_edges": num_orig_mp,
            "transformed_message_passing_edges": num_orig_mp,
            "degree_preserved": True,
            "original_edge_overlap_count": num_orig_undir,
            "original_edge_overlap_ratio": 1.0 if num_orig_undir > 0 else 0.0,
            "target_swaps": 0,
            "attempted_swaps": 0,
            "successful_swaps": 0,
            "swap_acceptance_rate": 0.0,
            "swaps_per_edge_achieved": 0.0,
            "original_graph_fingerprint": orig_fp,
            "transformed_graph_fingerprint": orig_fp,
            "snapshot_stats": [],
        }
        return GraphStructureResult(graph=cloned, metadata=meta)

    if policy == "self_only":
        empty_edges = torch.empty((2, 0), dtype=torch.long)
        new_fp = compute_graph_fingerprint(empty_edges, num_nodes)
        cloned.edge_index = empty_edges
        if hasattr(cloned, "edge_index_in"):
            cloned.edge_index_in = empty_edges.clone()
        if hasattr(cloned, "edge_index_out"):
            cloned.edge_index_out = empty_edges.clone()
        cloned.graph_structure_policy = policy
        cloned.graph_seed = graph_seed
        cloned.validate(raise_on_error=True)
        meta = {
            "partition": partition_name,
            "graph_structure_policy": policy,
            "graph_seed": graph_seed,
            "num_nodes": num_nodes,
            "original_undirected_edges": num_orig_undir,
            "transformed_undirected_edges": 0,
            "original_message_passing_edges": num_orig_mp,
            "transformed_message_passing_edges": 0,
            "degree_preserved": num_orig_undir == 0,
            "original_edge_overlap_count": 0,
            "original_edge_overlap_ratio": 0.0,
            "target_swaps": 0,
            "attempted_swaps": 0,
            "successful_swaps": 0,
            "swap_acceptance_rate": 0.0,
            "swaps_per_edge_achieved": 0.0,
            "original_graph_fingerprint": orig_fp,
            "transformed_graph_fingerprint": new_fp,
            "snapshot_stats": [],
        }
        return GraphStructureResult(graph=cloned, metadata=meta)

    # policy == "degree_shuffled"
    if graph_seed is None:
        raise ValueError("graph_seed must be explicitly provided for 'degree_shuffled'.")
    if getattr(graph, "edge_direction_policy", "undirected") != "undirected":
        raise ValueError(
            "degree_shuffled graph structure requires edge_direction_policy='undirected'."
        )
    if num_orig_mp != 2 * num_orig_undir:
        raise ValueError(
            f"Expected symmetric undirected message-passing edges (2 * {num_orig_undir}), "
            f"got {num_orig_mp}."
        )
    if not hasattr(graph, "time_step"):
        raise ValueError("Graph must carry a 'time_step' node attribute for snapshot rewiring.")

    time_steps_np = graph.time_step.detach().cpu().numpy().astype(np.int64, copy=False)
    unique_steps = sorted(int(t) for t in np.unique(time_steps_np))

    # Group original unique undirected edges strictly by snapshot.
    edges_by_step: dict[int, list[tuple[int, int]]] = {t: [] for t in unique_steps}
    nodes_per_step = {t: int(np.sum(time_steps_np == t)) for t in unique_steps}
    for u, v in orig_undir_edges:
        tu = int(time_steps_np[u])
        tv = int(time_steps_np[v])
        if tu != tv:
            raise ValueError(
                f"Input graph contains cross-timestep edge ({u}, {v}) across steps {tu} and {tv}."
            )
        edges_by_step[tu].append((u, v))

    rng = _derive_partition_rng(graph_seed=int(graph_seed), partition_name=partition_name)

    shuffled_all_edges: list[tuple[int, int]] = []
    snapshot_stats: list[dict[str, Any]] = []
    total_target = 0
    total_attempted = 0
    total_successful = 0
    total_overlap = 0

    for step in unique_steps:
        step_edges = edges_by_step[step]
        new_step_edges, st = _shuffle_snapshot_edges(
            step_edges,
            rng=rng,
            swaps_per_edge=swaps_per_edge,
            max_attempt_multiplier=max_attempt_multiplier,
        )
        shuffled_all_edges.extend(new_step_edges)
        total_target += int(st["target_swaps"])
        total_attempted += int(st["attempted_swaps"])
        total_successful += int(st["successful_swaps"])
        total_overlap += int(st["overlap_count"])
        snapshot_stats.append(
            {
                "time_step": step,
                "num_nodes": nodes_per_step[step],
                **st,
            }
        )

    new_mp_edges = undirected_pairs_to_bidirectional_edge_index(shuffled_all_edges, num_nodes)

    # Strict structural verification invariants.
    if int(new_mp_edges.shape[1]) != num_orig_mp:
        raise AssertionError(
            f"Shuffled edge count mismatch: got {int(new_mp_edges.shape[1])}, expected {num_orig_mp}."
        )
    if new_mp_edges.shape[1] > 0:
        if bool((new_mp_edges[0] == new_mp_edges[1]).any()):
            raise AssertionError("Self-loop detected after degree-preserving shuffle.")
        src_steps = time_steps_np[new_mp_edges[0].numpy()]
        dst_steps = time_steps_np[new_mp_edges[1].numpy()]
        if not bool(np.all(src_steps == dst_steps)):
            raise AssertionError("Cross-timestep edge detected after degree-preserving shuffle.")

    new_deg = _node_degrees(new_mp_edges, num_nodes)
    deg_preserved = bool(np.array_equal(orig_deg, new_deg))
    if not deg_preserved:
        raise AssertionError("Node degrees changed during degree-preserving shuffle.")

    new_fp = compute_graph_fingerprint(new_mp_edges, num_nodes)
    cloned.edge_index = new_mp_edges
    cloned.graph_structure_policy = policy
    cloned.graph_seed = int(graph_seed)
    cloned.validate(raise_on_error=True)

    meta = {
        "partition": partition_name,
        "graph_structure_policy": policy,
        "graph_seed": int(graph_seed),
        "num_nodes": num_nodes,
        "original_undirected_edges": num_orig_undir,
        "transformed_undirected_edges": len(shuffled_all_edges),
        "original_message_passing_edges": num_orig_mp,
        "transformed_message_passing_edges": int(new_mp_edges.shape[1]),
        "degree_preserved": deg_preserved,
        "original_edge_overlap_count": total_overlap,
        "original_edge_overlap_ratio": (
            float(total_overlap / num_orig_undir) if num_orig_undir > 0 else 0.0
        ),
        "target_swaps": total_target,
        "attempted_swaps": total_attempted,
        "successful_swaps": total_successful,
        "swap_acceptance_rate": (
            float(total_successful / total_attempted) if total_attempted > 0 else 0.0
        ),
        "swaps_per_edge_achieved": (
            float(total_successful / num_orig_undir) if num_orig_undir > 0 else 0.0
        ),
        "original_graph_fingerprint": orig_fp,
        "transformed_graph_fingerprint": new_fp,
        "snapshot_stats": snapshot_stats,
    }
    return GraphStructureResult(graph=cloned, metadata=meta)


def _connected_components_summary(
    edges: list[tuple[int, int]],
    num_nodes: int,
) -> dict[str, Any]:
    """Compute exact undirected connected-component counts and largest CC size via Union-Find."""
    parent = list(range(num_nodes))
    size = [1] * num_nodes

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru = find(u)
        rv = find(v)
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]

    roots: dict[int, int] = {}
    for i in range(num_nodes):
        r = find(i)
        roots[r] = size[r]

    comp_sizes = list(roots.values())
    largest_cc = max(comp_sizes) if comp_sizes else 0
    non_isolated = sum(1 for c in comp_sizes if c > 1)
    return {
        "num_connected_components": len(comp_sizes),
        "num_non_isolated_components": non_isolated,
        "largest_cc_size": int(largest_cc),
        "largest_cc_fraction": float(largest_cc / num_nodes) if num_nodes > 0 else 0.0,
    }


def compute_graph_structure_diagnostics(
    graph: Data,
    *,
    reference_graph: Data | None = None,
) -> dict[str, Any]:
    """Compute post-hoc structural and label-homophily diagnostics for a PyG graph.

    Labels are used strictly for post-hoc analysis (never for rewiring or model input).
    """
    num_nodes = int(graph.num_nodes)
    edges = extract_unique_undirected_edges(graph.edge_index, num_nodes)
    num_undir = len(edges)
    deg = _node_degrees(graph.edge_index, num_nodes)

    deg_stats = {
        "degree_min": int(deg.min()) if num_nodes > 0 else 0,
        "degree_median": float(np.median(deg)) if num_nodes > 0 else 0.0,
        "degree_mean": float(deg.mean()) if num_nodes > 0 else 0.0,
        "degree_std": float(deg.std(ddof=0)) if num_nodes > 0 else 0.0,
        "degree_p90": float(np.percentile(deg, 90)) if num_nodes > 0 else 0.0,
        "degree_p99": float(np.percentile(deg, 99)) if num_nodes > 0 else 0.0,
        "degree_max": int(deg.max()) if num_nodes > 0 else 0,
        "num_isolated_nodes": int(np.sum(deg == 0)),
        "frac_isolated_nodes": float(np.mean(deg == 0)) if num_nodes > 0 else 0.0,
    }

    overlap_count: int | None = None
    overlap_ratio: float | None = None
    if reference_graph is not None:
        ref_edges = set(
            extract_unique_undirected_edges(
                reference_graph.edge_index, int(reference_graph.num_nodes)
            )
        )
        overlap_count = len(set(edges) & ref_edges)
        overlap_ratio = float(overlap_count / len(ref_edges)) if len(ref_edges) > 0 else 0.0

    cc_stats = _connected_components_summary(edges, num_nodes)

    y = graph.y.detach().cpu().numpy().astype(np.int64, copy=False)
    ll_edges = 0
    ii_edges = 0
    li_edges = 0
    labeled_nodes_with_labeled_neighbor_illicit: set[int] = set()
    labeled_nodes_with_labeled_neighbor_licit: set[int] = set()

    for u, v in edges:
        yu = int(y[u])
        yv = int(y[v])
        if yu in (LICIT_LABEL, ILLICIT_LABEL) and yv in (LICIT_LABEL, ILLICIT_LABEL):
            if yu == ILLICIT_LABEL and yv == ILLICIT_LABEL:
                ii_edges += 1
                labeled_nodes_with_labeled_neighbor_illicit.add(u)
                labeled_nodes_with_labeled_neighbor_illicit.add(v)
            elif yu == LICIT_LABEL and yv == LICIT_LABEL:
                ll_edges += 1
                labeled_nodes_with_labeled_neighbor_licit.add(u)
                labeled_nodes_with_labeled_neighbor_licit.add(v)
            else:
                li_edges += 1
                if yu == ILLICIT_LABEL:
                    labeled_nodes_with_labeled_neighbor_illicit.add(u)
                    labeled_nodes_with_labeled_neighbor_licit.add(v)
                else:
                    labeled_nodes_with_labeled_neighbor_licit.add(u)
                    labeled_nodes_with_labeled_neighbor_illicit.add(v)

    labeled_pair_edges = ll_edges + ii_edges + li_edges
    homophily = (
        float((ll_edges + ii_edges) / labeled_pair_edges) if labeled_pair_edges > 0 else None
    )

    # Directed endpoint counts among labeled-labeled edges for class-conditional neighbor distributions
    illicit_labeled_deg_sum = 2 * ii_edges + li_edges
    licit_labeled_deg_sum = 2 * ll_edges + li_edges

    n_illicit_total = int(np.sum(y == ILLICIT_LABEL))
    n_licit_total = int(np.sum(y == LICIT_LABEL))

    return {
        "num_nodes": num_nodes,
        "num_undirected_edges": num_undir,
        "graph_fingerprint": compute_graph_fingerprint(graph.edge_index, num_nodes),
        "original_edge_overlap_count": overlap_count,
        "original_edge_overlap_ratio": overlap_ratio,
        **deg_stats,
        **cc_stats,
        "num_labeled_endpoint_edges": labeled_pair_edges,
        "labeled_endpoint_edge_coverage": (
            float(labeled_pair_edges / num_undir) if num_undir > 0 else 0.0
        ),
        "num_ll_edges": ll_edges,
        "num_ii_edges": ii_edges,
        "num_li_edges": li_edges,
        "edge_homophily_labeled_pairs": homophily,
        "p_neighbor_illicit_given_illicit": (
            float((2 * ii_edges) / illicit_labeled_deg_sum) if illicit_labeled_deg_sum > 0 else None
        ),
        "p_neighbor_licit_given_illicit": (
            float(li_edges / illicit_labeled_deg_sum) if illicit_labeled_deg_sum > 0 else None
        ),
        "p_neighbor_illicit_given_licit": (
            float(li_edges / licit_labeled_deg_sum) if licit_labeled_deg_sum > 0 else None
        ),
        "p_neighbor_licit_given_licit": (
            float((2 * ll_edges) / licit_labeled_deg_sum) if licit_labeled_deg_sum > 0 else None
        ),
        "illicit_nodes_with_labeled_neighbor_frac": (
            float(len(labeled_nodes_with_labeled_neighbor_illicit) / n_illicit_total)
            if n_illicit_total > 0
            else 0.0
        ),
        "licit_nodes_with_labeled_neighbor_frac": (
            float(len(labeled_nodes_with_labeled_neighbor_licit) / n_licit_total)
            if n_licit_total > 0
            else 0.0
        ),
    }


__all__ = [
    "DEFAULT_MAX_ATTEMPT_MULTIPLIER",
    "DEFAULT_SWAPS_PER_EDGE",
    "SUPPORTED_GRAPH_STRUCTURES",
    "GraphStructurePolicy",
    "GraphStructureResult",
    "apply_graph_structure_policy",
    "compute_graph_fingerprint",
    "compute_graph_structure_diagnostics",
    "extract_unique_undirected_edges",
    "undirected_pairs_to_bidirectional_edge_index",
]
