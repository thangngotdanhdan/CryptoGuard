"""Cutoff-restricted structural & positional encoding orchestration (Milestone 4.3.2).

Provides two reusable temporal orchestration interfaces:
1. ``compute_snapshot_graph_encodings``: Snapshot-isolated step-close orchestration for
   transaction graphs (e.g., Elliptic++ T4 ``steps 1..34``), computing each encoding
   independently on snapshot ``G_t`` so future snapshots ``> t`` (and held-out ``35..49``)
   can never enter walks, degrees, anchor selection, BFS paths, or spectral decompositions.
2. ``compute_cutoff_historical_encodings``: Cutoff-restricted cumulative historical interface
   designed for future A2 address graph extension (materializes strictly ``node_first_step <= c``
   and ``edge_first_step <= c`` per cutoff ``c``, never touching full-release graphs).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from cryptoguard.graph.encodings.anchor_pe import (
    AnchorPEConfig,
    compute_anchor_positional_encoding,
)
from cryptoguard.graph.encodings.directed_se import (
    DirectedSEConfig,
    compute_directed_structural_encoding,
)
from cryptoguard.graph.encodings.laplacian_pe import (
    LapPEConfig,
    compute_laplacian_positional_encoding,
)

EncodingKind = Literal["none", "directed_se", "anchor_pe", "laplacian_pe"]
SUPPORTED_ENCODING_KINDS: tuple[EncodingKind, ...] = (
    "none",
    "directed_se",
    "anchor_pe",
    "laplacian_pe",
)


def _peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _hash_feature_submatrix(sub: np.ndarray) -> str:
    h = hashlib.sha256()
    arr = np.ascontiguousarray(sub, dtype=np.float32)
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _hash_feature_array(arr: np.ndarray, eligible_mask: np.ndarray) -> str:
    return _hash_feature_submatrix(arr[eligible_mask])


@dataclass(frozen=True)
class SnapshotEncodingResult:
    """Output of cutoff-restricted encoding computation across eligible snapshots."""

    encoding_kind: EncodingKind
    features: np.ndarray  # float32, shape (N_total, D_enc) or (N_active, D_enc) when compact=True
    feature_names: tuple[str, ...]
    eligible_mask: np.ndarray  # bool, shape (N_total,)
    per_snapshot_diagnostics: list[dict[str, Any]]
    aggregate_diagnostics: dict[str, Any]
    build_duration_sec: float
    peak_rss_mb: float | None
    feature_sha256: str
    config_dict: dict[str, Any]
    active_node_indices: np.ndarray | None = None  # sorted int32 global IDs when populated


def _run_single_graph_encoder(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    entity_ids: np.ndarray,
    *,
    encoding_kind: EncodingKind,
    snapshot_key: int,
    dse_config: DirectedSEConfig,
    anchor_config: AnchorPEConfig,
    lap_config: LapPEConfig,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    if encoding_kind == "none":
        return np.empty((num_nodes, 0), dtype=np.float32), (), {"num_nodes": int(num_nodes)}
    if encoding_kind == "directed_se":
        res = compute_directed_structural_encoding(num_nodes, src, dst, config=dse_config)
        return res.features, res.feature_names, res.diagnostics
    if encoding_kind == "anchor_pe":
        res_a = compute_anchor_positional_encoding(
            num_nodes,
            src,
            dst,
            entity_ids=entity_ids,
            snapshot_key=snapshot_key,
            config=anchor_config,
        )
        return res_a.features, res_a.feature_names, res_a.diagnostics
    if encoding_kind == "laplacian_pe":
        res_l = compute_laplacian_positional_encoding(
            num_nodes,
            src,
            dst,
            entity_ids=entity_ids,
            snapshot_key=snapshot_key,
            config=lap_config,
        )
        return res_l.features, res_l.feature_names, res_l.diagnostics
    raise ValueError(
        f"Unsupported encoding_kind {encoding_kind!r}; expected one of {SUPPORTED_ENCODING_KINDS}."
    )


def compute_snapshot_graph_encodings(
    num_nodes: int,
    node_time_steps: np.ndarray,
    entity_ids: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    *,
    encoding_kind: EncodingKind,
    max_time_step: int = 34,
    train_end: int = 29,
    dse_config: DirectedSEConfig | None = None,
    anchor_config: AnchorPEConfig | None = None,
    lap_config: LapPEConfig | None = None,
    require_no_cross_step_edges: bool = True,
) -> SnapshotEncodingResult:
    """Compute structural/positional encodings strictly per eligible snapshot ``t <= max_time_step``.

    Temporal guarantees:
    - Nodes and edges with ``time_step > max_time_step`` (e.g., held-out steps ``35..49``) are
      never materialized or inspected during encoding computation.
    - Each snapshot ``t`` is processed completely independently using only nodes with
      ``time_step == t`` and edges with both endpoints in snapshot ``t``.
    - Appending or mutating future snapshots ``s > t`` produces byte-for-byte identical
      encodings at every earlier cutoff ``<= t``.
    """
    if encoding_kind not in SUPPORTED_ENCODING_KINDS:
        raise ValueError(
            f"Unsupported encoding_kind {encoding_kind!r}; "
            f"expected one of {SUPPORTED_ENCODING_KINDS}."
        )
    ts = np.asarray(node_time_steps, dtype=np.int64)
    eids = np.asarray(entity_ids)
    es = np.asarray(edge_src, dtype=np.int64).reshape(-1)
    ed = np.asarray(edge_dst, dtype=np.int64).reshape(-1)
    if len(ts) != num_nodes or len(eids) != num_nodes:
        raise ValueError("node_time_steps and entity_ids must have length num_nodes.")

    dse_cfg = dse_config if dse_config is not None else DirectedSEConfig()
    anc_cfg = anchor_config if anchor_config is not None else AnchorPEConfig()
    lap_cfg = lap_config if lap_config is not None else LapPEConfig()

    t0 = time.perf_counter()
    eligible_mask = ts <= max_time_step

    # Filter edges strictly to eligible endpoints first; optionally enforce zero cross-step edges
    if len(es) > 0:
        elig_edge = (ts[es] <= max_time_step) & (ts[ed] <= max_time_step)
        es_el = es[elig_edge]
        ed_el = ed[elig_edge]
        if require_no_cross_step_edges and len(es_el) > 0:
            cross = int(np.sum(ts[es_el] != ts[ed_el]))
            if cross > 0:
                raise ValueError(
                    f"Expected 0 cross-timestep edges within <= {max_time_step}, found {cross}."
                )
    else:
        es_el = np.empty(0, dtype=np.int64)
        ed_el = np.empty(0, dtype=np.int64)

    enc_dim = (
        0
        if encoding_kind == "none"
        else (
            2 * dse_cfg.max_hops
            if encoding_kind == "directed_se"
            else (
                anc_cfg.num_anchor_sets
                if encoding_kind == "anchor_pe"
                else lap_cfg.num_eigenvectors
            )
        )
    )
    out_x = np.zeros((num_nodes, enc_dim), dtype=np.float32)
    feature_names: tuple[str, ...] = ()
    per_snap: list[dict[str, Any]] = []

    steps = sorted(int(s) for s in np.unique(ts[eligible_mask]).tolist())
    # Group eligible edges by snapshot once in O(|E|)
    edge_steps = ts[es_el] if len(es_el) > 0 else np.empty(0, dtype=np.int64)

    for step in steps:
        t_s0 = time.perf_counter()
        g_nodes = np.flatnonzero(ts == step)
        n_s = len(g_nodes)
        g2l = np.full(num_nodes, -1, dtype=np.int64)
        g2l[g_nodes] = np.arange(n_s, dtype=np.int64)

        if len(es_el) > 0:
            em = edge_steps == step
            ls = g2l[es_el[em]]
            ld = g2l[ed_el[em]]
        else:
            ls = np.empty(0, dtype=np.int64)
            ld = np.empty(0, dtype=np.int64)

        feats_s, names_s, diag_s = _run_single_graph_encoder(
            n_s,
            ls,
            ld,
            eids[g_nodes],
            encoding_kind=encoding_kind,
            snapshot_key=step,
            dse_config=dse_cfg,
            anchor_config=anc_cfg,
            lap_config=lap_cfg,
        )
        if not feature_names:
            feature_names = names_s
        if enc_dim > 0:
            out_x[g_nodes] = feats_s
        per_snap.append(
            {
                "time_step": step,
                "partition": "train" if step <= train_end else "val",
                "duration_sec": float(time.perf_counter() - t_s0),
                **diag_s,
            }
        )

    # Ensure feature names are populated even if eligible_mask is empty
    if not feature_names and enc_dim > 0:
        _, feature_names, _ = _run_single_graph_encoder(
            0,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            encoding_kind=encoding_kind,
            snapshot_key=0,
            dse_config=dse_cfg,
            anchor_config=anc_cfg,
            lap_config=lap_cfg,
        )

    duration = float(time.perf_counter() - t0)
    peak_rss = _peak_rss_mb()

    agg: dict[str, Any] = {
        "encoding_kind": encoding_kind,
        "output_dim": enc_dim,
        "max_time_step": int(max_time_step),
        "train_end": int(train_end),
        "snapshots_processed": len(steps),
        "eligible_nodes": int(np.sum(eligible_mask)),
        "held_out_nodes_excluded": int(np.sum(~eligible_mask)),
        "nonfinite_entries": int(np.sum(~np.isfinite(out_x[eligible_mask]))),
    }
    if encoding_kind == "directed_se" and per_snap:
        agg["all_snapshots_dag"] = bool(all(d.get("is_dag", False) for d in per_snap))
        agg["total_cycle_nodes"] = int(sum(int(d.get("cycle_node_count", 0)) for d in per_snap))
        agg["max_raw_walk_count"] = float(
            max(float(d.get("max_raw_walk_count", 0.0)) for d in per_snap)
        )
    elif encoding_kind == "anchor_pe" and per_snap:
        tot_u = sum(int(d.get("unreachable_entries", 0)) for d in per_snap)
        tot_e = sum(int(d.get("total_entries", 0)) for d in per_snap)
        agg["unreachable_entries"] = int(tot_u)
        agg["total_entries"] = int(tot_e)
        agg["unreachable_fraction"] = float(tot_u / tot_e) if tot_e > 0 else 0.0
        agg["mean_anchor_coverage_fraction"] = float(
            np.mean([float(d.get("anchor_node_coverage_fraction", 0.0)) for d in per_snap])
        )
        agg["max_finite_distance"] = int(
            max(int(d.get("max_finite_distance", 0)) for d in per_snap)
        )
    elif encoding_kind == "laplacian_pe" and per_snap:
        agg["all_snapshots_converged"] = bool(all(d.get("all_converged", False) for d in per_snap))
        agg["max_residual"] = float(max(float(d.get("max_residual", 0.0)) for d in per_snap))
        agg["max_orthogonality_fro_err"] = float(
            max(float(d.get("max_orthogonality_fro_err", 0.0)) for d in per_snap)
        )
        agg["max_symmetry_err"] = float(
            max(float(d.get("max_symmetry_err", 0.0)) for d in per_snap)
        )
        agg["total_components"] = int(sum(int(d.get("num_components", 0)) for d in per_snap))
        agg["total_null_space_dim"] = int(
            sum(int(d.get("total_null_space_dim", 0)) for d in per_snap)
        )
        agg["total_near_repeated_pairs"] = int(
            sum(int(d.get("near_repeated_pairs_total", 0)) for d in per_snap)
        )
        tot_p = sum(int(d.get("padded_entries", 0)) for d in per_snap)
        tot_n = sum(int(d.get("num_nodes", 0)) * enc_dim for d in per_snap)
        agg["padded_entries"] = int(tot_p)
        agg["padded_fraction"] = float(tot_p / tot_n) if tot_n > 0 else 0.0

    cfg_dict: dict[str, Any] = {
        "encoding_kind": encoding_kind,
        "max_time_step": int(max_time_step),
        "train_end": int(train_end),
        "scope": "snapshot_step_close_independent",
        "encoder_params": (
            {}
            if encoding_kind == "none"
            else (
                dse_cfg.to_dict()
                if encoding_kind == "directed_se"
                else (anc_cfg.to_dict() if encoding_kind == "anchor_pe" else lap_cfg.to_dict())
            )
        ),
    }

    return SnapshotEncodingResult(
        encoding_kind=encoding_kind,
        features=out_x,
        feature_names=feature_names,
        eligible_mask=eligible_mask,
        per_snapshot_diagnostics=per_snap,
        aggregate_diagnostics=agg,
        build_duration_sec=duration,
        peak_rss_mb=peak_rss,
        feature_sha256=_hash_feature_array(out_x, eligible_mask),
        config_dict=cfg_dict,
    )


def compute_cutoff_historical_encodings(
    num_nodes: int,
    node_first_step: np.ndarray,
    entity_ids: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_first_step: np.ndarray,
    *,
    target_cutoffs: tuple[int, ...] | list[int],
    encoding_kind: EncodingKind,
    dse_config: DirectedSEConfig | None = None,
    anchor_config: AnchorPEConfig | None = None,
    lap_config: LapPEConfig | None = None,
    compact: bool = False,
) -> dict[int, SnapshotEncodingResult]:
    """Reusable cutoff-restricted cumulative historical encoding interface (for A2 graphs).

    For each cutoff ``c`` in ``target_cutoffs``, builds the active historical graph strictly from
    nodes with ``node_first_step <= c`` and edges with ``edge_first_step <= c`` (plus both
    endpoints active at ``<= c``), guaranteeing strict prefix invariance under future additions.

    For cumulative graphs (which may contain cycles), defaults ``DirectedSEConfig`` to
    ``check_closed_walks=False`` so explicit adjacency powers (``A @ A``) are never constructed.
    When ``compact=True``, stores only ``(n_active, D)`` features alongside sorted
    ``active_node_indices`` (``int32``) while preserving identical ``feature_sha256`` values.
    """
    if encoding_kind not in SUPPORTED_ENCODING_KINDS:
        raise ValueError(f"Unsupported encoding_kind {encoding_kind!r}.")
    nfs = np.asarray(node_first_step, dtype=np.int64)
    eids = np.asarray(entity_ids)
    es = np.asarray(edge_src, dtype=np.int64).reshape(-1)
    ed = np.asarray(edge_dst, dtype=np.int64).reshape(-1)
    ets = np.asarray(edge_first_step, dtype=np.int64).reshape(-1)
    if len(nfs) != num_nodes or len(eids) != num_nodes:
        raise ValueError("node_first_step and entity_ids must have length num_nodes.")
    if not (len(es) == len(ed) == len(ets)):
        raise ValueError("edge_src, edge_dst, and edge_first_step must have equal lengths.")

    dse_cfg = dse_config if dse_config is not None else DirectedSEConfig(check_closed_walks=False)
    anc_cfg = anchor_config if anchor_config is not None else AnchorPEConfig()
    lap_cfg = lap_config if lap_config is not None else LapPEConfig()

    results: dict[int, SnapshotEncodingResult] = {}
    for cutoff in target_cutoffs:
        c = int(cutoff)
        t0 = time.perf_counter()
        active_mask = (nfs >= 1) & (nfs <= c)
        active_nodes = np.flatnonzero(active_mask)
        n_act = len(active_nodes)
        g2l = np.full(num_nodes, -1, dtype=np.int64)
        g2l[active_nodes] = np.arange(n_act, dtype=np.int64)

        if len(es) > 0:
            em = (ets <= c) & active_mask[es] & active_mask[ed]
            ls = g2l[es[em]]
            ld = g2l[ed[em]]
        else:
            ls = np.empty(0, dtype=np.int64)
            ld = np.empty(0, dtype=np.int64)

        feats_c, names_c, diag_c = _run_single_graph_encoder(
            n_act,
            ls,
            ld,
            eids[active_nodes],
            encoding_kind=encoding_kind,
            snapshot_key=c,
            dse_config=dse_cfg,
            anchor_config=anc_cfg,
            lap_config=lap_cfg,
        )
        if compact:
            stored_features = np.ascontiguousarray(feats_c, dtype=np.float32)
            feat_sha = _hash_feature_submatrix(stored_features)
        else:
            out_x = np.zeros((num_nodes, feats_c.shape[1]), dtype=np.float32)
            if feats_c.shape[1] > 0:
                out_x[active_nodes] = feats_c
            stored_features = out_x
            feat_sha = _hash_feature_array(out_x, active_mask)
        dur = float(time.perf_counter() - t0)
        results[c] = SnapshotEncodingResult(
            encoding_kind=encoding_kind,
            features=stored_features,
            feature_names=names_c,
            eligible_mask=active_mask,
            per_snapshot_diagnostics=[{"cutoff": c, "duration_sec": dur, **diag_c}],
            aggregate_diagnostics={"cutoff": c, "active_nodes": n_act, **diag_c},
            build_duration_sec=dur,
            peak_rss_mb=_peak_rss_mb(),
            feature_sha256=feat_sha,
            config_dict={
                "encoding_kind": encoding_kind,
                "cutoff": c,
                "compact": bool(compact),
                "scope": "cumulative_historical_cutoff_restricted",
                "encoder_params": (
                    dse_cfg.to_dict()
                    if encoding_kind == "directed_se"
                    else (
                        anc_cfg.to_dict()
                        if encoding_kind == "anchor_pe"
                        else (lap_cfg.to_dict() if encoding_kind == "laplacian_pe" else {})
                    )
                ),
            },
            active_node_indices=active_nodes.astype(np.int32, copy=False),
        )
    return results


__all__ = [
    "SUPPORTED_ENCODING_KINDS",
    "EncodingKind",
    "SnapshotEncodingResult",
    "compute_cutoff_historical_encodings",
    "compute_snapshot_graph_encodings",
]
