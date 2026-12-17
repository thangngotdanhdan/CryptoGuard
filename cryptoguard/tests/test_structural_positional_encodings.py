"""Mathematical, spectral, and temporal regression tests for Milestone 4.3.2 encodings.

Covers:
- Directed Structural Encoding (DSE): hand-computable DAG walk counts, empty/isolated/hub
  graphs, permutation equivariance, and DAG closed-walk degeneracy vs cyclic positive control.
- AnchorPE: independent pure-Python multi-source BFS parity, determinism, disconnected
  components, unreachable encoding (0.0 distinct from d=0 -> 1.0), entity_id permutation
  equivariance, and label independence.
- LapPE: analytical path-graph eigenvalues, Laplacian symmetry, sparse & dense eigenpair
  residuals and orthogonality, disconnected-component null-space multiplicity, isolated nodes,
  repeated eigenvalues, insufficient spectral dimensions, and canonical sign/basis handling.
- Temporal correctness: prefix invariance for all three encoders (snapshot & cumulative cutoff
  interfaces), non-vacuous negative controls, train-only preprocessing invariance, entity/row
  alignment, and deterministic feature fingerprinting.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from cryptoguard.data.elliptic_pp.splits import preprocess_node_features
from cryptoguard.graph.encodings import (
    AnchorPEConfig,
    DirectedSEConfig,
    LapPEConfig,
    build_symmetric_normalized_laplacian,
    compute_anchor_positional_encoding,
    compute_cutoff_historical_encodings,
    compute_directed_structural_encoding,
    compute_laplacian_positional_encoding,
    compute_snapshot_graph_encodings,
    verify_dag_and_closed_walks,
)


def _reference_multisource_bfs(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    """Independent pure-Python undirected multi-source BFS for ground-truth testing."""
    adj: list[set[int]] = [set() for _ in range(num_nodes)]
    for u, v in zip(src.tolist(), dst.tolist(), strict=True):
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    dist = np.full(num_nodes, -1, dtype=np.int32)
    q: deque[int] = deque()
    for a in anchors.tolist():
        if dist[a] == -1:
            dist[a] = 0
            q.append(a)
    while q:
        u = q.popleft()
        du = int(dist[u])
        for nb in adj[u]:
            if dist[nb] == -1:
                dist[nb] = du + 1
                q.append(nb)
    return dist


# ---------------------------------------------------------------------------
# 1. Directed Structural Encoding (DSE)
# ---------------------------------------------------------------------------


class TestDirectedStructuralEncoding:
    def test_hand_computable_diamond_dag_walk_counts_vs_unique_reachability(self) -> None:
        # Diamond + tail DAG: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3, 3 -> 4
        # Notice: node 3 has TWO distinct 2-hop incoming walks (0->1->3 and 0->2->3)
        # even though only ONE unique 2-hop ancestor (node 0) exists!
        src = np.array([0, 0, 1, 2, 3], dtype=np.int64)
        dst = np.array([1, 2, 3, 3, 4], dtype=np.int64)
        res = compute_directed_structural_encoding(5, src, dst, config=DirectedSEConfig(max_hops=3))

        assert res.features.shape == (5, 6)
        assert res.features.dtype == np.float32
        assert res.dag_audit["is_dag"] is True
        assert res.dag_audit["cycle_node_count"] == 0
        assert res.dag_audit["closed_walk_nonzero_by_k"] == {1: 0, 2: 0, 3: 0}

        # Incoming walks: (A^T)^k @ 1
        # k=1: [0, 1, 1, 2, 1]
        # k=2: [0, 0, 0, 2, 2]  (node 3: 0->1->3, 0->2->3; node 4: 1->3->4, 2->3->4)
        # k=3: [0, 0, 0, 0, 2]  (node 4: 0->1->3->4, 0->2->3->4)
        expected_in = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 0, 0],
                [2, 2, 0],
                [1, 2, 2],
            ],
            dtype=np.float64,
        )
        # Outgoing walks: A^k @ 1
        # k=1: [2, 1, 1, 1, 0]
        # k=2: [2, 1, 1, 0, 0]  (node 0: 0->1->3, 0->2->3; nodes 1,2: ->3->4)
        # k=3: [2, 0, 0, 0, 0]  (node 0: 0->1->3->4, 0->2->3->4)
        expected_out = np.array(
            [
                [2, 2, 2],
                [1, 1, 0],
                [1, 1, 0],
                [1, 0, 0],
                [0, 0, 0],
            ],
            dtype=np.float64,
        )
        expected_raw = np.concatenate([expected_in, expected_out], axis=1)
        np.testing.assert_allclose(res.raw_walk_counts, expected_raw, atol=0.0)
        np.testing.assert_allclose(
            res.features, np.log1p(expected_raw).astype(np.float32), atol=1e-6
        )

    def test_empty_and_isolated_graphs(self) -> None:
        empty = compute_directed_structural_encoding(
            0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        )
        assert empty.features.shape == (0, 6)
        assert empty.dag_audit["is_dag"] is True

        iso = compute_directed_structural_encoding(
            4, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        )
        assert iso.features.shape == (4, 6)
        assert np.all(iso.features == 0.0)
        assert iso.diagnostics["isolated_nodes"] == 4

        # Mixed: edge 0->1 plus isolated nodes 2 and 3
        mixed = compute_directed_structural_encoding(
            4, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
        )
        assert np.all(mixed.features[2:] == 0.0)
        assert mixed.diagnostics["isolated_nodes"] == 2

    def test_high_degree_hub_numerical_stability(self) -> None:
        # 500 -> hub(500) -> 500 outputs -> sink(1001): node 1001 has 500 * 500 = 250,000 3-hop walks
        n_in = 500
        n_out = 500
        hub = n_in
        out_start = hub + 1
        sink = out_start + n_out
        num_nodes = sink + 1

        s1 = np.arange(n_in, dtype=np.int64)
        d1 = np.full(n_in, hub, dtype=np.int64)
        s2 = np.full(n_out, hub, dtype=np.int64)
        d2 = np.arange(out_start, out_start + n_out, dtype=np.int64)
        s3 = np.arange(out_start, out_start + n_out, dtype=np.int64)
        d3 = np.full(n_out, sink, dtype=np.int64)

        res = compute_directed_structural_encoding(
            num_nodes, np.concatenate([s1, s2, s3]), np.concatenate([d1, d2, d3])
        )
        assert res.diagnostics["nonfinite_count"] == 0
        assert res.diagnostics["exceeds_float64_exact_int_limit"] is False
        assert res.raw_walk_counts[sink, 0] == 500.0
        assert res.raw_walk_counts[sink, 1] == 500.0
        assert res.raw_walk_counts[sink, 2] == 250_000.0
        np.testing.assert_allclose(res.features[sink, 2], np.log1p(250_000.0), rtol=1e-6)

    def test_permutation_equivariance(self) -> None:
        rng = np.random.default_rng(7)
        n = 25
        # Random DAG: edges only i -> j with i < j
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.15]
        src = np.array([e[0] for e in edges], dtype=np.int64)
        dst = np.array([e[1] for e in edges], dtype=np.int64)

        r0 = compute_directed_structural_encoding(n, src, dst)
        perm = rng.permutation(n)
        inv = np.argsort(perm)
        r1 = compute_directed_structural_encoding(n, inv[src], inv[dst])
        np.testing.assert_allclose(r1.features, r0.features[perm], atol=0.0)

    def test_closed_walk_degeneracy_positive_control_on_cycle(self) -> None:
        # 3-cycle 0 -> 1 -> 2 -> 0 has nonzero diag(A^3)
        src = np.array([0, 1, 2], dtype=np.int64)
        dst = np.array([1, 2, 0], dtype=np.int64)
        audit = verify_dag_and_closed_walks(3, src, dst, max_hops=3)
        assert audit["is_dag"] is False
        assert audit["cycle_node_count"] == 3
        assert audit["closed_walk_nonzero_by_k"][1] == 0
        assert audit["closed_walk_nonzero_by_k"][2] == 0
        assert audit["closed_walk_nonzero_by_k"][3] == 3


# ---------------------------------------------------------------------------
# 2. Anchor-based Positional Encoding (AnchorPE)
# ---------------------------------------------------------------------------


class TestAnchorPositionalEncoding:
    def test_multisource_bfs_matches_pure_python_reference(self) -> None:
        # Two components + isolated node:
        # Comp A: 0-1-2-3-4-5 (path) + chord 1-4; Comp B: 6-7; Isolated: 8
        src = np.array([0, 1, 2, 3, 4, 1, 6], dtype=np.int64)
        dst = np.array([1, 2, 3, 4, 5, 4, 7], dtype=np.int64)
        eids = np.array([100, 105, 102, 109, 101, 108, 104, 103, 107], dtype=np.int64)

        cfg = AnchorPEConfig(num_anchor_sets=8, num_tiers=4, seed=42)
        res = compute_anchor_positional_encoding(
            9, src, dst, entity_ids=eids, snapshot_key=1, config=cfg
        )

        assert res.features.shape == (9, 8)
        assert res.features.dtype == np.float32
        for i, a_set in enumerate(res.anchor_sets):
            ref_d = _reference_multisource_bfs(9, src, dst, a_set)
            np.testing.assert_array_equal(res.raw_distances[:, i], ref_d)
            np.testing.assert_array_equal(res.unreachable_mask[:, i], ref_d < 0)
            # Reachable -> 1/(1+d), unreachable -> 0.0 (strictly distinct from d=0 -> 1.0)
            for v in range(9):
                if ref_d[v] < 0:
                    assert res.features[v, i] == 0.0
                else:
                    np.testing.assert_allclose(
                        res.features[v, i], 1.0 / (1.0 + ref_d[v]), atol=1e-6
                    )
                    assert res.features[v, i] > 0.0

    def test_unreachable_strictly_distinct_from_zero_distance(self) -> None:
        # Node 0 connected to 1; node 2 isolated; 1 single-node anchor set (size 1)
        src = np.array([0], dtype=np.int64)
        dst = np.array([1], dtype=np.int64)
        cfg = AnchorPEConfig(num_anchor_sets=4, num_tiers=4, seed=11)
        res = compute_anchor_positional_encoding(
            3, src, dst, entity_ids=np.array([10, 20, 30]), snapshot_key=5, config=cfg
        )
        # Tier 0 (index 0) always has size 1, so at least one node is unreachable in another comp
        assert res.diagnostics["unreachable_entries"] > 0
        # Every anchor node (d == 0) has encoded value == 1.0; every unreachable node has 0.0
        assert np.all(res.features[res.raw_distances == 0] == 1.0)
        assert np.all(res.features[res.unreachable_mask] == 0.0)

    def test_determinism_permutation_equivariance_and_label_independence(self) -> None:
        rng = np.random.default_rng(123)
        n = 40
        eids = rng.choice(10_000, size=n, replace=False)
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.08]
        src = np.array([e[0] for e in edges], dtype=np.int64)
        dst = np.array([e[1] for e in edges], dtype=np.int64)
        cfg = AnchorPEConfig(num_anchor_sets=16, num_tiers=4, seed=42)

        r_a = compute_anchor_positional_encoding(
            n, src, dst, entity_ids=eids, snapshot_key=7, config=cfg
        )
        r_b = compute_anchor_positional_encoding(
            n, src, dst, entity_ids=eids, snapshot_key=7, config=cfg
        )
        np.testing.assert_array_equal(r_a.features, r_b.features)

        # Permute internal node order while keeping stable entity_ids consistent
        perm = rng.permutation(n)
        inv = np.argsort(perm)
        r_p = compute_anchor_positional_encoding(
            n, inv[src], inv[dst], entity_ids=eids[perm], snapshot_key=7, config=cfg
        )
        np.testing.assert_array_equal(r_p.features, r_a.features[perm])
        np.testing.assert_array_equal(r_p.raw_distances, r_a.raw_distances[perm])


# ---------------------------------------------------------------------------
# 3. Laplacian Positional Encoding (LapPE)
# ---------------------------------------------------------------------------


class TestLaplacianPositionalEncoding:
    def test_analytical_path_graph_eigenvalues_symmetry_and_residuals(self) -> None:
        # Path graph P_6: 0-1-2-3-4-5; normalized Laplacian eigenvalues are 1 - cos(pi*j / 5), j=0..5
        n = 6
        src = np.arange(n - 1, dtype=np.int64)
        dst = np.arange(1, n, dtype=np.int64)
        lap, _, _ = build_symmetric_normalized_laplacian(n, src, dst)
        assert float(np.max(np.abs((lap - lap.T).toarray()))) == 0.0

        cfg = LapPEConfig(num_eigenvectors=8, scale_by_sqrt_n=False)
        res = compute_laplacian_positional_encoding(n, src, dst, config=cfg)

        assert res.features.shape == (6, 8)
        assert res.diagnostics["all_converged"] is True
        assert res.diagnostics["total_null_space_dim"] == 1
        assert res.diagnostics["max_residual"] < 1e-12
        assert res.diagnostics["max_orthogonality_fro_err"] < 1e-12

        # Only 5 nontrivial eigenvectors exist for n=6 -> columns 5, 6, 7 deterministically padded 0
        assert np.all(res.valid_mask[:, :5])
        assert np.all(~res.valid_mask[:, 5:])
        assert np.all(res.features[:, 5:] == 0.0)

        expected_evals = np.array([1.0 - np.cos(np.pi * j / (n - 1)) for j in range(1, n)])
        np.testing.assert_allclose(res.eigenvalues[:5], expected_evals, atol=1e-12)

    def test_disconnected_components_isolated_and_null_space_count(self) -> None:
        # 3 components: Comp A (size 12 path), Comp B (size 4 path), Comp C (size 1 isolated)
        s_a = np.arange(11, dtype=np.int64)
        d_a = np.arange(1, 12, dtype=np.int64)
        s_b = np.array([12, 13, 14], dtype=np.int64)
        d_b = np.array([13, 14, 15], dtype=np.int64)
        src = np.concatenate([s_a, s_b])
        dst = np.concatenate([d_a, d_b])

        res = compute_laplacian_positional_encoding(
            17, src, dst, config=LapPEConfig(num_eigenvectors=8)
        )
        assert res.diagnostics["num_components"] == 3
        assert res.diagnostics["isolated_nodes"] == 1
        # Must remove ALL 3 trivial null-space vectors (NOT just 1!)
        assert res.diagnostics["total_null_space_dim"] == 3
        assert res.diagnostics["all_converged"] is True
        assert res.diagnostics["max_residual"] < 1e-11
        # Comp A: all 8 valid; Comp B (size 4): 3 valid, 5 padded; Isolated node 16: 0 valid
        assert np.all(res.valid_mask[:12, :])
        assert np.all(res.valid_mask[12:16, :3])
        assert np.all(~res.valid_mask[12:16, 3:])
        assert np.all(res.features[12:16, 3:] == 0.0)
        assert np.all(~res.valid_mask[16, :])
        assert np.all(res.features[16, :] == 0.0)

    def test_repeated_eigenvalues_sign_convention_and_permutation_equivariance(self) -> None:
        # Cycle graph C_10 has repeated eigenvalues (multiplicity 2 for j=1,2,3,4)
        n = 10
        src = np.arange(n, dtype=np.int64)
        dst = (np.arange(n, dtype=np.int64) + 1) % n
        eids = np.array([500, 100, 900, 200, 800, 300, 700, 400, 600, 150], dtype=np.int64)
        cfg = LapPEConfig(num_eigenvectors=8, seed=42)

        r0 = compute_laplacian_positional_encoding(
            n, src, dst, entity_ids=eids, snapshot_key=2, config=cfg
        )
        assert r0.diagnostics["all_converged"] is True
        assert r0.diagnostics["near_repeated_pairs_total"] >= 3
        assert r0.diagnostics["max_residual"] < 1e-11
        assert r0.diagnostics["max_orthogonality_fro_err"] < 1e-11

        # Canonical sign check: on canonical entity_id order, first max-abs entry of each dim is >= 0
        ord_e = np.argsort(eids)
        feats_canon = r0.features[ord_e]
        for j in range(8):
            col = feats_canon[:, j]
            m = float(np.max(np.abs(col)))
            idx = int(np.flatnonzero(np.abs(col) >= m - 1e-6)[0])
            assert col[idx] >= 0.0

        # Permutation equivariance (even with repeated eigenvalues, via canonical entity_id solve!)
        perm = np.random.default_rng(99).permutation(n)
        inv = np.argsort(perm)
        r1 = compute_laplacian_positional_encoding(
            n, inv[src], inv[dst], entity_ids=eids[perm], snapshot_key=2, config=cfg
        )
        np.testing.assert_allclose(r1.features, r0.features[perm], atol=1e-6)

    def test_large_sparse_eigsh_solver_path_residuals_and_orthogonality(self) -> None:
        # 220-node sparse connected DAG (> dense_component_threshold=128) exercises sparse eigsh
        rng = np.random.default_rng(2024)
        n = 220
        src_list = list(range(n - 1))
        dst_list = list(range(1, n))
        # Add sparse forward chords (DAG)
        for _ in range(180):
            u = int(rng.integers(0, n - 2))
            v = int(rng.integers(u + 1, min(n, u + 25)))
            src_list.append(u)
            dst_list.append(v)
        src = np.array(src_list, dtype=np.int64)
        dst = np.array(dst_list, dtype=np.int64)
        eids = np.arange(10_000, 10_000 + n, dtype=np.int64)

        cfg = LapPEConfig(num_eigenvectors=8, dense_component_threshold=128, seed=42)
        res = compute_laplacian_positional_encoding(
            n, src, dst, entity_ids=eids, snapshot_key=3, config=cfg
        )

        assert res.component_diagnostics[0]["solver"] == "sparse_eigsh_shift_invert"
        assert res.diagnostics["all_converged"] is True
        assert res.diagnostics["total_null_space_dim"] == 1
        assert res.diagnostics["max_residual"] < 1e-9
        assert res.diagnostics["max_orthogonality_fro_err"] < 1e-9

        # Permutation equivariance on sparse eigsh path too!
        perm = rng.permutation(n)
        inv = np.argsort(perm)
        res_p = compute_laplacian_positional_encoding(
            n, inv[src], inv[dst], entity_ids=eids[perm], snapshot_key=3, config=cfg
        )
        np.testing.assert_allclose(res_p.features, res.features[perm], atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Temporal Prefix Invariance & Non-Vacuous Negative Controls
# ---------------------------------------------------------------------------


def _make_temporal_multistep_graph(
    *, include_future: bool, with_cross_step_future_edges: bool = False
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic multi-step DAG with steps 1..3 (eligible) and optional future steps 4..5."""
    # Step 1: 12 nodes (0..11), Step 2: 12 nodes (12..23), Step 3: 12 nodes (24..35)
    ts_list: list[int] = []
    eid_list: list[int] = []
    s_list: list[int] = []
    d_list: list[int] = []
    ets_list: list[int] = []

    for step_idx, step in enumerate([1, 2, 3]):
        base = step_idx * 12
        for k in range(12):
            ts_list.append(step)
            eid_list.append(step * 1000 + k)
        for k in range(11):
            s_list.append(base + k)
            d_list.append(base + k + 1)
            ets_list.append(step)
        # Forward chords inside snapshot
        for u, v in [(0, 3), (2, 6), (4, 9), (5, 11)]:
            s_list.append(base + u)
            d_list.append(base + v)
            ets_list.append(step)

    if include_future:
        for step_idx, step in enumerate([4, 5], start=3):
            base = step_idx * 12
            for k in range(12):
                ts_list.append(step)
                eid_list.append(step * 1000 + k)
            for k in range(11):
                s_list.append(base + k)
                d_list.append(base + k + 1)
                ets_list.append(step)
        if with_cross_step_future_edges:
            # Future edges at step 4 connecting back to earlier step 2 nodes (12..23)
            for target_old, new_node in [(12, 36), (13, 37), (14, 38), (15, 39), (16, 40)]:
                s_list.append(target_old)
                d_list.append(new_node)
                ets_list.append(4)
                s_list.append(new_node + 1)
                d_list.append(target_old)
                ets_list.append(4)

    return (
        len(ts_list),
        np.array(ts_list, dtype=np.int64),
        np.array(eid_list, dtype=np.int64),
        np.array(s_list, dtype=np.int64),
        np.array(d_list, dtype=np.int64),
        np.array(ets_list, dtype=np.int64),
    )


class TestTemporalCorrectnessAndIntegration:
    @pytest.mark.parametrize("kind", ["directed_se", "anchor_pe", "laplacian_pe"])
    def test_snapshot_prefix_invariance_all_encoders(self, kind: str) -> None:
        n0, ts0, eid0, s0, d0, _ = _make_temporal_multistep_graph(include_future=False)
        n1, ts1, eid1, s1, d1, _ = _make_temporal_multistep_graph(include_future=True)

        r0 = compute_snapshot_graph_encodings(
            n0,
            ts0,
            eid0,
            s0,
            d0,
            encoding_kind=kind,
            max_time_step=3,
            train_end=2,  # type: ignore[arg-type]
        )
        r1 = compute_snapshot_graph_encodings(
            n1,
            ts1,
            eid1,
            s1,
            d1,
            encoding_kind=kind,
            max_time_step=3,
            train_end=2,  # type: ignore[arg-type]
        )
        # Rows 0..35 (steps 1..3) must be bit-for-bit identical regardless of future steps 4..5
        np.testing.assert_array_equal(r0.features, r1.features[:n0])
        assert r0.feature_sha256 == r1.feature_sha256
        # Held-out rows (> max_time_step=3) remain untouched zeros
        assert np.all(r1.features[n0:] == 0.0)
        assert int(np.sum(r1.eligible_mask)) == n0

    @pytest.mark.parametrize("kind", ["directed_se", "anchor_pe", "laplacian_pe"])
    def test_cutoff_historical_prefix_invariance_and_nonvacuous_negative_control(
        self, kind: str
    ) -> None:
        # Graph A: steps 1..3 only; Graph B: adds steps 4..5 with future cross-step edges to step 2
        n_a, ts_a, eid_a, s_a, d_a, ets_a = _make_temporal_multistep_graph(include_future=False)
        n_b, ts_b, eid_b, s_b, d_b, ets_b = _make_temporal_multistep_graph(
            include_future=True, with_cross_step_future_edges=True
        )

        # 1. Cutoff-enforced historical encodings at cutoff=3 MUST be bit-for-bit invariant!
        res_a = compute_cutoff_historical_encodings(
            n_a,
            ts_a,
            eid_a,
            s_a,
            d_a,
            ets_a,
            target_cutoffs=[3],
            encoding_kind=kind,  # type: ignore[arg-type]
        )[3]
        res_b = compute_cutoff_historical_encodings(
            n_b,
            ts_b,
            eid_b,
            s_b,
            d_b,
            ets_b,
            target_cutoffs=[3],
            encoding_kind=kind,  # type: ignore[arg-type]
        )[3]
        np.testing.assert_array_equal(res_a.features, res_b.features[:n_a])
        assert res_a.feature_sha256 == res_b.feature_sha256

        # 2. Non-vacuous negative control: deliberately removing cutoff enforcement (cutoff=5)
        #    MUST measurably alter earlier nodes (step 2 nodes 12..23) in Graph B!
        leaked_b = compute_cutoff_historical_encodings(
            n_b,
            ts_b,
            eid_b,
            s_b,
            d_b,
            ets_b,
            target_cutoffs=[5],
            encoding_kind=kind,  # type: ignore[arg-type]
        )[5]
        max_diff = float(np.max(np.abs(res_a.features[12:24] - leaked_b.features[12:24])))
        assert max_diff > 1e-4, f"Negative control was vacuous for {kind}: max_diff={max_diff}"

    def test_train_only_preprocessing_invariance_and_feature_fingerprints(self) -> None:
        n, ts, eid, s, d, _ = _make_temporal_multistep_graph(include_future=False)
        rng = np.random.default_rng(42)
        base_x = rng.normal(size=(n, 18)).astype(np.float32)

        enc_dse = compute_snapshot_graph_encodings(
            n, ts, eid, s, d, encoding_kind="directed_se", max_time_step=3, train_end=2
        )
        enc_anc = compute_snapshot_graph_encodings(
            n, ts, eid, s, d, encoding_kind="anchor_pe", max_time_step=3, train_end=2
        )
        enc_lap = compute_snapshot_graph_encodings(
            n, ts, eid, s, d, encoding_kind="laplacian_pe", max_time_step=3, train_end=2
        )
        assert enc_dse.features.shape == (n, 6)
        assert enc_anc.features.shape == (n, 16)
        assert enc_lap.features.shape == (n, 8)
        assert len({enc_dse.feature_sha256, enc_anc.feature_sha256, enc_lap.feature_sha256}) == 3

        # Mutating validation rows (step == 3) must NOT alter train-fitted scaler or train rows!
        x_concat = np.concatenate([base_x, enc_dse.features], axis=1)
        x_mut = x_concat.copy()
        x_mut[ts == 3] += 999.0
        fit_mask = ts <= 2
        names = tuple(f"f{i}" for i in range(18)) + enc_dse.feature_names

        p1 = preprocess_node_features(x_concat, names, fit_mask=fit_mask, node_type="transaction")
        p2 = preprocess_node_features(x_mut, names, fit_mask=fit_mask, node_type="transaction")
        np.testing.assert_array_equal(p1.x[fit_mask], p2.x[fit_mask])
        assert p1.fit_sample_count == int(np.sum(fit_mask))

    def test_t4_pilot_runner_synthetic_e2e_and_protected_guard(self, tmp_path) -> None:
        import importlib.util
        import json
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        import pandas as pd

        from cryptoguard.data.elliptic_pp.schema import (
            REL_TX_SPENDS_TO_TX,
            AddressTable,
            AddressTimeTable,
            RelationTable,
            TransactionTable,
        )

        sp = Path(__file__).resolve().parents[1] / "scripts" / "run_t4_encoding_pilot.py"
        spec = importlib.util.spec_from_file_location("run_t4_encoding_pilot", sp)
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)

        # Protected namespace must be rejected immediately
        with pytest.raises(ValueError, match="protected experiment namespace"):
            runner._assert_not_protected(runner.PROTECTED_ROOTS[0] / "sub")

        # Build synthetic 5-step dataset (steps 1..3 train, step 4 val, step 5 held-out)
        rng = np.random.default_rng(7)
        n_per_step = 18
        n_total = 5 * n_per_step
        ts = np.repeat(np.arange(1, 6, dtype=np.int16), n_per_step)
        tx_ids = np.arange(10_000, 10_000 + n_total, dtype=np.int64)
        y = np.tile(np.array([0, 0, 1, -1, 0, 1], dtype=np.int8), n_total // 6)
        x = rng.normal(size=(n_total, 21)).astype(np.float32)
        fnames = tuple(f"Local_feature_{i}" for i in range(1, 22))

        s_list: list[int] = []
        d_list: list[int] = []
        et_list: list[int] = []
        for s_idx in range(5):
            base = s_idx * n_per_step
            for k in range(n_per_step - 1):
                s_list.append(base + k)
                d_list.append(base + k + 1)
                et_list.append(s_idx + 1)
            for u, v in [(0, 4), (2, 7), (5, 11), (8, 15)]:
                s_list.append(base + u)
                d_list.append(base + v)
                et_list.append(s_idx + 1)

        tx_tbl = TransactionTable(tx_ids=tx_ids, time_step=ts, y=y, x=x, feature_names=fnames)
        addr_tbl = AddressTable(
            addresses=np.array(["a0"], dtype=object),
            y=np.array([-1], dtype=np.int8),
            first_seen_step=np.array([1], dtype=np.int16),
            last_seen_step=np.array([1], dtype=np.int16),
            observation_count=np.array([1], dtype=np.int32),
        )
        at_tbl = AddressTimeTable(
            address_idx=np.array([0], dtype=np.int32),
            time_step=np.array([1], dtype=np.int16),
            y=np.array([-1], dtype=np.int8),
            x=np.zeros((1, 2), dtype=np.float32),
            feature_names=("w0", "w1"),
        )
        rel_tx = RelationTable(
            edge_type=REL_TX_SPENDS_TO_TX,
            src=np.array(s_list, dtype=np.int32),
            dst=np.array(d_list, dtype=np.int32),
            time_step=np.array(et_list, dtype=np.int16),
            timestamp_provenance="derived_from_tx_time_step",
            source_file="synthetic",
        )
        ds = SimpleNamespace(
            transactions=tx_tbl,
            addresses=addr_tbl,
            address_time=at_tbl,
            relations={REL_TX_SPENDS_TO_TX: rel_tx},
            source_files={},
        )

        out_root = tmp_path / "spe_out"
        rep_dir = tmp_path / "spe_reports"
        res = runner.run_pilot(
            mode="run",
            output_root=out_root,
            report_dir=rep_dir,
            seed=42,
            max_epochs=2,
            patience=2,
            device_str="cpu",
            dataset_override=ds,
            train_end=3,
            val_end=4,
        )
        assert res["completed_variants"] == [
            "E0_baseline",
            "E1_directed_se",
            "E2_anchor_pe",
            "E3_laplacian_pe",
        ]
        assert res["skipped_variants"] == []

        df = pd.read_csv(rep_dir / "pilot_results.csv").set_index("variant_id")
        assert int(df.loc["E0_baseline", "trainable_parameters"]) == 15_937
        assert int(df.loc["E1_directed_se", "trainable_parameters"]) == 17_089
        assert int(df.loc["E2_anchor_pe", "trainable_parameters"]) == 19_009
        assert int(df.loc["E3_laplacian_pe", "trainable_parameters"]) == 17_473
        assert (df["reload_max_abs_diff"] <= 1e-6).all()
        assert (df["test_set_evaluated"] == False).all()

        # Verify entity alignment and zero held-out step 5 rows in validation_predictions.csv
        expected_val_ids = tx_ids[(ts == 4) & (y != -1)]
        for vid in res["completed_variants"]:
            rdir = out_root / "transaction_t4" / vid / "seed_42"
            pred = pd.read_csv(rdir / "validation_predictions.csv")
            np.testing.assert_array_equal(pred["entity_id"].to_numpy(), expected_val_ids)
            assert (pred["time_step"] == 4).all()
            man = json.loads((rdir / "artifact_manifest.json").read_text(encoding="utf-8"))
            assert man["test_set_evaluated"] is False
            assert len(man["files"]) == 5
