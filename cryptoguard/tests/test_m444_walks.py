import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import random

import m444_walks as w
import numpy as np


def _ref_counts(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
    out = np.zeros((n, 6), dtype=np.float64)
    for u in range(n):
        for a in adj[u]:
            out[a, 0] += 1.0
            out[u, 3] += 1.0
            for b in adj[a]:
                out[b, 1] += 1.0
                out[u, 4] += 1.0
                for c in adj[b]:
                    out[c, 2] += 1.0
                    out[u, 5] += 1.0
    return out


def _arrs(edges):
    if not edges:
        e = np.empty(0, dtype=np.int64)
        return e, e
    a = np.asarray(edges, dtype=np.int64)
    return a[:, 0].copy(), a[:, 1].copy()


def test_counts_synthetic_topologies():
    cases = [
        ("chain", 4, [(0, 1), (1, 2), (2, 3)]),
        ("diamond", 5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]),
        ("cycles", 3, [(0, 1), (1, 2), (2, 0)]),
        ("repeated_visits", 4, [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3)]),
        ("isolates_empty", 3, []),
        ("isolates_mixed", 5, [(1, 3)]),
        ("self_loops_only", 2, [(0, 0), (1, 1)]),
        ("self_loops", 4, [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]),
        ("duplicates", 4, [(0, 1), (0, 1), (1, 2), (1, 2), (1, 2), (2, 3), (1, 1)]),
    ]
    for name, n, edges in cases:
        got = w.counts(n, *_arrs(edges))
        assert got.dtype == np.float64 and got.shape == (n, 6), name
        np.testing.assert_array_equal(got, _ref_counts(n, edges), err_msg=name)
        if name == "chain":
            exp = np.array(
                [[0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 1, 0], [1, 1, 0, 1, 0, 0], [1, 1, 1, 0, 0, 0]],
                dtype=np.float64,
            )
            np.testing.assert_array_equal(got, exp)
        elif name == "repeated_visits":
            np.testing.assert_array_equal(got[1, 3:], [2.0, 3.0, 4.0])


def test_counts_permutation_invariance():
    n = 7
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 3), (4, 5), (0, 1), (2, 2)]
    src, dst = _arrs(edges)
    base = w.counts(n, src, dst)
    np.testing.assert_array_equal(base, _ref_counts(n, edges))
    perm = np.array([4, 0, 6, 2, 5, 1, 3], dtype=np.int64)
    got_perm = w.counts(n, perm[src], perm[dst])
    assert got_perm.dtype == np.float64
    np.testing.assert_array_equal(got_perm[perm], base)
    order = np.array([8, 3, 0, 6, 2, 7, 1, 5, 4], dtype=np.int64)
    np.testing.assert_array_equal(w.counts(n, src[order], dst[order]), base)


class _StubStore:
    def __init__(self, tx_edges, addr_edges):
        self._edges = {"transaction": tx_edges, "address": addr_edges}

    def materialize_cutoff_edge_index_dict(self, cutoff, edge_types):
        def _mat(kind):
            k = [(u, v) for u, v, t in self._edges[kind] if t <= cutoff]
            return (
                np.array(([u for u, _ in k], [v for _, v in k]), dtype=np.int64)
                if k
                else np.empty((2, 0), dtype=np.int64)
            )

        return {r: _mat(r[0]) for r in edge_types}


class _StubCtx:
    def __init__(self, tx_edges, addr_edges):
        steps = np.array([1, 1, 1, 1, 1, 29, 31, 34], dtype=np.int64)
        self.tx_steps, self.addr_first_step = steps.copy(), steps.copy()
        self.store = _StubStore(tx_edges, addr_edges)


def _kind(bank, prefix):
    return next(k for k in bank.scalers if k.startswith(prefix))


def _make_banks():
    tx_e = [(0, 1, 1), (1, 2, 1), (3, 4, 1), (4, 3, 1)]
    addr_base = [(0, 1, 1), (1, 2, 1), (3, 4, 1), (4, 3, 1)]
    return (
        w.build(_StubCtx(tx_e, addr_base)),
        w.build(_StubCtx(tx_e, addr_base + [(2, 7, 34)])),
        tx_e,
        addr_base,
    )


def test_build_prefix_invariance_and_digest():
    b0, b1, tx_e, addr_base = _make_banks()
    ak = _kind(b0, "addr")
    ids_early = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    ids_fut = np.array([0, 1, 2, 7], dtype=np.int64)
    ref_early = _ref_counts(8, [(u, v) for u, v, _ in addr_base])[ids_early]
    np.testing.assert_array_equal(b0.raw(ak, 29, ids_early), ref_early)
    np.testing.assert_array_equal(b1.raw(ak, 29, ids_early), ref_early)
    np.testing.assert_array_equal(b0.scalers[ak].mean_, b1.scalers[ak].mean_)
    assert b0.scalers[ak].mean_.shape == (6,)
    r0, r1 = b0.raw(ak, 34, ids_fut), b1.raw(ak, 34, ids_fut)
    assert r0[0, 5] == 0.0 and r1[0, 5] == 1.0 and r0[3, 2] == 0.0 and r1[3, 2] == 1.0
    assert isinstance(b0.digest, str) and b0.digest and isinstance(b1.digest, str) and b1.digest
    assert b0.digest == w.build(_StubCtx(tx_e, addr_base)).digest and b0.digest != b1.digest


def test_build_noise_rng_isolation():
    b0, _, _, _ = _make_banks()
    ak, tk = _kind(b0, "addr"), _kind(b0, "t")
    ids = np.array([0, 1, 2, 3], dtype=np.int64)
    np.random.seed(12345)
    exp_np = np.random.random(4)
    random.seed(12345)
    exp_py = [random.random() for _ in range(4)]
    np.random.seed(12345)
    random.seed(12345)
    x1 = np.asarray(b0.extra(ak, 34, ids, "C2", 7))
    np.testing.assert_array_equal(np.random.random(4), exp_np)
    assert [random.random() for _ in range(4)] == exp_py
    assert x1.shape == (4, 6) and np.issubdtype(x1.dtype, np.floating) and np.all(np.isfinite(x1))
    np.random.seed(99999)
    _ = np.random.random(8)
    random.seed(99999)
    _ = random.random()
    _ = b0.extra(tk, 34, ids, "C2", 7)
    np.testing.assert_array_equal(x1, np.asarray(b0.extra(ak, 34, ids, "C2", 7)))
    assert any(
        not np.array_equal(x1, np.asarray(b0.extra(ak, 34, ids, "C2", s))) for s in (8, 9, 10)
    )


def test_cross_step_spends_rejected():
    import pytest

    with pytest.raises(ValueError, match="snapshots"):
        w.build(_StubCtx([(0, 5, 29)], []))


def test_future_projection_edge_does_not_enter_through_target_degree():
    b0, b1, _, _ = _make_banks()
    assert b0.raw("address", 29, [2])[0, 3] == b1.raw("address", 29, [2])[0, 3] == 0
    assert b1.raw("address", 34, [2])[0, 3] == 1
    # Deliberate full-prefix masking error changes the past row.
    assert b1.raw("address", 34, [0])[0, 5] != b1.raw("address", 29, [0])[0, 5]
