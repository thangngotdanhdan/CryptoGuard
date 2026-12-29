"""Synthetic pytest suite for m48_features."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from m48_features import assemble, extract, noise, structural
from torch import nn


class _SyntheticHeteroModel(nn.Module):
    """Synthetic heterogeneous GNN with dropout, encode_nodes()[task], and per-task heads."""

    def __init__(
        self,
        in_dims: dict[str, int],
        hidden_dim: int = 64,
        num_classes: int = 2,
        active_task: str = "transaction",
        dropout_p: float = 0.5,
    ) -> None:
        super().__init__()
        self.active_task = active_task
        self.self_proj = nn.ModuleDict(
            {nt: nn.Linear(dim, hidden_dim) for nt, dim in in_dims.items()}
        )
        self.msg_proj = nn.ModuleDict(
            {nt: nn.Linear(dim, hidden_dim, bias=False) for nt, dim in in_dims.items()}
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.out_proj = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in in_dims})
        self.heads = nn.ModuleDict({nt: nn.Linear(hidden_dim, num_classes) for nt in in_dims})
        self.seen_training_flags: list[bool] = []
        self.seen_grad_flags: list[bool] = []

    def encode_nodes(
        self,
        x: dict[str, torch.Tensor],
        edges: dict[tuple[str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        self.seen_training_flags.append(self.training)
        self.seen_grad_flags.append(torch.is_grad_enabled())

        agg: dict[str, torch.Tensor] = {nt: self.self_proj[nt](feat) for nt, feat in x.items()}
        for (src_type, dst_type), edge_index in edges.items():
            if edge_index.numel() == 0:
                continue
            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            msgs = self.msg_proj[src_type](x[src_type][src_idx])
            agg[dst_type] = agg[dst_type].index_add(0, dst_idx, msgs)

        encoded: dict[str, torch.Tensor] = {}
        for nt, h in agg.items():
            h = torch.relu(h)
            h = self.dropout(h)
            encoded[nt] = self.out_proj[nt](h)
        return encoded

    def forward(
        self,
        x: dict[str, torch.Tensor],
        edges: dict[tuple[str, str], torch.Tensor],
    ) -> torch.Tensor:
        encoded = self.encode_nodes(x, edges)
        return self.heads[self.active_task](encoded[self.active_task])


class _NonFiniteModel(nn.Module):
    def __init__(self, bad_value: float) -> None:
        super().__init__()
        self.bad_value = bad_value

    def encode_nodes(self, x: dict[str, torch.Tensor], edges: object) -> dict[str, torch.Tensor]:
        tx = torch.ones((4, 64), dtype=torch.float32)
        tx[2, 5] = self.bad_value
        addr = torch.zeros((3, 64), dtype=torch.float32)
        return {"transaction": tx, "address": addr}


def test_noise_determinism_keying_and_dtypes() -> None:
    ids = np.array([101, 202, 303, 404], dtype=np.int64)
    z_tx_a = noise(ids, "transaction", 7)
    z_tx_b = noise(ids.astype(np.int32), "transaction", np.int64(7))
    z_tx_list = noise([101, 202, 303, 404], "transaction", 7)
    z_addr = noise(ids, "address", 7)
    z_seed2 = noise(ids, "transaction", 8)

    assert z_tx_a.shape == (4, 64)
    assert z_tx_a.dtype == np.float32
    assert z_tx_a.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(z_tx_a))
    assert np.array_equal(z_tx_a, z_tx_b)
    assert np.array_equal(z_tx_a, z_tx_list)
    assert not np.array_equal(z_tx_a, z_addr)
    assert not np.array_equal(z_tx_a, z_seed2)

    empty = noise([], "address", 0)
    assert empty.shape == (0, 64)
    assert empty.dtype == np.float32
    assert empty.flags["C_CONTIGUOUS"]


def test_noise_permutation_subset_and_duplicate_stability() -> None:
    ids = np.array([10, 500, 3, 999999, 42, -7], dtype=np.int64)
    full = noise(ids, "transaction", 42)

    perm = np.array([4, 1, 5, 0, 3, 2], dtype=np.int64)
    permuted = noise(ids[perm], "transaction", 42)
    assert np.array_equal(permuted, full[perm])

    subset = np.array([2, 5, 0], dtype=np.int64)
    sub_out = noise(ids[subset], "transaction", 42)
    assert np.array_equal(sub_out, full[subset])

    dup_ids = np.array([500, 3, 500], dtype=np.int64)
    dup_out = noise(dup_ids, "transaction", 42)
    assert np.array_equal(dup_out[0], full[1])
    assert np.array_equal(dup_out[1], full[2])
    assert np.array_equal(dup_out[2], full[1])


@pytest.mark.parametrize("task", ["transaction", "address"])
def test_noise_gaussian_independence_and_no_ordering_signal(task: str) -> None:
    ids = np.arange(3000, dtype=np.int64)
    z = noise(ids, task, 12345).astype(np.float64)

    assert abs(float(z.mean())) < 0.05
    assert abs(float(z.std()) - 1.0) < 0.05

    cov = np.cov(z, rowvar=False)
    diag = np.diag(cov)
    off_diag = cov - np.diag(diag)
    assert float(np.max(np.abs(diag - 1.0))) < 0.18
    assert float(np.max(np.abs(off_diag))) < 0.15

    # Verify zero linear ordering signal with monotonic node IDs.
    centered_ids = ids.astype(np.float64) - float(ids.mean())
    centered_z = z - z.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(centered_ids) * np.linalg.norm(centered_z, axis=0)
    order_corrs = (centered_ids @ centered_z) / denom
    assert float(np.max(np.abs(order_corrs))) < 0.12

    # Verify zero lag-1 autocorrelation across consecutive rows.
    lag1_corr = float(np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1])
    assert abs(lag1_corr) < 0.05


def test_noise_cross_task_independence() -> None:
    ids = np.arange(3000, dtype=np.int64)
    z_tx = noise(ids, "transaction", 99).astype(np.float64)
    z_addr = noise(ids, "address", 99).astype(np.float64)
    cross_corr = float(np.corrcoef(z_tx.ravel(), z_addr.ravel())[0, 1])
    assert abs(cross_corr) < 0.05


def test_noise_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        noise([1, 2], "invalid", 0)
    with pytest.raises(ValueError):
        noise([1, 2], "TRANSACTION", 0)
    with pytest.raises(ValueError):
        noise([1, 2], "", 0)
    with pytest.raises(ValueError):
        noise([1, 2], "transaction", True)
    with pytest.raises(ValueError):
        noise([1, 2], "transaction", 1.5)
    with pytest.raises(ValueError):
        noise(np.array([[1, 2]], dtype=np.int64), "transaction", 0)
    with pytest.raises(ValueError):
        noise(np.array([1.0, 2.0]), "transaction", 0)
    with pytest.raises(ValueError):
        noise([1, True], "transaction", 0)
    with pytest.raises(ValueError):
        noise(42, "transaction", 0)


def test_structural_exact_counts_isolates_and_multi_incidences() -> None:
    ids = np.array([10, 20, 30, 40], dtype=np.int64)
    incidences = [
        # Incoming edges (table 1: e.g. tx->tx)
        (
            "in",
            np.array([10, 10, 10, 20, 30, 999], dtype=np.int64),
            np.array([100, 100, 101, 100, 200, 300], dtype=np.int64),
            np.array([5, 10, 8, 10, 11, 1], dtype=np.int64),
        ),
        # Incoming edges (table 2: same peer 101 plus new peer 102 for node 10)
        (
            "in",
            np.array([10, 10], dtype=np.int64),
            np.array([101, 102], dtype=np.int64),
            np.array([9, 10], dtype=np.int64),
        ),
        # Outgoing edges
        (
            "out",
            np.array([10, 20, 20, 20, 30], dtype=np.int64),
            np.array([500, 501, 501, 502, 503], dtype=np.int64),
            np.array([10, 1, 2, 12, 15], dtype=np.int64),
        ),
    ]

    # At cutoff=10:
    # node 10: in_edges=5 (peers {100,101,102} -> 3), out_edges=1 (peers {500} -> 1)
    # node 20: in_edges=1 (peers {100} -> 1), out_edges=2 (peers {501} -> 1; t=12 excluded)
    # node 30: only future edges (t=11, 15) -> isolate [0, 0, 0, 0]
    # node 40: no edges at all -> isolate [0, 0, 0, 0]
    got = structural(ids, cutoff=10, incidences=incidences)
    expected_counts = np.array(
        [
            [5, 1, 3, 1],
            [1, 2, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    expected = np.log1p(expected_counts).astype(np.float32)

    assert got.shape == (4, 4)
    assert got.dtype == np.float32
    assert got.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(got))
    assert np.array_equal(got, expected)
    assert np.array_equal(got[2], np.zeros(4, dtype=np.float32))
    assert np.array_equal(got[3], np.zeros(4, dtype=np.float32))

    # Permutation and subset stability
    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    assert np.array_equal(structural(ids[perm], 10, incidences), got[perm])
    assert np.array_equal(structural(ids[[1, 3]], 10, incidences), got[[1, 3]])


def test_structural_future_edge_invariance_and_injection() -> None:
    ids = np.array([1, 2, 3, 4], dtype=np.int64)
    base_incidences = [
        (
            "in",
            np.array([1, 2], dtype=np.int64),
            np.array([50, 51], dtype=np.int64),
            np.array([3.0, 10.0], dtype=np.float64),
        ),
        (
            "out",
            np.array([1, 2], dtype=np.int64),
            np.array([60, 61], dtype=np.int64),
            np.array([5.0, 10.0], dtype=np.float64),
        ),
    ]
    baseline = structural(ids, cutoff=10.0, incidences=base_incidences)

    # Inject numerous future edges strictly after cutoff -> bit-for-bit identical output.
    with_future = base_incidences + [
        (
            "in",
            np.array([1, 2, 3, 4, 4, 4], dtype=np.int64),
            np.array([70, 71, 72, 73, 74, 75], dtype=np.int64),
            np.array([10.0001, 11.0, 12.0, 20.0, 30.0, 100.0], dtype=np.float64),
        ),
        (
            "out",
            np.array([1, 2, 3, 4], dtype=np.int64),
            np.array([80, 81, 82, 83], dtype=np.int64),
            np.array([10.5, 15.0, 10.0001, 50.0], dtype=np.float64),
        ),
    ]
    after_future = structural(ids, cutoff=10.0, incidences=with_future)
    assert np.array_equal(after_future, baseline)

    # Inject a boundary edge at t == cutoff for isolate node 3 -> changes ONLY node 3 incoming cols.
    with_boundary = with_future + [
        (
            "in",
            np.array([3], dtype=np.int64),
            np.array([99], dtype=np.int64),
            np.array([10.0], dtype=np.float64),
        ),
    ]
    after_boundary = structural(ids, cutoff=10.0, incidences=with_boundary)
    assert np.array_equal(after_boundary[[0, 1, 3]], baseline[[0, 1, 3]])
    expected_node3 = np.log1p(np.array([1, 0, 1, 0], dtype=np.float64)).astype(np.float32)
    assert np.array_equal(after_boundary[2], expected_node3)

    # Advancing cutoff brings previously future edges into scope.
    later = structural(ids, cutoff=100.0, incidences=with_future)
    assert later[3, 0] > baseline[3, 0]
    assert later[3, 2] > baseline[3, 2]


def test_structural_node_types_precision_and_efficiency() -> None:
    # Address-style bipartite economic edges (tx->addr in, addr->tx out) with 64-bit ns timestamps.
    t_cut = 1_700_000_000_000_000_000
    addr_ids = np.array([1000, 1001, 1002], dtype=np.int64)
    addr_incidences = [
        (
            "in",
            np.array([1000, 1000, 1001], dtype=np.int64),
            np.array([10, 11, 10], dtype=np.int64),
            np.array([t_cut, t_cut + 1, t_cut - 1], dtype=np.int64),
        ),
        (
            "out",
            np.array([1000, 1001], dtype=np.int64),
            np.array([20, 21], dtype=np.int64),
            np.array([t_cut, t_cut + 1], dtype=np.int64),
        ),
    ]
    addr_stats = structural(addr_ids, cutoff=t_cut, incidences=addr_incidences)
    expected = np.log1p(
        np.array([[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=np.float64)
    ).astype(np.float32)
    assert np.array_equal(addr_stats, expected)

    # Empty incidences and empty ids
    assert np.array_equal(structural(addr_ids, t_cut, []), np.zeros((3, 4), dtype=np.float32))
    empty_out = structural([], t_cut, addr_incidences)
    assert empty_out.shape == (0, 4)
    assert empty_out.dtype == np.float32

    # Vectorized moderate-scale stress test
    rng = np.random.default_rng(0)
    n_nodes = 4000
    n_edges = 40000
    big_ids = np.arange(n_nodes, dtype=np.int64)
    big_inc = [
        (
            "in",
            rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
            rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
            rng.integers(0, 100, size=n_edges, dtype=np.int64),
        ),
        (
            "out",
            rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
            rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
            rng.integers(0, 100, size=n_edges, dtype=np.int64),
        ),
    ]
    big_stats = structural(big_ids, cutoff=50, incidences=big_inc)
    assert big_stats.shape == (n_nodes, 4)
    assert big_stats.dtype == np.float32
    assert np.all(np.isfinite(big_stats))
    assert np.all(big_stats[:, 0] >= big_stats[:, 2])
    assert np.all(big_stats[:, 1] >= big_stats[:, 3])


def test_structural_rejects_malformed_inputs() -> None:
    valid_t = np.array([1, 2], dtype=np.int64)
    valid_p = np.array([3, 4], dtype=np.int64)
    valid_e = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(ValueError):
        structural([1, 2], float("nan"), [])
    with pytest.raises(ValueError):
        structural([1, 2], float("inf"), [])
    with pytest.raises(ValueError):
        structural([1, 2], True, [])
    with pytest.raises(ValueError):
        structural([1, 2], 5, ("in", valid_t, valid_p, valid_e))  # not list of tuples
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("in", valid_t, valid_p)])  # wrong tuple arity
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("both", valid_t, valid_p, valid_e)])  # bad direction
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("IN", valid_t, valid_p, valid_e)])  # case-sensitive direction
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("in", valid_t, valid_p[:1], valid_e)])  # length mismatch
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("in", valid_t.reshape(1, 2), valid_p, valid_e)])  # 2D
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("in", np.array([1.0, 2.0]), valid_p, valid_e)])  # float target_ids
    with pytest.raises(ValueError):
        structural([1, 2], 5, [("in", valid_t, np.array([True, False]), valid_e)])  # bool peers
    with pytest.raises(ValueError):
        # Non-finite edge_time must be rejected even on non-target edges and empty target ids.
        structural(
            [],
            5,
            [
                (
                    "in",
                    np.array([99], dtype=np.int64),
                    np.array([1], dtype=np.int64),
                    np.array([np.nan]),
                )
            ],
        )


@pytest.mark.parametrize("task", ["transaction", "address"])
def test_assemble_all_arms_and_node_types(task: str) -> None:
    rng = np.random.default_rng(7)
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    raw_f = np.asfortranarray(rng.normal(size=(5, 6)).astype(np.float64))
    z = rng.normal(size=(5, 64)).astype(np.float32)
    stats = rng.uniform(0.0, 3.0, size=(5, 4)).astype(np.float32)

    m_x = assemble("X", ids, raw_f, None, None, None, None, None)
    m_z = assemble("Z", ids, None, ids, z, None, None, None)
    m_xz = assemble("XZ", ids, raw_f, ids, z, None, None, None)
    m_xn = assemble("XN", ids, raw_f, None, None, None, task, 11)
    m_xs = assemble("XS", ids, raw_f, None, None, stats, None, None)

    for mat in (m_x, m_z, m_xz, m_xn, m_xs):
        assert mat.dtype == np.float32
        assert mat.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(mat))

    raw_f32 = raw_f.astype(np.float32)
    assert m_x.shape == (5, 6)
    assert np.array_equal(m_x, raw_f32)
    assert m_z.shape == (5, 64)
    assert np.array_equal(m_z, z)
    assert m_xz.shape == (5, 70)
    assert np.array_equal(m_xz[:, :6], raw_f32)
    assert np.array_equal(m_xz[:, 6:], z)
    assert m_xn.shape == (5, 70)
    assert np.array_equal(m_xn[:, :6], raw_f32)
    assert np.array_equal(m_xn[:, 6:], noise(ids, task, 11))
    assert m_xs.shape == (5, 10)
    assert np.array_equal(m_xs[:, :6], raw_f32)
    assert np.array_equal(m_xs[:, 6:], stats)

    # Returned array must not alias caller buffer.
    raw_copy = raw_f32.copy()
    m_x_from_c = assemble("X", ids, raw_copy)
    raw_copy[0, 0] = -999.0
    assert m_x_from_c[0, 0] != -999.0


def test_assemble_invalid_joins_and_rejections() -> None:
    ids = np.array([10, 20, 30], dtype=np.int64)
    raw = np.ones((3, 4), dtype=np.float32)
    z = np.ones((3, 64), dtype=np.float32)
    stats = np.ones((3, 4), dtype=np.float32)

    # Duplicate target IDs rejected for all arms
    dup_ids = np.array([10, 20, 10], dtype=np.int64)
    for arm in ("X", "Z", "XZ", "XN", "XS"):
        with pytest.raises(ValueError):
            assemble(arm, dup_ids, raw, dup_ids, z, stats, "transaction", 0)

    # Wrong-order join rejected
    wrong_order = np.array([20, 10, 30], dtype=np.int64)
    for arm in ("Z", "XZ"):
        with pytest.raises(ValueError):
            assemble(arm, ids, raw, wrong_order, z, stats, "transaction", 0)

    # Missing target ID in z_ids rejected
    with pytest.raises(ValueError):
        assemble("XZ", ids, raw, np.array([10, 20]), z[:2], stats, "transaction", 0)

    # Extra ID in z_ids rejected
    with pytest.raises(ValueError):
        assemble(
            "Z",
            ids,
            raw,
            np.array([10, 20, 30, 40]),
            np.ones((4, 64), dtype=np.float32),
            stats,
            "transaction",
            0,
        )

    # Duplicate ID in z_ids rejected
    with pytest.raises(ValueError):
        assemble("Z", ids, raw, np.array([10, 10, 30]), z, stats, "transaction", 0)

    # z_ids / z row count mismatch rejected
    with pytest.raises(ValueError):
        assemble("Z", ids, raw, ids, np.ones((2, 64), dtype=np.float32), stats, "transaction", 0)

    # Embedding width != 64 rejected
    with pytest.raises(ValueError):
        assemble("Z", ids, raw, ids, np.ones((3, 32), dtype=np.float32), stats, "transaction", 0)
    with pytest.raises(ValueError):
        assemble("XZ", ids, raw, ids, np.ones((3, 65), dtype=np.float32), stats, "transaction", 0)

    # Non-finite values rejected (NaN, Inf, float32 overflow)
    bad_raw_nan = raw.copy()
    bad_raw_nan[1, 0] = np.nan
    with pytest.raises(ValueError):
        assemble("X", ids, bad_raw_nan)

    bad_raw_overflow = np.array([[1e300, 0.0], [1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        assemble("X", ids, bad_raw_overflow)

    bad_z_inf = z.copy()
    bad_z_inf[0, 63] = np.inf
    with pytest.raises(ValueError):
        assemble("Z", ids, None, ids, bad_z_inf)

    bad_stats_nan = stats.copy()
    bad_stats_nan[2, 1] = -np.inf
    with pytest.raises(ValueError):
        assemble("XS", ids, raw, None, None, bad_stats_nan)

    # Invalid arm or missing required args
    with pytest.raises(ValueError):
        assemble("BAD", ids, raw, ids, z, stats, "transaction", 0)
    with pytest.raises(ValueError):
        assemble("XN", ids, raw, None, None, None, None, 0)
    with pytest.raises(ValueError):
        assemble("XN", ids, raw, None, None, None, "transaction", None)
    with pytest.raises(ValueError):
        assemble("XS", ids, raw, None, None, None)
    with pytest.raises(ValueError):
        assemble("X", ids, np.ones((3,), dtype=np.float32))


@pytest.mark.parametrize("task", ["transaction", "address"])
def test_extract_eval_no_grad_no_dropout_and_head_logits(task: str) -> None:
    torch.manual_seed(123)
    model = _SyntheticHeteroModel(
        in_dims={"transaction": 5, "address": 3},
        hidden_dim=64,
        num_classes=2,
        active_task=task,
        dropout_p=0.5,
    )
    x = {
        "transaction": torch.randn(10, 5, requires_grad=True),
        "address": torch.randn(7, 3, requires_grad=True),
    }
    edges = {
        ("transaction", "transaction"): torch.tensor(
            [[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long
        ),
        ("address", "transaction"): torch.tensor(
            [[0, 1, 2, 3, 4], [0, 2, 4, 6, 8]], dtype=torch.long
        ),
        ("transaction", "address"): torch.tensor([[1, 3, 5, 7], [0, 2, 4, 6]], dtype=torch.long),
    }
    positions = [5, 0, 3, 1]

    # Confirm dropout is active when running directly in training mode.
    model.train()
    with torch.no_grad():
        train_a = model.encode_nodes(x, edges)[task][positions]
        train_b = model.encode_nodes(x, edges)[task][positions]
    assert not torch.allclose(train_a, train_b)

    # Keep model in train mode and grad enabled prior to calling extract.
    model.seen_training_flags.clear()
    model.seen_grad_flags.clear()
    model.train()
    with torch.enable_grad():
        z1 = extract(model, x, edges, task, positions)
        z2 = extract(model, x, edges, task, np.array(positions, dtype=np.int32))
        z3 = extract(model, x, edges, task, torch.tensor(positions, dtype=torch.int64))

    assert model.training is True
    assert model.seen_training_flags == [False, False, False]
    assert model.seen_grad_flags == [False, False, False]
    assert isinstance(z1, torch.Tensor)
    assert z1.shape == (len(positions), 64)
    assert z1.is_contiguous()
    assert not z1.requires_grad
    assert z1.grad_fn is None
    assert bool(torch.isfinite(z1).all().item())
    assert torch.equal(z1, z2)
    assert torch.equal(z1, z3)

    # Verify head logits on extracted penultimate embeddings equal model(x, edges)[positions].
    model.eval()
    with torch.no_grad():
        full_logits = model(x, edges)[positions]
        head_logits = model.heads[task](z1)
    assert torch.allclose(head_logits, full_logits, atol=1e-6, rtol=1e-5)

    # End-to-end compatibility with assemble()
    node_ids = np.array([100 + p for p in positions], dtype=np.int64)
    raw = x[task].detach().cpu().numpy()[positions]
    assembled = assemble("XZ", node_ids, raw, node_ids, z1.cpu().numpy(), None, task, 0)
    assert assembled.shape == (len(positions), raw.shape[1] + 64)
    assert assembled.dtype == np.float32
    assert np.all(np.isfinite(assembled))


def test_extract_empty_and_rejections() -> None:
    torch.manual_seed(7)
    model = _SyntheticHeteroModel(in_dims={"transaction": 4, "address": 4}, hidden_dim=64)
    x = {"transaction": torch.randn(4, 4), "address": torch.randn(3, 4)}
    edges: dict[tuple[str, str], torch.Tensor] = {}

    empty_z = extract(model, x, edges, "address", [])
    assert empty_z.shape == (0, 64)
    assert not empty_z.requires_grad

    with pytest.raises(ValueError):
        extract(model, x, edges, "unknown_type", [0])
    with pytest.raises(ValueError):
        extract(model, x, edges, "", [0])
    with pytest.raises(ValueError):
        extract(model, x, edges, "transaction", [-1])
    with pytest.raises(ValueError):
        extract(model, x, edges, "transaction", [4])
    with pytest.raises(ValueError):
        extract(model, x, edges, "transaction", torch.tensor([True, False]))
    with pytest.raises(ValueError):
        extract(model, x, edges, "transaction", [[0, 1]])
    with pytest.raises(ValueError):
        extract(object(), x, edges, "transaction", [0])

    # Non-finite embeddings must be rejected and training state must still be restored.
    for bad_val in (float("nan"), float("inf")):
        bad_model = _NonFiniteModel(bad_val)
        bad_model.train()
        with pytest.raises(ValueError):
            extract(bad_model, x, edges, "transaction", [0, 2])
        assert bad_model.training is True


def test_label_free_api_and_pipeline() -> None:
    for fn in (noise, structural, assemble, extract):
        params = set(inspect.signature(fn).parameters.keys())
        assert not (params & {"y", "label", "labels", "target", "targets"})

    ids = np.array([10, 20, 30], dtype=np.int64)
    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    z = noise(ids, "transaction", 1)
    incidences = [
        (
            "in",
            np.array([10, 20], dtype=np.int64),
            np.array([99, 98], dtype=np.int64),
            np.array([1, 2], dtype=np.int64),
        )
    ]
    stats = structural(ids, cutoff=2, incidences=incidences)

    # Changing external labels (never passed into feature builders) leaves all arms identical.
    _labels_a = np.array([0, 1, 0], dtype=np.int64)
    _labels_b = np.array([1, 0, 1], dtype=np.int64)
    assert not np.array_equal(_labels_a, _labels_b)

    for arm in ("X", "Z", "XZ", "XN", "XS"):
        out_a = assemble(arm, ids, raw, ids, z, stats, "transaction", 5)
        out_b = assemble(arm, ids, raw, ids, z, stats, "transaction", 5)
        assert np.array_equal(out_a, out_b)
