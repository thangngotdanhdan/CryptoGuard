from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

try:
    from cryptoguard.models.gnn.hgt import HGT, HGTLayer, normalize
except ImportError:
    from hgt import HGT, HGTLayer, normalize


def _make_graph(
    with_tx_tx: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[
    dict[str, int],
    list[tuple[str, str, str]],
    dict[str, torch.Tensor],
    dict[tuple[str, str, str], torch.Tensor],
]:
    in_channels = {"transaction": 8, "address": 6}
    relations = [
        ("address", "sends", "transaction"),
        ("transaction", "pays", "address"),
    ]
    if with_tx_tx:
        relations.append(("transaction", "next", "transaction"))

    x = {
        "transaction": torch.randn(5, 8, dtype=dtype),
        "address": torch.randn(4, 6, dtype=dtype),
    }
    edges = {
        ("address", "sends", "transaction"): torch.tensor(
            [[0, 1, 2, 0], [0, 0, 2, 3]], dtype=torch.long
        ),
        ("transaction", "pays", "address"): torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long),
    }
    if with_tx_tx:
        edges[("transaction", "next", "transaction")] = torch.tensor(
            [[0, 1, 2], [1, 0, 3]], dtype=torch.long
        )
    return in_channels, relations, x, edges


def test_normalize_cross_relation_oracle() -> None:
    scores = torch.tensor(
        [
            [1.0, -2.0],
            [3.0, 0.0],
            [1.0, 2.0],
            [5.0, 4.0],
        ],
        dtype=torch.float64,
    )
    dst = torch.tensor([2, 0, 2, 2], dtype=torch.long)

    weights = normalize(scores, dst, n=4, uniform=False)

    exp_dst2_h0 = torch.softmax(torch.tensor([1.0, 1.0, 5.0], dtype=torch.float64), dim=0)
    exp_dst2_h1 = torch.softmax(torch.tensor([-2.0, 2.0, 4.0], dtype=torch.float64), dim=0)

    expected = torch.tensor(
        [
            [exp_dst2_h0[0], exp_dst2_h1[0]],
            [1.0, 1.0],
            [exp_dst2_h0[1], exp_dst2_h1[1]],
            [exp_dst2_h0[2], exp_dst2_h1[2]],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(weights, expected, atol=1e-12, rtol=1e-12)

    u_weights = normalize(scores, dst, n=4, uniform=True)
    u_expected = torch.tensor(
        [
            [1.0 / 3.0, 1.0 / 3.0],
            [1.0, 1.0],
            [1.0 / 3.0, 1.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(u_weights, u_expected, atol=1e-12, rtol=1e-12)


def test_normalize_empty() -> None:
    scores = torch.empty((0, 4), dtype=torch.float32)
    dst = torch.empty((0,), dtype=torch.long)
    out = normalize(scores, dst, n=3, uniform=False)
    assert out.shape == (0, 4)


def test_uniform_layer_averaging_oracle() -> None:
    torch.manual_seed(0)
    relations = [
        ("address", "sends", "transaction"),
        ("transaction", "next", "transaction"),
    ]
    layer = HGTLayer(relations=relations, hidden_dim=64, num_heads=4, dropout=0.0, uniform=True)
    layer.eval()
    layer.double()

    h = {
        "address": torch.randn(2, 64, dtype=torch.float64),
        "transaction": torch.randn(3, 64, dtype=torch.float64),
    }
    edges = {
        ("address", "sends", "transaction"): torch.tensor([[0, 1], [0, 0]], dtype=torch.long),
        ("transaction", "next", "transaction"): torch.tensor([[1], [0]], dtype=torch.long),
    }
    out = layer(h, edges)

    # Node 1 and 2 of transaction have no incoming edges -> exact root
    assert torch.equal(out["transaction"][1], h["transaction"][1])
    assert torch.equal(out["transaction"][2], h["transaction"][2])

    # Node 0 of transaction has 3 incoming edges: 2 from address->tx, 1 from tx->tx
    v_addr = layer.v_proj["address"](h["address"]).view(2, 4, 16)
    v_tx = layer.v_proj["transaction"](h["transaction"]).view(3, 4, 16)

    m0 = torch.matmul(v_addr[0].unsqueeze(1), layer.r_msg["address__sends__transaction"]).squeeze(1)
    m1 = torch.matmul(v_addr[1].unsqueeze(1), layer.r_msg["address__sends__transaction"]).squeeze(1)
    m2 = torch.matmul(v_tx[1].unsqueeze(1), layer.r_msg["transaction__next__transaction"]).squeeze(
        1
    )

    avg = ((m0 + m1 + m2) / 3.0).reshape(1, 64)
    upd = F.gelu(layer.out_proj["transaction"](avg)).squeeze(0)
    alpha = torch.sigmoid(layer.gates["transaction"])
    expected_0 = alpha * upd + (1.0 - alpha) * h["transaction"][0]

    assert torch.allclose(out["transaction"][0], expected_0, atol=1e-12, rtol=1e-12)


def test_learned_layer_hand_oracle_fp64() -> None:
    torch.manual_seed(42)
    relations = [
        ("address", "sends", "transaction"),
        ("transaction", "next", "transaction"),
    ]
    layer = HGTLayer(relations=relations, hidden_dim=64, num_heads=4, dropout=0.0, uniform=False)
    layer.eval()
    layer.double()

    # Explicitly set nonsymmetric transforms and distinct priors
    with torch.no_grad():
        for h_idx in range(4):
            layer.r_att["address__sends__transaction"][h_idx].copy_(
                torch.arange(256, dtype=torch.float64).view(16, 16) * 0.01 * (h_idx + 1)
            )
            layer.r_att["transaction__next__transaction"][h_idx].copy_(
                torch.arange(256, dtype=torch.float64).view(16, 16).t() * 0.015 * (h_idx + 1)
            )
            layer.r_msg["address__sends__transaction"][h_idx].copy_(
                torch.randn(16, 16, dtype=torch.float64)
            )
            layer.r_msg["transaction__next__transaction"][h_idx].copy_(
                torch.randn(16, 16, dtype=torch.float64)
            )
        layer.prior["address__sends__transaction"].copy_(
            torch.tensor([1.1, 0.8, 1.3, 0.9], dtype=torch.float64)
        )
        layer.prior["transaction__next__transaction"].copy_(
            torch.tensor([0.7, 1.2, 0.6, 1.4], dtype=torch.float64)
        )
        layer.gates["transaction"].fill_(0.35)

    h = {
        "address": torch.randn(2, 64, dtype=torch.float64, requires_grad=True),
        "transaction": torch.randn(2, 64, dtype=torch.float64, requires_grad=True),
    }
    edges = {
        ("address", "sends", "transaction"): torch.tensor([[0, 1], [0, 0]], dtype=torch.long),
        ("transaction", "next", "transaction"): torch.tensor([[1], [0]], dtype=torch.long),
    }

    out = layer(h, edges)

    # Manual per-edge calculation for destination node 0
    q = layer.q_proj["transaction"](h["transaction"][0]).view(4, 16)
    k_addr = layer.k_proj["address"](h["address"]).view(2, 4, 16)
    v_addr = layer.v_proj["address"](h["address"]).view(2, 4, 16)
    k_tx = layer.k_proj["transaction"](h["transaction"]).view(2, 4, 16)
    v_tx = layer.v_proj["transaction"](h["transaction"]).view(2, 4, 16)

    scale = 4.0
    scores_list = []
    msgs_list = []

    for src_i in (0, 1):
        k_att = torch.matmul(
            k_addr[src_i].unsqueeze(1), layer.r_att["address__sends__transaction"]
        ).squeeze(1)
        s = (q * k_att).sum(dim=-1) * layer.prior["address__sends__transaction"] / scale
        m = torch.matmul(
            v_addr[src_i].unsqueeze(1), layer.r_msg["address__sends__transaction"]
        ).squeeze(1)
        scores_list.append(s)
        msgs_list.append(m)

    k_att_tx = torch.matmul(
        k_tx[1].unsqueeze(1), layer.r_att["transaction__next__transaction"]
    ).squeeze(1)
    s_tx = (q * k_att_tx).sum(dim=-1) * layer.prior["transaction__next__transaction"] / scale
    m_tx = torch.matmul(
        v_tx[1].unsqueeze(1), layer.r_msg["transaction__next__transaction"]
    ).squeeze(1)
    scores_list.append(s_tx)
    msgs_list.append(m_tx)

    scores_mat = torch.stack(scores_list, dim=0)  # [3, 4]
    msgs_mat = torch.stack(msgs_list, dim=0)  # [3, 4, 16]
    attn = torch.softmax(scores_mat, dim=0)
    agg = (attn.unsqueeze(-1) * msgs_mat).sum(dim=0).reshape(1, 64)
    upd = F.gelu(layer.out_proj["transaction"](agg)).squeeze(0)
    alpha = torch.sigmoid(layer.gates["transaction"])
    expected_0 = alpha * upd + (1.0 - alpha) * h["transaction"][0]

    assert torch.allclose(out["transaction"][0], expected_0, atol=1e-12, rtol=1e-12)
    assert torch.equal(out["transaction"][1], h["transaction"][1])

    loss = out["transaction"][0].sum()
    loss.backward()

    assert layer.q_proj["transaction"].weight.grad is not None
    assert layer.k_proj["address"].weight.grad is not None
    assert layer.k_proj["transaction"].weight.grad is not None
    assert layer.r_att["address__sends__transaction"].grad is not None
    assert layer.r_att["transaction__next__transaction"].grad is not None
    assert layer.r_msg["address__sends__transaction"].grad is not None
    assert layer.r_msg["transaction__next__transaction"].grad is not None
    assert layer.prior["address__sends__transaction"].grad is not None
    assert layer.prior["transaction__next__transaction"].grad is not None


@pytest.mark.parametrize("with_tx_tx", [False, True])
def test_hgt_forward_shapes_empty_and_isolated(with_tx_tx: bool) -> None:
    torch.manual_seed(7)
    in_channels, relations, x, edges = _make_graph(with_tx_tx=with_tx_tx)
    model = HGT(in_channels=in_channels, relations=relations, target="transaction")
    model.eval()

    logits = model(x, edges)
    assert logits.ndim == 1
    assert logits.shape == (x["transaction"].shape[0],)

    # Empty edges and missing relations
    empty_logits = model(x, {})
    assert empty_logits.shape == (x["transaction"].shape[0],)

    # Empty tensor for a relation
    partial_edges = {k: v[:, :0] for k, v in edges.items()}
    partial_logits = model(x, partial_edges)
    assert torch.equal(empty_logits, partial_logits)


def test_edge_permutation_invariance() -> None:
    torch.manual_seed(11)
    in_channels, relations, x, edges = _make_graph(with_tx_tx=True)
    model = HGT(in_channels=in_channels, relations=relations, target="transaction")
    model.eval()

    out1 = model(x, edges)

    perm_edges = {}
    for k, v in edges.items():
        perm = torch.randperm(v.shape[1])
        perm_edges[k] = v[:, perm]

    out2 = model(x, perm_edges)
    assert torch.allclose(out1, out2, atol=1e-6, rtol=1e-6)


def test_effective_active_params_and_uniform_omission() -> None:
    in_channels = {"transaction": 8, "address": 6}
    relations = [
        ("address", "sends", "transaction"),
        ("transaction", "pays", "address"),
        ("transaction", "next", "transaction"),
    ]
    learned = HGT(in_channels=in_channels, relations=relations, target="transaction", uniform=False)
    uniform = HGT(in_channels=in_channels, relations=relations, target="transaction", uniform=True)

    # Layer 1 only targets "transaction", so "address" has no q_proj/out_proj/gates in layer1
    assert "address" not in learned.layer1.q_proj
    assert "address" not in learned.layer1.out_proj
    assert "address" not in learned.layer1.gates

    # Uniform omits q_proj, k_proj, r_att, prior
    assert not hasattr(uniform.layer0, "q_proj")
    assert not hasattr(uniform.layer0, "k_proj")
    assert not hasattr(uniform.layer0, "r_att")
    assert not hasattr(uniform.layer0, "prior")

    n_learned = sum(p.numel() for p in learned.parameters())
    n_uniform = sum(p.numel() for p in uniform.parameters())
    assert n_learned > n_uniform


def test_deterministic_adam_step_bitwise() -> None:
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        in_channels, relations, x, edges = _make_graph(with_tx_tx=True)
        y = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])

        def run_step() -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
            torch.manual_seed(1234)
            m = HGT(in_channels=in_channels, relations=relations, target="transaction")
            m.train()
            opt = torch.optim.Adam(m.parameters(), lr=1e-2)
            opt.zero_grad()
            logits = m(x, edges)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            grads = [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]
            opt.step()
            weights = [p.detach().clone() for p in m.parameters()]
            return logits.detach().clone(), grads, weights

        l1, g1, w1 = run_step()
        l2, g2, w2 = run_step()

        assert torch.equal(l1, l2)
        assert len(g1) == len(g2) and len(g1) > 0
        for a, b in zip(g1, g2, strict=True):
            assert torch.equal(a, b)
        for a, b in zip(w1, w2, strict=True):
            assert torch.equal(a, b)
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_strict_serialization_replay() -> None:
    torch.manual_seed(99)
    in_channels, relations, x, edges = _make_graph(with_tx_tx=True)
    m1 = HGT(in_channels=in_channels, relations=relations, target="transaction")
    m1.eval()
    out1 = m1(x, edges)

    state = copy.deepcopy(m1.state_dict())
    m2 = HGT(in_channels=in_channels, relations=relations, target="transaction")
    m2.load_state_dict(state, strict=True)
    m2.eval()
    out2 = m2(x, edges)

    assert torch.equal(out1, out2)
