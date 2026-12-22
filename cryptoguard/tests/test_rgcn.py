"""Tests for cryptoguard.models.gnn.rgcn."""

from __future__ import annotations

import io
import math

import pytest
import torch

from cryptoguard.models.gnn.rgcn import RGCN, RGCNLayer, StudyConfig


def _valid_config(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "code": "T0",
        "mode": "independent",
        "seed": 42,
        "hidden_dim": 64,
        "num_bases": 1,
        "train_end": 29,
        "val_end": 34,
        "fanouts": [15, 10],
        "dropout": 0.3,
    }
    cfg.update(overrides)
    return cfg


def test_hand_oracle_unequal_degrees_and_exact_logits() -> None:
    edge_types = [("user", "r1", "item"), ("item", "r2", "item")]
    model = RGCN(
        {"user": 2, "item": 2},
        edge_types,
        "item",
        hidden_dim=2,
        dropout=0.0,
        mode="independent",
    )
    model.eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.input_projections["user"].weight.copy_(torch.eye(2))
        model.input_projections["item"].weight.copy_(torch.eye(2))
        model.layers[0].root_linears["item"].weight.copy_(torch.eye(2))
        r1_idx = model.layers[0].edge_types.index(("user", "r1", "item"))
        r2_idx = model.layers[0].edge_types.index(("item", "r2", "item"))
        model.layers[0].rel_linears[r1_idx].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        model.layers[0].rel_linears[r2_idx].weight.copy_(torch.tensor([[0.5, 0.0], [0.0, 0.5]]))
        model.layers[1].root_linears["item"].weight.copy_(torch.eye(2))
        model.classifier.weight.copy_(torch.tensor([[1.0, 2.0]]))
        model.classifier.bias.copy_(torch.tensor([0.5]))

    x_dict = {
        "user": torch.tensor([[2.0, 0.0], [4.0, 2.0]]),
        "item": torch.tensor([[1.0, 1.0], [0.0, 2.0], [3.0, 0.0]]),
    }
    edge_index_dict = {
        ("user", "r1", "item"): torch.tensor([[0, 1, 0], [0, 0, 1]]),
        ("item", "r2", "item"): torch.tensor([[2], [0]]),
    }
    logits = model(x_dict, edge_index_dict)
    # item 0: root=[1,1] + r1_mean([2,0],[4,2])=[3,1] + r2_mean([3,0])=[1.5,0] -> [5.5, 2.0]
    # item 1: root=[0,2] + r1_mean([2,0])=[2,0] + r2_mean=0 -> [2.0, 2.0]
    # item 2: root=[3,0] + 0 + 0 -> [3.0, 0.0]
    # layer2 has only root=I -> same; classifier: x0 + 2*x1 + 0.5
    expected = torch.tensor([5.5 + 4.0 + 0.5, 2.0 + 4.0 + 0.5, 3.0 + 0.5])
    assert logits.shape == (3,)
    assert torch.allclose(logits, expected, atol=1e-6)


def test_relation_specific_gradients_and_basis_equivalence() -> None:
    edge_types = [("a", "r1", "t"), ("a", "r2", "t")]
    layer_ind = RGCNLayer(3, 4, ["t"], edge_types, mode="independent")
    layer_basis = RGCNLayer(3, 4, ["t"], edge_types, mode="basis", num_bases=2)
    with torch.no_grad():
        layer_basis.root_linears["t"].weight.copy_(layer_ind.root_linears["t"].weight)
        layer_basis.biases["t"].copy_(layer_ind.biases["t"])
        layer_basis.basis_coeffs.copy_(torch.eye(2))
        layer_basis.bases[0].copy_(layer_ind.rel_linears[0].weight)
        layer_basis.bases[1].copy_(layer_ind.rel_linears[1].weight)

    x = {"a": torch.randn(3, 3), "t": torch.randn(2, 3)}
    edges = {
        ("a", "r1", "t"): torch.tensor([[0, 1], [0, 1]]),
        ("a", "r2", "t"): torch.tensor([[2], [1]]),
    }
    out_ind = layer_ind(x, edges)["t"]
    out_basis = layer_basis(x, edges)["t"]
    assert torch.allclose(out_ind, out_basis, atol=1e-6)

    out_ind.sum().backward()
    assert layer_ind.rel_linears[0].weight.grad is not None
    assert layer_ind.rel_linears[1].weight.grad is not None
    assert not torch.allclose(
        layer_ind.rel_linears[0].weight.grad,
        layer_ind.rel_linears[1].weight.grad,
    )


def test_edge_order_and_node_permutation_invariance() -> None:
    edge_types = [("a", "r1", "t"), ("t", "r2", "t")]
    model = RGCN({"a": 3, "t": 3}, edge_types, "t", hidden_dim=4, dropout=0.0)
    model.eval()
    x_a = torch.randn(3, 3)
    x_t = torch.randn(4, 3)
    e1 = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 2]])
    e2 = torch.tensor([[1, 2], [0, 3]])

    out1 = model(
        {"a": x_a, "t": x_t},
        {("a", "r1", "t"): e1, ("t", "r2", "t"): e2},
    )
    perm_e1 = torch.tensor([3, 1, 0, 2])
    out2 = model(
        {"a": x_a, "t": x_t},
        {("a", "r1", "t"): e1[:, perm_e1], ("t", "r2", "t"): e2},
    )
    assert torch.allclose(out1, out2, atol=1e-6)

    perm_t = torch.tensor([2, 0, 3, 1])
    inv_t = torch.argsort(perm_t)
    e1_p = torch.stack([e1[0], inv_t[e1[1]]])
    e2_p = torch.stack([inv_t[e2[0]], inv_t[e2[1]]])
    out_p = model(
        {"a": x_a, "t": x_t[perm_t]},
        {("a", "r1", "t"): e1_p, ("t", "r2", "t"): e2_p},
    )
    assert torch.allclose(out_p, out1[perm_t], atol=1e-6)


def test_empties_isolated_and_parallel_edges() -> None:
    edge_types = [("a", "r1", "t")]
    model = RGCN({"a": 2, "t": 2}, edge_types, "t", hidden_dim=3, dropout=0.0)
    model.eval()

    x = {"a": torch.randn(2, 2), "t": torch.randn(3, 2)}
    out_empty = model(x, {})
    out_zero_edges = model(x, {("a", "r1", "t"): torch.empty((2, 0), dtype=torch.long)})
    assert torch.allclose(out_empty, out_zero_edges, atol=1e-6)

    # Parallel edges with identical source should equal single edge mean
    x_same = {"a": torch.tensor([[1.0, 2.0], [9.0, 9.0]]), "t": torch.randn(2, 2)}
    out_single = model(x_same, {("a", "r1", "t"): torch.tensor([[0], [0]])})
    out_parallel = model(x_same, {("a", "r1", "t"): torch.tensor([[0, 0, 0], [0, 0, 0]])})
    assert torch.allclose(out_single, out_parallel, atol=1e-6)

    # Empty target nodes
    out_no_target = model({"a": torch.randn(2, 2), "t": torch.empty((0, 2))}, {})
    assert out_no_target.shape == (0,)


def test_pruning_projections_and_parameter_count() -> None:
    edge_types = [
        ("far", "e_far", "mid"),
        ("mid", "e_mid", "src"),
        ("src", "e_src", "dst"),
        ("unreach", "e_un", "other"),
    ]
    in_ch = {"far": 2, "mid": 3, "src": 4, "dst": 5, "unreach": 6, "other": 7}
    model = RGCN(in_ch, edge_types, "dst", hidden_dim=8, mode="tied")

    assert set(model.input_projections.keys()) == {"mid", "src", "dst"}
    assert model.layers[1].edge_types == (("src", "e_src", "dst"),)
    assert model.layers[0].edge_types == (
        ("mid", "e_mid", "src"),
        ("src", "e_src", "dst"),
    )

    # Tied mode: 1 shared_linear per layer + root_linears + biases + projections + classifier
    proj_params = sum((d * 8 + 8) for d in (3, 4, 5))
    l0_params = 2 * (8 * 8 + 8) + 8 * 8  # dst in {dst, src}, 1 shared_linear
    l1_params = 1 * (8 * 8 + 8) + 8 * 8  # dst in {dst}, 1 shared_linear
    cls_params = 8 + 1
    expected_total = proj_params + l0_params + l1_params + cls_params
    assert sum(p.numel() for p in model.parameters()) == expected_total


def test_checkpoint_restoration_and_seed_reproducibility() -> None:
    edge_types = [("a", "r", "t")]
    torch.manual_seed(42)
    m1 = RGCN({"a": 4, "t": 4}, edge_types, "t", hidden_dim=8, dropout=0.0)
    torch.manual_seed(42)
    m2 = RGCN({"a": 4, "t": 4}, edge_types, "t", hidden_dim=8, dropout=0.0)
    x = {"a": torch.randn(3, 4), "t": torch.randn(2, 4)}
    edges = {("a", "r", "t"): torch.tensor([[0, 1], [0, 1]])}
    m1.eval()
    m2.eval()
    assert torch.allclose(m1(x, edges), m2(x, edges), atol=1e-6)

    buf = io.BytesIO()
    torch.save(m1.state_dict(), buf)
    buf.seek(0)
    m3 = RGCN({"a": 4, "t": 4}, edge_types, "t", hidden_dim=8, dropout=0.0)
    m3.load_state_dict(torch.load(buf, weights_only=True))
    m3.eval()
    assert torch.allclose(m1(x, edges), m3(x, edges), atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_cuda_parity() -> None:
    edge_types = [("a", "r", "t")]
    model_cpu = RGCN({"a": 4, "t": 4}, edge_types, "t", hidden_dim=8, dropout=0.0)
    model_cpu.eval()
    model_gpu = RGCN({"a": 4, "t": 4}, edge_types, "t", hidden_dim=8, dropout=0.0).cuda()
    model_gpu.load_state_dict(model_cpu.state_dict())
    model_gpu.eval()

    x_cpu = {"a": torch.randn(3, 4), "t": torch.randn(2, 4)}
    e_cpu = {("a", "r", "t"): torch.tensor([[0, 1], [0, 1]])}
    x_gpu = {k: v.cuda() for k, v in x_cpu.items()}
    e_gpu = {k: v.cuda() for k, v in e_cpu.items()}
    assert torch.allclose(model_cpu(x_cpu, e_cpu), model_gpu(x_gpu, e_gpu).cpu(), atol=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_channels_by_type": {}, "edge_types": [], "target_node_type": "t"},
        {"in_channels_by_type": {"t": 0}, "edge_types": [], "target_node_type": "t"},
        {"in_channels_by_type": {"t": True}, "edge_types": [], "target_node_type": "t"},
        {"in_channels_by_type": {"t": 4}, "edge_types": [], "target_node_type": "x"},
        {
            "in_channels_by_type": {"t": 4},
            "edge_types": [("t", "r", "t"), ("t", "r", "t")],
            "target_node_type": "t",
        },
        {"in_channels_by_type": {"t": 4}, "edge_types": [], "target_node_type": "t", "mode": "bad"},
        {
            "in_channels_by_type": {"t": 4},
            "edge_types": [],
            "target_node_type": "t",
            "num_bases": 0,
        },
        {
            "in_channels_by_type": {"t": 4},
            "edge_types": [],
            "target_node_type": "t",
            "dropout": 1.0,
        },
        {
            "in_channels_by_type": {"t": 4},
            "edge_types": [],
            "target_node_type": "t",
            "dropout": math.nan,
        },
    ],
)
def test_invalid_rgcn_args(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RGCN(**kwargs)  # type: ignore[arg-type]


def test_study_config_validation() -> None:
    cfg = StudyConfig.from_dict(_valid_config(code="T2", mode="basis"))
    assert cfg.code == "T2"
    assert cfg.fanouts == (15, 10)

    for bad in [
        _valid_config(code="BAD"),
        _valid_config(code="T0", mode="tied"),
        _valid_config(seed=99),
        _valid_config(seed=True),
        _valid_config(hidden_dim=32),
        _valid_config(num_bases=2),
        _valid_config(train_end=30),
        _valid_config(val_end=35),
        _valid_config(fanouts=[15, 11]),
        _valid_config(fanouts=[True, 10]),
        _valid_config(dropout=0.5),
        _valid_config(dropout=False),
        {**_valid_config(), "extra": 1},
        {k: v for k, v in _valid_config().items() if k != "code"},
    ]:
        with pytest.raises(ValueError):
            StudyConfig.from_dict(bad)
