"""Regression tests for deterministic R-GCN core, RNG setup, and threshold boundary audits."""

from __future__ import annotations

import io
import json
import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from rgcn_v2_core import (
    DeterministicRGCN,
    boundary,
    canonicalize_edge_index,
    capture_rng,
    restore_rng,
    setup,
    threshold,
)
from torch import Tensor

from cryptoguard.models.gnn.rgcn import RGCN, EdgeType

DEVICES: list[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

IN_CHANNELS: dict[str, int] = {
    "tx": 4,
    "addr": 3,
    "cluster": 2,
    "unused": 2,
}
TARGET_TYPE = "tx"
EDGE_TYPES: tuple[EdgeType, ...] = (
    ("addr", "pays", "tx"),
    ("tx", "flows_to", "tx"),
    ("tx", "empty_rel", "tx"),
    ("cluster", "owns", "addr"),
    ("unused", "noise", "unused"),
)


def _make_tiny_graph(
    device: str,
    *,
    seed: int = 101,
) -> tuple[dict[str, Tensor], dict[EdgeType, Tensor], Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_dict: dict[str, Tensor] = {
        "tx": torch.randn((5, 4), generator=gen, dtype=torch.float32).to(device),
        "addr": torch.randn((4, 3), generator=gen, dtype=torch.float32).to(device),
        "cluster": torch.randn((3, 2), generator=gen, dtype=torch.float32).to(device),
        "unused": torch.randn((2, 2), generator=gen, dtype=torch.float32).to(device),
    }
    # Deliberately unsorted edges with duplicates; tx node 4 is fully isolated.
    edge_index_dict: dict[EdgeType, Tensor] = {
        ("addr", "pays", "tx"): torch.tensor(
            [[2, 0, 2, 1, 0, 3], [1, 0, 1, 3, 2, 0]], dtype=torch.long, device=device
        ),
        ("tx", "flows_to", "tx"): torch.tensor(
            [[3, 1, 1, 0, 2], [2, 0, 0, 1, 2]], dtype=torch.long, device=device
        ),
        ("tx", "empty_rel", "tx"): torch.empty((2, 0), dtype=torch.long, device=device),
        ("cluster", "owns", "addr"): torch.tensor(
            [[2, 0, 2, 1], [1, 0, 1, 2]], dtype=torch.long, device=device
        ),
        ("unused", "noise", "unused"): torch.tensor(
            [[1, 0], [0, 1]], dtype=torch.long, device=device
        ),
    }
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32, device=device)
    return x_dict, edge_index_dict, labels


def _shuffle_edge_index_dict(
    edge_index_dict: dict[EdgeType, Tensor],
    *,
    seed: int,
) -> dict[EdgeType, Tensor]:
    rng = random.Random(seed)
    shuffled: dict[EdgeType, Tensor] = {}
    for et, edges in edge_index_dict.items():
        num_edges = edges.shape[1]
        if num_edges <= 1:
            shuffled[et] = edges.clone()
            continue
        perm = list(range(num_edges))
        rng.shuffle(perm)
        if perm == list(range(num_edges)):
            perm.reverse()
        perm_t = torch.tensor(perm, dtype=torch.long, device=edges.device)
        shuffled[et] = edges.index_select(1, perm_t)
    return shuffled


def _explicit_oracle_forward(
    model: RGCN,
    x_dict: dict[str, Tensor],
    edge_index_dict: dict[EdgeType, Tensor],
) -> Tensor:
    """Independent float64 loop oracle computing relation means and weight sharing explicitly."""
    device = x_dict[model.target_node_type].device
    h: dict[str, Tensor] = {}
    for nt in model.reachable_input_types:
        proj = model.input_projections[nt]
        h[nt] = x_dict[nt].double() @ proj.weight.detach().double().T + proj.bias.detach().double()

    for layer in model.layers:
        rel_weights: dict[EdgeType, Tensor] = {}
        for idx, et in enumerate(layer.edge_types):
            if layer.mode == "independent":
                assert layer.rel_linears is not None
                rel_weights[et] = layer.rel_linears[idx].weight.detach().double()
            elif layer.mode == "tied":
                assert layer.shared_linear is not None
                rel_weights[et] = layer.shared_linear.weight.detach().double()
            else:
                assert layer.bases is not None and layer.basis_coeffs is not None
                w = torch.zeros((layer.out_dim, layer.in_dim), dtype=torch.float64, device=device)
                for b in range(layer.num_bases):
                    w = (
                        w
                        + layer.basis_coeffs[idx, b].detach().double()
                        * layer.bases[b].detach().double()
                    )
                rel_weights[et] = w

        out: dict[str, Tensor] = {}
        for dst in layer.dst_types:
            root_w = layer.root_linears[dst].weight.detach().double()
            bias = layer.biases[dst].detach().double()
            out[dst] = h[dst] @ root_w.T + bias

        for et in layer.edge_types:
            src_type, _, dst_type = et
            num_dst = h[dst_type].shape[0]
            mean_src = torch.zeros((num_dst, layer.in_dim), dtype=torch.float64, device=device)
            raw_edges = edge_index_dict.get(et)
            if raw_edges is not None and raw_edges.shape[1] > 0:
                src_list = raw_edges[0].detach().cpu().tolist()
                dst_list = raw_edges[1].detach().cpu().tolist()
                incoming: list[list[int]] = [[] for _ in range(num_dst)]
                for s, d in zip(src_list, dst_list, strict=True):
                    incoming[d].append(s)
                for d, srcs in enumerate(incoming):
                    if srcs:
                        acc = torch.zeros(layer.in_dim, dtype=torch.float64, device=device)
                        for s in sorted(srcs):
                            acc = acc + h[src_type][s]
                        mean_src[d] = acc / float(len(srcs))
            out[dst_type] = out[dst_type] + mean_src @ rel_weights[et].T

        h = {nt: torch.clamp(feat, min=0.0) for nt, feat in out.items()}

    cls_w = model.classifier.weight.detach().double()
    cls_b = model.classifier.bias.detach().double()
    return (h[model.target_node_type] @ cls_w.T + cls_b).squeeze(-1)


def _build_model(
    cls: type[RGCN],
    *,
    device: str,
    mode: str = "independent",
    num_bases: int = 1,
    dropout: float = 0.3,
    hidden_dim: int = 6,
) -> RGCN:
    return cls(
        in_channels_by_type=IN_CHANNELS,
        edge_types=EDGE_TYPES,
        target_node_type=TARGET_TYPE,
        hidden_dim=hidden_dim,
        dropout=dropout,
        mode=mode,
        num_bases=num_bases,
    ).to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("mode", "num_bases"),
    [("independent", 1), ("tied", 1), ("basis", 1), ("basis", 2)],
)
def test_relation_means_vs_explicit_oracle_and_rgcn_parity(
    device: str,
    mode: str,
    num_bases: int,
) -> None:
    setup(42)
    x_dict, edge_index_dict, _ = _make_tiny_graph(device)

    setup(123)
    det_model = _build_model(
        DeterministicRGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3
    )
    setup(123)
    base_model = _build_model(RGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3)

    assert list(det_model.state_dict().keys()) == list(base_model.state_dict().keys())
    for key in base_model.state_dict():
        assert torch.equal(det_model.state_dict()[key], base_model.state_dict()[key])

    det_model.eval()
    base_model.eval()
    with torch.no_grad():
        det_logits = det_model(x_dict, edge_index_dict)
        oracle_logits = _explicit_oracle_forward(det_model, x_dict, edge_index_dict)
        torch.testing.assert_close(det_logits.double(), oracle_logits, atol=1e-6, rtol=1e-6)

        canonical_edges = {
            et: canonicalize_edge_index(edges) for et, edges in edge_index_dict.items()
        }
        base_logits = base_model(x_dict, canonical_edges)
        assert torch.equal(det_logits, base_logits)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    ("mode", "num_bases"),
    [("independent", 1), ("tied", 1), ("basis", 2)],
)
def test_shuffled_edges_exact_forward_and_backward_equality(
    device: str,
    training: bool,
    mode: str,
    num_bases: int,
) -> None:
    setup(42)
    x_dict, edge_index_dict, labels = _make_tiny_graph(device)
    model_a = _build_model(
        DeterministicRGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3
    )
    model_b = _build_model(
        DeterministicRGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3
    )
    model_b.load_state_dict(model_a.state_dict(), strict=True)
    model_a.train(training)
    model_b.train(training)

    rng_state = capture_rng()
    logits_a = model_a(x_dict, edge_index_dict)
    loss_a = F.binary_cross_entropy_with_logits(logits_a, labels)
    loss_a.backward()

    for perm_seed in (7, 19, 99):
        shuffled_edges = _shuffle_edge_index_dict(edge_index_dict, seed=perm_seed)
        model_b.zero_grad(set_to_none=True)
        restore_rng(rng_state)
        logits_b = model_b(x_dict, shuffled_edges)
        loss_b = F.binary_cross_entropy_with_logits(logits_b, labels)
        loss_b.backward()

        assert torch.equal(logits_a, logits_b)
        assert torch.equal(loss_a, loss_b)
        for (name_a, p_a), (name_b, p_b) in zip(
            model_a.named_parameters(), model_b.named_parameters(), strict=True
        ):
            assert name_a == name_b
            assert p_a.grad is not None and p_b.grad is not None
            assert torch.equal(p_a.grad, p_b.grad)


@pytest.mark.parametrize("device", DEVICES)
def test_canonicalize_edge_index_keeps_duplicates_and_sorts_dst_then_src(device: str) -> None:
    setup(42)
    edges = torch.tensor(
        [[2, 0, 2, 1, 0, 3], [1, 0, 1, 2, 0, 0]],
        dtype=torch.long,
        device=device,
    )
    original = edges.clone()
    canonical = canonicalize_edge_index(edges)
    expected = torch.tensor(
        [[0, 0, 3, 2, 2, 1], [0, 0, 0, 1, 1, 2]],
        dtype=torch.long,
        device=device,
    )
    assert torch.equal(canonical, expected)
    assert torch.equal(edges, original)


@pytest.mark.parametrize("device", DEVICES)
def test_repeated_forward_backward_and_adam_update_equality(device: str) -> None:
    setup(2024)
    x_dict, edge_index_dict, labels = _make_tiny_graph(device)
    shuffled_edges = _shuffle_edge_index_dict(edge_index_dict, seed=55)

    def _run_steps(
        edges: dict[EdgeType, Tensor],
    ) -> tuple[
        list[Tensor],
        list[Tensor],
        list[dict[str, Tensor]],
        dict[str, Tensor],
        dict[int, dict[str, Tensor]],
    ]:
        setup(2024)
        model = _build_model(DeterministicRGCN, device=device, mode="independent", dropout=0.3)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        logits_hist: list[Tensor] = []
        loss_hist: list[Tensor] = []
        grad_hist: list[dict[str, Tensor]] = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            logits = model(x_dict, edges)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            logits_hist.append(logits.detach().clone())
            loss_hist.append(loss.detach().clone())
            grad_hist.append(
                {
                    name: p.grad.detach().clone()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                }
            )
            opt.step()
        opt_state = {
            idx: {k: v.detach().clone() for k, v in opt.state[p].items() if isinstance(v, Tensor)}
            for idx, p in enumerate(model.parameters())
        }
        final_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return logits_hist, loss_hist, grad_hist, final_sd, opt_state

    run_a = _run_steps(edge_index_dict)
    run_b = _run_steps(shuffled_edges)

    for la, lb in zip(run_a[0], run_b[0], strict=True):
        assert torch.equal(la, lb)
    for loss_a, loss_b in zip(run_a[1], run_b[1], strict=True):
        assert torch.equal(loss_a, loss_b)
    for ga, gb in zip(run_a[2], run_b[2], strict=True):
        assert ga.keys() == gb.keys()
        for key in ga:
            assert torch.equal(ga[key], gb[key])
    assert run_a[3].keys() == run_b[3].keys()
    for key in run_a[3]:
        assert torch.equal(run_a[3][key], run_b[3][key])
    assert run_a[4].keys() == run_b[4].keys()
    for idx in run_a[4]:
        assert run_a[4][idx].keys() == run_b[4][idx].keys()
        for key in run_a[4][idx]:
            assert torch.equal(run_a[4][idx][key], run_b[4][idx][key])


@pytest.mark.parametrize("device", DEVICES)
def test_rng_capture_and_restore_idempotent(device: str) -> None:
    setup(42)
    snapshot = capture_rng()

    def _draw() -> tuple[float, np.ndarray, Tensor, Tensor | None]:
        py_val = random.random()
        np_val = np.random.rand(6)
        cpu_val = torch.rand(6)
        cuda_val = torch.rand(6, device="cuda") if device == "cuda" else None
        return py_val, np_val, cpu_val, cuda_val

    first = _draw()
    _ = _draw()  # Advance all RNG streams before restoring.

    restore_rng(snapshot)
    second = _draw()

    _ = _draw()  # Verify snapshot itself was not mutated by restore_rng.
    restore_rng(snapshot)
    third = _draw()

    for repeated in (second, third):
        assert first[0] == repeated[0]
        assert np.array_equal(first[1], repeated[1])
        assert torch.equal(first[2], repeated[2])
        if device == "cuda":
            assert first[3] is not None and repeated[3] is not None
            assert torch.equal(first[3], repeated[3])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("mode", "num_bases"),
    [("independent", 1), ("tied", 1), ("basis", 2)],
)
def test_strict_checkpoint_round_trip(device: str, mode: str, num_bases: int) -> None:
    setup(42)
    x_dict, edge_index_dict, _ = _make_tiny_graph(device)
    model = _build_model(
        DeterministicRGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3
    )
    model.eval()
    with torch.no_grad():
        expected_logits = model(x_dict, edge_index_dict)

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    loaded_sd = torch.load(buf, map_location=device, weights_only=True)

    restored_det = _build_model(
        DeterministicRGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3
    )
    incompatible_det = restored_det.load_state_dict(loaded_sd, strict=True)
    assert incompatible_det.missing_keys == []
    assert incompatible_det.unexpected_keys == []
    restored_det.eval()

    restored_base = _build_model(RGCN, device=device, mode=mode, num_bases=num_bases, dropout=0.3)
    incompatible_base = restored_base.load_state_dict(loaded_sd, strict=True)
    assert incompatible_base.missing_keys == []
    assert incompatible_base.unexpected_keys == []
    restored_base.eval()

    canonical_edges = {et: canonicalize_edge_index(e) for et, e in edge_index_dict.items()}
    with torch.no_grad():
        assert torch.equal(restored_det(x_dict, edge_index_dict), expected_logits)
        assert torch.equal(restored_base(x_dict, canonical_edges), expected_logits)


@pytest.mark.parametrize("device", DEVICES)
def test_isolated_node_behavior_and_gradients(device: str) -> None:
    setup(42)
    x_dict, edge_index_dict, labels = _make_tiny_graph(device)
    x_dict_grad = {k: v.clone().requires_grad_(True) for k, v in x_dict.items()}

    model = _build_model(DeterministicRGCN, device=device, mode="independent", dropout=0.0)
    model.eval()
    logits = model(x_dict_grad, edge_index_dict)
    assert torch.isfinite(logits).all()

    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    assert x_dict_grad["tx"].grad is not None
    assert torch.isfinite(x_dict_grad["tx"].grad[4]).all()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Perturbing all non-isolated nodes must not affect isolated target node 4 at all.
    x_perturbed = {k: v.clone() for k, v in x_dict.items()}
    x_perturbed["tx"][:4] = x_perturbed["tx"][:4] + 7.5
    x_perturbed["addr"] = x_perturbed["addr"] - 3.25
    x_perturbed["cluster"] = x_perturbed["cluster"] * -2.0
    with torch.no_grad():
        logits_orig = model(x_dict, edge_index_dict)
        logits_pert = model(x_perturbed, edge_index_dict)
        assert torch.equal(logits_orig[4], logits_pert[4])

        # Isolated node 4 equals pure root-path computation with zero neighbor contribution.
        h4 = model.input_projections["tx"](x_dict["tx"][4:5])
        h4 = F.relu(model.layers[0].root_linears["tx"](h4) + model.layers[0].biases["tx"])
        h4 = F.relu(model.layers[1].root_linears["tx"](h4) + model.layers[1].biases["tx"])
        expected_4 = model.classifier(h4).squeeze(-1)[0]
        torch.testing.assert_close(logits_orig[4], expected_4, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_tied_and_basis_parameter_sharing_preserved(device: str) -> None:
    setup(42)
    tied = _build_model(DeterministicRGCN, device=device, mode="tied", num_bases=1)
    for layer in tied.layers:
        assert layer.shared_linear is not None
        assert layer.rel_linears is None
        assert layer.bases is None
        assert layer.basis_coeffs is None
        rel_weights = layer.get_relation_weights()
        assert len(rel_weights) == len(layer.edge_types)
        for weight in rel_weights.values():
            assert weight is layer.shared_linear.weight

    basis = _build_model(DeterministicRGCN, device=device, mode="basis", num_bases=2)
    for layer in basis.layers:
        assert layer.bases is not None
        assert layer.basis_coeffs is not None
        assert layer.rel_linears is None
        assert layer.shared_linear is None
        assert layer.bases.shape == (2, layer.out_dim, layer.in_dim)
        assert layer.basis_coeffs.shape == (len(layer.edge_types), 2)
        rel_weights = layer.get_relation_weights()
        expected = torch.einsum("rb,boi->roi", layer.basis_coeffs, layer.bases)
        for idx, et in enumerate(layer.edge_types):
            assert torch.equal(rel_weights[et], expected[idx])


def test_threshold_and_boundary_84_tied_and_one_ulp_negative_control() -> None:
    t0 = 0.73
    t_minus = float(np.nextafter(np.float64(t0), np.float64(-np.inf)))
    t_plus = float(np.nextafter(np.float64(t0), np.float64(np.inf)))
    assert t_minus < t0 < t_plus
    assert (t0 - t_minus) < 1e-12

    # 84 tied observations at t0 (60 pos, 24 neg), 1 negative control 1 ULP below t0,
    # plus 10 clear low-score negatives.
    y = np.array([1] * 60 + [0] * 24 + [0] + [0] * 10, dtype=np.int64)
    p = np.array([t0] * 84 + [t_minus] + [0.1] * 10, dtype=np.float64)

    chosen = threshold(y, p)
    assert chosen == t0
    assert chosen != t_minus

    audit = boundary(y, p, chosen)
    encoded = json.dumps(audit, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded == audit

    assert audit["threshold"] == t0
    assert audit["n"] == 95
    assert audit["n_pos"] == 60
    assert audit["n_neg"] == 35
    assert audit["tie_count"] == 84
    assert audit["tie_pos_count"] == 60
    assert audit["tie_neg_count"] == 24

    adj = audit["adjacent_float64"]
    assert adj["below"] == t_minus
    assert adj["above"] == t_plus
    assert adj["below_count"] == 1
    assert adj["above_count"] == 0
    assert adj["nearest_observed_below"] == t_minus
    assert adj["nearest_observed_above"] is None

    inc = audit["inclusive"]
    strict = audit["strict"]
    assert inc["predicted_positive"] == 84
    assert inc["predicted_negative"] == 11
    assert inc["tp"] == 60
    assert inc["fp"] == 24
    assert inc["fn"] == 0
    assert inc["tn"] == 11
    assert inc["f1"] == pytest.approx(120.0 / 144.0, abs=0.0, rel=0.0)

    assert strict["predicted_positive"] == 0
    assert strict["predicted_negative"] == 95
    assert strict["tp"] == 0
    assert strict["fp"] == 0
    assert strict["fn"] == 60
    assert strict["tn"] == 35
    assert strict["f1"] == 0.0

    # Strict vs inclusive difference equals exact tie count, excluding the 1-ULP negative control.
    assert inc["predicted_positive"] - strict["predicted_positive"] == audit["tie_count"]
    assert inc["tp"] - strict["tp"] == audit["tie_pos_count"]
    assert inc["fp"] - strict["fp"] == audit["tie_neg_count"]


def test_threshold_no_epsilon_and_highest_distinct_tie_break() -> None:
    t0 = 0.73
    t_minus = float(np.nextafter(np.float64(t0), np.float64(-np.inf)))
    t_plus = float(np.nextafter(np.float64(t0), np.float64(np.inf)))

    # 1-ULP negative control: if decisions used an epsilon, t0 would include t_minus as FP.
    y_ctrl = np.array([0, 1, 1], dtype=np.int64)
    p_ctrl = np.array([t_minus, t0, t_plus], dtype=np.float64)
    assert threshold(y_ctrl, p_ctrl) == t0
    b_ctrl = boundary(y_ctrl, p_ctrl, t0)
    assert json.loads(json.dumps(b_ctrl, allow_nan=False)) == b_ctrl
    assert b_ctrl["inclusive"]["tp"] == 2
    assert b_ctrl["inclusive"]["fp"] == 0
    assert b_ctrl["inclusive"]["tn"] == 1
    assert b_ctrl["strict"]["tp"] == 1
    assert b_ctrl["strict"]["fn"] == 1
    assert b_ctrl["tie_count"] == 1
    assert b_ctrl["adjacent_float64"]["below_count"] == 1
    assert b_ctrl["adjacent_float64"]["above_count"] == 1
    assert b_ctrl["adjacent_float64"]["nearest_observed_below"] == t_minus
    assert b_ctrl["adjacent_float64"]["nearest_observed_above"] == t_plus

    # Highest distinct validation score within 1e-12 of max pooled F1:
    # At 0.2: tp=2, fp=2, fn=0 -> F1 = 4/6 = 2/3.
    # At 0.8: tp=1, fp=0, fn=1 -> F1 = 2/3.
    y_tie = torch.tensor([1, 0, 0, 1], dtype=torch.int64)
    p_tie = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float64)
    assert threshold(y_tie, p_tie) == 0.8

    # All-negative labels: all distinct scores achieve F1=0.0 -> highest distinct score chosen.
    assert threshold([0, 0, 0], [0.1, 0.4, 0.9]) == 0.9

    # Reject non-finite scores, non-binary labels, and mismatched or empty inputs.
    with pytest.raises(ValueError):
        threshold([0, 1], [0.1, float("nan")])
    with pytest.raises(ValueError):
        threshold([0, 2], [0.1, 0.9])
    with pytest.raises(ValueError):
        threshold([], [])
    with pytest.raises(ValueError):
        boundary([0, 1], [0.1, 0.9], float("inf"))
    with pytest.raises(ValueError):
        boundary([0, 1], [0.1, 0.9], float("-inf"))
    with pytest.raises(ValueError):
        boundary([0, 1], [0.1, 0.9], float("nan"))


@pytest.mark.parametrize(
    "invalid_t",
    [True, False, np.bool_(True), "0.5", None, 0.5 + 0j, torch.tensor(True)],
)
def test_boundary_rejects_invalid_threshold_type(invalid_t: object) -> None:
    with pytest.raises(TypeError):
        boundary([0, 1], [0.1, 0.9], invalid_t)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", DEVICES)
def test_disabled_determinism_and_tf32_rejected_fail_closed(device: str) -> None:
    setup(42)
    x_dict, edge_index_dict, labels = _make_tiny_graph(device)
    model = _build_model(DeterministicRGCN, device=device, mode="independent", dropout=0.0)

    try:
        # 1. Deterministic algorithms disabled.
        torch.use_deterministic_algorithms(False)
        with pytest.raises(RuntimeError):
            model(x_dict, edge_index_dict)

        # 2. Deterministic algorithms warn-only.
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.raises(RuntimeError):
            model(x_dict, edge_index_dict)

        # 3. CUDA matmul TF32 enabled.
        setup(42)
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError):
            model(x_dict, edge_index_dict)

        # 4. Reduced float32 matmul precision (fast math).
        setup(42)
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
            with pytest.raises(RuntimeError):
                model(x_dict, edge_index_dict)

        # 5. cuDNN benchmark enabled.
        setup(42)
        torch.backends.cudnn.benchmark = True
        with pytest.raises(RuntimeError):
            model(x_dict, edge_index_dict)

        # 6. CUDA-specific cuDNN TF32 and cuDNN nondeterministic rejection.
        if device == "cuda":
            setup(42)
            torch.backends.cudnn.allow_tf32 = True
            with pytest.raises(RuntimeError):
                model(x_dict, edge_index_dict)

            setup(42)
            torch.backends.cudnn.deterministic = False
            with pytest.raises(RuntimeError):
                model(x_dict, edge_index_dict)

        # 7. Backward guard rejects determinism disabled between forward and backward.
        setup(42)
        logits = model(x_dict, edge_index_dict)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        torch.use_deterministic_algorithms(False)
        with pytest.raises(RuntimeError):
            loss.backward()
    finally:
        setup(42)


def test_setup_enforces_env_and_strict_settings() -> None:
    setup(42)
    assert torch.get_num_threads() == 1
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.is_deterministic_algorithms_warn_only_enabled() is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    if hasattr(torch, "get_float32_matmul_precision"):
        assert torch.get_float32_matmul_precision() == "highest"

    with pytest.raises(ValueError):
        setup(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        setup(-1)

    orig_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    orig_hash = os.environ.get("PYTHONHASHSEED")
    try:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        with pytest.raises(RuntimeError):
            setup(42)
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        with pytest.raises(RuntimeError):
            setup(42)
        if orig_cublas is not None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = orig_cublas

        os.environ["PYTHONHASHSEED"] = "1"
        with pytest.raises(RuntimeError):
            setup(42)
        os.environ.pop("PYTHONHASHSEED", None)
        with pytest.raises(RuntimeError):
            setup(42)
    finally:
        if orig_cublas is not None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = orig_cublas
        if orig_hash is not None:
            os.environ["PYTHONHASHSEED"] = orig_hash
        setup(42)
