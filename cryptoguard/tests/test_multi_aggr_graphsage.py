"""Comprehensive direct unit, temporal, mathematical, CLI, manifest, publication-safety,
and reproducibility regression tests for Multi-Aggregator [SUM, MEAN, MAX] GraphSAGE
and its hardened confirmation runner (F01/F06/F09 + R01–R06).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from cryptoguard.data.elliptic_pp import (
    ADDR_ADDR_EDGELIST_FILE,
    ADDR_TX_EDGELIST_FILE,
    TX_ADDR_EDGELIST_FILE,
    TX_CLASSES_FILE,
    TX_EDGELIST_FILE,
    TX_FEATURES_FILE,
    WALLETS_CLASSES_FILE,
    WALLETS_FEATURES_FILE,
    EllipticPlusPlusLoader,
    build_address_split,
    build_transaction_split,
    build_tx_homogeneous_graphs,
    extract_first_appearance_topology_features,
    preprocess_node_features,
    project_timestamped_addr_edges,
    sample_k_hop_temporal_subgraph,
    select_transaction_feature_set,
)
from cryptoguard.models.gnn import build_gnn_optimizer_param_groups
from cryptoguard.models.gnn.multi_aggr_graphsage import (
    _aggregate_branch,
    build_multi_aggr_graphsage_model,
    canonicalize_aggregators,
    extract_multi_aggr_contribution_norms,
)

REPO_CG = Path(__file__).resolve().parents[1]


def _load_runner_module() -> Any:
    """Dynamically import ``scripts/run_multi_aggr_ablation.py`` for direct unit testing."""
    script_path = REPO_CG / "scripts" / "run_multi_aggr_ablation.py"
    spec = importlib.util.spec_from_file_location("run_multi_aggr_ablation", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_elliptic_pp(
    root: Path,
    *,
    append_future_step: bool = False,
    mutate_future_features: bool = False,
    nested_layout: bool = False,
    seed: int = 42,
) -> Path:
    """Build a small deterministic synthetic Elliptic++ fixture (flat or official nested layout)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    tx_dir = (root / "Transactions Dataset") if nested_layout else root
    addr_dir = (root / "Actors Dataset") if nested_layout else root
    tx_dir.mkdir(parents=True, exist_ok=True)
    addr_dir.mkdir(parents=True, exist_ok=True)

    base_steps = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int64)
    tx_steps = (
        np.concatenate([base_steps, np.array([7, 7, 8], dtype=np.int64)])
        if append_future_step
        else base_steps
    )
    n_tx = len(tx_steps)
    tx_ids = np.arange(1000, 1000 + n_tx, dtype=np.int64)
    base_tx_y = ["1", "2", "1", "2", "3", "2", "1", "2", "1", "2", "2", "3"]
    tx_y = base_tx_y + (["1", "2", "3"] if append_future_step else [])

    tx_cols = [f"Local_feature_{i}" for i in range(1, 22)]
    x_tx_base = rng.normal(0.0, 1.0, size=(12, len(tx_cols))).astype(np.float32)
    if append_future_step:
        scale = 1000.0 if mutate_future_features else 2.0
        x_tx_extra = rng.normal(5.0, scale, size=(3, len(tx_cols))).astype(np.float32)
        x_tx = np.vstack([x_tx_base, x_tx_extra])
    else:
        x_tx = x_tx_base

    tx_df = pd.DataFrame(x_tx, columns=tx_cols)
    tx_df.insert(0, "Time step", tx_steps)
    tx_df.insert(0, "txId", tx_ids)
    tx_df.to_csv(tx_dir / TX_FEATURES_FILE, index=False)
    pd.DataFrame({"txId": tx_ids, "class": tx_y}).to_csv(tx_dir / TX_CLASSES_FILE, index=False)

    tx_edges = [
        (1000, 1001),
        (1002, 1003),
        (1004, 1005),
        (1006, 1007),
        (1008, 1009),
        (1010, 1011),
    ]
    if append_future_step:
        tx_edges.append((1012, 1013))
    pd.DataFrame(tx_edges, columns=["txId1", "txId2"]).to_csv(
        tx_dir / TX_EDGELIST_FILE, index=False
    )

    base_addrs = [f"a_{i:02d}" for i in range(12)]
    base_addr_y = ["1", "2", "1", "2", "3", "2", "1", "2", "1", "2", "2", "3"]
    base_addr_first = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    if append_future_step:
        addrs = base_addrs + ["z_fut_0", "z_fut_1", "z_fut_2"]
        addr_y = base_addr_y + ["1", "2", "2"]
        addr_first = base_addr_first + [7, 7, 8]
    else:
        addrs = base_addrs
        addr_y = base_addr_y
        addr_first = base_addr_first

    addr_cols = [f"w_{i}" for i in range(1, 11)]
    x_w_base = rng.normal(0.0, 1.0, size=(12, len(addr_cols))).astype(np.float32)
    x_w = (
        np.vstack(
            [
                x_w_base,
                rng.normal(
                    500.0 if mutate_future_features else 3.0, 1.0, size=(3, len(addr_cols))
                ).astype(np.float32),
            ]
        )
        if append_future_step
        else x_w_base
    )
    w_df = pd.DataFrame(x_w, columns=addr_cols)
    w_df.insert(0, "Time step", addr_first)
    w_df.insert(0, "address", addrs)
    w_df.to_csv(addr_dir / WALLETS_FEATURES_FILE, index=False)
    pd.DataFrame({"address": addrs, "class": addr_y}).to_csv(
        addr_dir / WALLETS_CLASSES_FILE, index=False
    )

    addr_tx = [
        ("a_00", 1000),
        ("a_01", 1000),
        ("a_01", 1002),
        ("a_02", 1002),
        ("a_00", 1004),
        ("a_03", 1006),
        ("a_04", 1006),
        ("a_05", 1006),
        ("a_04", 1008),
        ("a_06", 1008),
        ("a_07", 1008),
        ("a_08", 1010),
        ("a_09", 1010),
    ]
    tx_addr = [
        (1000, "a_00"),
        (1000, "a_01"),
        (1001, "a_01"),
        (1002, "a_02"),
        (1002, "a_03"),
        (1004, "a_01"),
        (1004, "a_04"),
        (1004, "a_05"),
        (1006, "a_06"),
        (1006, "a_07"),
        (1008, "a_08"),
        (1008, "a_09"),
        (1010, "a_10"),
        (1010, "a_11"),
    ]
    if append_future_step:
        # Future edges connecting:
        # (a) future node z_fut_0 -> historical 1-hop context node a_06 (tests 2-hop leak into a_08)
        # (b) already-existing node a_00 -> validation target a_08 (tests future edge between old nodes!)
        # (c) future nodes -> validation targets a_09, a_10
        addr_tx.extend(
            [
                ("a_00", 1012),
                ("z_fut_0", 1012),
                ("z_fut_1", 1012),
                ("z_fut_1", 1013),
                ("z_fut_2", 1014),
                ("a_09", 1014),
            ]
        )
        tx_addr.extend(
            [
                (1012, "a_06"),
                (1012, "a_08"),
                (1012, "z_fut_0"),
                (1013, "a_09"),
                (1013, "z_fut_1"),
                (1014, "z_fut_2"),
                (1014, "a_10"),
            ]
        )

    pd.DataFrame(addr_tx, columns=["input_address", "txId"]).to_csv(
        addr_dir / ADDR_TX_EDGELIST_FILE, index=False
    )
    pd.DataFrame(tx_addr, columns=["txId", "output_address"]).to_csv(
        addr_dir / TX_ADDR_EDGELIST_FILE, index=False
    )
    pd.DataFrame([("a_00", "a_01")], columns=["input_address", "output_address"]).to_csv(
        addr_dir / ADDR_ADDR_EDGELIST_FILE, index=False
    )
    return root


# ---------------------------------------------------------------------------
# Mathematical Correctness Tests (Original + F06 + F09 P1/P2)
# ---------------------------------------------------------------------------


def test_exact_sum_mean_max_and_log_deg_values_with_isolated_and_negative_nodes() -> None:
    x = torch.tensor(
        [
            [-4.0, 2.0],
            [-2.0, 6.0],
            [1.0, 1.0],
            [5.0, -3.0],
        ],
        dtype=torch.float32,
    )
    edge_index = torch.tensor([[0, 1], [2, 2]], dtype=torch.long)

    m_sum = _aggregate_branch(x, edge_index, aggr="sum", sum_scaling="none")
    m_sum_log = _aggregate_branch(x, edge_index, aggr="sum", sum_scaling="log_deg")
    m_mean = _aggregate_branch(x, edge_index, aggr="mean", sum_scaling="none")
    m_max = _aggregate_branch(x, edge_index, aggr="max", sum_scaling="none")

    torch.testing.assert_close(m_sum[2], torch.tensor([-6.0, 8.0]))
    torch.testing.assert_close(m_sum_log[2], torch.tensor([-6.0, 8.0]) / float(np.log(2.0 + 2.0)))
    torch.testing.assert_close(m_mean[2], torch.tensor([-3.0, 4.0]))
    torch.testing.assert_close(m_max[2], torch.tensor([-2.0, 6.0]))

    for m in [m_sum, m_sum_log, m_mean, m_max]:
        torch.testing.assert_close(m[3], torch.zeros(2))
        assert torch.isfinite(m).all()


def test_completely_empty_edge_index_returns_exact_zero_neighborhood() -> None:
    torch.manual_seed(11)
    x = torch.tensor([[-3.0, -1.5, 2.0], [4.0, -2.0, -0.5]], dtype=torch.float32)
    empty_ei = torch.empty((2, 0), dtype=torch.long)

    for aggr, scaling in [("sum", "none"), ("sum", "log_deg"), ("mean", "none"), ("max", "none")]:
        out = _aggregate_branch(x, empty_ei, aggr=aggr, sum_scaling=scaling)  # type: ignore[arg-type]
        assert out.shape == x.shape
        torch.testing.assert_close(out, torch.zeros_like(x))

    for dmode in ("incoming", "separate"):
        model = build_multi_aggr_graphsage_model(
            3,
            aggregators=("sum", "mean", "max"),
            hidden_dim=8,
            num_layers=2,
            dropout=0.0,
            sum_scaling="log_deg",
            direction_mode=dmode,  # type: ignore[arg-type]
        )
        model.eval()
        root_expected = x
        for conv, act in zip(model.convs, model.activations, strict=True):
            root_expected = act(conv.lin_root(root_expected) + conv.bias)
        expected_logits = model.head(root_expected).squeeze(-1)

        actual = (
            model(x, empty_ei, edge_index_out=empty_ei)
            if dmode == "separate"
            else model(x, empty_ei)
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected_logits)


def test_directional_manual_example_and_nonempty_direction_normalization() -> None:
    x = torch.tensor(
        [
            [1.0, -2.0],
            [3.0, 4.0],
            [-5.0, 6.0],
            [2.0, -1.0],
            [7.0, 8.0],
        ],
        dtype=torch.float32,
    )
    ei_in = torch.tensor([[0, 2, 1], [1, 1, 3]], dtype=torch.long)
    ei_out = torch.stack([ei_in[1], ei_in[0]], dim=0)

    model = build_multi_aggr_graphsage_model(
        2,
        aggregators=("sum", "mean", "max"),
        hidden_dim=2,
        num_layers=1,
        dropout=0.0,
        sum_scaling="log_deg",
        direction_mode="separate",
    )
    conv = model.convs[0]
    with torch.no_grad():
        conv.lin_root.weight.copy_(torch.eye(2))
        conv.lin_in["sum"].weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        conv.lin_in["mean"].weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
        conv.lin_in["max"].weight.copy_(torch.tensor([[5.0, 0.0], [0.0, 5.0]]))
        conv.lin_out["sum"].weight.copy_(torch.tensor([[7.0, 0.0], [0.0, 7.0]]))
        conv.lin_out["mean"].weight.copy_(torch.tensor([[11.0, 0.0], [0.0, 11.0]]))
        conv.lin_out["max"].weight.copy_(torch.tensor([[13.0, 0.0], [0.0, 13.0]]))
        conv.bias.copy_(torch.tensor([0.5, -0.5]))

    out = conv(x, ei_in, ei_out)
    torch.testing.assert_close(out[4], x[4] + conv.bias)
    torch.testing.assert_close(out[3], x[3] + (2.0 / np.log(3.0) + 3.0 + 5.0) * x[1] + conv.bias)
    torch.testing.assert_close(out[0], x[0] + (7.0 / np.log(3.0) + 11.0 + 13.0) * x[1] + conv.bias)

    in_sum = (x[0] + x[2]) / float(np.log(4.0))
    in_mean = 0.5 * (x[0] + x[2])
    in_max = torch.maximum(x[0], x[2])
    out_sum = x[3] / float(np.log(3.0))
    out_mean = x[3]
    out_max = x[3]
    in_term = 2.0 * in_sum + 3.0 * in_mean + 5.0 * in_max
    out_term = 7.0 * out_sum + 11.0 * out_mean + 13.0 * out_max
    torch.testing.assert_close(out[1], x[1] + 0.5 * (in_term + out_term) + conv.bias)


def test_finite_nonzero_gradients_across_all_14_directional_matrices() -> None:
    torch.manual_seed(17)
    x = torch.randn(10, 6)
    ei_in = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    ei_out = torch.stack([ei_in[1], ei_in[0]], dim=0)

    model = build_multi_aggr_graphsage_model(
        6,
        aggregators=("sum", "mean", "max"),
        hidden_dim=12,
        num_layers=2,
        dropout=0.0,
        sum_scaling="log_deg",
        direction_mode="separate",
    )
    model.train()
    logits = model(x, ei_in, edge_index_out=ei_out)
    logits.pow(2).mean().backward()

    checked = 0
    for conv in model.convs:
        assert conv.lin_root.weight.grad is not None
        assert torch.isfinite(conv.lin_root.weight.grad).all()
        assert float(conv.lin_root.weight.grad.abs().sum().item()) > 0.0
        checked += 1
        for branch in ("sum", "mean", "max"):
            for mod_dict in (conv.lin_in, conv.lin_out):
                assert mod_dict is not None
                g = mod_dict[branch].weight.grad
                assert g is not None
                assert torch.isfinite(g).all()
                assert float(g.abs().sum().item()) > 0.0
                checked += 1
    assert checked == 14


def test_analytical_parameter_count_formula() -> None:
    cases = [
        (18, 64, ("mean",), "incoming", 1, 10689),
        (19, 64, ("mean",), "incoming", 1, 10817),
        (18, 64, ("sum", "mean"), "incoming", 2, 15937),
        (19, 64, ("sum", "mean"), "incoming", 2, 16129),
        (18, 64, ("sum", "mean", "max"), "incoming", 3, 21185),
        (19, 64, ("sum", "mean", "max"), "incoming", 3, 21441),
        (18, 94, ("mean",), "incoming", 1, 21339),
        (19, 94, ("mean",), "incoming", 1, 21527),
        (18, 64, ("mean",), "separate", 2, 15937),
        (19, 64, ("mean",), "separate", 2, 16129),
        (18, 64, ("sum", "mean", "max"), "separate", 6, 36929),
    ]
    for d, h, aggrs, dmode, b, expected in cases:
        model = build_multi_aggr_graphsage_model(
            d,
            aggregators=aggrs,
            hidden_dim=h,
            num_layers=2,
            activation="relu",
            direction_mode=dmode,  # type: ignore[arg-type]
        )
        formula = (1 + b) * (d * h + h * h) + 3 * h + 1
        actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert formula == expected
        assert actual == expected


def test_sampled_degree_semantics_and_full_neighborhood_parity(tmp_path: Path) -> None:
    x = torch.ones((6, 2), dtype=torch.float32) * 3.0
    full_ei = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]], dtype=torch.long)
    sampled_ei = torch.tensor([[1, 2], [0, 0]], dtype=torch.long)

    full_log = _aggregate_branch(x, full_ei, aggr="sum", sum_scaling="log_deg")[0]
    samp_log = _aggregate_branch(x, sampled_ei, aggr="sum", sum_scaling="log_deg")[0]
    torch.testing.assert_close(full_log, torch.tensor([15.0, 15.0]) / float(np.log(5.0 + 2.0)))
    torch.testing.assert_close(samp_log, torch.tensor([6.0, 6.0]) / float(np.log(2.0 + 2.0)))
    assert not torch.allclose(full_log, samp_log)

    runner = _load_runner_module()
    d_base = _write_synthetic_elliptic_pp(tmp_path / "parity", append_future_step=False, seed=42)
    ds = EllipticPlusPlusLoader(d_base).load(load_addr_addr=False)
    proj = project_timestamped_addr_edges(ds, max_time_step=6, max_edges_per_tx=None, seed=42)
    topo = extract_first_appearance_topology_features(ds)
    addr_split = build_address_split(
        ds.addresses, ds.address_time, protocol="first_appearance_cohort", train_end=4, val_end=6
    )
    node_first = ds.addresses.first_seen_step
    val_mask = addr_split.masks.val_labeled

    torch.manual_seed(42)
    model = build_multi_aggr_graphsage_model(
        topo.x.shape[1],
        aggregators=("sum", "mean", "max"),
        hidden_dim=12,
        num_layers=2,
        dropout=0.0,
        sum_scaling="log_deg",
        direction_mode="incoming",
    )
    val_idx, exact_probs, _, _ = runner._eval_a2_exact(
        model,
        topo.x,
        node_first,
        val_mask,
        proj,
        torch.device("cpu"),
        return_diagnostics=False,
        train_end=4,
        val_end=6,
    )

    g2pos = {int(g): i for i, g in enumerate(val_idx)}
    sampled_full_probs = np.empty_like(exact_probs)
    model.eval()
    with torch.inference_mode():
        for c in (5, 6):
            step_val = np.flatnonzero(val_mask & (node_first == c)).astype(np.int32)
            sub = sample_k_hop_temporal_subgraph(
                seed_targets=step_val,
                cutoff=c,
                csr_in=proj.csr_in,
                csr_out=None,
                fanouts=(1000, 1000),
                seed=42,
                epoch=1,
            )
            logits = model(
                torch.from_numpy(topo.x[sub.global_node_ids]),
                torch.from_numpy(sub.edge_index_in),
            )
            probs = torch.sigmoid(logits[: sub.num_seed_targets]).numpy().astype(np.float64)
            for node_id, p in zip(step_val, probs, strict=True):
                sampled_full_probs[g2pos[int(node_id)]] = p

    assert float(np.max(np.abs(exact_probs - sampled_full_probs))) <= 1e-6


def test_branch_norm_vector_cancellation_does_not_imply_causal_importance() -> None:
    x = torch.tensor([[2.0, 1.0], [3.0, -1.0]], dtype=torch.float32)
    ei = torch.tensor([[0], [1]], dtype=torch.long)
    model = build_multi_aggr_graphsage_model(
        2,
        aggregators=("sum", "mean"),
        hidden_dim=2,
        num_layers=1,
        dropout=0.0,
        sum_scaling="none",
    )
    conv = model.convs[0]
    with torch.no_grad():
        conv.lin_root.weight.copy_(torch.eye(2) * 0.1)
        conv.lin_in["sum"].weight.copy_(torch.eye(2) * 10.0)
        conv.lin_in["mean"].weight.copy_(torch.eye(2) * -10.0)
        conv.bias.zero_()

    torch.testing.assert_close(conv(x, ei)[1], 0.1 * x[1])
    norms = extract_multi_aggr_contribution_norms(model, x, ei, node_mask=np.array([False, True]))
    assert norms[0]["sum_share_mean"] > 0.45
    assert norms[0]["mean_share_mean"] > 0.45


def test_zero_masking_sum_and_max_reproduces_mean_identically() -> None:
    torch.manual_seed(42)
    x = torch.randn(10, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 2, 4, 4, 7, 7]], dtype=torch.long)

    m_triple = build_multi_aggr_graphsage_model(
        8, aggregators=("sum", "mean", "max"), hidden_dim=16, num_layers=2, dropout=0.0
    )
    m_mean = build_multi_aggr_graphsage_model(
        8, aggregators=("mean",), hidden_dim=16, num_layers=2, dropout=0.0
    )
    with torch.no_grad():
        for c_t, c_m in zip(m_triple.convs, m_mean.convs, strict=True):
            c_t.lin_root.weight.copy_(c_m.lin_root.weight)
            c_t.lin_in["mean"].weight.copy_(c_m.lin_in["mean"].weight)
            c_t.lin_in["sum"].weight.zero_()
            c_t.lin_in["max"].weight.zero_()
            c_t.bias.copy_(c_m.bias)
        m_triple.head.weight.copy_(m_mean.head.weight)
        m_triple.head.bias.copy_(m_mean.head.bias)

    m_triple.eval()
    m_mean.eval()
    assert float((m_triple(x, edge_index) - m_mean(x, edge_index)).abs().max().item()) == 0.0


def test_permutation_invariance_gradients_prelu_and_contribution_norms() -> None:
    torch.manual_seed(7)
    x = torch.randn(8, 6)
    ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 1, 5, 6]], dtype=torch.long)

    model = build_multi_aggr_graphsage_model(
        6,
        aggregators=("max", "sum", "mean"),
        hidden_dim=12,
        num_layers=2,
        dropout=0.0,
        activation="prelu",
        sum_scaling="log_deg",
    )
    assert model.aggregators == ("sum", "mean", "max")
    assert len(build_gnn_optimizer_param_groups(model, weight_decay=5e-4)) == 2

    model.eval()
    logits = model(x, ei)
    perm = torch.randperm(8)
    inv_perm = torch.argsort(perm)
    e_perm = torch.randperm(ei.shape[1])
    ei_p = torch.stack([inv_perm[ei[0, e_perm]], inv_perm[ei[1, e_perm]]], dim=0)
    torch.testing.assert_close(model(x[perm], ei_p), logits[perm], atol=1e-5, rtol=1e-5)

    model.train()
    logits.sum().backward()
    for conv in model.convs:
        for branch in ("sum", "mean", "max"):
            assert conv.lin_in[branch].weight.grad is not None
            assert torch.isfinite(conv.lin_in[branch].weight.grad).all()

    norms = extract_multi_aggr_contribution_norms(model, x, ei)
    assert len(norms) == 2
    for rec in norms:
        share_sum = (
            rec["root_share_mean"]
            + rec["sum_share_mean"]
            + rec["mean_share_mean"]
            + rec["max_share_mean"]
        )
        assert abs(share_sum - 1.0) < 1e-5


def test_validation_errors_on_invalid_aggregators() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        canonicalize_aggregators([])
    with pytest.raises(ValueError, match="Unsupported"):
        canonicalize_aggregators(["median"])
    with pytest.raises(ValueError, match="Duplicate"):
        canonicalize_aggregators(["mean", "mean"])


# ---------------------------------------------------------------------------
# Temporal Correctness + Non-Vacuous Negative Controls (F09 + Section 8)
# ---------------------------------------------------------------------------


def test_direct_multi_aggr_2layer_prefix_invariance_and_future_isolation(tmp_path: Path) -> None:
    runner = _load_runner_module()
    d_base = _write_synthetic_elliptic_pp(tmp_path / "base", append_future_step=False, seed=42)
    d_fut = _write_synthetic_elliptic_pp(
        tmp_path / "fut", append_future_step=True, mutate_future_features=True, seed=42
    )
    ds_base = EllipticPlusPlusLoader(d_base).load(load_addr_addr=False)
    ds_fut = EllipticPlusPlusLoader(d_fut).load(load_addr_addr=False)

    p_base = project_timestamped_addr_edges(ds_base, max_time_step=6, seed=42)
    p_fut = project_timestamped_addr_edges(ds_fut, max_time_step=8, seed=42)
    assert int(np.sum(p_fut.edge_first_step > 6)) > 0

    topo_base = extract_first_appearance_topology_features(ds_base)
    topo_fut = extract_first_appearance_topology_features(ds_fut)
    x_fut = topo_fut.x.copy()
    x_fut[ds_fut.addresses.first_seen_step > 6] = 1e5

    val_mask_b = (ds_base.addresses.first_seen_step >= 5) & (ds_base.addresses.y >= 0)
    val_mask_f = (
        (ds_fut.addresses.first_seen_step >= 5)
        & (ds_fut.addresses.first_seen_step <= 6)
        & (ds_fut.addresses.y >= 0)
    )
    device = torch.device("cpu")

    configs: list[tuple[tuple[str, ...], str, str]] = [
        (("mean",), "none", "incoming"),
        (("sum",), "none", "incoming"),
        (("sum",), "log_deg", "incoming"),
        (("max",), "none", "incoming"),
        (("sum", "mean", "max"), "log_deg", "incoming"),
        (("sum", "mean", "max"), "log_deg", "separate"),
    ]
    for aggrs, scaling, dmode in configs:
        torch.manual_seed(42)
        model = build_multi_aggr_graphsage_model(
            topo_base.x.shape[1],
            aggregators=aggrs,
            hidden_dim=12,
            num_layers=2,
            dropout=0.0,
            sum_scaling=scaling,  # type: ignore[arg-type]
            direction_mode=dmode,  # type: ignore[arg-type]
        )
        idx_b, probs_b, degs_b, norms_b = runner._eval_a2_exact(
            model,
            topo_base.x,
            ds_base.addresses.first_seen_step,
            val_mask_b,
            p_base,
            device,
            return_diagnostics=True,
            train_end=4,
            val_end=6,
        )
        idx_f, probs_f, degs_f, norms_f = runner._eval_a2_exact(
            model,
            x_fut,
            ds_fut.addresses.first_seen_step,
            val_mask_f,
            p_fut,
            device,
            return_diagnostics=True,
            train_end=4,
            val_end=6,
        )
        np.testing.assert_array_equal(idx_b, idx_f)
        np.testing.assert_array_equal(degs_b, degs_f)
        assert float(np.max(np.abs(probs_b - probs_f))) <= 1e-6
        assert norms_b is not None and norms_f is not None
        for nb, nf in zip(norms_b, norms_f, strict=True):
            for k in nb:
                assert abs(nb[k] - nf[k]) <= 1e-5


def test_temporal_negative_controls_prove_fixture_is_non_vacuous(tmp_path: Path) -> None:
    """Negative controls (Section 8): intentionally permitting future edges or future features
    on the exact prefix-invariance synthetic fixture MUST produce measurable prediction shifts:
      1. Future edge connecting already-existing nodes (a_00 -> a_08 at step 7) changes val pred.
      2. Future edge from future node (z_fut_0 with mutated features) entering 1-hop historical
         context node (a_06) propagates over 2 layers to change val target a_08's prediction.
    """
    runner = _load_runner_module()
    d_base = _write_synthetic_elliptic_pp(tmp_path / "nc_base", append_future_step=False, seed=42)
    d_fut = _write_synthetic_elliptic_pp(
        tmp_path / "nc_fut", append_future_step=True, mutate_future_features=True, seed=42
    )
    ds_base = EllipticPlusPlusLoader(d_base).load(load_addr_addr=False)
    ds_fut = EllipticPlusPlusLoader(d_fut).load(load_addr_addr=False)
    p_base = project_timestamped_addr_edges(ds_base, max_time_step=6, seed=42)
    p_fut = project_timestamped_addr_edges(ds_fut, max_time_step=8, seed=42)

    topo_base = extract_first_appearance_topology_features(ds_base)
    topo_fut = extract_first_appearance_topology_features(ds_fut)
    x_fut = topo_fut.x.copy()
    x_fut[ds_fut.addresses.first_seen_step > 6] = 50.0  # distinct nonzero future features

    val_mask_b = (ds_base.addresses.first_seen_step >= 5) & (ds_base.addresses.y >= 0)
    addr2idx = {str(a): i for i, a in enumerate(ds_fut.addresses.addresses)}
    a00, a06, a08 = addr2idx["a_00"], addr2idx["a_06"], addr2idx["a_08"]
    z0 = addr2idx["z_fut_0"]

    torch.manual_seed(42)
    model = build_multi_aggr_graphsage_model(
        topo_base.x.shape[1],
        aggregators=("sum", "mean", "max"),
        hidden_dim=12,
        num_layers=2,
        dropout=0.0,
        sum_scaling="log_deg",
    )
    model.eval()

    idx_b, probs_b, _, _ = runner._eval_a2_exact(
        model,
        topo_base.x,
        ds_base.addresses.first_seen_step,
        val_mask_b,
        p_base,
        torch.device("cpu"),
        train_end=4,
        val_end=6,
    )
    a08_pos_in_val = int(np.flatnonzero(idx_b == a08)[0])

    # Negative Control 1: Permit future edge connecting ALREADY-EXISTING nodes (a_00 -> a_08, step 7)
    # at cutoff=5 while keeping all node timestamps <= 5.
    cutoff = 5
    active_5 = np.flatnonzero(ds_fut.addresses.first_seen_step <= cutoff)
    g2l_5 = np.full(len(x_fut), -1, dtype=np.int32)
    g2l_5[active_5] = np.arange(len(active_5), dtype=np.int32)
    # Intentionally DROP edge_first_step <= cutoff while keeping endpoint <= cutoff (existing nodes only!)
    leaked_existing_mask = (ds_fut.addresses.first_seen_step[p_fut.edge_src] <= cutoff) & (
        ds_fut.addresses.first_seen_step[p_fut.edge_dst] <= cutoff
    )
    assert np.any(leaked_existing_mask & (p_fut.edge_src == a00) & (p_fut.edge_dst == a08))
    ei_leak1 = torch.from_numpy(
        np.vstack(
            [
                g2l_5[p_fut.edge_src[leaked_existing_mask]].astype(np.int64),
                g2l_5[p_fut.edge_dst[leaked_existing_mask]].astype(np.int64),
            ]
        )
    )
    with torch.inference_mode():
        p_leak1 = float(
            torch.sigmoid(model(torch.from_numpy(x_fut[active_5]), ei_leak1)[g2l_5[a08]]).item()
        )
    assert abs(p_leak1 - float(probs_b[a08_pos_in_val])) > 1e-3

    # Negative Control 2: Permit ONLY future edge z_fut_0 -> a_06 (entering 1-hop context node a_06)
    # WITHOUT adding any direct future edge into validation target a_08!
    # Tests 2-hop temporal leakage from future node features into a_08 via a_06.
    base_e_mask = (
        (p_fut.edge_first_step <= cutoff)
        & (ds_fut.addresses.first_seen_step[p_fut.edge_src] <= cutoff)
        & (ds_fut.addresses.first_seen_step[p_fut.edge_dst] <= cutoff)
    )
    ctx_future_edge = (p_fut.edge_src == z0) & (p_fut.edge_dst == a06)
    assert np.any(ctx_future_edge)
    e_leak2_mask = base_e_mask | ctx_future_edge
    ei_leak2 = torch.from_numpy(
        np.vstack(
            [
                p_fut.edge_src[e_leak2_mask].astype(np.int64),
                p_fut.edge_dst[e_leak2_mask].astype(np.int64),
            ]
        )
    )
    with torch.inference_mode():
        p_leak2 = float(torch.sigmoid(model(torch.from_numpy(x_fut), ei_leak2)[a08]).item())
    assert abs(p_leak2 - float(probs_b[a08_pos_in_val])) > 1e-3


# ---------------------------------------------------------------------------
# R01: End-to-End Production CLI Integration Tests (Actual main() Entry Point)
# ---------------------------------------------------------------------------


def test_r01_cli_main_entry_point_all_tasks_and_preflight(tmp_path: Path) -> None:
    """Exercise actual scripts/run_multi_aggr_ablation.py::main() for --task transaction,
    --task address, --task all, and --preflight-only on a synthetic dataset.
    Would fail on the original defective ``loader.raw_dir`` implementation!
    """
    runner = _load_runner_module()
    d_syn = _write_synthetic_elliptic_pp(tmp_path / "cli_data", append_future_step=False, seed=42)
    perm_doc = tmp_path / "permission.md"
    perm_doc.write_text("Approved for synthetic CLI integration testing.\n", encoding="utf-8")
    out_root = tmp_path / "cli_confirmation"

    # Missing permission doc returns exit code 2
    rc_bad_perm = runner.main(
        [
            "--task",
            "address",
            "--permission-basis-doc",
            str(tmp_path / "missing_perm.md"),
            "--data-dir",
            str(d_syn),
            "--output-root",
            str(out_root),
            "--device",
            "cpu",
        ]
    )
    assert rc_bad_perm == 2

    # Preflight across all three tasks returns 0 without creating any run artifacts
    for task_arg in ("transaction", "address", "all"):
        rc_pre = runner.main(
            [
                "--task",
                task_arg,
                "--permission-basis-doc",
                str(perm_doc),
                "--data-dir",
                str(d_syn),
                "--output-root",
                str(out_root),
                "--variants",
                "V1_mean",
                "--seed",
                "123",
                "--train-end",
                "4",
                "--val-end",
                "6",
                "--device",
                "cpu",
                "--preflight-only",
            ]
        )
        assert rc_pre == 0
    assert not out_root.exists()

    # Actual end-to-end execution via main() for --task transaction (seed 123)
    rc_tx = runner.main(
        [
            "--task",
            "transaction",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_syn),
            "--output-root",
            str(out_root),
            "--variants",
            "V1_mean",
            "--seed",
            "123",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc_tx == 0
    tx_dir = out_root / "transaction_t4" / "V1_mean" / "seed_123"
    assert (tx_dir / "artifact_manifest.json").is_file()
    tx_cfg = json.loads((tx_dir / "config.json").read_text(encoding="utf-8"))
    assert tx_cfg["seed"] == 123 and tx_cfg["task"] == "transaction"
    assert len(tx_cfg["dataset_identity"]["required_files"]) == 7
    assert len(tx_cfg["dataset_identity"]["task_scientific_keys"]) == 3
    assert len(tx_cfg["dataset_identity"]["shared_loader_additional_keys"]) == 4

    # Actual end-to-end execution via main() for --task address (seed 123)
    rc_addr = runner.main(
        [
            "--task",
            "address",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_syn),
            "--output-root",
            str(out_root),
            "--variants",
            "V1_mean",
            "--seed",
            "123",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc_addr == 0
    addr_dir = out_root / "address_a2" / "V1_mean" / "seed_123"
    assert (addr_dir / "artifact_manifest.json").is_file()
    addr_cfg = json.loads((addr_dir / "config.json").read_text(encoding="utf-8"))
    assert addr_cfg["seed"] == 123 and addr_cfg["task"] == "address"
    assert len(addr_cfg["dataset_identity"]["required_files"]) == 7
    assert len(addr_cfg["dataset_identity"]["task_scientific_keys"]) == 5
    assert len(addr_cfg["dataset_identity"]["shared_loader_additional_keys"]) == 2

    # Actual end-to-end execution via main() for --task all (seed 2024 -> fresh seed directories!)
    rc_all = runner.main(
        [
            "--task",
            "all",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_syn),
            "--output-root",
            str(out_root),
            "--variants",
            "V1_mean",
            "--seed",
            "2024",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc_all == 0
    assert (
        out_root / "transaction_t4" / "V1_mean" / "seed_2024" / "artifact_manifest.json"
    ).is_file()
    assert (out_root / "address_a2" / "V1_mean" / "seed_2024" / "artifact_manifest.json").is_file()


# ---------------------------------------------------------------------------
# R02: Complete Manifest Identity Tampering & Environment Compatibility Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tamper_case",
    [
        "schema_version",
        "seed",
        "task",
        "variant_id",
        "config_canonical_sha256",
        "config_sha256",
        "checkpoint_sha256",
        "predictions_sha256",
        "train_cohort_sha256",
        "val_cohort_sha256",
        "source_code_fingerprint",
        "dataset_fingerprint_sha256",
        "test_set_evaluated_summary",
        "test_set_evaluated_manifest",
        "execution_status_summary",
        "execution_status_manifest",
        "environment_device_mismatch",
        "environment_torch_mismatch",
        "preprocessed_features_fingerprint",
    ],
)
def test_r02_manifest_identity_tampering_rejected_even_with_valid_payloads(
    tmp_path: Path, tamper_case: str
) -> None:
    runner = _load_runner_module()
    d_syn = _write_synthetic_elliptic_pp(tmp_path / "syn", append_future_step=False, seed=42)
    ds = EllipticPlusPlusLoader(d_syn).load(load_addr_addr=False)
    out_root = tmp_path / "conf"
    runner.run_t4_ablation(
        ds,
        out_root,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        patience=2,
        train_end=4,
        val_end=6,
        variant_ids=["V1_mean"],
        data_dir=d_syn,
    )
    run_dir = out_root / "transaction_t4" / "V1_mean" / "seed_42"
    expected_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    # Baseline must pass validation cleanly
    runner.validate_completed_run_dir(run_dir, expected_cfg)

    def _mutate_json(path: Path, fn: Any) -> None:
        obj = json.loads(path.read_text(encoding="utf-8"))
        fn(obj)
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    # Apply targeted single-field contradiction (leaving model.pt & validation_predictions.csv untouched!)
    if tamper_case == "schema_version":
        _mutate_json(
            run_dir / "artifact_manifest.json", lambda o: o.__setitem__("schema_version", "9.9")
        )
    elif tamper_case == "seed":
        _mutate_json(run_dir / "artifact_manifest.json", lambda o: o.__setitem__("seed", 999))
    elif tamper_case == "task":
        _mutate_json(run_dir / "artifact_manifest.json", lambda o: o.__setitem__("task", "address"))
    elif tamper_case == "variant_id":
        _mutate_json(
            run_dir / "artifact_manifest.json", lambda o: o.__setitem__("variant_id", "V2_sum_raw")
        )
    elif tamper_case == "config_canonical_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("config_canonical_sha256", "0" * 64),
        )
    elif tamper_case == "config_sha256":
        _mutate_json(run_dir / "summary.json", lambda o: o.__setitem__("config_sha256", "0" * 64))
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o["files"].__setitem__(
                "summary.json", runner._sha256_file(run_dir / "summary.json")
            ),
        )
    elif tamper_case == "checkpoint_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("checkpoint_sha256", "a" * 64),
        )
    elif tamper_case == "predictions_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("predictions_sha256", "b" * 64),
        )
    elif tamper_case == "train_cohort_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("train_cohort_sha256", "c" * 64),
        )
    elif tamper_case == "val_cohort_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("val_cohort_sha256", "d" * 64),
        )
    elif tamper_case == "source_code_fingerprint":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("source_code_fingerprint", "e" * 64),
        )
    elif tamper_case == "dataset_fingerprint_sha256":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("dataset_fingerprint_sha256", "f" * 64),
        )
    elif tamper_case == "test_set_evaluated_summary":
        _mutate_json(run_dir / "summary.json", lambda o: o.__setitem__("test_set_evaluated", True))
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o["files"].__setitem__(
                "summary.json", runner._sha256_file(run_dir / "summary.json")
            ),
        )
    elif tamper_case == "test_set_evaluated_manifest":
        _mutate_json(
            run_dir / "artifact_manifest.json", lambda o: o.__setitem__("test_set_evaluated", True)
        )
    elif tamper_case == "execution_status_summary":
        _mutate_json(
            run_dir / "summary.json", lambda o: o.__setitem__("execution_status", "failed")
        )
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o["files"].__setitem__(
                "summary.json", runner._sha256_file(run_dir / "summary.json")
            ),
        )
    elif tamper_case == "execution_status_manifest":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o.__setitem__("execution_status", "interrupted"),
        )
    elif tamper_case == "environment_device_mismatch":
        expected_cfg["environment_compatibility"]["device_type"] = "cuda"
    elif tamper_case == "environment_torch_mismatch":
        expected_cfg["environment_compatibility"]["torch"] = "9.9.9+fake"
    elif tamper_case == "preprocessed_features_fingerprint":
        _mutate_json(
            run_dir / "artifact_manifest.json",
            lambda o: o["preprocessed_features_fingerprint"].__setitem__("values_sha256", "1" * 64),
        )

    with pytest.raises(runner.RunArtifactValidationError):
        runner.validate_completed_run_dir(run_dir, expected_cfg)


# ---------------------------------------------------------------------------
# R03: Complete Source-Code Closure & Preprocessed Feature Fingerprint Tests
# ---------------------------------------------------------------------------


def test_r03_source_dependency_closure_and_invalidation_on_code_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_runner_module()
    fp = runner.collect_source_code_fingerprint()
    files = fp["files"]

    # Must include full production dependency closure
    must_include = [
        "src/cryptoguard/data/elliptic_pp/loader.py",
        "src/cryptoguard/data/elliptic_pp/schema.py",
        "src/cryptoguard/data/elliptic_pp/indexing.py",
        "src/cryptoguard/data/elliptic_pp/temporal.py",
        "src/cryptoguard/data/elliptic_pp/splits.py",
        "src/cryptoguard/data/elliptic_pp/feature_sets.py",
        "src/cryptoguard/data/elliptic_pp/homogeneous_graphs.py",
        "src/cryptoguard/data/elliptic_pp/historical_topology.py",
        "src/cryptoguard/data/preprocessing.py",
        "src/cryptoguard/data/scaling.py",
        "src/cryptoguard/models/gnn/multi_aggr_graphsage.py",
        "src/cryptoguard/models/gnn/__init__.py",
        "src/cryptoguard/training/gnn_trainer.py",
        "src/cryptoguard/evaluation/metrics.py",
        "src/cryptoguard/evaluation/thresholding.py",
        "scripts/run_multi_aggr_ablation.py",
        "pyproject.toml",
    ]
    for rel in must_include:
        assert rel in files, f"Missing production dependency from R03 closure: {rel}"

    # Must exclude datasets, checkpoints, caches, notebooks, tests, reports
    for rel in files:
        assert not rel.startswith(("data/", "experiments/", "notebooks/", "tests/", "reports/"))
        assert "__pycache__" not in rel

    # Build a mirrored temporary source tree to verify that editing preprocessing, optimization,
    # or evaluation modules changes combined_sha256 AND invalidates incompatible resumption!
    mirror_root = tmp_path / "src_mirror"
    for rel in files:
        dst = mirror_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_CG / rel, dst)

    fp_base = runner.collect_source_code_fingerprint(root=mirror_root)
    assert fp_base["combined_sha256"] == fp["combined_sha256"]

    d_syn = _write_synthetic_elliptic_pp(tmp_path / "r03_data", append_future_step=False, seed=42)
    ds = EllipticPlusPlusLoader(d_syn).load(load_addr_addr=False)
    out_root = tmp_path / "r03_conf"
    monkeypatch.setattr(
        runner, "collect_source_code_fingerprint", lambda root=mirror_root: _orig_fp(mirror_root)
    )
    _orig_fp = _load_runner_module().collect_source_code_fingerprint
    monkeypatch.setattr(
        runner, "collect_source_code_fingerprint", lambda: _orig_fp(root=mirror_root)
    )

    runner.run_t4_ablation(
        ds,
        out_root,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        patience=2,
        train_end=4,
        val_end=6,
        variant_ids=["V1_mean"],
        data_dir=d_syn,
    )
    cfg_saved = json.loads(
        (out_root / "transaction_t4" / "V1_mean" / "seed_42" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    assert cfg_saved["preprocessed_features_fingerprint"]["shape"] == [12, 18]
    assert cfg_saved["preprocessed_features_fingerprint"]["dtype"] == "float32"
    assert cfg_saved["preprocessed_features_fingerprint"]["num_nonfinite"] == 0

    # Modifying preprocessing, optimization, or evaluation code MUST invalidate resumption!
    for target_rel in (
        "src/cryptoguard/data/elliptic_pp/feature_sets.py",
        "src/cryptoguard/models/gnn/__init__.py",
        "src/cryptoguard/evaluation/metrics.py",
        "src/cryptoguard/evaluation/thresholding.py",
    ):
        target_p = mirror_root / target_rel
        orig_txt = target_p.read_text(encoding="utf-8")
        try:
            target_p.write_text(orig_txt + "\n# r03_mutation_probe\n", encoding="utf-8")
            mutated_fp = _orig_fp(root=mirror_root)
            assert mutated_fp["combined_sha256"] != fp_base["combined_sha256"]
            with pytest.raises(runner.RunArtifactValidationError, match="source_code_fingerprint"):
                runner.run_t4_ablation(
                    ds,
                    out_root,
                    device=torch.device("cpu"),
                    seed=42,
                    max_epochs=2,
                    patience=2,
                    train_end=4,
                    val_end=6,
                    variant_ids=["V1_mean"],
                    data_dir=d_syn,
                )
        finally:
            target_p.write_text(orig_txt, encoding="utf-8")


# ---------------------------------------------------------------------------
# R04: Safe Artifact Publication, Interrupted Persistence, & Concurrency Tests
# ---------------------------------------------------------------------------


def test_r04_safe_publication_interrupted_recovery_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_runner_module()
    d_syn = _write_synthetic_elliptic_pp(tmp_path / "r04_data", append_future_step=False, seed=42)
    ds = EllipticPlusPlusLoader(d_syn).load(load_addr_addr=False)
    out_root = tmp_path / "r04_conf"
    run_dir = out_root / "address_a2" / "V1_mean" / "seed_42"

    # 1. Interrupted persistence: simulate failure midway through staging (torch.save raises)
    orig_save = torch.save

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Simulated mid-write disk interruption")

    monkeypatch.setattr(torch, "save", _boom)
    with pytest.raises(RuntimeError, match="Simulated mid-write"):
        runner.run_a2_ablation(
            ds,
            out_root,
            device=torch.device("cpu"),
            seed=42,
            max_epochs=2,
            patience=2,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_syn,
        )
    monkeypatch.setattr(torch, "save", orig_save)

    # Target run_dir MUST NOT be published as completed; failed marker + staging dir exist!
    assert not run_dir.exists()
    assert runner._failed_marker_path_for(run_dir).is_file()
    failed_obj = json.loads(runner._failed_marker_path_for(run_dir).read_text(encoding="utf-8"))
    assert failed_obj["execution_status"] == "failed"
    assert len(runner._find_stray_staging_dirs(run_dir)) == 1
    assert not runner._lock_path_for(run_dir).exists()

    # Without explicit recovery flag, runner refuses to silently proceed
    with pytest.raises(runner.RunArtifactValidationError, match="failed or interrupted"):
        runner.run_a2_ablation(
            ds,
            out_root,
            device=torch.device("cpu"),
            seed=42,
            max_epochs=2,
            patience=2,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_syn,
        )

    # 2. Explicit safe recovery clears failed/staging markers and publishes completed run cleanly
    st = runner.run_a2_ablation(
        ds,
        out_root,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        patience=2,
        batch_size=8,
        fanouts=(4, 4),
        train_end=4,
        val_end=6,
        variant_ids=["V1_mean"],
        data_dir=d_syn,
        allow_incomplete_recovery=True,
    )
    assert st == {"V1_mean": "executed"}
    assert (run_dir / "artifact_manifest.json").is_file()
    assert not runner._failed_marker_path_for(run_dir).exists()
    assert len(runner._find_stray_staging_dirs(run_dir)) == 0

    # 3. Safe resumption skips completed run and never overwrites it
    st_skip = runner.run_a2_ablation(
        ds,
        out_root,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        patience=2,
        batch_size=8,
        fanouts=(4, 4),
        train_end=4,
        val_end=6,
        variant_ids=["V1_mean"],
        data_dir=d_syn,
    )
    assert st_skip == {"V1_mean": "skipped"}

    # Direct attempt to publish over an already-completed run MUST fail
    with pytest.raises(runner.RunArtifactValidationError, match="Refusing to overwrite"):
        runner._publish_run_artifacts(
            run_dir=run_dir,
            resolved_config={},
            best_state={},
            hist_df=pd.DataFrame(),
            pred_df=pd.DataFrame(),
            summary_base={},
        )

    # 4. Concurrent writer protection via exclusive lockfile
    run_dir_123 = out_root / "address_a2" / "V1_mean" / "seed_123"
    with (
        runner._acquire_run_lock(run_dir_123),
        pytest.raises(runner.ConcurrentRunError, match="Concurrent writer detected"),
    ):
        runner.run_a2_ablation(
            ds,
            out_root,
            device=torch.device("cpu"),
            seed=123,
            max_epochs=2,
            patience=2,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_syn,
        )


# ---------------------------------------------------------------------------
# R05: Legacy Namespace & Descendant Protection Tests (Incl. Traversal & Junction)
# ---------------------------------------------------------------------------


def test_r05_protected_legacy_and_descendant_paths_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_runner_module()
    legacy = runner.LEGACY_EXPLORATORY_ROOT

    # 1. Exact legacy root
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(legacy)
    with pytest.raises(runner.ProtectedPathError):
        runner.build_seed_run_dir(legacy, "address_a2", "V2s_sum_logdeg", 42)

    # 2. Nested legacy descendants (existing AND non-existent!)
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(legacy / "address_a2" / "V2s_sum_logdeg")
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(legacy / "brand_new_child" / "seed_123")

    # 3. Relative path traversal (..) into protected legacy namespace
    traversal = runner.DEFAULT_CONFIRMATION_ROOT / ".." / "multi_aggr_ablation" / "address_a2"
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(traversal)

    # 4. Other protected Track A, M4.2, and M4.3 experiment namespaces
    for prot in runner.PROTECTED_EXPERIMENT_ROOTS:
        with pytest.raises(runner.ProtectedPathError):
            runner.assert_not_protected_path(prot)
        with pytest.raises(runner.ProtectedPathError):
            runner.assert_not_protected_path(prot / "sub" / "seed_42")

    # 5. Symlink or Windows directory junction pointing into a protected directory
    fake_prot = tmp_path / "protected_sim"
    fake_prot.mkdir()
    link_path = tmp_path / "sneaky_link"
    created_link = False
    try:
        link_path.symlink_to(fake_prot, target_is_directory=True)
        created_link = True
    except OSError:
        if sys.platform == "win32":
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(fake_prot)],
                capture_output=True,
                text=True,
                check=False,
            )
            created_link = proc.returncode == 0
    if created_link:
        try:
            with pytest.raises(runner.ProtectedPathError):
                runner.assert_not_protected_path(link_path, protected_roots=(fake_prot,))
            with pytest.raises(runner.ProtectedPathError):
                runner.assert_not_protected_path(
                    link_path / "nested_child" / "seed_42", protected_roots=(fake_prot,)
                )
        finally:
            if link_path.exists() or link_path.is_symlink():
                link_path.rmdir() if link_path.is_dir() else link_path.unlink()

    # Deterministic symlink/junction realpath resolution test (works even in restricted sandboxes)
    import os

    orig_realpath = os.path.realpath
    sim_link = tmp_path / "sim_junction"

    def _fake_realpath(p: str) -> str:
        norm_p = os.path.normcase(os.path.abspath(p))
        norm_link = os.path.normcase(os.path.abspath(str(sim_link)))
        if norm_p == norm_link:
            return orig_realpath(str(fake_prot))
        if norm_p.startswith(norm_link + os.sep):
            suffix = os.path.abspath(p)[len(os.path.abspath(str(sim_link))) :]
            return orig_realpath(str(fake_prot)) + suffix
        return orig_realpath(p)

    monkeypatch.setattr(os.path, "realpath", _fake_realpath)
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(sim_link, protected_roots=(fake_prot,))
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected_path(
            sim_link / "nested_child" / "seed_42", protected_roots=(fake_prot,)
        )
    monkeypatch.setattr(os.path, "realpath", orig_realpath)

    # 6. Valid confirmation namespace passes without creating any directory on disk
    valid_conf = tmp_path / "valid_confirmation_root"
    assert not valid_conf.exists()
    resolved_run = runner.build_seed_run_dir(valid_conf, "address_a2", "V1_mean", 42)
    assert resolved_run.name == "seed_42"
    assert not valid_conf.exists()


# ---------------------------------------------------------------------------
# R06: Complete Dataset Provenance Tests (Flat, Nested, Missing, Mutated)
# ---------------------------------------------------------------------------


def test_r06_dataset_provenance_flat_nested_missing_and_mutation(tmp_path: Path) -> None:
    runner = _load_runner_module()
    d_flat = _write_synthetic_elliptic_pp(
        tmp_path / "flat_ds", append_future_step=False, nested_layout=False, seed=42
    )
    d_nested = _write_synthetic_elliptic_pp(
        tmp_path / "nested_ds", append_future_step=False, nested_layout=True, seed=42
    )

    ds_flat = EllipticPlusPlusLoader(d_flat).load(load_addr_addr=False)
    ds_nested = EllipticPlusPlusLoader(d_nested).load(load_addr_addr=False)

    # Flat vs nested produce identical combined SHA-256 for identical CSV contents!
    for task, expected_sci_count, expected_loader_extra in (
        ("transaction", 3, 4),
        ("address", 5, 2),
    ):
        p_flat = runner.collect_dataset_provenance(ds_flat, task=task)
        p_nested = runner.collect_dataset_provenance(ds_nested, task=task)
        assert p_flat["layout"] == "flat"
        assert p_nested["layout"] == "nested"
        assert len(p_flat["required_files"]) == 7
        assert len(p_nested["required_files"]) == 7
        assert len(p_flat["task_scientific_keys"]) == expected_sci_count
        assert len(p_flat["shared_loader_additional_keys"]) == expected_loader_extra
        assert p_flat["combined_required_sha256"] == p_nested["combined_required_sha256"]
        assert (
            p_flat["combined_task_scientific_sha256"] == p_nested["combined_task_scientific_sha256"]
        )
        assert "addr_addr_edgelist" in p_flat["unconsumed_release_files_present"]
        assert "addr_addr_edgelist" not in p_flat["required_files"]

    # Incorrect dataset path MUST fail explicitly
    with pytest.raises(FileNotFoundError):
        runner.collect_dataset_provenance(
            None, task="address", data_dir=tmp_path / "does_not_exist"
        )

    # Missing required file MUST fail explicitly (never silently omit or return empty!)
    d_missing = tmp_path / "missing_ds"
    shutil.copytree(d_flat, d_missing)
    (d_missing / TX_ADDR_EDGELIST_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="missing required dataset"):
        runner.collect_dataset_provenance(None, task="address", data_dir=d_missing)

    # Changed dataset content changes combined SHA-256 AND invalidates resumption
    out_root = tmp_path / "r06_conf"
    runner.run_t4_ablation(
        ds_flat,
        out_root,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=2,
        patience=2,
        train_end=4,
        val_end=6,
        variant_ids=["V1_mean"],
        data_dir=d_flat,
    )
    # Append a benign trailing newline to txs_edgelist.csv -> changes file bytes & SHA-256!
    edgelist_p = d_flat / TX_EDGELIST_FILE
    edgelist_p.write_text(edgelist_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ds_mutated = EllipticPlusPlusLoader(d_flat).load(load_addr_addr=False)
    with pytest.raises(runner.RunArtifactValidationError, match="dataset_identity"):
        runner.run_t4_ablation(
            ds_mutated,
            out_root,
            device=torch.device("cpu"),
            seed=42,
            max_epochs=2,
            patience=2,
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_flat,
        )


# ---------------------------------------------------------------------------
# Seed Isolation, Resumption, AND Genuine T4 & A2 Checkpoint Replay (F01/F09 + Sec 8)
# ---------------------------------------------------------------------------


def test_seed_isolation_resumption_and_genuine_t4_and_a2_checkpoint_replay(tmp_path: Path) -> None:
    runner = _load_runner_module()
    d_syn = _write_synthetic_elliptic_pp(tmp_path / "syn_replay", append_future_step=False, seed=42)
    ds = EllipticPlusPlusLoader(d_syn).load(load_addr_addr=False)
    out_root = tmp_path / "multi_aggr_confirmation"
    device = torch.device("cpu")

    # 1. Seed isolation on A2 across seeds 42, 123, 2024
    for s in (42, 123, 2024):
        st = runner.run_a2_ablation(
            ds,
            out_root,
            device=device,
            seed=s,
            max_epochs=3,
            patience=3,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean", "V2s_sum_logdeg"],
            data_dir=d_syn,
        )
        assert st == {"V1_mean": "executed", "V2s_sum_logdeg": "executed"}

    dir_42 = out_root / "address_a2" / "V2s_sum_logdeg" / "seed_42"
    dir_123 = out_root / "address_a2" / "V2s_sum_logdeg" / "seed_123"
    dir_2024 = out_root / "address_a2" / "V2s_sum_logdeg" / "seed_2024"
    ckpts = [
        json.loads((d / "summary.json").read_text(encoding="utf-8"))["checkpoint_sha256"]
        for d in (dir_42, dir_123, dir_2024)
    ]
    assert len(set(ckpts)) == 3

    # 2. Genuine A2 Checkpoint Replay & Full Alignment
    cfg42 = json.loads((dir_42 / "config.json").read_text(encoding="utf-8"))
    pred42 = pd.read_csv(dir_42 / "validation_predictions.csv")
    assert list(pred42.columns) == ["entity_id", "cutoff_step", "y_true", "y_prob", "in_degree"]
    proj = project_timestamped_addr_edges(ds, max_time_step=6, max_edges_per_tx=None, seed=42)
    addr_split = build_address_split(
        ds.addresses, ds.address_time, protocol="first_appearance_cohort", train_end=4, val_end=6
    )
    topo = extract_first_appearance_topology_features(ds)
    perm_idx = np.flatnonzero(ds.addresses.first_seen_step <= 6)
    prep = preprocess_node_features(
        topo.x[perm_idx],
        feature_names=topo.feature_names,
        fit_mask=addr_split.masks.train_time[perm_idx],
        node_type="address",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled_a2 = np.zeros_like(topo.x, dtype=np.float32)
    x_scaled_a2[perm_idx] = prep.x

    reloaded_a2 = build_multi_aggr_graphsage_model(
        cfg42["model_config"]["in_channels"],
        aggregators=cfg42["model_config"]["aggregators"],
        hidden_dim=cfg42["model_config"]["hidden_dim"],
        num_layers=cfg42["model_config"]["num_layers"],
        dropout=cfg42["model_config"]["dropout"],
        activation=cfg42["model_config"]["activation"],
        sum_scaling=cfg42["model_config"]["sum_scaling"],
        direction_mode=cfg42["model_config"]["direction_mode"],
    )
    reloaded_a2.load_state_dict(
        torch.load(dir_42 / "model.pt", map_location="cpu", weights_only=True)
    )
    val_gidx, replay_probs_a2, replay_degs_a2, _ = runner._eval_a2_exact(
        reloaded_a2,
        x_scaled_a2,
        ds.addresses.first_seen_step,
        addr_split.masks.val_labeled,
        proj,
        device,
        return_diagnostics=False,
        train_end=4,
        val_end=6,
    )
    np.testing.assert_array_equal(pred42["entity_id"].to_numpy(), ds.addresses.addresses[val_gidx])
    np.testing.assert_array_equal(
        pred42["cutoff_step"].to_numpy(), ds.addresses.first_seen_step[val_gidx]
    )
    np.testing.assert_array_equal(pred42["y_true"].to_numpy(), ds.addresses.y[val_gidx])
    np.testing.assert_array_equal(pred42["in_degree"].to_numpy(), replay_degs_a2)
    assert float(np.max(np.abs(pred42["y_prob"].to_numpy() - replay_probs_a2))) <= 1e-6

    # 3. Genuine T4 Checkpoint Replay (Section 8: IDs, labels, cutoffs, degrees, & probabilities!)
    st_t4 = runner.run_t4_ablation(
        ds,
        out_root,
        device=device,
        seed=42,
        max_epochs=3,
        patience=3,
        train_end=4,
        val_end=6,
        variant_ids=["C3_dir_sum_mean_max_logdeg"],
        data_dir=d_syn,
    )
    assert st_t4 == {"C3_dir_sum_mean_max_logdeg": "executed"}
    t4_dir = out_root / "transaction_t4" / "C3_dir_sum_mean_max_logdeg" / "seed_42"
    t4_cfg = json.loads((t4_dir / "config.json").read_text(encoding="utf-8"))
    t4_pred = pd.read_csv(t4_dir / "validation_predictions.csv")
    assert list(t4_pred.columns) == ["entity_id", "cutoff_step", "y_true", "y_prob", "in_degree"]
    assert t4_cfg["feature_set"]["provenance_qualification"] == (
        "provenance_restricted_NOT_leakage_free_F3_F6"
    )

    tx_g = build_tx_homogeneous_graphs(ds, train_end=4, val_end=6)
    tx_split = build_transaction_split(ds.transactions, train_end=4, val_end=6)
    sel = select_transaction_feature_set(ds.transactions, "tx_provenance_restricted_18")
    perm_tx = np.flatnonzero(ds.transactions.time_step <= 6)
    prep_tx = preprocess_node_features(
        sel.x[perm_tx],
        feature_names=sel.feature_names,
        fit_mask=tx_split.train_time[perm_tx],
        node_type="transaction",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled_tx = np.zeros_like(sel.x, dtype=np.float32)
    x_scaled_tx[perm_tx] = prep_tx.x

    reloaded_t4 = build_multi_aggr_graphsage_model(
        t4_cfg["model_config"]["in_channels"],
        aggregators=t4_cfg["model_config"]["aggregators"],
        hidden_dim=t4_cfg["model_config"]["hidden_dim"],
        num_layers=t4_cfg["model_config"]["num_layers"],
        dropout=t4_cfg["model_config"]["dropout"],
        activation=t4_cfg["model_config"]["activation"],
        sum_scaling=t4_cfg["model_config"]["sum_scaling"],
        direction_mode=t4_cfg["model_config"]["direction_mode"],
    )
    reloaded_t4.load_state_dict(
        torch.load(t4_dir / "model.pt", map_location="cpu", weights_only=True)
    )
    reloaded_t4.eval()
    va_idx = tx_g.val_node_indices
    m_va = tx_split.val_labeled[va_idx]
    with torch.inference_mode():
        logits_t4 = reloaded_t4(
            torch.from_numpy(x_scaled_tx[va_idx]),
            torch.from_numpy(tx_g.val_edge_index_in),
            edge_index_out=torch.from_numpy(tx_g.val_edge_index_out),
        )
        replay_probs_t4 = torch.sigmoid(logits_t4[m_va]).numpy().astype(np.float64)
    replay_degs_t4 = np.bincount(tx_g.val_edge_index_in[1], minlength=len(va_idx))[m_va]

    np.testing.assert_array_equal(
        t4_pred["entity_id"].to_numpy(), ds.transactions.tx_ids[va_idx[m_va]]
    )
    np.testing.assert_array_equal(
        t4_pred["cutoff_step"].to_numpy(), ds.transactions.time_step[va_idx[m_va]]
    )
    np.testing.assert_array_equal(t4_pred["y_true"].to_numpy(), ds.transactions.y[va_idx[m_va]])
    np.testing.assert_array_equal(t4_pred["in_degree"].to_numpy(), replay_degs_t4)
    assert float(np.max(np.abs(t4_pred["y_prob"].to_numpy() - replay_probs_t4))) <= 1e-6

    # 4. Incomplete artifact directory (summary.json ONLY!) rejected
    incomplete_dir = out_root / "address_a2" / "V3_max" / "seed_42"
    incomplete_dir.mkdir(parents=True, exist_ok=True)
    (incomplete_dir / "summary.json").write_text('{"val_ap": 0.5, "seed": 42}', encoding="utf-8")
    with pytest.raises(runner.RunArtifactValidationError, match="Incomplete artifact directory"):
        runner.run_a2_ablation(
            ds,
            out_root,
            device=device,
            seed=42,
            max_epochs=3,
            patience=3,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V3_max"],
            data_dir=d_syn,
        )


# ---------------------------------------------------------------------------
# B01: Recovery Must Respect Exclusive Lock Ownership (T4 & A2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_mode", ["transaction", "address"])
def test_b01_recovery_respects_exclusive_lock_ownership_t4_and_a2(
    tmp_path: Path, task_mode: str
) -> None:
    """Exact Codex B01 reproduction & verification for both T4 and A2:
    - An active writer holds the exclusive lock and owns a populated staging directory.
    - A competing invocation requesting ``allow_incomplete_recovery=True`` raises
      ``ConcurrentRunError`` without deleting or altering ANY file in the active staging dir.
    - The active writer's lock file remains byte-for-byte intact.
    - Once the lock is released (genuinely orphaned staging/failed markers), recovery succeeds.
    """
    import hashlib

    runner = _load_runner_module()
    d_syn = _write_synthetic_elliptic_pp(
        tmp_path / f"b01_{task_mode}", append_future_step=False, seed=42
    )
    ds = EllipticPlusPlusLoader(d_syn).load(load_addr_addr=False)
    out_root = tmp_path / f"b01_out_{task_mode}"
    task_dir = "transaction_t4" if task_mode == "transaction" else "address_a2"
    run_dir = out_root / task_dir / "V1_mean" / "seed_42"

    with runner._acquire_run_lock(run_dir) as lock_path:
        lock_bytes_before = lock_path.read_bytes()
        stage_dir = run_dir.parent / ".seed_42.staging.active_writer_99999"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_payloads = {
            stage_dir / "model.pt": b"active-writer-checkpoint-bytes-v1",
            stage_dir / "config.json": b'{"seed": 42, "active": true}\n',
            stage_dir / "validation_predictions.csv": b"entity_id,y_prob\n1,0.5\n",
        }
        expected_hashes: dict[Path, str] = {}
        for fp, raw in staged_payloads.items():
            fp.write_bytes(raw)
            expected_hashes[fp] = hashlib.sha256(raw).hexdigest()

        with pytest.raises(runner.ConcurrentRunError, match="Concurrent writer detected"):
            if task_mode == "transaction":
                runner.run_t4_ablation(
                    ds,
                    out_root,
                    device=torch.device("cpu"),
                    seed=42,
                    max_epochs=2,
                    patience=2,
                    train_end=4,
                    val_end=6,
                    variant_ids=["V1_mean"],
                    data_dir=d_syn,
                    allow_incomplete_recovery=True,
                )
            else:
                runner.run_a2_ablation(
                    ds,
                    out_root,
                    device=torch.device("cpu"),
                    seed=42,
                    max_epochs=2,
                    patience=2,
                    batch_size=8,
                    fanouts=(4, 4),
                    train_end=4,
                    val_end=6,
                    variant_ids=["V1_mean"],
                    data_dir=d_syn,
                    allow_incomplete_recovery=True,
                )

        # Active writer's staging directory, every contained file, and lock MUST be untouched!
        assert stage_dir.is_dir()
        for fp, exp_sha in expected_hashes.items():
            assert fp.is_file(), f"Competing recovery deleted active writer file {fp}!"
            assert hashlib.sha256(fp.read_bytes()).hexdigest() == exp_sha
        assert lock_path.is_file()
        assert lock_path.read_bytes() == lock_bytes_before

    # Now lock is released (no active writer): add a failed marker and verify legitimate recovery!
    failed_marker = runner._failed_marker_path_for(run_dir)
    failed_marker.write_text('{"execution_status": "failed"}\n', encoding="utf-8")
    if task_mode == "transaction":
        st = runner.run_t4_ablation(
            ds,
            out_root,
            device=torch.device("cpu"),
            seed=42,
            max_epochs=2,
            patience=2,
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_syn,
            allow_incomplete_recovery=True,
        )
    else:
        st = runner.run_a2_ablation(
            ds,
            out_root,
            device=torch.device("cpu"),
            seed=42,
            max_epochs=2,
            patience=2,
            batch_size=8,
            fanouts=(4, 4),
            train_end=4,
            val_end=6,
            variant_ids=["V1_mean"],
            data_dir=d_syn,
            allow_incomplete_recovery=True,
        )
    assert st == {"V1_mean": "executed"}
    assert (run_dir / "artifact_manifest.json").is_file()
    assert not failed_marker.exists()
    assert len(runner._find_stray_staging_dirs(run_dir)) == 0


# ---------------------------------------------------------------------------
# B02: Unified Preflight & Execution Validation (Read-Only, Loader Deps, Parity)
# ---------------------------------------------------------------------------


def test_b02_unified_preflight_compatibility_loader_deps_and_readonly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify B02 unified preflight & execution validation:
    1. Preflight resolves exact same canonical config SHA-256 as execution (T4 & A2).
    2. Compatible completed-run preflight passes with action=skip and zero mutations.
    3. Incompatible completed-run (max_epochs=5 vs saved max_epochs=2) is rejected by BOTH
       preflight AND execution.
    4. Missing loader-required file (txs_classes.csv during A2, TxAddr_edgelist.csv during T4)
       is rejected by BOTH preflight AND execution.
    5. Flat and nested dataset layouts pass preflight with identical cfg_sha and ds_sha.
    6. Preflight with --recover-incomplete makes ZERO filesystem modifications.
    """
    import re

    runner = _load_runner_module()
    d_flat = _write_synthetic_elliptic_pp(
        tmp_path / "b02_flat", append_future_step=False, nested_layout=False, seed=42
    )
    d_nested = _write_synthetic_elliptic_pp(
        tmp_path / "b02_nested", append_future_step=False, nested_layout=True, seed=42
    )
    perm_doc = tmp_path / "perm.md"
    perm_doc.write_text("Approved for B02 tests.\n", encoding="utf-8")

    def _extract_cfg_sha(stdout: str, task_name: str) -> str:
        pat = rf"CLI_PREFLIGHT_OK task={task_name} .* cfg_sha=([0-9a-f]{{64}})"
        m = re.search(pat, stdout)
        assert m is not None, f"Missing cfg_sha for {task_name} in stdout:\n{stdout}"
        return m.group(1)

    # 1. Flat vs nested preflight parity & zero filesystem creation
    out_flat = tmp_path / "b02_out_flat"
    out_nested = tmp_path / "b02_out_nested"
    capsys.readouterr()
    rc_f = runner.main(
        [
            "--task",
            "all",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_flat),
            "--output-root",
            str(out_flat),
            "--variants",
            "V1_mean",
            "--seed",
            "42",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
            "--preflight-only",
        ]
    )
    out_f_str = capsys.readouterr().out
    assert rc_f == 0
    assert not out_flat.exists()

    rc_n = runner.main(
        [
            "--task",
            "all",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_nested),
            "--output-root",
            str(out_nested),
            "--variants",
            "V1_mean",
            "--seed",
            "42",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
            "--preflight-only",
        ]
    )
    out_n_str = capsys.readouterr().out
    assert rc_n == 0
    assert not out_nested.exists()
    assert "layout=flat" in out_f_str and "layout=nested" in out_n_str

    pre_tx_sha = _extract_cfg_sha(out_f_str, "transaction")
    pre_a2_sha = _extract_cfg_sha(out_f_str, "address")

    # 2. Actual execution produces the EXACT same config_canonical_sha256 as preflight!
    rc_exec = runner.main(
        [
            "--task",
            "all",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_flat),
            "--output-root",
            str(out_flat),
            "--variants",
            "V1_mean",
            "--seed",
            "42",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc_exec == 0
    tx_manifest = json.loads(
        (out_flat / "transaction_t4" / "V1_mean" / "seed_42" / "artifact_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    a2_manifest = json.loads(
        (out_flat / "address_a2" / "V1_mean" / "seed_42" / "artifact_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert tx_manifest["config_canonical_sha256"] == pre_tx_sha
    assert a2_manifest["config_canonical_sha256"] == pre_a2_sha

    # 3. Compatible completed-run preflight succeeds with action=skip
    capsys.readouterr()
    rc_compat = runner.main(
        [
            "--task",
            "all",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_flat),
            "--output-root",
            str(out_flat),
            "--variants",
            "V1_mean",
            "--seed",
            "42",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
            "--preflight-only",
        ]
    )
    compat_out = capsys.readouterr().out
    assert rc_compat == 0
    assert "task=transaction variant=V1_mean seed=42 action=skip" in compat_out
    assert "task=address variant=V1_mean seed=42 action=skip" in compat_out

    # 4. Incompatible completed-run (max_epochs=5 vs saved 2) rejected by BOTH preflight & execution!
    for task_arg in ("transaction", "address"):
        for extra_flags in (["--preflight-only"], []):
            with pytest.raises(runner.RunArtifactValidationError, match="training_config"):
                runner.main(
                    [
                        "--task",
                        task_arg,
                        "--permission-basis-doc",
                        str(perm_doc),
                        "--data-dir",
                        str(d_flat),
                        "--output-root",
                        str(out_flat),
                        "--variants",
                        "V1_mean",
                        "--seed",
                        "42",
                        "--max-epochs",
                        "5",
                        "--patience",
                        "2",
                        "--train-end",
                        "4",
                        "--val-end",
                        "6",
                        "--device",
                        "cpu",
                        *extra_flags,
                    ]
                )

    # 5. Missing loader-required txs_classes.csv during A2 rejected by BOTH preflight & execution!
    d_miss_tx_cls = tmp_path / "b02_miss_tx_cls"
    shutil.copytree(d_flat, d_miss_tx_cls)
    (d_miss_tx_cls / TX_CLASSES_FILE).unlink()
    for extra_flags in (["--preflight-only"], []):
        with pytest.raises(FileNotFoundError):
            runner.main(
                [
                    "--task",
                    "address",
                    "--permission-basis-doc",
                    str(perm_doc),
                    "--data-dir",
                    str(d_miss_tx_cls),
                    "--output-root",
                    str(tmp_path / "b02_unused_a"),
                    "--variants",
                    "V1_mean",
                    "--seed",
                    "42",
                    "--train-end",
                    "4",
                    "--val-end",
                    "6",
                    "--device",
                    "cpu",
                    *extra_flags,
                ]
            )

    # Missing loader-required TxAddr_edgelist.csv during T4 rejected by BOTH preflight & execution!
    d_miss_txa = tmp_path / "b02_miss_txa"
    shutil.copytree(d_flat, d_miss_txa)
    (d_miss_txa / TX_ADDR_EDGELIST_FILE).unlink()
    for extra_flags in (["--preflight-only"], []):
        with pytest.raises(FileNotFoundError):
            runner.main(
                [
                    "--task",
                    "transaction",
                    "--permission-basis-doc",
                    str(perm_doc),
                    "--data-dir",
                    str(d_miss_txa),
                    "--output-root",
                    str(tmp_path / "b02_unused_t"),
                    "--variants",
                    "V1_mean",
                    "--seed",
                    "42",
                    "--train-end",
                    "4",
                    "--val-end",
                    "6",
                    "--device",
                    "cpu",
                    *extra_flags,
                ]
            )

    # 6. Preflight with --recover-incomplete makes ZERO filesystem modifications!
    out_ro = tmp_path / "b02_readonly_recovery"
    rdir_ro = out_ro / "address_a2" / "V1_mean" / "seed_42"
    rdir_ro.parent.mkdir(parents=True, exist_ok=True)
    failed_m = runner._failed_marker_path_for(rdir_ro)
    failed_m.write_text('{"execution_status": "failed"}\n', encoding="utf-8")
    stage_d = rdir_ro.parent / ".seed_42.staging.orphan"
    stage_d.mkdir()
    stage_f = stage_d / "partial.tmp"
    stage_f.write_text("keep-untouched-during-preflight", encoding="utf-8")

    capsys.readouterr()
    rc_ro = runner.main(
        [
            "--task",
            "address",
            "--permission-basis-doc",
            str(perm_doc),
            "--data-dir",
            str(d_flat),
            "--output-root",
            str(out_ro),
            "--variants",
            "V1_mean",
            "--seed",
            "42",
            "--train-end",
            "4",
            "--val-end",
            "6",
            "--device",
            "cpu",
            "--recover-incomplete",
            "--preflight-only",
        ]
    )
    ro_out = capsys.readouterr().out
    assert rc_ro == 0
    assert "action=recover_and_run" in ro_out
    assert failed_m.is_file()
    assert (
        stage_f.is_file()
        and stage_f.read_text(encoding="utf-8") == "keep-untouched-during-preflight"
    )
    assert not rdir_ro.exists()
