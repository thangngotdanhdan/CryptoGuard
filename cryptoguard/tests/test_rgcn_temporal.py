"""Synthetic integration tests for rgcn_temporal and temporal leakage controls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import rgcn_temporal as rt

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    HeteroTemporalGraphStore,
    TypedTemporalCSR,
)
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.models.gnn.rgcn import RGCN

REL_TX_ADDR = ("transaction", "to", "address")
REL_ADDR_TX = ("address", "rev_to", "transaction")
RELATIONS = (REL_TX_ADDR, REL_ADDR_TX)


def _make_store(
    n_tx: int,
    n_addr: int,
    tx_steps: np.ndarray,
    addr_steps: np.ndarray,
    tx_to_addr_edges: list[tuple[int, int, int]],
    addr_to_tx_edges: list[tuple[int, int, int]],
) -> HeteroTemporalGraphStore:
    def _csr(triple, n_src, n_dst, edges):
        if edges:
            src = np.array([e[0] for e in edges], dtype=np.int32)
            dst = np.array([e[1] for e in edges], dtype=np.int32)
            ts = np.array([e[2] for e in edges], dtype=np.int32)
        else:
            src = np.zeros(0, dtype=np.int32)
            dst = np.zeros(0, dtype=np.int32)
            ts = np.zeros(0, dtype=np.int32)
        return TypedTemporalCSR.from_edges(
            edge_type=triple,
            num_src=n_src,
            num_dst=n_dst,
            src=src,
            dst=dst,
            edge_ts=ts,
        )

    csr_map = {
        REL_TX_ADDR: _csr(REL_TX_ADDR, n_tx, n_addr, tx_to_addr_edges),
        REL_ADDR_TX: _csr(REL_ADDR_TX, n_addr, n_tx, addr_to_tx_edges),
    }
    return HeteroTemporalGraphStore(
        {"transaction": n_tx, "address": n_addr},
        {"transaction": tx_steps, "address": addr_steps},
        csr_map,
        34,
        0.0,
        None,
        (),
    )


def _make_ctx(
    store: HeteroTemporalGraphStore,
    tx_steps: np.ndarray,
    addr_steps: np.ndarray,
    x_tx: np.ndarray,
    x_addr: np.ndarray,
    y_tx: np.ndarray,
    y_addr: np.ndarray,
    tx_train_labeled: np.ndarray,
    addr_train_labeled: np.ndarray,
    tx_val_labeled: np.ndarray,
    addr_val_labeled: np.ndarray,
):
    return SimpleNamespace(
        store=store,
        tx_steps=tx_steps,
        addr_first_step=addr_steps,
        y_tx=y_tx,
        y_addr=y_addr,
        tx_train_labeled=tx_train_labeled,
        addr_train_labeled=addr_train_labeled,
        tx_val_labeled=tx_val_labeled,
        addr_val_labeled=addr_val_labeled,
        raw_tx_total=int(tx_steps.size),
        raw_addr_total=int(addr_steps.size),
        train_end=29,
        val_end=34,
        x_dict_for_variant=lambda _spec: {"transaction": x_tx, "address": x_addr},
    )


def _make_positive_rgcn(target_node_type: str) -> RGCN:
    model = RGCN(
        in_channels_by_type={"transaction": 2, "address": 2},
        edge_types=RELATIONS,
        target_node_type=target_node_type,
        hidden_dim=4,
        dropout=0.0,
    )
    model.eval()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.25)
    return model


@pytest.mark.parametrize("task", ["transaction", "address"])
def test_exact_cutoff_blocks_future_nodes_edges_dilution_and_features(task: str):
    """Exact cutoff=10 must match a clean graph without future nodes, edges, or features."""
    n_tx, n_addr = 4, 4
    tx_steps = np.array([10, 10, 31, 32], dtype=np.int32)
    addr_steps = np.array([10, 10, 31, 32], dtype=np.int32)

    base_tx_addr = [(0, 0, 10), (1, 1, 10)]
    base_addr_tx = [(0, 0, 10), (1, 1, 10)]
    future_tx_addr = [(0, 2, 31), (2, 0, 31), (0, 3, 32), (3, 1, 32)]
    future_addr_tx = [(0, 2, 31), (2, 0, 31), (0, 3, 32), (3, 1, 32)]

    x_tx_clean = np.array([[1.0, 0.5], [0.2, 0.8], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    x_addr_clean = np.array([[0.7, 0.3], [0.4, 0.6], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)

    x_tx_contam = x_tx_clean.copy()
    x_tx_contam[2:] = 50.0
    x_addr_contam = x_addr_clean.copy()
    x_addr_contam[2:] = 50.0

    y_tx = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    y_addr = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    tx_train = np.array([True, True, False, False])
    addr_train = np.array([True, True, False, False])
    tx_val = np.array([False, False, False, False])
    addr_val = np.array([False, False, False, False])

    store_clean = _make_store(n_tx, n_addr, tx_steps, addr_steps, base_tx_addr, base_addr_tx)
    store_contam = _make_store(
        n_tx,
        n_addr,
        tx_steps,
        addr_steps,
        base_tx_addr + future_tx_addr,
        base_addr_tx + future_addr_tx,
    )

    spec = SimpleNamespace(task=task, relations=RELATIONS)
    model = _make_positive_rgcn(task)
    device = torch.device("cpu")
    seed_ids = np.array([0, 1], dtype=np.int32)

    sub_clean = rt.h.sample_k_hop_hetero_subgraph(
        store=store_clean,
        target_node_type=task,
        seed_targets=seed_ids,
        edge_types=RELATIONS,
        cutoff=10,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="cumulative_prefix",
        seed=7,
        epoch=0,
    )
    sub_contam = rt.h.sample_k_hop_hetero_subgraph(
        store=store_contam,
        target_node_type=task,
        seed_targets=seed_ids,
        edge_types=RELATIONS,
        cutoff=10,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="cumulative_prefix",
        seed=7,
        epoch=0,
    )

    ctx_clean = _make_ctx(
        store_clean,
        tx_steps,
        addr_steps,
        x_tx_clean,
        x_addr_clean,
        y_tx,
        y_addr,
        tx_train,
        addr_train,
        tx_val,
        addr_val,
    )
    ctx_contam = _make_ctx(
        store_contam,
        tx_steps,
        addr_steps,
        x_tx_contam,
        x_addr_contam,
        y_tx,
        y_addr,
        tx_train,
        addr_train,
        tx_val,
        addr_val,
    )

    with torch.no_grad():
        logits_clean, loss_clean = rt.loss_for(model, ctx_clean, spec, sub_clean, seed_ids, device)
        logits_contam, loss_contam = rt.loss_for(
            model, ctx_contam, spec, sub_contam, seed_ids, device
        )

        assert torch.allclose(logits_clean, logits_contam, atol=1e-6)
        assert torch.allclose(loss_clean, loss_contam, atol=1e-6)

        # Full cutoff=34 on contaminated graph must differ due to future 1/2-hop neighbors.
        sub_full = rt.h.sample_k_hop_hetero_subgraph(
            store=store_contam,
            target_node_type=task,
            seed_targets=seed_ids,
            edge_types=RELATIONS,
            cutoff=34,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
            temporal_mode="cumulative_prefix",
            seed=7,
            epoch=0,
        )
        x_full, edges_full = rt.h._subgraph_to_device_tensors(
            sub_full, ctx_contam.x_dict_for_variant(spec), device
        )
        logits_full = model(x_full, edges_full)[: seed_ids.size]
        assert not torch.allclose(logits_clean, logits_full, atol=1e-5)


def test_train_batches_unknown_exclusion_and_wrong_seed_order():
    """Unknown nodes are excluded from train_batches and wrong seed order is rejected."""
    tx_steps = np.array([5, 5, 12, 31], dtype=np.int32)
    addr_steps = np.array([5, 12, 31], dtype=np.int32)
    store = _make_store(4, 3, tx_steps, addr_steps, [(0, 0, 5)], [(0, 0, 5)])
    ctx = _make_ctx(
        store,
        tx_steps,
        addr_steps,
        np.ones((4, 2), dtype=np.float32),
        np.ones((3, 2), dtype=np.float32),
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
        np.array([True, False, True, False]),  # node 1 is unknown, node 3 is val
        np.array([True, True, False]),
        np.array([False, False, False, True]),
        np.array([False, False, True]),
    )
    spec = SimpleNamespace(task="transaction", relations=RELATIONS)

    batches = list(rt.train_batches(ctx, spec, seed=3, epoch=1))
    seen_ids = sorted(int(i) for _, b in batches for i in b)
    assert seen_ids == [0, 2]

    sub = rt.sample(ctx, spec, 5, np.array([0], dtype=np.int32), seed=3, epoch=1)
    assert sub.cutoff == 5

    # Wrong seed order / unlabeled seed must fail validation.
    with pytest.raises(ValueError):
        rt.sample(ctx, spec, 5, np.array([1], dtype=np.int32), seed=3, epoch=1)


def test_loss_for_rejects_reversed_seed_order():
    """Reversed two valid train ids must be rejected at the loss_for boundary."""
    tx_steps = np.array([5, 5, 12], dtype=np.int32)
    addr_steps = np.array([5, 12], dtype=np.int32)
    store = _make_store(3, 2, tx_steps, addr_steps, [(0, 0, 5), (1, 0, 5)], [(0, 0, 5), (0, 1, 5)])
    ctx = _make_ctx(
        store,
        tx_steps,
        addr_steps,
        np.ones((3, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([True, True, True]),
        np.array([True, True]),
        np.array([False, False, False]),
        np.array([False, False]),
    )
    spec = SimpleNamespace(task="transaction", relations=RELATIONS)
    model = _make_positive_rgcn("transaction")
    sub = rt.sample(ctx, spec, 5, np.array([0, 1], dtype=np.int32), seed=3, epoch=1)

    with pytest.raises(ValueError, match="prefix"):
        rt.loss_for(
            model,
            ctx,
            spec,
            sub,
            np.array([1, 0], dtype=np.int32),
            torch.device("cpu"),
        )


def test_train_only_standard_scaler_ignores_future_rows():
    """Changing future rows must not affect TrainOnlyStandardScaler when fit_mask is train-only."""
    x_base = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [100.0, 200.0]],
        dtype=np.float32,
    )
    x_future_changed = x_base.copy()
    x_future_changed[3] = np.array([9999.0, -9999.0], dtype=np.float32)
    fit_mask = np.array([True, True, True, False])

    scaler_a = TrainOnlyStandardScaler().fit(x_base, fit_mask=fit_mask)
    scaler_b = TrainOnlyStandardScaler().fit(x_future_changed, fit_mask=fit_mask)

    assert np.allclose(scaler_a.transform(x_base[:3]), scaler_b.transform(x_future_changed[:3]))

    wrong_mask = np.array([True, True, True, True])
    scaler_wrong_a = TrainOnlyStandardScaler().fit(x_base, fit_mask=wrong_mask)
    scaler_wrong_b = TrainOnlyStandardScaler().fit(x_future_changed, fit_mask=wrong_mask)
    assert not np.allclose(
        scaler_wrong_a.transform(x_base[:3]),
        scaler_wrong_b.transform(x_future_changed[:3]),
    )


def test_exact_valid_targets_and_corrupted_identity_rejection(monkeypatch: pytest.MonkeyPatch):
    """exact() must validate tuple return, exact id order, finite probs, and cutoff counts."""
    tx_steps = np.array([10, 30, 32], dtype=np.int32)
    addr_steps = np.array([10, 30, 32], dtype=np.int32)
    store = _make_store(
        3,
        3,
        tx_steps,
        addr_steps,
        [(0, 0, 10), (1, 1, 30), (2, 2, 32)],
        [(0, 0, 10), (1, 1, 30), (2, 2, 32)],
    )
    ctx = _make_ctx(
        store,
        tx_steps,
        addr_steps,
        np.array([[1.0, 0.5], [0.2, 0.8], [0.4, 0.6]], dtype=np.float32),
        np.array([[0.7, 0.3], [0.5, 0.5], [0.1, 0.9]], dtype=np.float32),
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
        np.array([1.0, 0.0, 1.0], dtype=np.float32),
        np.array([True, False, False]),
        np.array([True, False, False]),
        np.array([False, True, True]),
        np.array([False, True, True]),
    )
    spec = SimpleNamespace(task="transaction", relations=RELATIONS)
    model = _make_positive_rgcn("transaction")
    device = torch.device("cpu")

    ids, probs, stats = rt.exact(model, ctx, spec, device)
    assert np.array_equal(ids, np.array([1, 2], dtype=np.int32))
    assert probs.shape == (2,)
    assert np.all(np.isfinite(probs))
    assert stats[30]["n_val_targets"] == 1
    assert stats[32]["n_val_targets"] == 1

    monkeypatch.setattr(
        rt.h,
        "eval_exact_hetero_cutoffs",
        lambda **_kw: (
            np.array([2, 1], dtype=np.int32),
            probs,
            stats,
        ),
    )
    with pytest.raises(ValueError, match="ids"):
        rt.exact(model, ctx, spec, device)
