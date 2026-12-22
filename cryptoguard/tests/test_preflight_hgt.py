import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import preflight_hgt


def _setup_cuda_env(
    monkeypatch,
    gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
    free_gib=7,
    total_gib=8,
    peak_reserved_gib=2,
):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.backends, "cudnn", SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _dev=None: gpu_name)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _dev=None: (free_gib * 1024**3, total_gib * 1024**3),
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda _frac, _dev=None: None
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _seed: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda _dev=None: peak_reserved_gib * 1024**3
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: 1 * 1024**3)
    monkeypatch.setattr(
        preflight_hgt.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(peak_wset=512 * 1024**2)),
    )


class _DummyHGT(nn.Module):
    def __init__(self, in_channels, relations, task, uniform=False):
        super().__init__()
        self.linear = nn.Linear(4, 1)
        self.uniform = uniform

    def forward(self, x):
        return self.linear(x).squeeze(-1)


def _install_fake_modules(monkeypatch, mismatch_logits=False, zero_grad=False, val_rows=3513):
    cg_mod = ModuleType("cryptoguard")
    models_mod = ModuleType("cryptoguard.models")
    gnn_mod = ModuleType("cryptoguard.models.gnn")
    hgt_mod = ModuleType("cryptoguard.models.gnn.hgt")
    hgt_mod.HGT = _DummyHGT
    monkeypatch.setitem(sys.modules, "cryptoguard", cg_mod)
    monkeypatch.setitem(sys.modules, "cryptoguard.models", models_mod)
    monkeypatch.setitem(sys.modules, "cryptoguard.models.gnn", gnn_mod)
    monkeypatch.setitem(sys.modules, "cryptoguard.models.gnn.hgt", hgt_mod)

    call_state = {"exact_calls": 0}

    def train_batches(ctx, spec, seed, workers):
        return [
            (1, np.array([0, 1], dtype=np.int64)),
            (2, np.array([2, 3, 4], dtype=np.int64)),
            (5, np.array([5], dtype=np.int64)),
        ]

    def sample(ctx, spec, c, ids, seed, workers):
        return SimpleNamespace(
            edge_index_dict={("tx", "to", "tx"): np.array([[0], [1]], dtype=np.int64)},
            global_node_ids_by_type={"tx": ids.astype(np.int64)},
        )

    def loss_for(model, ctx, spec, sub, ids, device):
        x = torch.ones((len(ids), 4), dtype=torch.float32)
        logits = model(x)
        if zero_grad:
            loss = (logits * 0.0).sum()
        else:
            loss = logits.sum()
        return logits, loss

    def exact(model, ctx, spec, device):
        call_state["exact_calls"] += 1
        ids = np.arange(val_rows, dtype=np.int64)
        logits = np.linspace(-1.0, 1.0, val_rows, dtype=np.float32)
        if mismatch_logits and call_state["exact_calls"] > 1:
            logits = logits + 0.1
        probs = 1.0 / (1.0 + np.exp(-logits))
        return ids, logits, probs.astype(np.float32)

    t_mod = ModuleType("hgt_temporal")
    t_mod.train_batches = train_batches
    t_mod.sample = sample
    t_mod.loss_for = loss_for
    t_mod.exact = exact
    monkeypatch.setitem(sys.modules, "hgt_temporal", t_mod)


def _make_ctx_spec(val_rows=3513, task="transaction"):
    tx_mask = np.ones(val_rows, dtype=bool)
    addr_mask = (np.arange(val_rows) % 2) == 0
    ctx = SimpleNamespace(
        in_channels_by_type=lambda: {"tx": 4},
        tx_val_labeled=tx_mask,
        addr_val_labeled=addr_mask,
    )
    spec = SimpleNamespace(relations=[("tx", "to", "tx")], task=task)
    return ctx, spec


def test_bitwise_equal_scalar_and_mismatch():
    a = torch.tensor(1.5, dtype=torch.float32)
    b = torch.tensor(1.5, dtype=torch.float32)
    preflight_hgt._bitwise_equal(a, b, label="scalar")

    with pytest.raises(RuntimeError, match="dtype mismatch"):
        preflight_hgt._bitwise_equal(a, torch.tensor(1.5, dtype=torch.float64), label="dtype")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        preflight_hgt._bitwise_equal(a, torch.tensor([1.5], dtype=torch.float32), label="shape")

    with pytest.raises(RuntimeError, match="bitwise mismatch"):
        preflight_hgt._bitwise_equal(a, torch.tensor(2.5, dtype=torch.float32), label="val")


def test_select_batches_dedup_and_empty():
    with pytest.raises(RuntimeError, match="No nonempty"):
        preflight_hgt._select_batches([(1, np.array([], dtype=np.int64))])

    same = preflight_hgt._select_batches(
        [
            (1, np.array([1], dtype=np.int64)),
            (5, np.array([1, 2, 3], dtype=np.int64)),
        ]
    )
    assert len(same) == 1
    assert same[0][0] == 5

    both = preflight_hgt._select_batches(
        [
            (1, np.array([1, 2, 3], dtype=np.int64)),
            (5, np.array([4], dtype=np.int64)),
        ]
    )
    assert len(both) == 2
    assert [b[0] for b in both] == [1, 5]


def test_validate_exact_outputs_3513_and_rejections():
    ctx, spec = _make_ctx_spec(val_rows=3513)
    ids = np.arange(3513, dtype=np.int64)
    logits = np.zeros(3513, dtype=np.float32)
    probs = np.full(3513, 0.5, dtype=np.float32)
    preflight_hgt._validate_exact_outputs(ids, logits, probs, ctx, spec)

    with pytest.raises(RuntimeError, match="empty"):
        preflight_hgt._validate_exact_outputs(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            ctx,
            spec,
        )

    bad_ids = ids.copy()
    bad_ids[1] = 0
    with pytest.raises(RuntimeError, match="duplicate"):
        preflight_hgt._validate_exact_outputs(bad_ids, logits, probs, ctx, spec)

    with pytest.raises(TypeError, match="numpy arrays"):
        preflight_hgt._validate_exact_outputs([0, 1], logits[:2], probs[:2], ctx, spec)

    addr_ctx, addr_spec = _make_ctx_spec(val_rows=3513, task="address")
    addr_ids = np.flatnonzero(addr_ctx.addr_val_labeled)
    preflight_hgt._validate_exact_outputs(
        addr_ids,
        np.zeros(len(addr_ids), dtype=np.float32),
        np.full(len(addr_ids), 0.5, dtype=np.float32),
        addr_ctx,
        addr_spec,
    )
    with pytest.raises(RuntimeError, match="expected validation mask"):
        preflight_hgt._validate_exact_outputs(ids, logits, probs, addr_ctx, addr_spec)

    _, bad_spec = _make_ctx_spec(val_rows=3513, task="tx")
    with pytest.raises(RuntimeError, match="Unsupported task"):
        preflight_hgt._validate_exact_outputs(ids, logits, probs, ctx, bad_spec)


def test_run_success_cpu_mock(monkeypatch):
    _setup_cuda_env(monkeypatch)
    _install_fake_modules(monkeypatch, val_rows=3513)
    ctx, spec = _make_ctx_spec(val_rows=3513)
    res = preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))
    json.dumps(res)
    assert res["code"] == "U-HGT"
    assert res["batches_per_epoch"] == 3
    assert res["validation_count"] == 3513
    assert res["repeatability"] is True
    assert res["grad_registered_count"] == 2
    assert res["grad_reached_count"] == 2
    assert res["grad_nonzero_count"] == 2


def test_run_failure_gates(monkeypatch):
    _setup_cuda_env(monkeypatch, gpu_name="Other GPU")
    _install_fake_modules(monkeypatch)
    ctx, spec = _make_ctx_spec()
    with pytest.raises(RuntimeError, match="Unsupported GPU"):
        preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))

    _setup_cuda_env(monkeypatch, free_gib=5)
    with pytest.raises(RuntimeError, match="Insufficient free CUDA memory"):
        preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))

    _setup_cuda_env(monkeypatch, peak_reserved_gib=7)
    with pytest.raises(RuntimeError, match="exceeded 6 GiB"):
        preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))

    _setup_cuda_env(monkeypatch)
    _install_fake_modules(monkeypatch, zero_grad=True)
    with pytest.raises(RuntimeError, match="All gradients are zero"):
        preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))

    _setup_cuda_env(monkeypatch)
    _install_fake_modules(monkeypatch, mismatch_logits=True)
    with pytest.raises(RuntimeError, match="bitwise mismatch"):
        preflight_hgt.run(ctx, spec, "U-HGT", torch.device("cpu"))
