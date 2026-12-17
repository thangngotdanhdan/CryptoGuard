"""Focused regression tests for Milestone 4.3.2 Controlled DSE Confirmation Runner.

Verifies:
- Exact parameter counts across all 6 configurations (15,937 / 17,089 / 17,287 / 17,089 /
  10,689 / 11,457).
- Self-only edge removal invariance and zero gradient on inactive neighborhood weights (C4/C5).
- Noise control (C3): 6d N(0,1), determinism, seed separation, entity-ID permutation
  alignment, held-out node exclusion, and strict RNG stream isolation from Python/NumPy/Torch.
- Protected-namespace rejection (including the 4-run pilot directory).
- Synthetic end-to-end confirmation preflight and execution with prediction alignment, reload
  parity, and zero held-out leakage.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from cryptoguard.data.elliptic_pp.schema import (
    REL_TX_SPENDS_TO_TX,
    AddressTable,
    AddressTimeTable,
    RelationTable,
    TransactionTable,
)


def _load_confirmation_runner() -> Any:
    sp = Path(__file__).resolve().parents[1] / "scripts" / "run_t4_dse_confirmation.py"
    spec = importlib.util.spec_from_file_location("run_t4_dse_confirmation", sp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_dataset() -> Any:
    rng = np.random.default_rng(19)
    n_per_step = 18
    n_total = 5 * n_per_step
    ts = np.repeat(np.arange(1, 6, dtype=np.int16), n_per_step)
    tx_ids = np.arange(50_000, 50_000 + n_total, dtype=np.int64)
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
    return SimpleNamespace(
        transactions=tx_tbl,
        addresses=addr_tbl,
        address_time=at_tbl,
        relations={REL_TX_SPENDS_TO_TX: rel_tx},
        source_files={},
    )


def test_exact_verified_parameter_counts_and_self_only_edge_invariance() -> None:
    runner = _load_confirmation_runner()
    expected = {
        "C0_dir_baseline": 15_937,
        "C1_dir_dse": 17_089,
        "C2_dir_param_matched": 17_287,
        "C3_dir_noise_control": 17_089,
        "C4_self_only_baseline": 10_689,
        "C5_self_only_dse": 11_457,
    }
    for spec in runner.CONFIRMATION_VARIANTS:
        m = runner.build_confirmation_model(spec, spec.expected_input_dim)
        n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert n_params == expected[spec.variant_id]

    # Self-only models (C4 & C5) must be strictly invariant to arbitrary supplied edges and
    # must produce identically zero gradient on inactive neighborhood projection lin_l.weight
    for vid in ("C4_self_only_baseline", "C5_self_only_dse"):
        spec = runner.VARIANT_BY_ID[vid]
        m = runner.build_confirmation_model(spec, spec.expected_input_dim)
        m.eval()
        x = torch.randn(10, spec.expected_input_dim)
        ei_empty = torch.empty((2, 0), dtype=torch.long)
        ei_dense = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
        out_a = runner.forward_confirmation_model(m, spec, x, ei_empty, None)
        out_b = runner.forward_confirmation_model(m, spec, x, ei_dense, ei_dense)
        torch.testing.assert_close(out_a, out_b, atol=0.0, rtol=0.0)

        # Backward check: lin_l.weight receives zero gradient when edges are empty
        m.train()
        m.zero_grad()
        loss = runner.forward_confirmation_model(m, spec, x, ei_dense, None).sum()
        loss.backward()
        for conv in m.convs:
            assert conv.lin_l.weight.grad is not None
            assert float(conv.lin_l.weight.grad.abs().max().item()) == 0.0
            assert float(conv.lin_r.weight.grad.abs().max().item()) > 0.0


def test_noise_control_determinism_entity_alignment_heldout_isolation_and_rng_isolation() -> None:
    runner = _load_confirmation_runner()
    tx_ids = np.array([905, 102, 508, 301, 704, 888, 999], dtype=np.int64)
    elig = np.array([True, True, True, True, True, False, False], dtype=bool)

    # 1. Strict RNG isolation: global random, np.random, and torch RNG states must NOT move!
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    py_before = random.getstate()
    np_before = np.random.get_state()
    th_before = torch.get_rng_state()

    n1, names, sha1 = runner.generate_entity_aligned_noise_features(tx_ids, elig, seed=42)

    assert random.getstate() == py_before
    assert np_before[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(np_before[1], np.random.get_state()[1])
    torch.testing.assert_close(torch.get_rng_state(), th_before)

    # 2. Exact dimensionality, determinism, and zero held-out entries
    assert n1.shape == (7, 6)
    assert names == tuple(f"noise_ctrl_{j:02d}" for j in range(6))
    assert np.all(n1[~elig] == 0.0)
    n2, _, sha2 = runner.generate_entity_aligned_noise_features(tx_ids, elig, seed=42)
    np.testing.assert_array_equal(n1, n2)
    assert sha1 == sha2

    # 3. Distinct across confirmation seeds
    shas = {
        runner.generate_entity_aligned_noise_features(tx_ids, elig, seed=s)[2]
        for s in runner.CONFIRMATION_SEEDS
    }
    assert len(shas) == 5

    # 4. Exact entity-ID permutation alignment (permuting rows keeps each tx_id's noise identical)
    perm = np.array([3, 0, 4, 1, 2, 6, 5], dtype=np.int64)
    n_perm, _, _ = runner.generate_entity_aligned_noise_features(tx_ids[perm], elig[perm], seed=42)
    np.testing.assert_array_equal(n_perm, n1[perm])

    # 5. Held-out exclusion: mutating or appending held-out nodes never alters eligible noise!
    tx_ids_ext = np.concatenate([tx_ids[:5], np.array([1, 2, 3, 4], dtype=np.int64)])
    elig_ext = np.array([True, True, True, True, True, False, False, False, False], dtype=bool)
    n_ext, _, sha_ext = runner.generate_entity_aligned_noise_features(tx_ids_ext, elig_ext, seed=42)
    np.testing.assert_array_equal(n_ext[:5], n1[:5])
    assert sha_ext == sha1


def test_protected_paths_and_synthetic_confirmation_preflight_and_run(tmp_path: Path) -> None:
    runner = _load_confirmation_runner()
    # Must reject pilot namespace and all earlier protected namespaces
    for prot in runner.PROTECTED_ROOTS:
        with pytest.raises(ValueError, match="protected experiment namespace"):
            runner.assert_not_protected(prot / "transaction_t4")

    ds = _make_synthetic_dataset()
    out_root = tmp_path / "conf_out"

    # 1. Preflight all 6 variants x 2 seeds
    pf = runner.run_confirmation(
        mode="preflight",
        block="all",
        seeds=(42, 123),
        output_root=out_root,
        device_str="cpu",
        dataset_override=ds,
        train_end=3,
        val_end=4,
    )
    assert pf["checked_count"] == 12
    assert not out_root.exists()  # Preflight must be strictly read-only

    # 2. Execute Block 1 & Block 2 sequentially (2 epochs CPU)
    r1 = runner.run_confirmation(
        mode="run",
        block="1",
        seeds=(42, 123),
        output_root=out_root,
        max_epochs=2,
        patience=2,
        device_str="cpu",
        dataset_override=ds,
        train_end=3,
        val_end=4,
    )
    r2 = runner.run_confirmation(
        mode="run",
        block="2",
        seeds=(42, 123),
        output_root=out_root,
        max_epochs=2,
        patience=2,
        device_str="cpu",
        dataset_override=ds,
        train_end=3,
        val_end=4,
    )
    assert r1["completed_count"] == 8
    assert r2["completed_count"] == 4

    expected_val_ids = ds.transactions.tx_ids[
        (ds.transactions.time_step == 4) & (ds.transactions.y != -1)
    ]
    for spec in runner.CONFIRMATION_VARIANTS:
        for seed in (42, 123):
            rdir = out_root / "transaction_t4" / spec.variant_id / f"seed_{seed}"
            pred = pd.read_csv(rdir / "validation_predictions.csv")
            np.testing.assert_array_equal(pred["entity_id"].to_numpy(), expected_val_ids)
            assert (pred["time_step"] == 4).all()
            summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            assert summ["trainable_parameters"] == spec.expected_params
            assert summ["test_set_evaluated"] is False
            assert summ["reload_max_abs_diff"] <= 1e-6
