"""Mandatory temporal, cyclic, and negative-control regression tests for A2 DSE (Milestone 4.3.2).

Exercises the actual A2 production runner (`scripts/run_a2_dse_confirmation.py`), including
both sampled training-batch construction (`build_a2_sampled_training_batch`) and exact
per-cutoff validation (`eval_exact_a2_cutoffs`), verifying all 12 required properties:
 1. Directed cyclic walk-count correctness.
 2. Walk multiplicity and node revisits vs. simple paths / unique reachability.
 3. Node and feature alignment under local reindexing / row permutation.
 4. Exact cutoff-specific target features.
 5. Exact cutoff-specific first-hop context features.
 6. Exact cutoff-specific second-hop context features.
 7. Prefix invariance under appended future edges and nodes.
 8. Train-only preprocessing invariance & exact first-appearance fit population.
 9. Cache cutoff identity and invalidation.
10. Deterministic fixed 6d noise control & strict RNG isolation.
11. Identical target populations & exact parameter counts (16,129 / 17,281 / 17,281) across C0–C2.
12. Runtime proof that zero explicit adjacency powers (`A @ A`) execute on the A2 encoding path.
Plus non-vacuous negative controls proving that leaking later-cutoff context DSE (both 1-hop
and 2-hop) measurably alters earlier target predictions in both training and validation paths.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    AddressTable,
    AddressTimeTable,
    RelationTable,
    TransactionTable,
)
from cryptoguard.graph.encodings import (
    DirectedSEConfig,
    compute_directed_structural_encoding,
)


def _load_a2_runner() -> Any:
    sp_path = Path(__file__).resolve().parents[1] / "scripts" / "run_a2_dse_confirmation.py"
    spec = importlib.util.spec_from_file_location("run_a2_dse_confirmation", sp_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_a2_dataset(
    *,
    include_future_steps: bool = False,
    add_future_context_edges_at_step4: bool = False,
    permute_seed: int | None = None,
) -> tuple[Any, dict[str, str]]:
    """Build a synthetic multi-step Elliptic++ dataset with controlled 2-hop context & cycles.

    Key named addresses (tracked by stable string ID so permutations stay verifiable):
    - ``addr_u2``: 2nd-hop context node, first appears at step 1 (in a directed cycle at step 1).
      Acquires additional edges at step 2 (including ``addr_u2 -> addr_u1``), and optionally
      acquires a burst of new future edges at step 4 (``add_future_context_edges_at_step4=True``).
    - ``addr_u1``: 1st-hop context node, first appears at step 1, receives ``addr_u2 -> addr_u1``
      at step 2, sends ``addr_u1 -> addr_v_val`` at step 3, and optionally acquires new future
      edges at step 4.
    - ``addr_v_val``: labeled target address first appearing at step 3 (``train_end=2, val_end=3``
      or ``train_end=3, val_end=4`` depending on test split).
    - Additional cyclic/branching background addresses across steps 1..4 (+ optional held-out 5..6).
    """
    # Map stable address string -> (first_step, label)
    # Build transactions (tx_idx, step, list_of_in_addrs, list_of_out_addrs)
    tx_specs: list[tuple[int, list[str], list[str]]] = [
        # Step 1: directed cycle among addr_u2 -> addr_c1 -> addr_c2 -> addr_u2, plus addr_u1 base
        (1, ["addr_u2"], ["addr_c1"]),
        (1, ["addr_c1"], ["addr_c2"]),
        (1, ["addr_c2"], ["addr_u2"]),
        (1, ["addr_u1"], ["addr_b1"]),
        (1, ["addr_b1"], ["addr_b2"]),
        (1, ["addr_b2"], ["addr_b3"]),
        (1, ["addr_b3"], ["addr_b4"]),
        # Step 2: addr_u2 -> addr_u1 (establishing 2-hop chain) + extra step-2 edges on u2 & u1
        (2, ["addr_u2"], ["addr_u1", "addr_d1", "addr_d2"]),
        (2, ["addr_d1"], ["addr_d3"]),
        (2, ["addr_d2"], ["addr_d3"]),
        (2, ["addr_d3"], ["addr_d4"]),
        (2, ["addr_b4"], ["addr_d4"]),
        # Step 3: addr_u1 -> addr_v_val (so at cutoff=3, u1 is 1-hop and u2 is 2-hop of v_val!)
        # Also include step-3 training/val cohort peers
        (3, ["addr_u1"], ["addr_v_val", "addr_e1"]),
        (3, ["addr_e1"], ["addr_e2"]),
        (3, ["addr_d4"], ["addr_e2", "addr_e3"]),
        (3, ["addr_e2"], ["addr_e4"]),
        (3, ["addr_e3"], ["addr_e4"]),
        # Step 4: validation/later step addresses
        (4, ["addr_e4"], ["addr_f1", "addr_f2"]),
        (4, ["addr_f1"], ["addr_f3"]),
        (4, ["addr_f2"], ["addr_f4"]),
    ]

    if add_future_context_edges_at_step4:
        # Burst of new step-4 edges on BOTH 2nd-hop context (addr_u2) and 1st-hop context (addr_u1)
        tx_specs.extend(
            [
                (4, ["addr_f1", "addr_f2", "addr_f3", "addr_f4"], ["addr_u2"]),
                (4, ["addr_u2"], ["addr_g1", "addr_g2", "addr_g3", "addr_g4"]),
                (4, ["addr_g1", "addr_g2"], ["addr_u1"]),
                (4, ["addr_u1"], ["addr_g3", "addr_g4"]),
            ]
        )

    if include_future_steps:
        # Held-out steps 5 & 6 attaching directly back to earlier nodes (u2, u1, v_val)
        tx_specs.extend(
            [
                (5, ["addr_u2", "addr_u1", "addr_v_val"], ["addr_h1", "addr_h2", "addr_h3"]),
                (5, ["addr_h1", "addr_h2"], ["addr_u2", "addr_u1"]),
                (6, ["addr_h3"], ["addr_h4", "addr_u2"]),
            ]
        )

    # Collect unique addresses and their first/last observed steps
    addr_steps: dict[str, list[int]] = {}
    for step, ins, outs in tx_specs:
        for a in ins + outs:
            addr_steps.setdefault(a, []).append(step)

    addr_names = sorted(addr_steps.keys())
    if permute_seed is not None:
        rng_p = np.random.default_rng(permute_seed)
        addr_names = [addr_names[i] for i in rng_p.permutation(len(addr_names)).tolist()]

    a2i = {a: idx for idx, a in enumerate(addr_names)}
    n_addr = len(addr_names)

    # Deterministic binary labels (balanced 0/1 plus a few unknown -1) keyed by address name
    labels = np.empty(n_addr, dtype=np.int8)
    first_seen = np.empty(n_addr, dtype=np.int16)
    last_seen = np.empty(n_addr, dtype=np.int16)
    obs_cnt = np.empty(n_addr, dtype=np.int32)
    for i, a in enumerate(addr_names):
        st = sorted(set(addr_steps[a]))
        first_seen[i] = st[0]
        last_seen[i] = st[-1]
        obs_cnt[i] = len(st)
        if a in {"addr_v_val", "addr_u2", "addr_d2", "addr_f1", "addr_e2"}:
            labels[i] = 1
        elif a in {"addr_b4", "addr_g4"}:
            labels[i] = -1
        else:
            labels[i] = 0 if (sum(ord(ch) for ch in a) % 2 == 0) else 1

    # Build AddressTimeTable rows (one per unique (addr, step))
    at_addr_idx: list[int] = []
    at_step: list[int] = []
    at_y: list[int] = []
    for i, a in enumerate(addr_names):
        for s in sorted(set(addr_steps[a])):
            at_addr_idx.append(i)
            at_step.append(s)
            at_y.append(int(labels[i]))

    # Build transactions and AddrTx / TxAddr incidence tables
    n_tx = len(tx_specs)
    tx_ids = np.arange(10_000, 10_000 + n_tx, dtype=np.int64)
    tx_ts = np.array([t[0] for t in tx_specs], dtype=np.int16)
    tx_y = np.zeros(n_tx, dtype=np.int8)
    tx_x = np.zeros((n_tx, 2), dtype=np.float32)

    at_src: list[int] = []
    at_dst: list[int] = []
    at_ets: list[int] = []
    ta_src: list[int] = []
    ta_dst: list[int] = []
    ta_ets: list[int] = []
    for t_idx, (step, ins, outs) in enumerate(tx_specs):
        for a in ins:
            at_src.append(a2i[a])
            at_dst.append(t_idx)
            at_ets.append(step)
        for a in outs:
            ta_src.append(t_idx)
            ta_dst.append(a2i[a])
            ta_ets.append(step)

    tx_tbl = TransactionTable(
        tx_ids=tx_ids,
        time_step=tx_ts,
        y=tx_y,
        x=tx_x,
        feature_names=("tx_f0", "tx_f1"),
    )
    addr_tbl = AddressTable(
        addresses=np.array(addr_names, dtype=object),
        y=labels,
        first_seen_step=first_seen,
        last_seen_step=last_seen,
        observation_count=obs_cnt,
    )
    at_tbl = AddressTimeTable(
        address_idx=np.array(at_addr_idx, dtype=np.int32),
        time_step=np.array(at_step, dtype=np.int16),
        y=np.array(at_y, dtype=np.int8),
        x=np.zeros((len(at_addr_idx), 2), dtype=np.float32),
        feature_names=("w0", "w1"),
    )
    rel_at = RelationTable(
        edge_type=REL_ADDR_INPUT_TO_TX,
        src=np.array(at_src, dtype=np.int32),
        dst=np.array(at_dst, dtype=np.int32),
        time_step=np.array(at_ets, dtype=np.int16),
        timestamp_provenance="derived_from_tx_time_step",
        source_file="synthetic",
    )
    rel_ta = RelationTable(
        edge_type=REL_TX_OUTPUT_TO_ADDR,
        src=np.array(ta_src, dtype=np.int32),
        dst=np.array(ta_dst, dtype=np.int32),
        time_step=np.array(ta_ets, dtype=np.int16),
        timestamp_provenance="derived_from_tx_time_step",
        source_file="synthetic",
    )
    ds = SimpleNamespace(
        transactions=tx_tbl,
        addresses=addr_tbl,
        address_time=at_tbl,
        relations={REL_ADDR_INPUT_TO_TX: rel_at, REL_TX_OUTPUT_TO_ADDR: rel_ta},
        source_files={},
    )
    named = {"u2": "addr_u2", "u1": "addr_u1", "v_val": "addr_v_val"}
    return ds, named


def _idx_by_name(ctx: Any, name: str) -> int:
    matches = np.flatnonzero(ctx.address_ids == name)
    assert len(matches) == 1
    return int(matches[0])


# ---------------------------------------------------------------------------
# Requirements 1, 2, & 12: Cyclic Walk-Count Correctness, Revisits, & Zero A @ A
# ---------------------------------------------------------------------------


def test_directed_cyclic_walk_counts_multiplicity_revisits_and_zero_adj_powers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 1, 2, 12: Exact cyclic walk counts, node revisits, and zero explicit A @ A."""
    # Graph: 2-cycle 0 <-> 1, parallel paths 1 -> 2 -> 3 and 1 -> 4 -> 3, plus 3 -> 0
    # Node 0 revisits itself via 0 -> 1 -> 0 (walk length 2) and 0 -> 1 -> 0 -> 1 (length 3)!
    src = np.array([0, 1, 1, 1, 2, 4, 3], dtype=np.int64)
    dst = np.array([1, 0, 2, 4, 3, 3, 0], dtype=np.int64)
    n = 5

    # Ground-truth exact walk counts by brute-force adjacency recursion on tiny 5x5 dense matrix
    adj_dense = np.zeros((n, n), dtype=np.float64)
    for u, v in zip(src.tolist(), dst.tolist(), strict=True):
        adj_dense[u, v] = 1.0
    ones = np.ones(n, dtype=np.float64)
    exp_in = np.column_stack(
        [
            adj_dense.T @ ones,
            adj_dense.T @ (adj_dense.T @ ones),
            adj_dense.T @ (adj_dense.T @ (adj_dense.T @ ones)),
        ]
    )
    exp_out = np.column_stack(
        [
            adj_dense @ ones,
            adj_dense @ (adj_dense @ ones),
            adj_dense @ (adj_dense @ (adj_dense @ ones)),
        ]
    )
    exp_raw = np.concatenate([exp_in, exp_out], axis=1)

    # Guard sparse matrix-matrix multiplication: forbid ANY 2D/sparse RHS in `@` or `.dot()`!
    orig_matmul = sp.csr_matrix.__matmul__
    orig_dot = sp.csr_matrix.dot

    def _guarded_matmul(self: sp.csr_matrix, other: Any) -> Any:
        if sp.issparse(other) or getattr(other, "ndim", 1) >= 2:
            raise AssertionError("Explicit adjacency power (sparse/2D matmul) detected!")
        return orig_matmul(self, other)

    def _guarded_dot(self: sp.csr_matrix, other: Any) -> Any:
        if sp.issparse(other) or getattr(other, "ndim", 1) >= 2:
            raise AssertionError("Explicit adjacency power (sparse/2D dot) detected!")
        return orig_dot(self, other)

    monkeypatch.setattr(sp.csr_matrix, "__matmul__", _guarded_matmul)
    monkeypatch.setattr(sp.csr_matrix, "dot", _guarded_dot)

    cfg = DirectedSEConfig(max_hops=3, apply_log1p=True, check_closed_walks=False)
    res = compute_directed_structural_encoding(n, src, dst, config=cfg)

    assert res.dag_audit["is_dag"] is False
    assert res.dag_audit["cycle_node_count"] == 5
    assert res.dag_audit["closed_walk_diagnostic_enabled"] is False
    np.testing.assert_allclose(res.raw_walk_counts, exp_raw, atol=0.0)
    np.testing.assert_allclose(res.features, np.log1p(exp_raw).astype(np.float32), atol=1e-6)

    # Explicit revisit & multiplicity checks:
    # Outgoing walks from node 0 of length 3:
    # 0->1->0->1 (revisits 0 & 1!), 0->1->2->3, 0->1->4->3 (parallel paths!) => count = 3,
    # whereas unique 3-hop reachable nodes from 0 is only {1, 3} (size 2) and simple 3-hop paths is 2!
    assert res.raw_walk_counts[0, 5] == 3.0  # out_walk_3 of node 0
    # Node 3 incoming walks of length 3:
    # 0->1->2->3, 0->1->4->3, 3->0->1->2? no, ends at 3:
    # 2-hop into 3 are 1->2->3 and 1->4->3 (multiplicity 2 from single node 1)
    assert res.raw_walk_counts[3, 1] == 2.0  # in_walk_2 of node 3


def test_a2_production_encoding_path_never_builds_adjacency_powers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 12: Guard full A2 CutoffDSEStore production path on cyclic graph (nnz << 200k)."""
    runner = _load_a2_runner()
    ds, _ = _build_synthetic_a2_dataset(add_future_context_edges_at_step4=True)

    # Explicitly reject check_closed_walks=True on A2 CutoffDSEStore
    proj = runner.project_timestamped_addr_edges(ds, max_time_step=4)
    with pytest.raises(ValueError, match="check_closed_walks=False"):
        runner.CutoffDSEStore.build_from_projected_graph(
            num_addresses=ds.addresses.num_nodes,
            node_first_step=ds.addresses.first_seen_step,
            address_ids=ds.addresses.addresses,
            proj=proj,
            target_cutoffs=[1, 2, 3, 4],
            dse_config=DirectedSEConfig(check_closed_walks=True),
        )

    orig_matmul = sp.csr_matrix.__matmul__

    def _guarded_matmul(self: sp.csr_matrix, other: Any) -> Any:
        if sp.issparse(other) or getattr(other, "ndim", 1) >= 2:
            raise AssertionError("Explicit adjacency power detected in A2 encoding path!")
        return orig_matmul(self, other)

    monkeypatch.setattr(sp.csr_matrix, "__matmul__", _guarded_matmul)
    ctx = runner.prepare_a2_context(ds, train_end=2, val_end=4)
    # Confirm synthetic graph actually IS cyclic (non-vacuous check!)
    assert ctx.dse_store.entries[1].diagnostics["is_dag"] is False
    assert ctx.dse_store.entries[1].diagnostics["cycle_node_count"] >= 3


# ---------------------------------------------------------------------------
# Requirements 3, 4, 5, 6, 7, & Non-Vacuous Two-Hop Context Negative Control
# ---------------------------------------------------------------------------


def test_cutoff_specific_target_1hop_2hop_features_and_nonvacuous_negative_controls() -> None:
    """Req 4, 5, 6, 7 + Non-Vacuous 2-Hop Context Negative Control on BOTH train & val paths."""
    runner = _load_a2_runner()

    # Dataset A: stops at step 4 WITHOUT extra step-4 edges on u2/u1
    # Dataset B: adds burst of step-4 edges on u2 (2-hop) and u1 (1-hop) + held-out steps 5..6!
    ds_a, named = _build_synthetic_a2_dataset(
        include_future_steps=False, add_future_context_edges_at_step4=False
    )
    ds_b, _ = _build_synthetic_a2_dataset(
        include_future_steps=True, add_future_context_edges_at_step4=True
    )

    # Split: train steps 1..2, val steps 3..4 (target addr_v_val is at cutoff c = 3!)
    ctx_a = runner.prepare_a2_context(ds_a, train_end=2, val_end=4)
    ctx_b = runner.prepare_a2_context(ds_b, train_end=2, val_end=4)

    v_a = _idx_by_name(ctx_a, named["v_val"])
    u2_b, u1_b, v_b = (
        _idx_by_name(ctx_b, named["u2"]),
        _idx_by_name(ctx_b, named["u1"]),
        _idx_by_name(ctx_b, named["v_val"]),
    )

    spec_c1 = runner.A2_VARIANT_BY_ID["A2_C1_dir_dse"]
    prov_a = runner.build_feature_provider_for_variant(ctx_a, spec_c1, seed=42)
    prov_b = runner.build_feature_provider_for_variant(ctx_b, spec_c1, seed=42)

    # 1. Verify cutoff-specific DSE semantics for target (v), 1st-hop context (u1), 2nd-hop (u2):
    #    At cutoff=3, u2 & u1 MUST have their cutoff-3 DSE (strictly != step-1 first-appearance
    #    DSE AND strictly != step-4 future DSE in Dataset B)!
    dse_u2_c1 = ctx_b.dse_store.gather_raw(1, np.array([u2_b], dtype=np.int32))[0]
    dse_u2_c3 = ctx_b.dse_store.gather_raw(3, np.array([u2_b], dtype=np.int32))[0]
    dse_u2_c4 = ctx_b.dse_store.gather_raw(4, np.array([u2_b], dtype=np.int32))[0]
    assert float(np.max(np.abs(dse_u2_c3 - dse_u2_c1))) > 0.1
    assert float(np.max(np.abs(dse_u2_c4 - dse_u2_c3))) > 0.1

    dse_u1_c1 = ctx_b.dse_store.gather_raw(1, np.array([u1_b], dtype=np.int32))[0]
    dse_u1_c3 = ctx_b.dse_store.gather_raw(3, np.array([u1_b], dtype=np.int32))[0]
    dse_u1_c4 = ctx_b.dse_store.gather_raw(4, np.array([u1_b], dtype=np.int32))[0]
    assert float(np.max(np.abs(dse_u1_c3 - dse_u1_c1))) > 0.1
    assert float(np.max(np.abs(dse_u1_c4 - dse_u1_c3))) > 0.1

    # 2. Sampled training-batch construction at cutoff=3 (exercising production batch builder!):
    sub_a, x_batch_a, _ = runner.build_a2_sampled_training_batch(
        batch_seeds=np.array([v_a], dtype=np.int32),
        cutoff=3,
        proj=ctx_a.proj,
        feature_provider=prov_a,
        y_float_all=ctx_a.y_all.astype(np.float32),
        fanouts=(15, 10),
        seed=42,
        epoch=1,
    )
    sub_b, x_batch_b, _ = runner.build_a2_sampled_training_batch(
        batch_seeds=np.array([v_b], dtype=np.int32),
        cutoff=3,
        proj=ctx_b.proj,
        feature_provider=prov_b,
        y_float_all=ctx_b.y_all.astype(np.float32),
        fanouts=(15, 10),
        seed=42,
        epoch=1,
    )
    # Confirm v, u1 (1-hop), and u2 (2-hop) are ALL present inside the sampled cutoff=3 batch!
    names_in_sub_a = [str(ctx_a.address_ids[g]) for g in sub_a.global_node_ids.tolist()]
    names_in_sub_b = [str(ctx_b.address_ids[g]) for g in sub_b.global_node_ids.tolist()]
    assert names_in_sub_a == names_in_sub_b
    assert named["v_val"] == names_in_sub_b[0]
    assert named["u1"] in names_in_sub_b
    assert named["u2"] in names_in_sub_b

    # Exact feature equality for target, 1-hop context, and 2-hop context:
    pos_u1 = names_in_sub_b.index(named["u1"])
    pos_u2 = names_in_sub_b.index(named["u2"])
    np.testing.assert_array_equal(x_batch_a, x_batch_b)
    # Check exact scaled cutoff-3 DSE in last 6 columns for target, 1-hop, and 2-hop
    np.testing.assert_array_equal(
        x_batch_b[0, 19:], ctx_b.dse_store.gather_scaled(3, np.array([v_b], dtype=np.int32))[0]
    )
    np.testing.assert_array_equal(
        x_batch_b[pos_u1, 19:],
        ctx_b.dse_store.gather_scaled(3, np.array([u1_b], dtype=np.int32))[0],
    )
    np.testing.assert_array_equal(
        x_batch_b[pos_u2, 19:],
        ctx_b.dse_store.gather_scaled(3, np.array([u2_b], dtype=np.int32))[0],
    )
    # Check original first-appearance 19d features preserved in first 19 columns
    np.testing.assert_array_equal(x_batch_b[pos_u1, :19], ctx_b.x_base_scaled_all[u1_b])
    np.testing.assert_array_equal(x_batch_b[pos_u2, :19], ctx_b.x_base_scaled_all[u2_b])

    # 3. Prefix invariance + NON-VACUOUS NEGATIVE CONTROL on sampled training-batch prediction!
    runner._seed_everything(42)
    model = runner.build_a2_model(spec_c1, 25)
    model.eval()
    with torch.inference_mode():
        logit_a = float(
            model(
                torch.from_numpy(x_batch_a),
                torch.from_numpy(sub_a.edge_index_in),
                edge_index_out=torch.from_numpy(sub_a.edge_index_out),
            )[0].item()
        )
        logit_b = float(
            model(
                torch.from_numpy(x_batch_b),
                torch.from_numpy(sub_b.edge_index_in),
                edge_index_out=torch.from_numpy(sub_b.edge_index_out),
            )[0].item()
        )
        # Positive prefix invariance: appending step-4 burst edges & steps 5..6 leaves cutoff-3 exact!
        assert abs(logit_a - logit_b) == 0.0

        # Non-vacuous negative control 1: corrupt ONLY 2nd-hop context node u2 with cutoff-4 DSE!
        x_leak_2hop = x_batch_b.copy()
        x_leak_2hop[pos_u2, 19:] = ctx_b.dse_store.gather_scaled(
            4, np.array([u2_b], dtype=np.int32)
        )[0]
        logit_leak_2hop = float(
            model(
                torch.from_numpy(x_leak_2hop),
                torch.from_numpy(sub_b.edge_index_in),
                edge_index_out=torch.from_numpy(sub_b.edge_index_out),
            )[0].item()
        )
        assert abs(logit_leak_2hop - logit_b) > 1e-4, (
            f"2-hop context negative control was vacuous! diff={abs(logit_leak_2hop - logit_b)}"
        )

        # Non-vacuous negative control 2: corrupt ONLY 1st-hop context node u1 with cutoff-4 DSE!
        x_leak_1hop = x_batch_b.copy()
        x_leak_1hop[pos_u1, 19:] = ctx_b.dse_store.gather_scaled(
            4, np.array([u1_b], dtype=np.int32)
        )[0]
        logit_leak_1hop = float(
            model(
                torch.from_numpy(x_leak_1hop),
                torch.from_numpy(sub_b.edge_index_in),
                edge_index_out=torch.from_numpy(sub_b.edge_index_out),
            )[0].item()
        )
        assert abs(logit_leak_1hop - logit_b) > 1e-4, (
            f"1-hop context negative control was vacuous! diff={abs(logit_leak_1hop - logit_b)}"
        )

    # 4. Exact validation construction (`eval_exact_a2_cutoffs` at cutoff=3):
    #    Verify prefix invariance AND non-vacuous negative control when substituting c=4 DSE!
    val_idx_a, val_probs_a = runner.eval_exact_a2_cutoffs(
        model=model,
        feature_provider=prov_a,
        node_first_step=ctx_a.node_first_step,
        val_labeled_mask=(ctx_a.val_labeled_mask & (ctx_a.node_first_step == 3)),
        proj=ctx_a.proj,
        device=torch.device("cpu"),
        train_end=2,
        val_end=3,
    )
    val_idx_b, val_probs_b = runner.eval_exact_a2_cutoffs(
        model=model,
        feature_provider=prov_b,
        node_first_step=ctx_b.node_first_step,
        val_labeled_mask=(ctx_b.val_labeled_mask & (ctx_b.node_first_step == 3)),
        proj=ctx_b.proj,
        device=torch.device("cpu"),
        train_end=2,
        val_end=3,
    )
    pos_va = int(np.flatnonzero(val_idx_a == v_a)[0])
    pos_vb = int(np.flatnonzero(val_idx_b == v_b)[0])
    assert abs(val_probs_a[pos_va] - val_probs_b[pos_vb]) == 0.0

    # Also verify exact numerical parity between 2-hop dependency-induced validation
    # (eval_exact_a2_cutoffs) and brute-force full-graph cutoff validation on C1!
    for cutoff_chk in (3, 4):
        step_v = np.flatnonzero(ctx_b.val_labeled_mask & (ctx_b.node_first_step == cutoff_chk))
        if len(step_v) == 0:
            continue
        active_nodes, x_full = prov_b.build_full_cutoff_features(cutoff_chk)
        g2l = np.full(ctx_b.num_addresses, -1, dtype=np.int32)
        g2l[active_nodes] = np.arange(len(active_nodes), dtype=np.int32)
        em = (
            (ctx_b.proj.edge_first_step <= cutoff_chk)
            & (ctx_b.node_first_step[ctx_b.proj.edge_src] >= 1)
            & (ctx_b.node_first_step[ctx_b.proj.edge_src] <= cutoff_chk)
            & (ctx_b.node_first_step[ctx_b.proj.edge_dst] >= 1)
            & (ctx_b.node_first_step[ctx_b.proj.edge_dst] <= cutoff_chk)
        )
        ls = g2l[ctx_b.proj.edge_src[em]].astype(np.int64)
        ld = g2l[ctx_b.proj.edge_dst[em]].astype(np.int64)
        with torch.inference_mode():
            out_full = model(
                torch.from_numpy(x_full),
                torch.from_numpy(np.vstack([ls, ld])),
                edge_index_out=torch.from_numpy(np.vstack([ld, ls])),
            )
            p_full = (
                torch.sigmoid(out_full[torch.from_numpy(g2l[step_v].astype(np.int64))])
                .numpy()
                .astype(np.float64)
            )
        _, p_2hop = runner.eval_exact_a2_cutoffs(
            model=model,
            feature_provider=prov_b,
            node_first_step=ctx_b.node_first_step,
            val_labeled_mask=(ctx_b.val_labeled_mask & (ctx_b.node_first_step == cutoff_chk)),
            proj=ctx_b.proj,
            device=torch.device("cpu"),
            train_end=cutoff_chk - 1,
            val_end=cutoff_chk,
        )
        assert float(np.max(np.abs(p_full - p_2hop))) < 1e-6

    # Deliberately leak cutoff-4 DSE for u2 inside a cloned cutoff-3 entry and re-run exact validation!
    e3 = ctx_b.dse_store.entries[3]
    leaked_scaled = e3.scaled_features.copy()
    u2_loc = int(np.searchsorted(e3.active_node_indices, u2_b))
    leaked_scaled[u2_loc] = ctx_b.dse_store.gather_scaled(4, np.array([u2_b], dtype=np.int32))[0]
    e3_leaked = runner.CutoffDSEEntry(
        cutoff=3,
        graph_prefix_sha256=e3.graph_prefix_sha256,
        dse_config_sha256=e3.dse_config_sha256,
        active_node_indices=e3.active_node_indices,
        raw_features=e3.raw_features,
        scaled_features=leaked_scaled,
        feature_sha256=e3.feature_sha256,
        build_duration_sec=e3.build_duration_sec,
        diagnostics=e3.diagnostics,
    )
    leaked_store = runner.CutoffDSEStore(
        entries={**ctx_b.dse_store.entries, 3: e3_leaked},
        feature_names=ctx_b.dse_store.feature_names,
        dse_config=ctx_b.dse_store.dse_config,
        total_build_duration_sec=0.0,
    )
    leaked_prov = runner.A2FeatureProvider(
        variant=prov_b.variant,
        node_first_step=prov_b.node_first_step,
        x_base_scaled=prov_b.x_base_scaled,
        base_feature_names=prov_b.base_feature_names,
        base_scaler=prov_b.base_scaler,
        extra_feature_names=prov_b.extra_feature_names,
        extra_scaler=prov_b.extra_scaler,
        dse_store=leaked_store,
        x_noise_scaled=None,
        val_end=prov_b.val_end,
        preprocessing_metadata=prov_b.preprocessing_metadata,
    )
    _, val_probs_leaked = runner.eval_exact_a2_cutoffs(
        model=model,
        feature_provider=leaked_prov,
        node_first_step=ctx_b.node_first_step,
        val_labeled_mask=(ctx_b.val_labeled_mask & (ctx_b.node_first_step == 3)),
        proj=ctx_b.proj,
        device=torch.device("cpu"),
        train_end=2,
        val_end=3,
    )
    assert abs(val_probs_leaked[pos_vb] - val_probs_b[pos_vb]) > 1e-4, (
        "Exact validation 2-hop context negative control was vacuous!"
    )


def test_local_reindexing_permutation_alignment_and_train_only_preprocessing_invariance() -> None:
    """Req 3 & 8: Exact alignment under address row permutation + train-only fit invariance."""
    runner = _load_a2_runner()
    ds_orig, _ = _build_synthetic_a2_dataset(include_future_steps=True)
    ds_perm, _ = _build_synthetic_a2_dataset(include_future_steps=True, permute_seed=123)

    ctx_o = runner.prepare_a2_context(ds_orig, train_end=2, val_end=4)
    ctx_p = runner.prepare_a2_context(ds_perm, train_end=2, val_end=4)

    # Exact train-only fit sample count equals number of unique training addresses (steps 1..2)
    n_train_addrs = int(
        np.sum((ds_orig.addresses.first_seen_step >= 1) & (ds_orig.addresses.first_seen_step <= 2))
    )
    assert ctx_o.base_prep_meta["fit_sample_count"] == n_train_addrs
    assert ctx_o.dse_prep_meta["fit_sample_count"] == n_train_addrs
    assert ctx_p.dse_prep_meta["fit_sample_count"] == n_train_addrs

    # Train-fitted scalers must match across row permutations!
    np.testing.assert_allclose(ctx_o.base_scaler.mean_, ctx_p.base_scaler.mean_, atol=1e-6)
    np.testing.assert_allclose(ctx_o.dse_scaler.mean_, ctx_p.dse_scaler.mean_, atol=1e-6)
    np.testing.assert_allclose(ctx_o.dse_scaler.scale_, ctx_p.dse_scaler.scale_, atol=1e-6)

    # Every validation entity's exact probability under C1 must match across permutations!
    spec_c1 = runner.A2_VARIANT_BY_ID["A2_C1_dir_dse"]
    prov_o = runner.build_feature_provider_for_variant(ctx_o, spec_c1, seed=42)
    prov_p = runner.build_feature_provider_for_variant(ctx_p, spec_c1, seed=42)

    runner._seed_everything(77)
    model = runner.build_a2_model(spec_c1, 25)
    v_idx_o, probs_o = runner.eval_exact_a2_cutoffs(
        model=model,
        feature_provider=prov_o,
        node_first_step=ctx_o.node_first_step,
        val_labeled_mask=ctx_o.val_labeled_mask,
        proj=ctx_o.proj,
        device=torch.device("cpu"),
        train_end=2,
        val_end=4,
    )
    v_idx_p, probs_p = runner.eval_exact_a2_cutoffs(
        model=model,
        feature_provider=prov_p,
        node_first_step=ctx_p.node_first_step,
        val_labeled_mask=ctx_p.val_labeled_mask,
        proj=ctx_p.proj,
        device=torch.device("cpu"),
        train_end=2,
        val_end=4,
    )
    map_o = {str(ctx_o.address_ids[i]): float(p) for i, p in zip(v_idx_o, probs_o, strict=True)}
    map_p = {str(ctx_p.address_ids[i]): float(p) for i, p in zip(v_idx_p, probs_p, strict=True)}
    assert set(map_o.keys()) == set(map_p.keys())
    for k, val_o in map_o.items():
        assert abs(val_o - map_p[k]) < 1e-6

    # Train-only preprocessing invariance: adding step-4 future edges must NEVER alter
    # train-fitted scalers (steps 1..2)!
    ds_mut, _ = _build_synthetic_a2_dataset(
        include_future_steps=True, add_future_context_edges_at_step4=True
    )
    ctx_m = runner.prepare_a2_context(ds_mut, train_end=2, val_end=4)
    np.testing.assert_array_equal(ctx_o.base_scaler.mean_, ctx_m.base_scaler.mean_)
    np.testing.assert_array_equal(ctx_o.base_scaler.scale_, ctx_m.base_scaler.scale_)
    np.testing.assert_array_equal(ctx_o.dse_scaler.mean_, ctx_m.dse_scaler.mean_)
    np.testing.assert_array_equal(ctx_o.dse_scaler.scale_, ctx_m.dse_scaler.scale_)


# ---------------------------------------------------------------------------
# Requirements 9, 10, & 11: Cache Invalidation, Noise Isolation, & 9-Config Preflight
# ---------------------------------------------------------------------------


def test_cache_cutoff_identity_invalidation_and_future_node_rejection(tmp_path: Path) -> None:
    """Req 9: Verify disk/memory cache cutoff identity, graph/config invalidation, and future rejection."""
    runner = _load_a2_runner()
    ds, _ = _build_synthetic_a2_dataset(include_future_steps=True)
    ctx = runner.prepare_a2_context(ds, train_end=2, val_end=4)

    cache_file = tmp_path / "a2_dse_cache.joblib"
    ctx.dse_store.save_cache(cache_file)

    exp_prefixes = {c: e.graph_prefix_sha256 for c, e in ctx.dse_store.entries.items()}
    reloaded = runner.CutoffDSEStore.load_and_validate_cache(
        cache_file,
        expected_prefix_hashes=exp_prefixes,
        expected_dse_config=runner.A2_DSE_CONFIG,
    )
    assert reloaded.combined_feature_sha256() == ctx.dse_store.combined_feature_sha256()

    # 1. Invalidated when graph prefix hash changes
    bad_prefixes = dict(exp_prefixes)
    bad_prefixes[3] = "0" * 64
    with pytest.raises(ValueError, match="graph_prefix_sha256 mismatch"):
        runner.CutoffDSEStore.load_and_validate_cache(
            cache_file,
            expected_prefix_hashes=bad_prefixes,
            expected_dse_config=runner.A2_DSE_CONFIG,
        )

    # 2. Invalidated when DSE config changes (e.g. max_hops=2 instead of 3)
    with pytest.raises(ValueError, match="dse_config_sha256 mismatch"):
        runner.CutoffDSEStore.load_and_validate_cache(
            cache_file,
            expected_prefix_hashes=exp_prefixes,
            expected_dse_config=DirectedSEConfig(max_hops=2, check_closed_walks=False),
        )

    # 3. In-memory cutoff key mismatch rejected explicitly
    reloaded.entries[2] = reloaded.entries[3]
    with pytest.raises(ValueError, match="Cache cutoff identity mismatch"):
        reloaded.validate_entry(2)

    # 4. Requesting a future node (first_seen_step == 4) at cutoff=2 rejected explicitly
    step4_nodes = np.flatnonzero(ctx.node_first_step == 4).astype(np.int32)
    assert len(step4_nodes) > 0
    with pytest.raises(ValueError, match="Temporal/alignment violation"):
        ctx.dse_store.gather_scaled(2, step4_nodes[:1])

    # 5. Prepared mmap-backed context cache round-trip parity & binary corruption rejection
    mmap_cache = tmp_path / "prepared_mmap_cache"
    runner.save_prepared_a2_cache(ctx, mmap_cache, seeds=(42,))
    ctx_mm, val_subs, _, n_cache, mmaps = runner.load_prepared_a2_cache(
        mmap_cache, expected_dse_config=runner.A2_DSE_CONFIG
    )
    try:
        np.testing.assert_array_equal(ctx_mm.x_base_scaled_all, ctx.x_base_scaled_all)
        for c in (1, 2, 3, 4):
            np.testing.assert_array_equal(
                ctx_mm.dse_store.entries[c].scaled_features,
                ctx.dse_store.entries[c].scaled_features,
            )
        assert 42 in n_cache
        assert len(val_subs) >= 1
    finally:
        ctx_mm.dse_store.close_mmaps()
        for mm in mmaps:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()

    # Tampering one byte of a2_dse_scaled_cutoffs.bin must invalidate load immediately
    dse_bin = mmap_cache / "a2_dse_scaled_cutoffs.bin"
    raw_b = bytearray(dse_bin.read_bytes())
    raw_b[0] ^= 0xFF
    dse_bin.write_bytes(bytes(raw_b))
    with pytest.raises(ValueError, match="a2_dse_scaled_cutoffs.bin SHA-256 mismatch"):
        runner.load_prepared_a2_cache(mmap_cache, expected_dse_config=runner.A2_DSE_CONFIG)


def test_a2_noise_control_determinism_rng_isolation_and_cutoff_constancy() -> None:
    """Req 10: Fixed 6d entity-aligned noise, RNG stream isolation, held-out exclusion, constancy."""
    runner = _load_a2_runner()
    addrs = np.array(
        ["bc1_z", "bc1_a", "bc1_m", "bc1_b", "bc1_future1", "bc1_future2"], dtype=object
    )
    elig = np.array([True, True, True, True, False, False], dtype=bool)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    py_s = random.getstate()
    np_s = np.random.get_state()
    th_s = torch.get_rng_state()

    n1, names, sha1 = runner.generate_address_noise_features(addrs, elig, seed=42)

    assert random.getstate() == py_s
    assert np_s[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(np_s[1], np.random.get_state()[1])
    torch.testing.assert_close(torch.get_rng_state(), th_s)

    assert n1.shape == (6, 6)
    assert names == tuple(f"a2_noise_ctrl_{j:02d}" for j in range(6))
    assert np.all(n1[~elig] == 0.0)

    # Permutation invariance on address strings
    perm = np.array([2, 0, 3, 1, 5, 4], dtype=np.int64)
    n_perm, _, _ = runner.generate_address_noise_features(addrs[perm], elig[perm], seed=42)
    np.testing.assert_array_equal(n_perm, n1[perm])

    # Distinct across all 3 confirmation seeds
    shas = {
        runner.generate_address_noise_features(addrs, elig, seed=s)[2]
        for s in runner.A2_CONFIRMATION_SEEDS
    }
    assert len(shas) == 3

    # Held-out exclusion: mutating/appending held-out addresses never alters eligible noise
    addrs_ext = np.concatenate([addrs[:4], np.array(["000_aaa", "zzz_999", "mmm"], dtype=object)])
    elig_ext = np.array([True, True, True, True, False, False, False], dtype=bool)
    n_ext, _, sha_ext = runner.generate_address_noise_features(addrs_ext, elig_ext, seed=42)
    np.testing.assert_array_equal(n_ext[:4], n1[:4])
    assert sha_ext == sha1

    # Fixed across cutoffs for recurring context nodes inside A2FeatureProvider
    ds, named = _build_synthetic_a2_dataset()
    ctx = runner.prepare_a2_context(ds, train_end=2, val_end=4)
    prov_c2 = runner.build_feature_provider_for_variant(
        ctx, runner.A2_VARIANT_BY_ID["A2_C2_dir_noise_control"], seed=42
    )
    u2_idx = np.array([_idx_by_name(ctx, named["u2"])], dtype=np.int32)
    f_c1 = prov_c2.build_batch_features(1, u2_idx)
    f_c3 = prov_c2.build_batch_features(3, u2_idx)
    f_c4 = prov_c2.build_batch_features(4, u2_idx)
    np.testing.assert_array_equal(f_c1, f_c3)
    np.testing.assert_array_equal(f_c1, f_c4)


def test_nine_config_preflight_identical_targets_exact_params_and_protected_guards(
    tmp_path: Path,
) -> None:
    """Req 11: 9-config synthetic preflight, exact params (16,129/17,281), identical cohorts, read-only."""
    runner = _load_a2_runner()
    for prot in runner.PROTECTED_ROOTS:
        with pytest.raises(ValueError, match="protected experiment namespace"):
            runner.assert_not_protected(prot / "address_a2")

    ds, _ = _build_synthetic_a2_dataset(
        include_future_steps=True, add_future_context_edges_at_step4=True
    )
    out_root = tmp_path / "a2_out"
    pf = runner.run_a2_preflight(
        output_root=out_root,
        seeds=(42, 123, 2024),
        device_str="cpu",
        train_end=2,
        val_end=4,
        dataset_override=ds,
        run_audit=True,
    )
    assert pf["checked_count"] == 9
    assert pf["all_passed"] is True
    assert not out_root.exists()  # Strictly read-only!

    df = pf["preflight_df"]
    assert len(df) == 9
    assert df["val_cohort_sha256"].nunique() == 1
    assert df["n_train_labeled"].nunique() == 1
    assert df["n_val_labeled"].nunique() == 1
    assert df["fit_sample_count"].nunique() == 1
    assert (df["params_match"]).all()
    assert (df["weights_unmodified_after_smoke"]).all()
    assert (df["grads_all_finite"]).all()
    assert (df["val_probs_finite"]).all()
    assert (df["test_set_evaluated"] == False).all()

    by_v = df.groupby("variant_id")["parameter_count"].first().to_dict()
    assert by_v == {
        "A2_C0_dir_baseline": 16_129,
        "A2_C1_dir_dse": 17_281,
        "A2_C2_dir_noise_control": 17_281,
    }
