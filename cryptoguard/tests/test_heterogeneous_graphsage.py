"""Comprehensive synthetic unit, graph, temporal, and runner tests for Milestone 4.4.1.

Covers every mandatory check specified for Heterogeneous GraphSAGE:
- Mathematical correctness (manual reference, independent relation weights, single root,
  nonempty-relation normalization, empty relations/isolated nodes, directional asymmetry,
  exact parameter counts across all 10 variants, gradient flow to 100% of active params).
- Graph correctness (node permutation equivariance, edge permutation invariance, relation
  ordering invariance, asymmetric node-type indexing/dims, PyG HeteroData parity,
  duplicate-edge earliest-step collapse, same-type self-loop removal).
- Temporal correctness (future tx/addr/reverse-edge injection invariance, non-vacuous
  two-hop future-contamination negative controls, historical address reuse under
  cumulative_prefix vs snapshot_isolated, train-only preprocessing invariance,
  first-appearance assignment, unconditional exclusion of untimestamped AddrAddr).
- Training and CLI correctness (unknown-label masking, task-specific supervision isolation,
  deterministic waterfill sampling budget cap, CPU & CUDA forward/backward parity,
  exact full-graph vs 2-hop dependency-subgraph parity, checkpoint reload parity,
  zero-mutation preflight, exclusive lock, recovery, config mismatch, protected-path guard).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_heterogeneous_graphsage as runner

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    TypedTemporalCSR,
    build_hetero_temporal_graph_store,
    sample_k_hop_hetero_subgraph,
)
from cryptoguard.data.elliptic_pp.indexing import AddressIndexer, TransactionIndexer
from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset
from cryptoguard.data.elliptic_pp.schema import (
    REL_ADDR_INPUT_TO_TX,
    REL_ADDR_INTERACTS_ADDR,
    REL_TX_OUTPUT_TO_ADDR,
    REL_TX_SPENDS_TO_TX,
    TIMESTAMP_DERIVED_TX,
    TIMESTAMP_UNAVAILABLE,
    AddressTable,
    AddressTimeTable,
    EdgeType,
    NodeType,
    RelationTable,
    TransactionTable,
)
from cryptoguard.data.elliptic_pp.temporal import TemporalIndex
from cryptoguard.models.gnn.hetero_graphsage import (
    ALL_HETERO_RELATIONS,
    BIPARTITE_RELATIONS,
    REL_ADDR_REV_OUTPUT_TO_TX,
    REL_TX_REV_INPUT_TO_ADDR,
    REL_TX_REV_SPENDS_TO_TX,
    HeteroGraphSAGENodeClassifier,
    build_hetero_graphsage_model,
    canonical_edge_key,
    measure_loss_connected_parameters,
)

# ---------------------------------------------------------------------------
# Synthetic Elliptic++ Dataset Factory (steps 1..38 matching train<=29/val 30..34/test>=35)
# ---------------------------------------------------------------------------


def _make_synthetic_elliptic_pp(
    *,
    seed: int = 1234,
    extra_future_tx: bool = False,
    extra_future_addr: bool = False,
    extra_future_edges_on_past_nodes: bool = False,
    mutate_val_test_tx_features: bool = False,
    mutate_addr_labels: bool = False,
    mutate_tx_labels: bool = False,
    attach_untimestamped_addr_addr: bool = True,
) -> EllipticPlusPlusDataset:
    """Build a compact realistic synthetic Elliptic++ dataset spanning steps 1..38."""
    rng = np.random.default_rng(seed)

    # Transactions across train (2, 5, 15, 29), val (30, 33, 34), and held-out (35, 38)
    step_plan = (
        [2] * 14
        + [5] * 14
        + [15] * 14
        + [29] * 14
        + [30] * 12
        + [33] * 12
        + [34] * 12
        + [35] * 8
        + [38] * 8
    )
    if extra_future_tx:
        step_plan = step_plan + [31, 36, 37]
    tx_steps = np.array(step_plan, dtype=np.int16)
    n_tx = len(tx_steps)
    tx_ids = np.arange(1000, 1000 + n_tx, dtype=np.int64)

    # Labels: mix of 0 (licit), 1 (illicit), and -1 (unknown) in every split
    y_tx = np.array(
        [1 if i % 5 == 0 else (0 if i % 5 in (1, 2, 3) else -1) for i in range(n_tx)], dtype=np.int8
    )
    if mutate_tx_labels:
        known = y_tx != -1
        y_tx[known] = 1 - y_tx[known]

    # 18 T4 columns with exact official Local_feature names
    t4_names = runner.T4_LOCAL_FEATURE_COLUMNS
    x_tx = rng.normal(loc=0.5, scale=1.5, size=(n_tx, len(t4_names))).astype(np.float32)
    if mutate_val_test_tx_features:
        x_tx[tx_steps >= 30] += 77.0

    # Unique addresses: 80 base addresses + optional future addresses
    n_base_addr = 80
    n_addr = n_base_addr + (6 if extra_future_addr else 0)
    addr_strs = np.array([f"1AddrSyn{i:04d}" for i in range(n_addr)], dtype=object)
    y_addr = np.array(
        [1 if i % 6 == 0 else (0 if i % 6 in (1, 2, 3, 4) else -1) for i in range(n_addr)],
        dtype=np.int8,
    )
    if mutate_addr_labels:
        known_a = y_addr != -1
        y_addr[known_a] = 1 - y_addr[known_a]

    # Build deterministic intra-step tx->tx edges + bipartite AddrTx & TxAddr edges
    tx_src: list[int] = []
    tx_dst: list[int] = []
    at_src: list[int] = []
    at_dst: list[int] = []
    ta_src: list[int] = []
    ta_dst: list[int] = []

    # Assign address cohorts across steps so train, val, held-out, AND reused historical addresses exist
    # Addresses 0..44 first appear in train steps (2, 5, 15, 29), with addresses 0..9 reused in val 30..34
    # Addresses 45..67 first appear in val steps (30, 33, 34)
    # Addresses 68..79 first appear ONLY in held-out steps (35, 38)
    step_to_txs: dict[int, list[int]] = {}
    for idx, st in enumerate(tx_steps.tolist()):
        step_to_txs.setdefault(st, []).append(idx)

    # Intra-step tx->tx chains (DAG within each step)
    for st, t_list in sorted(step_to_txs.items()):
        for j in range(len(t_list) - 1):
            tx_src.append(t_list[j])
            tx_dst.append(t_list[j + 1])
            if j + 2 < len(t_list) and j % 2 == 0:
                tx_src.append(t_list[j])
                tx_dst.append(t_list[j + 2])

    # Bipartite incidence mapping per step
    train_steps_list = [2, 5, 15, 29]
    for s_idx, st in enumerate(train_steps_list):
        t_list = step_to_txs[st]
        a_start = s_idx * 11
        a_pool = list(range(a_start, min(a_start + 12, 45)))
        for j, t_id in enumerate(t_list):
            # 2 input addresses, 2 output addresses (ensuring rich bipartite + projected connectivity)
            a_in1 = a_pool[j % len(a_pool)]
            a_in2 = a_pool[(j + 1) % len(a_pool)]
            a_out1 = a_pool[(j + 2) % len(a_pool)]
            a_out2 = a_pool[(j + 3) % len(a_pool)]
            at_src.extend([a_in1, a_in2])
            at_dst.extend([t_id, t_id])
            ta_src.extend([t_id, t_id])
            ta_dst.extend([a_out1, a_out2])

    # Validation steps 30, 33, 34: mix of newly appearing val addresses (45..67) + reused train addrs (0..9)
    val_addr_slices = {30: list(range(45, 53)), 33: list(range(53, 61)), 34: list(range(61, 68))}
    for st, new_pool in val_addr_slices.items():
        t_list = step_to_txs[st]
        for j, t_id in enumerate(t_list):
            reused_a = j % 10  # first seen in train!
            new_a1 = new_pool[j % len(new_pool)]
            new_a2 = new_pool[(j + 1) % len(new_pool)]
            at_src.extend([reused_a, new_a1])
            at_dst.extend([t_id, t_id])
            ta_src.extend([t_id, t_id])
            ta_dst.extend([new_a2, new_pool[(j + 2) % len(new_pool)]])

    # Held-out steps 35, 38: held-out addresses 68..79 + reused earlier addresses
    for st, pool in [(35, list(range(68, 74))), (38, list(range(74, 80)))]:
        t_list = step_to_txs[st]
        for j, t_id in enumerate(t_list):
            a_in = pool[j % len(pool)]
            a_out = pool[(j + 1) % len(pool)]
            at_src.extend([a_in, j % 5])
            at_dst.extend([t_id, t_id])
            ta_src.extend([t_id, t_id])
            ta_dst.extend([a_out, 45 + (j % 5)])

    if extra_future_tx:
        # Connect appended future transactions (t=31, 36, 37) to existing past addresses 0, 1, 45, 46
        f_txs = [i for i in range(n_tx - 3, n_tx)]
        for k, f_tx in enumerate(f_txs):
            at_src.append(k)
            at_dst.append(f_tx)
            ta_src.append(f_tx)
            ta_dst.append(45 + k)
            # Also add a future tx-tx edge between two future txs if same/later step
            if k > 0:
                tx_src.append(f_txs[k - 1])
                tx_dst.append(f_tx)

    if extra_future_addr:
        # Connect brand-new addresses (80..85) strictly to future transactions at step 35/38
        f_tlist = step_to_txs[35] + step_to_txs[38]
        for k in range(6):
            a_new = n_base_addr + k
            t_fut = f_tlist[k % len(f_tlist)]
            at_src.append(a_new)
            at_dst.append(t_fut)
            ta_src.append(t_fut)
            ta_dst.append(a_new)

    if extra_future_edges_on_past_nodes:
        # Connect existing t=30 transactions/addresses to step 33/35 transactions via future edges
        t33 = step_to_txs[33][0]
        t35 = step_to_txs[35][0]
        # Address 45 (first seen at 30) participates at future step 33 & 35
        at_src.extend([45, 46, 0])
        at_dst.extend([t33, t35, t33])
        ta_src.extend([t33, t35])
        ta_dst.extend([45, 46])

    # Build AddressTimeTable observations strictly from incidence steps (so first_seen_step is exact)
    obs_pairs: set[tuple[int, int]] = set()
    for a_i, t_i in zip(at_src, at_dst, strict=True):
        obs_pairs.add((a_i, int(tx_steps[t_i])))
    for t_i, a_i in zip(ta_src, ta_dst, strict=True):
        obs_pairs.add((a_i, int(tx_steps[t_i])))
    # Ensure every address has at least one observation
    for a_i in range(n_addr):
        if not any(p[0] == a_i for p in obs_pairs):
            obs_pairs.add((a_i, 38 if a_i >= 68 else 2))

    obs_sorted = sorted(obs_pairs)
    obs_addr_idx = np.array([p[0] for p in obs_sorted], dtype=np.int32)
    obs_steps = np.array([p[1] for p in obs_sorted], dtype=np.int16)
    obs_y = y_addr[obs_addr_idx].copy()

    first_seen = np.full(n_addr, 999, dtype=np.int16)
    last_seen = np.full(n_addr, -1, dtype=np.int16)
    obs_cnt = np.zeros(n_addr, dtype=np.int32)
    np.minimum.at(first_seen, obs_addr_idx, obs_steps)
    np.maximum.at(last_seen, obs_addr_idx, obs_steps)
    np.add.at(obs_cnt, obs_addr_idx, 1)

    tx_table = TransactionTable(
        tx_ids=tx_ids,
        time_step=tx_steps,
        y=y_tx,
        x=x_tx,
        feature_names=t4_names,
        missing_value_counts={},
        infinite_value_counts={},
    )
    addr_table = AddressTable(
        addresses=addr_strs,
        y=y_addr,
        first_seen_step=first_seen,
        last_seen_step=last_seen,
        observation_count=obs_cnt,
    )
    atime_table = AddressTimeTable(
        address_idx=obs_addr_idx,
        time_step=obs_steps,
        y=obs_y,
        x=np.empty((len(obs_addr_idx), 0), dtype=np.float32),
        feature_names=(),
        missing_value_counts={},
        infinite_value_counts={},
    )

    tx_src_a = np.array(tx_src, dtype=np.int32)
    tx_dst_a = np.array(tx_dst, dtype=np.int32)
    at_src_a = np.array(at_src, dtype=np.int32)
    at_dst_a = np.array(at_dst, dtype=np.int32)
    ta_src_a = np.array(ta_src, dtype=np.int32)
    ta_dst_a = np.array(ta_dst, dtype=np.int32)

    relations: dict[EdgeType, RelationTable] = {
        REL_TX_SPENDS_TO_TX: RelationTable(
            edge_type=REL_TX_SPENDS_TO_TX,
            src=tx_src_a,
            dst=tx_dst_a,
            time_step=tx_steps[tx_dst_a].copy(),
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file="txs_edgelist.csv",
        ),
        REL_ADDR_INPUT_TO_TX: RelationTable(
            edge_type=REL_ADDR_INPUT_TO_TX,
            src=at_src_a,
            dst=at_dst_a,
            time_step=tx_steps[at_dst_a].copy(),
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file="AddrTx_edgelist.csv",
        ),
        REL_TX_OUTPUT_TO_ADDR: RelationTable(
            edge_type=REL_TX_OUTPUT_TO_ADDR,
            src=ta_src_a,
            dst=ta_dst_a,
            time_step=tx_steps[ta_src_a].copy(),
            timestamp_provenance=TIMESTAMP_DERIVED_TX,
            source_file="TxAddr_edgelist.csv",
        ),
    }
    if attach_untimestamped_addr_addr:
        # Attach a deliberately contaminating untimestamped AddrAddr table (connecting held-out -> train)
        relations[REL_ADDR_INTERACTS_ADDR] = RelationTable(
            edge_type=REL_ADDR_INTERACTS_ADDR,
            src=np.array([70, 71, 45], dtype=np.int32),
            dst=np.array([0, 45, 70], dtype=np.int32),
            time_step=None,
            timestamp_provenance=TIMESTAMP_UNAVAILABLE,
            source_file="AddrAddr_edgelist.csv",
        )

    return EllipticPlusPlusDataset(
        transactions=tx_table,
        addresses=addr_table,
        address_time=atime_table,
        relations=relations,
        tx_indexer=TransactionIndexer.from_tx_ids(tx_ids),
        addr_indexer=AddressIndexer.from_addresses(addr_strs),
        temporal_index=TemporalIndex.build(tx_table, atime_table),
        data_dir=Path("synthetic"),
        source_files={},
    )


def _manual_numpy_forward(
    model: HeteroGraphSAGENodeClassifier,
    x_dict_np: dict[NodeType, np.ndarray],
    edge_index_dict_np: dict[EdgeType, np.ndarray],
) -> np.ndarray:
    """Exact independent NumPy reference implementing Sections 6.1-6.4 equations."""
    h: dict[NodeType, np.ndarray] = {}
    for nt in model.reachability.active_input_node_types:
        lin = model.input_projs[nt]
        w = lin.weight.detach().cpu().numpy()
        b = lin.bias.detach().cpu().numpy()
        h[nt] = x_dict_np[nt] @ w.T + b

    for layer in model.layers:
        h_next: dict[NodeType, np.ndarray] = {}
        for dst_t in layer.active_dst_types:
            n_dst = h[dst_t].shape[0]
            hdim = model.hidden_dim
            agg_sum = np.zeros((n_dst, hdim), dtype=np.float64)
            nonempty_cnt = np.zeros((n_dst, 1), dtype=np.float64)
            for et in layer.active_relations:
                if et[2] != dst_t:
                    continue
                ei = edge_index_dict_np.get(et)
                if ei is None or ei.shape[1] == 0:
                    continue
                src_t = et[0]
                w_r = (
                    layer.rel_lins[canonical_edge_key(et)]
                    .weight.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                for v in range(n_dst):
                    nbrs = ei[0, ei[1] == v]
                    if len(nbrs) == 0:
                        continue
                    m_vr = np.mean(h[src_t][nbrs].astype(np.float64), axis=0)
                    agg_sum[v] += m_vr @ w_r.T
                    nonempty_cnt[v, 0] += 1.0
            m_v = agg_sum / np.maximum(nonempty_cnt, 1.0)
            w_root = layer.root_lins[dst_t].weight.detach().cpu().numpy().astype(np.float64)
            b_t = layer.biases[dst_t].detach().cpu().numpy().astype(np.float64)
            pre = h[dst_t].astype(np.float64) @ w_root.T + m_v + b_t
            h_next[dst_t] = np.maximum(pre, 0.0).astype(np.float32)
        h = h_next

    w_head = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b_head = model.head.bias.detach().cpu().numpy().astype(np.float64)
    logits = (h[model.target_node_type].astype(np.float64) @ w_head.T + b_head).reshape(-1)
    return logits.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Mathematical Correctness Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_nt", ["transaction", "address"])
def test_manual_numpy_hetero_mean_aggregation_exact_parity(target_nt: NodeType) -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    x_np: dict[NodeType, np.ndarray] = {
        "transaction": rng.standard_normal((6, 18)).astype(np.float32),
        "address": rng.standard_normal((9, 19)).astype(np.float32),
    }
    ei_np: dict[EdgeType, np.ndarray] = {
        REL_TX_SPENDS_TO_TX: np.array([[0, 1, 2, 0], [1, 2, 3, 2]], dtype=np.int64),
        REL_TX_REV_SPENDS_TO_TX: np.array([[1, 2, 3, 2], [0, 1, 2, 0]], dtype=np.int64),
        REL_ADDR_INPUT_TO_TX: np.array([[0, 1, 2, 5], [0, 0, 2, 4]], dtype=np.int64),
        REL_TX_REV_INPUT_TO_ADDR: np.array([[0, 0, 2, 4], [0, 1, 2, 5]], dtype=np.int64),
        REL_TX_OUTPUT_TO_ADDR: np.array([[0, 1, 3, 4], [2, 3, 4, 7]], dtype=np.int64),
        REL_ADDR_REV_OUTPUT_TO_TX: np.array([[2, 3, 4, 7], [0, 1, 3, 4]], dtype=np.int64),
    }
    model = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 18, "address": 19},
        edge_types=ALL_HETERO_RELATIONS,
        target_node_type=target_nt,
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()
    ref_logits = _manual_numpy_forward(model, x_np, ei_np)
    with torch.no_grad():
        got_logits = (
            model(
                {k: torch.from_numpy(v) for k, v in x_np.items()},
                {k: torch.from_numpy(v) for k, v in ei_np.items()},
            )
            .cpu()
            .numpy()
        )
    np.testing.assert_allclose(got_logits, ref_logits, atol=1e-5, rtol=1e-5)


def test_independent_relation_specific_transformations_and_asymmetry() -> None:
    torch.manual_seed(11)
    model = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 4, "address": 5},
        edge_types=ALL_HETERO_RELATIONS,
        target_node_type="transaction",
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
    )
    model.eval()
    x_t = {
        "transaction": torch.randn(4, 4),
        "address": torch.randn(4, 5),
    }
    # Tx 0 receives ONLY spends_to; Tx 1 receives ONLY rev_spends_to; Tx 2 receives ONLY input_to; Tx 3 isolated
    ei_t = {
        REL_TX_SPENDS_TO_TX: torch.tensor([[1], [0]], dtype=torch.long),
        REL_TX_REV_SPENDS_TO_TX: torch.tensor([[0], [1]], dtype=torch.long),
        REL_ADDR_INPUT_TO_TX: torch.tensor([[0], [2]], dtype=torch.long),
        REL_ADDR_REV_OUTPUT_TO_TX: torch.empty((2, 0), dtype=torch.long),
        REL_TX_REV_INPUT_TO_ADDR: torch.empty((2, 0), dtype=torch.long),
        REL_TX_OUTPUT_TO_ADDR: torch.empty((2, 0), dtype=torch.long),
    }
    with torch.no_grad():
        base = model(x_t, ei_t).clone()
        # Perturb ONLY spends_to weight: must change ONLY tx 0, not tx 1, 2, or 3
        model.layers[0].rel_lins[canonical_edge_key(REL_TX_SPENDS_TO_TX)].weight.add_(2.5)
        after = model(x_t, ei_t).clone()

    assert abs(float(after[0] - base[0])) > 1e-3
    assert abs(float(after[1] - base[1])) == 0.0
    assert abs(float(after[2] - base[2])) == 0.0
    assert abs(float(after[3] - base[3])) == 0.0


def test_single_root_contribution_and_nonempty_relation_normalization() -> None:
    model = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 2, "address": 2},
        edge_types=ALL_HETERO_RELATIONS,
        target_node_type="transaction",
        hidden_dim=2,
        num_layers=1,
        dropout=0.0,
    )
    model.eval()
    with torch.no_grad():
        # Set identity projections (zero bias), identity root, and distinct known relation weights
        for nt in ("transaction", "address"):
            model.input_projs[nt].weight.copy_(torch.eye(2))
            model.input_projs[nt].bias.zero_()
        layer = model.layers[0]
        layer.root_lins["transaction"].weight.copy_(torch.eye(2))
        layer.biases["transaction"].copy_(torch.tensor([0.5, 0.5]))
        for lin in layer.rel_lins.values():
            lin.weight.copy_(torch.eye(2))
        model.head.weight.copy_(torch.tensor([[1.0, 0.0]]))
        model.head.bias.zero_()

        # Tx 0: isolated (0 nonempty rels) -> root(1.0) + 0 + bias(0.5) = 1.5
        # Tx 1: 1 active rel (spends_to from tx 0 with val 1.0) -> root(2.0) + (1/1)*1.0 + 0.5 = 3.5
        # Tx 2: 2 active rels (spends_to from tx 0 [1.0] AND input_to from addr 0 [5.0])
        #       -> root(0.0) + (1/2)*(1.0 + 5.0) + 0.5 = 3.5 (NOT /4!)
        x_t = {
            "transaction": torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]]),
            "address": torch.tensor([[5.0, 0.0]]),
        }
        ei_t = {
            REL_TX_SPENDS_TO_TX: torch.tensor([[0, 0], [1, 2]], dtype=torch.long),
            REL_TX_REV_SPENDS_TO_TX: torch.empty((2, 0), dtype=torch.long),
            REL_ADDR_INPUT_TO_TX: torch.tensor([[0], [2]], dtype=torch.long),
            REL_ADDR_REV_OUTPUT_TO_TX: torch.empty((2, 0), dtype=torch.long),
            REL_TX_REV_INPUT_TO_ADDR: torch.empty((2, 0), dtype=torch.long),
            REL_TX_OUTPUT_TO_ADDR: torch.empty((2, 0), dtype=torch.long),
        }
        logits = model(x_t, ei_t)
    np.testing.assert_allclose(
        logits.numpy(), np.array([1.5, 3.5, 3.5], dtype=np.float32), atol=1e-6
    )


def test_exact_parameter_counts_and_gradient_flow_all_10_variants() -> None:
    expected = {
        "HTX_T0_tx_only": 25_985,
        "HTX_T1_bipartite": 39_617,
        "HTX_T1c_bipartite_const_addr": 39_617,
        "HTX_T2_full_hetero": 56_001,
        "HTX_T2c_full_const_addr": 56_001,
        "HADDR_A0_proj_only": 26_049,
        "HADDR_A1_bipartite": 39_617,
        "HADDR_A1c_bipartite_const_tx": 39_617,
        "HADDR_A2_full_hetero": 47_809,
        "HADDR_A2c_full_const_tx": 47_809,
    }
    in_dims: dict[NodeType, int] = {"transaction": 18, "address": 19}
    rows = runner.build_parameter_count_table(
        runner.DEFAULT_VARIANTS,
        in_channels_by_type=in_dims,
        hidden_dim=64,
        num_layers=2,
        dropout=0.3,
    )
    assert len(rows) == 10
    for r in rows:
        vid = r["variant_id"]
        assert r["total_parameters"] == expected[vid], f"Param count mismatch on {vid}: {r}"
        assert r["trainable_parameters"] == expected[vid]
        assert r["loss_connected_parameters"] == expected[vid]
        assert r["nonzero_grad_parameters"] == expected[vid]
        assert r["all_params_loss_connected"] is True
        assert r["unreachable_relation_count"] == 0


@pytest.mark.parametrize("target_nt", ["transaction", "address"])
def test_all_isolated_nodes_and_empty_relations_no_nan_no_empty_bias(target_nt: NodeType) -> None:
    torch.manual_seed(17)
    model = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 18, "address": 19},
        edge_types=ALL_HETERO_RELATIONS,
        target_node_type=target_nt,
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()
    x_t: dict[NodeType, torch.Tensor] = {
        "transaction": torch.randn(5, 18),
        "address": torch.randn(6, 19),
    }
    empty_ei: dict[EdgeType, torch.Tensor] = {
        et: torch.empty((2, 0), dtype=torch.long) for et in ALL_HETERO_RELATIONS
    }
    with torch.no_grad():
        logits_empty = model(x_t, empty_ei)
        # Perturb all relation weights heavily: isolated nodes must remain 100% invariant
        for layer in model.layers:
            for lin in layer.rel_lins.values():
                lin.weight.add_(50.0)
        logits_after = model(x_t, empty_ei)
    assert bool(torch.isfinite(logits_empty).all().item())
    torch.testing.assert_close(logits_empty, logits_after, atol=0.0, rtol=0.0)


def test_constant_auxiliary_controls_zero_variance_and_full_grad() -> None:
    ds = _make_synthetic_elliptic_pp(seed=131)
    ctx = runner.prepare_hetero_context(dataset_override=ds, train_end=29, val_end=34, test_end=49)
    for vid, aux_nt in [
        ("HTX_T2c_full_const_addr", "address"),
        ("HADDR_A1c_bipartite_const_tx", "transaction"),
    ]:
        spec = runner.VARIANT_BY_ID[vid]
        x_map = ctx.x_dict_for_variant(spec)
        perm_mask = ctx.addr_permitted_mask if aux_nt == "address" else ctx.tx_permitted_mask
        # Zero cross-node variance across all permitted auxiliary nodes (all entries == 1.0)
        assert float(np.std(x_map[aux_nt][perm_mask])) == 0.0  # type: ignore[index]
        assert float(np.mean(x_map[aux_nt][perm_mask])) == 1.0  # type: ignore[index]
        # Held-out auxiliary nodes remain strictly 0.0
        assert float(np.max(np.abs(x_map[aux_nt][~perm_mask]))) == 0.0  # type: ignore[index]

        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx.in_channels_by_type(),
            edge_types=spec.relations,
            target_node_type=spec.task,
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        steps = ctx.tx_steps if spec.task == "transaction" else ctx.addr_first_step
        mask = ctx.tx_train_labeled if spec.task == "transaction" else ctx.addr_train_labeled
        seeds = np.flatnonzero(mask & (steps == 29)).astype(np.int32)
        sub = sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=spec.task,
            seed_targets=seeds,
            edge_types=spec.relations,
            cutoff=29,
        )
        xt, eit = runner._subgraph_to_device_tensors(sub, x_map, torch.device("cpu"))
        lc = measure_loss_connected_parameters(model, xt, eit, num_seed_targets=len(seeds))
        assert lc["loss_connected_parameters"] == lc["total_parameters"]
        assert lc["nonzero_grad_parameters"] == lc["total_parameters"]


# ---------------------------------------------------------------------------
# 2. Graph Correctness Tests
# ---------------------------------------------------------------------------


def test_node_permutation_equivariance_and_heterodata_parity() -> None:
    from torch_geometric.data import HeteroData

    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    n_tx, n_addr = 7, 11
    x_tx = torch.from_numpy(rng.standard_normal((n_tx, 18)).astype(np.float32))
    x_addr = torch.from_numpy(rng.standard_normal((n_addr, 19)).astype(np.float32))

    ei_orig: dict[EdgeType, torch.Tensor] = {
        REL_TX_SPENDS_TO_TX: torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 5, 6]], dtype=torch.long),
        REL_TX_REV_SPENDS_TO_TX: torch.tensor([[1, 2, 3, 5, 6], [0, 1, 2, 3, 4]], dtype=torch.long),
        REL_ADDR_INPUT_TO_TX: torch.tensor([[0, 2, 4, 7, 10], [0, 1, 3, 4, 6]], dtype=torch.long),
        REL_TX_REV_INPUT_TO_ADDR: torch.tensor(
            [[0, 1, 3, 4, 6], [0, 2, 4, 7, 10]], dtype=torch.long
        ),
        REL_TX_OUTPUT_TO_ADDR: torch.tensor([[0, 2, 3, 5, 6], [1, 3, 5, 8, 9]], dtype=torch.long),
        REL_ADDR_REV_OUTPUT_TO_TX: torch.tensor(
            [[1, 3, 5, 8, 9], [0, 2, 3, 5, 6]], dtype=torch.long
        ),
    }
    perm_tx = torch.tensor(rng.permutation(n_tx), dtype=torch.long)
    perm_addr = torch.tensor(rng.permutation(n_addr), dtype=torch.long)
    inv_tx = torch.empty_like(perm_tx)
    inv_tx[perm_tx] = torch.arange(n_tx)
    inv_addr = torch.empty_like(perm_addr)
    inv_addr[perm_addr] = torch.arange(n_addr)
    inv_map = {"transaction": inv_tx, "address": inv_addr}

    ei_perm = {
        et: torch.stack([inv_map[et[0]][ei[0]], inv_map[et[2]][ei[1]]], dim=0)
        for et, ei in ei_orig.items()
    }

    for target_nt, perm_tgt in [("transaction", perm_tx), ("address", perm_addr)]:
        model = build_hetero_graphsage_model(
            in_channels_by_type={"transaction": 18, "address": 19},
            edge_types=ALL_HETERO_RELATIONS,
            target_node_type=target_nt,  # type: ignore[arg-type]
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()
        # Verify PyG HeteroData parity too
        hdata = HeteroData()
        hdata["transaction"].x = x_tx
        hdata["address"].x = x_addr
        for et, ei in ei_orig.items():
            hdata[et].edge_index = ei
        hdata.validate(raise_on_error=True)

        with torch.no_grad():
            out_orig = model({"transaction": x_tx, "address": x_addr}, ei_orig)
            out_hdata = model(hdata)
            out_perm = model({"transaction": x_tx[perm_tx], "address": x_addr[perm_addr]}, ei_perm)
        torch.testing.assert_close(out_orig, out_hdata, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_perm, out_orig[perm_tgt], atol=1e-5, rtol=1e-5)


def test_edge_permutation_and_relation_ordering_invariance() -> None:
    ds = _make_synthetic_elliptic_pp(seed=23)
    store = build_hetero_temporal_graph_store(
        ds, max_time_step=34, include_projected_addr_control=False
    )
    rng = np.random.default_rng(23)

    # 1. Model relation-order invariance (weights + outputs identical under same seed)
    rels_fwd = ALL_HETERO_RELATIONS
    rels_rev = tuple(reversed(ALL_HETERO_RELATIONS))
    torch.manual_seed(99)
    m1 = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 18, "address": 19},
        edge_types=rels_fwd,
        target_node_type="transaction",
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    torch.manual_seed(99)
    m2 = build_hetero_graphsage_model(
        in_channels_by_type={"transaction": 18, "address": 19},
        edge_types=rels_rev,
        target_node_type="transaction",
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    m1.eval()
    m2.eval()

    # 2. Sampler relation-order invariance under total_budget_waterfill
    seeds = np.flatnonzero(ds.transactions.time_step == 30).astype(np.int32)
    sub1 = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=seeds,
        edge_types=rels_fwd,
        cutoff=30,
        fanouts=(3, 2),
        fanout_policy="total_budget_waterfill",
        seed=42,
        epoch=1,
    )
    sub2 = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=seeds,
        edge_types=rels_rev,
        cutoff=30,
        fanouts=(3, 2),
        fanout_policy="total_budget_waterfill",
        seed=42,
        epoch=1,
    )
    for nt in ("transaction", "address"):
        np.testing.assert_array_equal(
            sub1.global_node_ids_by_type[nt],
            sub2.global_node_ids_by_type[nt],  # type: ignore[index]
        )
    for et in rels_fwd:
        np.testing.assert_array_equal(sub1.edge_index_dict[et], sub2.edge_index_dict[et])

    # 3. Edge permutation invariance inside model forward pass
    x_d: dict[NodeType, torch.Tensor] = {
        "transaction": torch.randn(len(sub1.global_node_ids_by_type["transaction"]), 18),
        "address": torch.randn(len(sub1.global_node_ids_by_type["address"]), 19),
    }
    ei_1 = {et: torch.from_numpy(arr) for et, arr in sub1.edge_index_dict.items()}
    ei_shuf = {
        et: arr[:, torch.tensor(rng.permutation(arr.shape[1]), dtype=torch.long)]
        if arr.shape[1] > 1
        else arr
        for et, arr in ei_1.items()
    }
    with torch.no_grad():
        y1 = m1(x_d, ei_1)
        y2 = m2(x_d, ei_shuf)
    torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)


def test_duplicate_edge_earliest_collapse_and_same_type_self_loop_policy() -> None:
    # Same-type relation: self-loop (2->2) must be removed; duplicate (0->1) at t=10 and t=3 collapses to t=3
    csr_tx = TypedTemporalCSR.from_edges(
        edge_type=REL_TX_SPENDS_TO_TX,
        num_src=5,
        num_dst=5,
        src=np.array([0, 0, 2, 1], dtype=np.int32),
        dst=np.array([1, 1, 2, 3], dtype=np.int32),
        edge_ts=np.array([10, 3, 4, 5], dtype=np.int16),
    )
    assert csr_tx.self_loops_removed == 1
    assert csr_tx.duplicates_collapsed == 1
    assert csr_tx.num_edges == 2
    nbrs_at_3 = csr_tx.slice_eligible_neighbors(
        1, cutoff=3, temporal_mode="cumulative_prefix", src_first_step=np.ones(5, dtype=np.int16)
    )
    np.testing.assert_array_equal(nbrs_at_3, np.array([0], dtype=np.int32))

    # Bipartite relation: numeric index 2 -> 2 connects address[2] to tx[2] (NOT a self-loop!)
    csr_bip = TypedTemporalCSR.from_edges(
        edge_type=REL_ADDR_INPUT_TO_TX,
        num_src=5,
        num_dst=5,
        src=np.array([2, 2], dtype=np.int32),
        dst=np.array([2, 2], dtype=np.int32),
        edge_ts=np.array([8, 4], dtype=np.int16),
    )
    assert csr_bip.self_loops_removed == 0
    assert csr_bip.duplicates_collapsed == 1
    assert csr_bip.num_edges == 1
    assert int(csr_bip.edge_ts[0]) == 4


# ---------------------------------------------------------------------------
# 3. Temporal Correctness & Non-Vacuous Future-Contamination Negative Controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"extra_future_tx": True},
        {"extra_future_addr": True},
        {"extra_future_edges_on_past_nodes": True},
    ],
)
def test_future_injection_invariance_tx_addr_and_reverse_edges(kwargs: dict[str, Any]) -> None:
    ds_base = _make_synthetic_elliptic_pp(seed=31)
    ds_fut = _make_synthetic_elliptic_pp(seed=31, **kwargs)

    ctx_base = runner.prepare_hetero_context(
        dataset_override=ds_base, train_end=29, val_end=34, test_end=49
    )
    ctx_fut = runner.prepare_hetero_context(
        dataset_override=ds_fut, train_end=29, val_end=34, test_end=49
    )

    # Check cutoff = 30 exact 2-hop subgraphs & logits for BOTH transaction and address tasks
    for spec_id in ("HTX_T2_full_hetero", "HADDR_A2_full_hetero", "HADDR_A0_proj_only"):
        spec = runner.VARIANT_BY_ID[spec_id]
        target_nt: NodeType = spec.task
        steps_b = ctx_base.tx_steps if target_nt == "transaction" else ctx_base.addr_first_step
        mask_b = (
            ctx_base.tx_val_labeled if target_nt == "transaction" else ctx_base.addr_val_labeled
        )
        targets_30 = np.flatnonzero(mask_b & (steps_b == 30)).astype(np.int32)
        assert len(targets_30) > 0

        sub_b = sample_k_hop_hetero_subgraph(
            store=ctx_base.store,
            target_node_type=target_nt,
            seed_targets=targets_30,
            edge_types=spec.relations,
            cutoff=30,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
            temporal_mode="cumulative_prefix",
        )
        sub_f = sample_k_hop_hetero_subgraph(
            store=ctx_fut.store,
            target_node_type=target_nt,
            seed_targets=targets_30,
            edge_types=spec.relations,
            cutoff=30,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
            temporal_mode="cumulative_prefix",
        )
        for nt in ("transaction", "address"):
            np.testing.assert_array_equal(
                sub_b.global_node_ids_by_type[nt],
                sub_f.global_node_ids_by_type[nt],  # type: ignore[index]
            )
        for et in spec.relations:
            np.testing.assert_array_equal(sub_b.edge_index_dict[et], sub_f.edge_index_dict[et])

        torch.manual_seed(42)
        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx_base.in_channels_by_type(),
            edge_types=spec.relations,
            target_node_type=target_nt,
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()
        xb_t, eib_t = runner._subgraph_to_device_tensors(
            sub_b, ctx_base.x_dict_for_variant(spec), torch.device("cpu")
        )
        xf_t, eif_t = runner._subgraph_to_device_tensors(
            sub_f, ctx_fut.x_dict_for_variant(spec), torch.device("cpu")
        )
        with torch.no_grad():
            lb = model(xb_t, eib_t)[: len(targets_30)]
            lf = model(xf_t, eif_t)[: len(targets_30)]
        torch.testing.assert_close(lb, lf, atol=1e-6, rtol=1e-6)


def test_nonvacuous_two_hop_future_contamination_negative_controls() -> None:
    """Prove our temporal tests ACTUALLY detect 2-hop future contamination on BOTH tasks!"""
    ds = _make_synthetic_elliptic_pp(seed=41, extra_future_edges_on_past_nodes=True)
    ctx = runner.prepare_hetero_context(dataset_override=ds, train_end=29, val_end=34, test_end=49)

    # Identify a future step-33 transaction connected via address 45 (first_seen=30) to a step-30 target
    fut_tx_idx = int(np.flatnonzero(ctx.tx_steps == 33)[0])
    x_clean = {
        "transaction": ctx.x_tx_scaled.copy(),
        "address": ctx.x_addr_scaled.copy(),
    }
    x_mut_fut = {
        "transaction": ctx.x_tx_scaled.copy(),
        "address": ctx.x_addr_scaled.copy(),
    }
    # Perturb ONLY the future step-33 transaction's features strongly
    x_mut_fut["transaction"][fut_tx_idx] += 50.0

    # Target at cutoff=30 for BOTH transaction and address tasks
    tx30_targets = np.flatnonzero(ctx.tx_val_labeled & (ctx.tx_steps == 30)).astype(np.int32)
    addr30_targets = np.flatnonzero(ctx.addr_val_labeled & (ctx.addr_first_step == 30)).astype(
        np.int32
    )

    for target_nt, targets in [("transaction", tx30_targets), ("address", addr30_targets)]:
        torch.manual_seed(123)
        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx.in_channels_by_type(),
            edge_types=ALL_HETERO_RELATIONS,
            target_node_type=target_nt,  # type: ignore[arg-type]
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()

        # Part A (Clean cutoff=30): perturbing fut_tx_idx (step 33) must cause EXACTLY 0.0 diff!
        sub_clean = sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=target_nt,  # type: ignore[arg-type]
            seed_targets=targets,
            edge_types=ALL_HETERO_RELATIONS,
            cutoff=30,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
        )
        assert fut_tx_idx not in set(sub_clean.global_node_ids_by_type["transaction"].tolist())
        xc_t, eic_t = runner._subgraph_to_device_tensors(sub_clean, x_clean, torch.device("cpu"))
        xm_t, _ = runner._subgraph_to_device_tensors(sub_clean, x_mut_fut, torch.device("cpu"))
        with torch.no_grad():
            diff_clean = float(
                (model(xc_t, eic_t)[: len(targets)] - model(xm_t, eic_t)[: len(targets)])
                .abs()
                .max()
            )
        assert diff_clean == 0.0

        # Part B (Deliberately contaminated graph: evaluate cutoff=30 targets using cutoff=33 edges!)
        # This simulates leaking future step-33 incidence/reverse edges across a 2-hop path.
        sub_leaked = sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=target_nt,  # type: ignore[arg-type]
            seed_targets=targets,
            edge_types=ALL_HETERO_RELATIONS,
            cutoff=33,  # Deliberate leak of future steps 31..33 into cutoff-30 target!
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
        )
        assert fut_tx_idx in set(sub_leaked.global_node_ids_by_type["transaction"].tolist())
        xlc_t, eil_t = runner._subgraph_to_device_tensors(sub_leaked, x_clean, torch.device("cpu"))
        xlm_t, _ = runner._subgraph_to_device_tensors(sub_leaked, x_mut_fut, torch.device("cpu"))
        with torch.no_grad():
            diff_leaked = float(
                (model(xlc_t, eil_t)[: len(targets)] - model(xlm_t, eil_t)[: len(targets)])
                .abs()
                .max()
            )
        assert diff_leaked > 1e-2, (
            f"Negative control was vacuous for {target_nt}: diff={diff_leaked}"
        )


def test_historical_address_reuse_cumulative_vs_snapshot_isolated() -> None:
    ds = _make_synthetic_elliptic_pp(seed=51)
    store = build_hetero_temporal_graph_store(
        ds, max_time_step=34, include_projected_addr_control=False
    )
    tx30 = np.flatnonzero(ds.transactions.time_step == 30).astype(np.int32)

    sub_cum = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=tx30,
        edge_types=BIPARTITE_RELATIONS,
        cutoff=30,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="cumulative_prefix",
    )
    sub_snap = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=tx30,
        edge_types=BIPARTITE_RELATIONS,
        cutoff=30,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="snapshot_isolated",
    )

    cum_tx_steps = ds.transactions.time_step[sub_cum.global_node_ids_by_type["transaction"]]
    snap_tx_steps = ds.transactions.time_step[sub_snap.global_node_ids_by_type["transaction"]]

    # Under cumulative_prefix, reused train addresses bridge to prior (< 30) transactions, NEVER > 30!
    assert bool(np.any(cum_tx_steps < 30))
    assert bool(np.all(cum_tx_steps <= 30))
    # Under snapshot_isolated, ONLY step-30 transactions appear!
    assert bool(np.all(snap_tx_steps == 30))


def test_train_only_preprocessing_invariance_and_untimestamped_exclusion() -> None:
    ds_a = _make_synthetic_elliptic_pp(
        seed=61, mutate_val_test_tx_features=False, attach_untimestamped_addr_addr=True
    )
    ds_b = _make_synthetic_elliptic_pp(
        seed=61, mutate_val_test_tx_features=True, attach_untimestamped_addr_addr=True
    )

    ctx_a = runner.prepare_hetero_context(
        dataset_override=ds_a, train_end=29, val_end=34, test_end=49
    )
    ctx_b = runner.prepare_hetero_context(
        dataset_override=ds_b, train_end=29, val_end=34, test_end=49
    )

    # Untimestamped AddrAddr must NEVER enter store.relations
    assert REL_ADDR_INTERACTS_ADDR not in ctx_a.store.relations
    # Scalers and training scaled features must be byte-for-byte identical despite mutated val/test raw features
    assert ctx_a.tx_prep_meta["scaler_sha256"] == ctx_b.tx_prep_meta["scaler_sha256"]
    assert ctx_a.addr_prep_meta["scaler_sha256"] == ctx_b.addr_prep_meta["scaler_sha256"]
    tr_tx = ctx_a.tx_steps <= 29
    np.testing.assert_array_equal(ctx_a.x_tx_scaled[tr_tx], ctx_b.x_tx_scaled[tr_tx])
    # Held-out rows remain strictly zero in scaled tensors
    np.testing.assert_array_equal(ctx_a.x_tx_scaled[ctx_a.tx_steps > 34], 0.0)
    np.testing.assert_array_equal(ctx_a.x_addr_scaled[ctx_a.addr_first_step > 34], 0.0)
    # First-appearance cohort assignment: no address appears in both train and val labeled masks
    assert not bool(np.any(ctx_a.addr_train_labeled & ctx_a.addr_val_labeled))


# ---------------------------------------------------------------------------
# 4. Training, Sampling, Parity, and Runner Correctness Tests
# ---------------------------------------------------------------------------


def test_unknown_label_masking_and_task_specific_supervision_isolation() -> None:
    ds_orig = _make_synthetic_elliptic_pp(seed=71)
    ds_flip_addr = _make_synthetic_elliptic_pp(seed=71, mutate_addr_labels=True)
    ds_flip_tx = _make_synthetic_elliptic_pp(seed=71, mutate_tx_labels=True)

    ctx_orig = runner.prepare_hetero_context(
        dataset_override=ds_orig, train_end=29, val_end=34, test_end=49
    )
    ctx_flip_addr = runner.prepare_hetero_context(
        dataset_override=ds_flip_addr, train_end=29, val_end=34, test_end=49
    )
    ctx_flip_tx = runner.prepare_hetero_context(
        dataset_override=ds_flip_tx, train_end=29, val_end=34, test_end=49
    )

    # Unknown labels (-1) must NEVER be marked True in train_labeled or val_labeled
    assert bool(np.all(ctx_orig.y_tx[ctx_orig.tx_train_labeled] != -1))
    assert bool(np.all(ctx_orig.y_tx[ctx_orig.tx_val_labeled] != -1))
    assert bool(np.all(ctx_orig.y_addr[ctx_orig.addr_train_labeled] != -1))
    assert bool(np.all(ctx_orig.y_addr[ctx_orig.addr_val_labeled] != -1))

    # Flipping ALL address labels produces BIT-FOR-BIT identical transaction loss & gradients
    spec_tx = runner.VARIANT_BY_ID["HTX_T2_full_hetero"]
    seeds_tx = np.flatnonzero(ctx_orig.tx_train_labeled & (ctx_orig.tx_steps == 29)).astype(
        np.int32
    )
    sub_tx = sample_k_hop_hetero_subgraph(
        store=ctx_orig.store,
        target_node_type="transaction",
        seed_targets=seeds_tx,
        edge_types=spec_tx.relations,
        cutoff=29,
    )
    grads_pair = []
    for c_item in (ctx_orig, ctx_flip_addr):
        torch.manual_seed(42)
        m = build_hetero_graphsage_model(
            in_channels_by_type=c_item.in_channels_by_type(),
            edge_types=spec_tx.relations,
            target_node_type="transaction",
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        xt, eit = runner._subgraph_to_device_tensors(
            sub_tx, c_item.x_dict_for_variant(spec_tx), torch.device("cpu")
        )
        loss = F.binary_cross_entropy_with_logits(
            m(xt, eit)[: sub_tx.num_seed_targets],
            torch.from_numpy(c_item.y_tx[seeds_tx].astype(np.float32)),
        )
        loss.backward()
        grads_pair.append([p.grad.detach().clone() for p in m.parameters()])
    for g1, g2 in zip(grads_pair[0], grads_pair[1], strict=True):
        torch.testing.assert_close(g1, g2, atol=0.0, rtol=0.0)

    # Flipping ALL transaction labels produces BIT-FOR-BIT identical address loss & gradients
    spec_ad = runner.VARIANT_BY_ID["HADDR_A2_full_hetero"]
    seeds_ad = np.flatnonzero(
        ctx_orig.addr_train_labeled & (ctx_orig.addr_first_step == 29)
    ).astype(np.int32)
    sub_ad = sample_k_hop_hetero_subgraph(
        store=ctx_orig.store,
        target_node_type="address",
        seed_targets=seeds_ad,
        edge_types=spec_ad.relations,
        cutoff=29,
    )
    grads_ad = []
    for c_item in (ctx_orig, ctx_flip_tx):
        torch.manual_seed(42)
        m = build_hetero_graphsage_model(
            in_channels_by_type=c_item.in_channels_by_type(),
            edge_types=spec_ad.relations,
            target_node_type="address",
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        xt, eit = runner._subgraph_to_device_tensors(
            sub_ad, c_item.x_dict_for_variant(spec_ad), torch.device("cpu")
        )
        loss = F.binary_cross_entropy_with_logits(
            m(xt, eit)[: sub_ad.num_seed_targets],
            torch.from_numpy(c_item.y_addr[seeds_ad].astype(np.float32)),
        )
        loss.backward()
        grads_ad.append([p.grad.detach().clone() for p in m.parameters()])
    for g1, g2 in zip(grads_ad[0], grads_ad[1], strict=True):
        torch.testing.assert_close(g1, g2, atol=0.0, rtol=0.0)


def test_deterministic_sampling_and_waterfill_budget_cap() -> None:
    ds = _make_synthetic_elliptic_pp(seed=81)
    store = build_hetero_temporal_graph_store(
        ds, max_time_step=34, include_projected_addr_control=False
    )
    seeds = np.flatnonzero(ds.transactions.time_step == 30).astype(np.int32)

    # Budget = 2 across 4 incoming tx relations: waterfill MUST cap total sampled edges per seed to <= 2!
    s1 = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=seeds,
        edge_types=ALL_HETERO_RELATIONS,
        cutoff=30,
        fanouts=(2, 2),
        fanout_policy="total_budget_waterfill",
        seed=42,
        epoch=1,
    )
    s2 = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=seeds,
        edge_types=ALL_HETERO_RELATIONS,
        cutoff=30,
        fanouts=(2, 2),
        fanout_policy="total_budget_waterfill",
        seed=42,
        epoch=1,
    )
    for et in ALL_HETERO_RELATIONS:
        np.testing.assert_array_equal(s1.edge_index_dict[et], s2.edge_index_dict[et])

    # Count total incoming edges per seed target across all 4 dst='transaction' relations
    deg_per_seed = np.zeros(len(seeds), dtype=np.int64)
    for et, ei in s1.edge_index_dict.items():
        if et[2] == "transaction" and ei.shape[1] > 0:
            seed_dst = ei[1, ei[1] < len(seeds)]
            np.add.at(deg_per_seed, seed_dst, 1)
    assert int(np.max(deg_per_seed)) <= 2


def test_exact_full_graph_heterodata_vs_dependency_subgraph_parity() -> None:
    """Verify exact 2-hop dependency-subgraph validation matches full-graph HeteroData inference."""
    ds = _make_synthetic_elliptic_pp(seed=91)
    ctx = runner.prepare_hetero_context(dataset_override=ds, train_end=29, val_end=34, test_end=49)

    for vid in (
        "HTX_T0_tx_only",
        "HTX_T1_bipartite",
        "HTX_T2_full_hetero",
        "HADDR_A0_proj_only",
        "HADDR_A1_bipartite",
        "HADDR_A2_full_hetero",
    ):
        spec = runner.VARIANT_BY_ID[vid]
        torch.manual_seed(42)
        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx.in_channels_by_type(),
            edge_types=spec.relations,
            target_node_type=spec.task,
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()
        v_idx, sub_probs, _ = runner.eval_exact_hetero_cutoffs(
            model=model,
            ctx=ctx,
            spec=spec,
            device=torch.device("cpu"),
            temporal_mode="cumulative_prefix",
        )
        # Compare against full-graph PyG HeteroData materialized at each validation cutoff 30..34
        x_by_type = ctx.x_dict_for_variant(spec)
        node_steps = ctx.tx_steps if spec.task == "transaction" else ctx.addr_first_step
        full_probs = np.empty_like(sub_probs)
        for c in range(30, 35):
            pos_c = np.flatnonzero(node_steps[v_idx] == c)
            if len(pos_c) == 0:
                continue
            hdata, active_global = ctx.store.materialize_cutoff_hetero_data(
                cutoff=c,
                edge_types=spec.relations,
                x_by_type=x_by_type,
                temporal_mode="cumulative_prefix",
            )
            with torch.no_grad():
                logits_full = model(hdata)
            ag = active_global[spec.task]
            local_pos = np.searchsorted(ag, v_idx[pos_c])
            assert np.array_equal(ag[local_pos], v_idx[pos_c])
            full_probs[pos_c] = (
                torch.sigmoid(logits_full[local_pos]).cpu().numpy().astype(np.float64)
            )

        max_diff = float(np.max(np.abs(sub_probs - full_probs)))
        assert max_diff < 1e-5, f"Full-graph vs 2-hop subgraph mismatch for {vid}: {max_diff:.3e}"


def test_cpu_and_cuda_forward_backward_parity() -> None:
    ds = _make_synthetic_elliptic_pp(seed=101)
    ctx = runner.prepare_hetero_context(dataset_override=ds, train_end=29, val_end=34, test_end=49)
    spec = runner.VARIANT_BY_ID["HTX_T2_full_hetero"]
    seeds = np.flatnonzero(ctx.tx_train_labeled & (ctx.tx_steps == 29)).astype(np.int32)
    sub = sample_k_hop_hetero_subgraph(
        store=ctx.store,
        target_node_type="transaction",
        seed_targets=seeds,
        edge_types=spec.relations,
        cutoff=29,
    )

    torch.manual_seed(5)
    m_cpu = build_hetero_graphsage_model(
        in_channels_by_type=ctx.in_channels_by_type(),
        edge_types=spec.relations,
        target_node_type="transaction",
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    x_cpu, ei_cpu = runner._subgraph_to_device_tensors(
        sub, ctx.x_dict_for_variant(spec), torch.device("cpu")
    )
    y_cpu = torch.from_numpy(ctx.y_tx[seeds].astype(np.float32))
    out_cpu = m_cpu(x_cpu, ei_cpu)
    loss_cpu = F.binary_cross_entropy_with_logits(out_cpu[: len(seeds)], y_cpu)
    loss_cpu.backward()
    assert bool(torch.isfinite(out_cpu).all().item())
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in m_cpu.parameters()
    )

    if torch.cuda.is_available():
        # Execute CUDA forward/backward parity in an isolated child process so Windows
        # releases CUDA runtime DLL pagefile commit before later subprocess-spawning tests.
        cuda_script = (
            "import sys, numpy as np, torch, torch.nn.functional as F; "
            f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
            f"sys.path.insert(0, {str(ROOT / 'scripts')!r}); "
            f"sys.path.insert(0, {str(ROOT / 'tests')!r}); "
            "import run_heterogeneous_graphsage as runner; "
            "from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp; "
            "from cryptoguard.data.elliptic_pp.heterogeneous_graphs import sample_k_hop_hetero_subgraph; "
            "from cryptoguard.models.gnn.hetero_graphsage import build_hetero_graphsage_model; "
            "ds = _make_synthetic_elliptic_pp(seed=101); "
            "ctx = runner.prepare_hetero_context(dataset_override=ds, train_end=29, val_end=34, test_end=49); "
            "spec = runner.VARIANT_BY_ID['HTX_T2_full_hetero']; "
            "seeds = np.flatnonzero(ctx.tx_train_labeled & (ctx.tx_steps == 29)).astype(np.int32); "
            "sub = sample_k_hop_hetero_subgraph(store=ctx.store, target_node_type='transaction', "
            "seed_targets=seeds, edge_types=spec.relations, cutoff=29); "
            "torch.manual_seed(5); "
            "m_cpu = build_hetero_graphsage_model(in_channels_by_type=ctx.in_channels_by_type(), "
            "edge_types=spec.relations, target_node_type='transaction', hidden_dim=16, num_layers=2, dropout=0.0); "
            "x_cpu, ei_cpu = runner._subgraph_to_device_tensors(sub, ctx.x_dict_for_variant(spec), torch.device('cpu')); "
            "y_cpu = torch.from_numpy(ctx.y_tx[seeds].astype(np.float32)); "
            "out_cpu = m_cpu(x_cpu, ei_cpu); "
            "F.binary_cross_entropy_with_logits(out_cpu[:len(seeds)], y_cpu).backward(); "
            "device = torch.device('cuda'); "
            "m_gpu = build_hetero_graphsage_model(in_channels_by_type=ctx.in_channels_by_type(), "
            "edge_types=spec.relations, target_node_type='transaction', hidden_dim=16, num_layers=2, dropout=0.0).to(device); "
            "m_gpu.load_state_dict(m_cpu.state_dict()); "
            "x_gpu, ei_gpu = runner._subgraph_to_device_tensors(sub, ctx.x_dict_for_variant(spec), device); "
            "out_gpu = m_gpu(x_gpu, ei_gpu); "
            "F.binary_cross_entropy_with_logits(out_gpu[:len(seeds)], y_cpu.to(device)).backward(); "
            "torch.testing.assert_close(out_gpu.detach().cpu(), out_cpu.detach(), atol=1e-4, rtol=1e-4); "
            "assert all(torch.allclose(p2.grad.detach().cpu(), p1.grad.detach(), atol=1e-4, rtol=1e-4) "
            "for (_, p1), (_, p2) in zip(m_cpu.named_parameters(), m_gpu.named_parameters(), strict=True)); "
            "print('CUDA_PARITY_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", cuda_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0 and "CUDA_PARITY_OK" in proc.stdout, proc.stderr or proc.stdout


def test_cli_audit_preflight_run_resumability_lock_and_protected_guards(tmp_path: Path) -> None:
    ds = _make_synthetic_elliptic_pp(seed=111)
    out_root = tmp_path / "hetero_runs"
    rep_dir = tmp_path / "hetero_reports"

    # 1. Protected path rejection
    with pytest.raises(runner.ProtectedPathError):
        runner.assert_not_protected(
            ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_confirmation"
        )

    # 2. CLI --mode audit
    audit_res = runner.main(
        [
            "--task",
            "all",
            "--mode",
            "audit",
            "--output-root",
            str(out_root),
            "--report-dir",
            str(rep_dir),
            "--write-artifacts",
        ],
        dataset_override=ds,
    )
    assert audit_res["held_out_evaluated"] is False
    assert (rep_dir / "relation_schema.csv").is_file()
    assert (rep_dir / "parameter_count_analysis.csv").is_file()
    assert (rep_dir / "experiment_manifest.csv").is_file()
    assert not out_root.exists()

    # 3. CLI --mode preflight (zero optimizer updates, zero writes to output_root)
    pref_res = runner.main(
        [
            "--task",
            "all",
            "--mode",
            "preflight",
            "--variants",
            "HTX_T2_full_hetero",
            "HADDR_A1c_bipartite_const_tx",
            "--device",
            "cpu",
            "--output-root",
            str(out_root),
            "--report-dir",
            str(rep_dir),
            "--write-artifacts",
        ],
        dataset_override=ds,
    )
    assert pref_res["optimizer_steps_executed"] == 0
    assert pref_res["held_out_evaluated"] is False
    assert all(r["weights_unmodified"] is True for r in pref_res["preflight_rows"])
    assert all(r["all_grads_finite"] is True for r in pref_res["preflight_rows"])
    assert all(r["val_probs_finite"] is True for r in pref_res["preflight_rows"])
    assert not out_root.exists()

    # 4. CLI --mode run (end-to-end synthetic training + reload parity + atomic publication)
    run_res = runner.main(
        [
            "--task",
            "transaction",
            "--mode",
            "run",
            "--variants",
            "HTX_T2_full_hetero",
            "--device",
            "cpu",
            "--hidden-dim",
            "16",
            "--max-epochs",
            "3",
            "--patience",
            "3",
            "--batch-size",
            "32",
            "--seed",
            "42",
            "--output-root",
            str(out_root),
        ],
        dataset_override=ds,
    )
    s1 = run_res["results"]["HTX_T2_full_hetero"]
    assert s1["execution_status"] == "completed"
    assert s1["held_out_evaluated"] is False
    assert s1["reload_max_abs_diff"] < 1e-5
    run_dir = out_root / "transaction" / "HTX_T2_full_hetero" / "seed_42"
    ckpt_sha_before = hashlib.sha256((run_dir / "model_best.pt").read_bytes()).hexdigest()

    # 5. Compatible resumption skips retraining cleanly
    run_res_2 = runner.main(
        [
            "--task",
            "transaction",
            "--mode",
            "run",
            "--variants",
            "HTX_T2_full_hetero",
            "--device",
            "cpu",
            "--hidden-dim",
            "16",
            "--max-epochs",
            "3",
            "--patience",
            "3",
            "--batch-size",
            "32",
            "--seed",
            "42",
            "--output-root",
            str(out_root),
        ],
        dataset_override=ds,
    )
    assert run_res_2["results"]["HTX_T2_full_hetero"]["completed_utc"] == s1["completed_utc"]
    assert hashlib.sha256((run_dir / "model_best.pt").read_bytes()).hexdigest() == ckpt_sha_before

    # 6. Incompatible config (different max-epochs) MUST be rejected in both preflight and run
    with pytest.raises(runner.RunArtifactValidationError):
        runner.main(
            [
                "--task",
                "transaction",
                "--mode",
                "preflight",
                "--variants",
                "HTX_T2_full_hetero",
                "--device",
                "cpu",
                "--hidden-dim",
                "16",
                "--max-epochs",
                "5",
                "--patience",
                "3",
                "--batch-size",
                "32",
                "--seed",
                "42",
                "--output-root",
                str(out_root),
            ],
            dataset_override=ds,
        )

    # 7. Exclusive lock protection (B01): competing --recover-incomplete MUST NOT delete active writer's staging
    target_dir = out_root / "address" / "HADDR_A1_bipartite" / "seed_42"
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    active_staging = target_dir.parent / f".{target_dir.name}.staging_active_test"
    active_staging.mkdir(parents=True, exist_ok=True)
    sentinel_file = active_staging / "in_progress.bin"
    sentinel_bytes = b"active-writer-bytes-must-survive"
    sentinel_file.write_bytes(sentinel_bytes)

    with runner.ExclusiveRunLock(target_dir):
        with pytest.raises(runner.ConcurrentRunError):
            runner.main(
                [
                    "--task",
                    "address",
                    "--mode",
                    "run",
                    "--variants",
                    "HADDR_A1_bipartite",
                    "--device",
                    "cpu",
                    "--hidden-dim",
                    "16",
                    "--max-epochs",
                    "2",
                    "--patience",
                    "2",
                    "--seed",
                    "42",
                    "--output-root",
                    str(out_root),
                    "--recover-incomplete",
                ],
                dataset_override=ds,
            )
        assert active_staging.is_dir()
        assert sentinel_file.read_bytes() == sentinel_bytes

    # 8. Unlocked legitimate recovery cleans stale staging & completes run cleanly
    rec_res = runner.main(
        [
            "--task",
            "address",
            "--mode",
            "run",
            "--variants",
            "HADDR_A1_bipartite",
            "--device",
            "cpu",
            "--hidden-dim",
            "16",
            "--max-epochs",
            "2",
            "--patience",
            "2",
            "--seed",
            "42",
            "--output-root",
            str(out_root),
            "--recover-incomplete",
        ],
        dataset_override=ds,
    )
    assert not active_staging.exists()
    assert rec_res["results"]["HADDR_A1_bipartite"]["execution_status"] == "completed"
    manifest = json.loads((target_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["artifact_sha256"].keys()) == set(runner.REQUIRED_RUN_ARTIFACTS) - {
        "artifact_manifest.json"
    }
