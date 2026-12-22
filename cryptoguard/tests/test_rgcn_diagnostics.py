import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    HeteroTemporalGraphStore,
    TypedTemporalCSR,
    sample_k_hop_hetero_subgraph,
)
from cryptoguard.models.gnn.rgcn import RGCN

FORWARD_TRIPLES = [
    ("transaction", "spends_to", "transaction"),
    ("address", "input_to", "transaction"),
    ("transaction", "output_to", "address"),
    ("address", "proj_interacts_to", "address"),
]

REVERSE_TRIPLES = [(dst, f"rev_{rel}", src) for (src, rel, dst) in FORWARD_TRIPLES]

ALL_TRIPLES = FORWARD_TRIPLES + REVERSE_TRIPLES


def _set_positive_weights(model: torch.nn.Module, val: float = 0.25) -> None:
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(val)


def _build_x_dict(sub, x_global):
    for ntype, gids in sub.global_node_ids_by_type.items():
        if ntype not in x_global:
            assert len(gids) == 0
    return {
        ntype: x_global[ntype][gids]
        for ntype, gids in sub.global_node_ids_by_type.items()
        if ntype in x_global
    }


def _to_torch_edge_index(edge_index_dict):
    return {k: torch.as_tensor(v, dtype=torch.long) for k, v in edge_index_dict.items()}


@pytest.mark.parametrize("triple", ALL_TRIPLES)
def test_direction_and_dilution_per_triple(triple):
    src_type, _, dst_type = triple
    cutoff = 30

    # Distinct endpoints to avoid accidental self-loops on same-type edges
    src_edges = np.array([1, 2], dtype=np.int32)
    dst_edges = np.array([0, 0], dtype=np.int32)
    edge_ts = np.array([25, 32], dtype=np.int32)

    csr = TypedTemporalCSR.from_edges(
        edge_type=triple,
        num_src=4,
        num_dst=4,
        src=src_edges,
        dst=dst_edges,
        edge_ts=edge_ts,
    )

    if src_type == dst_type:
        num_nodes_dict = {dst_type: 4}
        step_arrays_dict = {dst_type: np.array([20, 22, 24, 26], dtype=np.int32)}
        x_global = {
            dst_type: torch.tensor(
                [[1.0, 0.5], [2.0, 1.0], [10.0, 10.0], [0.1, 0.2]],
                dtype=torch.float32,
            )
        }
        in_channels = {dst_type: 2}
    else:
        num_nodes_dict = {src_type: 4, dst_type: 4}
        step_arrays_dict = {
            src_type: np.array([20, 22, 24, 26], dtype=np.int32),
            dst_type: np.array([20, 22, 24, 26], dtype=np.int32),
        }
        x_global = {
            src_type: torch.tensor(
                [[1.0, 0.5], [2.0, 1.0], [10.0, 10.0], [0.1, 0.2]],
                dtype=torch.float32,
            ),
            dst_type: torch.tensor(
                [[1.0, 0.5], [0.5, 0.5], [0.5, 0.5], [0.1, 0.2]],
                dtype=torch.float32,
            ),
        }
        in_channels = {src_type: 2, dst_type: 2}

    store = HeteroTemporalGraphStore(
        num_nodes_dict,
        step_arrays_dict,
        {triple: csr},
        34,
        0.0,
        None,
        (),
    )

    sub = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type=dst_type,
        seed_targets=np.array([0], dtype=np.int32),
        edge_types=(triple,),
        cutoff=cutoff,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="cumulative_prefix",
        seed=42,
        epoch=1,
    )

    model = RGCN(
        in_channels,
        [triple],
        dst_type,
        hidden_dim=2,
        dropout=0.0,
        mode="independent",
        num_bases=1,
    )
    model.eval()
    _set_positive_weights(model, 0.25)

    x_sub = _build_x_dict(sub, x_global)
    ei_sub = _to_torch_edge_index(sub.edge_index_dict)
    with torch.no_grad():
        logits_sub = model(x_sub, ei_sub)[0]

    # Manual clean prefix (only edge 1 -> 0 at ts=25 <= 30)
    if src_type == dst_type:
        x_clean = {dst_type: x_global[dst_type][[0, 1]]}
        ei_clean = {triple: torch.tensor([[1], [0]], dtype=torch.long)}
    else:
        x_clean = {
            dst_type: x_global[dst_type][[0]],
            src_type: x_global[src_type][[1]],
        }
        ei_clean = {triple: torch.tensor([[0], [0]], dtype=torch.long)}

    with torch.no_grad():
        logits_clean = model(x_clean, ei_clean)[0]

    assert torch.allclose(logits_sub, logits_clean, atol=1e-6)

    # Mutate future node (node 2) features: sampled subgraph must be invariant
    x_mutated = {k: v.clone() for k, v in x_global.items()}
    x_mutated[src_type][2] = torch.tensor([999.0, 999.0], dtype=torch.float32)
    x_sub_mut = _build_x_dict(sub, x_mutated)
    with torch.no_grad():
        logits_mut = model(x_sub_mut, ei_sub)[0]
    assert torch.allclose(logits_sub, logits_mut, atol=1e-6)

    # Deliberately contaminated future edge (includes 2 -> 0 at ts=32)
    if src_type == dst_type:
        x_contam = {dst_type: x_global[dst_type][[0, 1, 2]]}
        ei_contam = {triple: torch.tensor([[1, 2], [0, 0]], dtype=torch.long)}
    else:
        x_contam = {
            dst_type: x_global[dst_type][[0]],
            src_type: x_global[src_type][[1, 2]],
        }
        ei_contam = {triple: torch.tensor([[0, 1], [0, 0]], dtype=torch.long)}

    with torch.no_grad():
        logits_contam = model(x_contam, ei_contam)[0]
    assert not torch.allclose(logits_sub, logits_contam, atol=1e-4)


def test_two_hop_future_influence_isolated():
    triple = ("transaction", "spends_to", "transaction")
    # 2 -> 1 (future ts=32) and 1 -> 0 (past ts=25)
    csr = TypedTemporalCSR.from_edges(
        edge_type=triple,
        num_src=4,
        num_dst=4,
        src=np.array([1, 2], dtype=np.int32),
        dst=np.array([0, 1], dtype=np.int32),
        edge_ts=np.array([25, 32], dtype=np.int32),
    )
    store = HeteroTemporalGraphStore(
        {"transaction": 4},
        {"transaction": np.array([20, 22, 24, 26], dtype=np.int32)},
        {triple: csr},
        34,
        0.0,
        None,
        (),
    )
    sub = sample_k_hop_hetero_subgraph(
        store=store,
        target_node_type="transaction",
        seed_targets=np.array([0], dtype=np.int32),
        edge_types=(triple,),
        cutoff=30,
        fanouts=(10**9, 10**9),
        fanout_policy="per_relation",
        temporal_mode="cumulative_prefix",
        seed=42,
        epoch=1,
    )

    x_global = {
        "transaction": torch.tensor(
            [[1.0, 1.0], [1.0, 1.0], [20.0, 20.0], [0.0, 0.0]],
            dtype=torch.float32,
        )
    }
    model = RGCN(
        {"transaction": 2},
        [triple],
        "transaction",
        hidden_dim=2,
        dropout=0.0,
        mode="independent",
        num_bases=1,
    )
    model.eval()
    _set_positive_weights(model, 0.25)

    x_sub = _build_x_dict(sub, x_global)
    ei_sub = _to_torch_edge_index(sub.edge_index_dict)
    with torch.no_grad():
        logits_clean = model(x_sub, ei_sub)[0]

    # Contaminated 2-hop chain: include 2 -> 1 -> 0
    x_contam = {"transaction": x_global["transaction"][[0, 1, 2]]}
    ei_contam = {triple: torch.tensor([[1, 2], [0, 1]], dtype=torch.long)}
    with torch.no_grad():
        logits_contam = model(x_contam, ei_contam)[0]

    assert torch.all(logits_contam > logits_clean)


def test_isolated_target_and_relation_tying():
    t1 = ("transaction", "spends_to", "transaction")
    t2 = ("address", "input_to", "transaction")
    in_channels = {"transaction": 2, "address": 2}

    m1 = RGCN(
        in_channels,
        [t1, t2],
        "transaction",
        hidden_dim=2,
        dropout=0.0,
        mode="independent",
        num_bases=1,
    )
    m2 = RGCN(
        in_channels,
        [t1, t2],
        "transaction",
        hidden_dim=2,
        dropout=0.0,
        mode="independent",
        num_bases=1,
    )
    m1.eval()
    m2.eval()
    _set_positive_weights(m1, 0.3)
    _set_positive_weights(m2, 0.3)

    # Node 3 is an isolated target with no incoming edges
    x_dict = {
        "transaction": torch.tensor(
            [[1.0, 0.5], [2.0, 1.0], [0.5, 0.5], [0.2, 0.4]],
            dtype=torch.float32,
        ),
        "address": torch.tensor([[1.0, 1.0], [0.5, 0.5]], dtype=torch.float32),
    }
    ei_dict = {
        t1: torch.tensor([[1], [0]], dtype=torch.long),
        t2: torch.tensor([[0], [0]], dtype=torch.long),
    }
    with torch.no_grad():
        out1 = m1(x_dict, ei_dict)
        out2 = m2(x_dict, ei_dict)

    assert torch.allclose(out1, out2, atol=1e-6)
    assert torch.isfinite(out1[3]).all()


def test_label_shuffle_sensitivity_unequal_ap():
    y_true = np.array([1, 0, 1, 0, 0, 0], dtype=np.int32)
    y_scores = np.array([0.95, 0.2, 0.85, 0.1, 0.05, 0.01], dtype=np.float32)

    ap_aligned = average_precision_score(y_true, y_scores)
    rng = np.random.default_rng(42)
    y_shuffled = rng.permutation(y_true)
    ap_shuffled = average_precision_score(y_shuffled, y_scores)

    assert ap_aligned > ap_shuffled
