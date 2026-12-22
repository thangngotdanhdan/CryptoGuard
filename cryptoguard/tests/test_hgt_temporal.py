import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hgt_temporal as ht

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    HeteroTemporalGraphStore,
    TypedTemporalCSR,
)
from cryptoguard.models.gnn.hgt import HGT


def _make_ctx(all_relations, future_edge_bump=0, future_feat_bump=0.0):
    rng = np.random.default_rng(42)
    n_tx = 12
    n_addr = 12

    tx_steps = np.array([1, 5, 10, 10, 15, 29, 30, 30, 31, 32, 33, 34], dtype=np.int64)
    addr_first_step = np.array([1, 5, 10, 10, 15, 29, 30, 30, 31, 32, 33, 34], dtype=np.int64)

    y_tx = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, -1], dtype=np.int64)
    y_addr = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, -1], dtype=np.int64)

    tx_train_labeled = np.array(
        [True, True, True, True, True, True, False, False, False, False, False, False]
    )
    addr_train_labeled = np.array(
        [True, True, True, True, True, True, False, False, False, False, False, False]
    )

    tx_val_labeled = np.array(
        [False, False, False, False, False, False, True, True, True, True, True, False]
    )
    addr_val_labeled = np.array(
        [False, False, False, False, False, False, True, True, True, True, True, False]
    )

    x_tx = rng.normal(size=(n_tx, 18)).astype(np.float32)
    x_addr = rng.normal(size=(n_addr, 19)).astype(np.float32)
    if future_feat_bump != 0.0:
        x_tx[tx_steps > 30] += future_feat_bump
        x_addr[addr_first_step > 30] += future_feat_bump

    num_nodes_by_type = {"transaction": n_tx, "address": n_addr}
    node_first_step_by_type = {"transaction": tx_steps, "address": addr_first_step}

    csrs = {}
    for et in all_relations:
        src_t, _, dst_t = et
        n_src = num_nodes_by_type[src_t]
        n_dst = num_nodes_by_type[dst_t]
        src_list = [0, 1, 2, 2, 3, 4, 6, 7, 8, 9]
        dst_list = [1, 2, 3, 3, 4, 5, 7, 8, 9, 10]
        ts_list = [5, 10, 10, 10, 15, 29, 30, 31, 32, 33]
        if future_edge_bump > 0:
            for k in range(future_edge_bump):
                src_list.append((8 + k) % n_src)
                dst_list.append((9 + k) % n_dst)
                ts_list.append(31 + (k % 4))
        csrs[et] = TypedTemporalCSR.from_edges(
            edge_type=et,
            num_src=n_src,
            num_dst=n_dst,
            src=np.array(src_list, dtype=np.int64),
            dst=np.array(dst_list, dtype=np.int64),
            edge_ts=np.array(ts_list, dtype=np.int64),
        )

    store = HeteroTemporalGraphStore(
        num_nodes_by_type,
        node_first_step_by_type,
        csrs,
        max_time_step=34,
        build_duration_sec=0.0,
        projected_graph_manifest=None,
        relation_audit_rows=(),
    )

    def x_dict_for_variant(_spec):
        return {"transaction": x_tx, "address": x_addr}

    return SimpleNamespace(
        store=store,
        tx_steps=tx_steps,
        addr_first_step=addr_first_step,
        y_tx=y_tx,
        y_addr=y_addr,
        tx_train_labeled=tx_train_labeled,
        addr_train_labeled=addr_train_labeled,
        tx_val_labeled=tx_val_labeled,
        addr_val_labeled=addr_val_labeled,
        x_dict_for_variant=x_dict_for_variant,
    )


def _all_relations(sp):
    rels = []
    seen = set()
    for s in sp.values():
        for et in s.relations:
            if et not in seen:
                seen.add(et)
                rels.append(et)
    return rels


def test_specs_and_all_four_variants():
    sp = ht.specs()
    assert set(sp.keys()) == {"T1", "T2", "A1", "A2"}
    for code, s in sp.items():
        assert s.short_code.upper() == code
        assert s.task in ("transaction", "address")


def test_train_batches_sample_and_loss_for():
    sp = ht.specs()
    ctx = _make_ctx(_all_relations(sp))
    device = torch.device("cpu")

    for code in ("T1", "T2", "A1", "A2"):
        spec = sp[code]
        batches = list(ht.train_batches(ctx, spec, seed=7, epoch=2))
        assert len(batches) > 0
        for c, ids in batches:
            assert 1 <= c <= 29
            assert ids.size <= 1024

        c0, ids0 = batches[0]
        sub = ht.sample(ctx, spec, c0, ids0, seed=7, epoch=2)
        assert sub.cutoff == c0
        assert np.array_equal(sub.global_node_ids_by_type[spec.task][: ids0.size], ids0)

        torch.manual_seed(0)
        model = HGT({"transaction": 18, "address": 19}, spec.relations, spec.task, uniform=False)
        logits, loss = ht.loss_for(model, ctx, spec, sub, ids0, device)
        assert logits.ndim == 1
        assert logits.shape[0] == ids0.size
        assert loss.ndim == 0
        assert torch.isfinite(loss)


def test_exact_matches_full_prefix_both_tasks():
    sp = ht.specs()
    ctx = _make_ctx(_all_relations(sp))
    device = torch.device("cpu")

    for code in ("T1", "A1"):
        spec = sp[code]
        torch.manual_seed(11)
        model = HGT({"transaction": 18, "address": 19}, spec.relations, spec.task, uniform=False)
        val_ids, logits, probs = ht.exact(model, ctx, spec, device)

        steps = ctx.tx_steps if spec.task == "transaction" else ctx.addr_first_step
        mask = ctx.tx_val_labeled if spec.task == "transaction" else ctx.addr_val_labeled
        assert np.array_equal(val_ids, np.flatnonzero(mask))
        assert logits.dtype == np.float32
        assert probs.dtype == np.float32

        x_np = ctx.x_dict_for_variant(spec)
        x_t = {k: torch.from_numpy(v).to(device) for k, v in x_np.items()}

        model.eval()
        with torch.inference_mode():
            for idx, nid in enumerate(val_ids):
                c = int(steps[nid])
                full_edges = ctx.store.materialize_cutoff_edge_index_dict(
                    cutoff=c, edge_types=spec.relations
                )
                e_t = {et: torch.from_numpy(arr).to(device) for et, arr in full_edges.items()}
                ref_logit = model(x_t, e_t)[nid].cpu().numpy().astype(np.float32)
                assert np.allclose(logits[idx], ref_logit, atol=1e-5)


def test_future_perturbation_invariance():
    sp = ht.specs()
    rels = _all_relations(sp)
    ctx_base = _make_ctx(rels, future_edge_bump=0, future_feat_bump=0.0)
    ctx_pert = _make_ctx(rels, future_edge_bump=3, future_feat_bump=5.0)
    device = torch.device("cpu")

    spec = sp["T2"]
    edges_base = ctx_base.store.materialize_cutoff_edge_index_dict(
        cutoff=30, edge_types=spec.relations
    )
    edges_pert = ctx_pert.store.materialize_cutoff_edge_index_dict(
        cutoff=30, edge_types=spec.relations
    )
    for et in spec.relations:
        assert np.array_equal(edges_base[et], edges_pert[et])

    seed_ids = np.array([2, 3], dtype=np.int64)
    sub_base = ht.sample(ctx_base, spec, 10, seed_ids, seed=1, epoch=0)
    sub_pert = ht.sample(ctx_pert, spec, 10, seed_ids, seed=1, epoch=0)
    for nt in ("transaction", "address"):
        assert np.array_equal(
            sub_base.global_node_ids_by_type[nt], sub_pert.global_node_ids_by_type[nt]
        )

    torch.manual_seed(3)
    model = HGT({"transaction": 18, "address": 19}, spec.relations, spec.task, uniform=False)
    _, logits_base, _ = ht.exact(model, ctx_base, spec, device)
    _, logits_pert, _ = ht.exact(model, ctx_pert, spec, device)

    step30_mask = ctx_base.tx_steps[ctx_base.tx_val_labeled] == 30
    assert np.array_equal(logits_base[step30_mask], logits_pert[step30_mask])


def test_rejections_and_edge_cases():
    sp = ht.specs()
    ctx = _make_ctx(_all_relations(sp))
    spec = sp["T1"]
    device = torch.device("cpu")
    model = HGT({"transaction": 18, "address": 19}, spec.relations, spec.task, uniform=False)

    with pytest.raises(TypeError):
        ht.sample(ctx, spec, "10", np.array([2]), seed=0, epoch=0)
    with pytest.raises(TypeError):
        ht.sample(ctx, spec, True, np.array([2]), seed=0, epoch=0)
    with pytest.raises(ValueError):
        ht.sample(ctx, spec, 30, np.array([6]), seed=0, epoch=0)
    with pytest.raises(TypeError):
        ht.sample(ctx, spec, 10, np.array([2.5]), seed=0, epoch=0)

    sub = ht.sample(ctx, spec, 10, np.array([2, 3]), seed=0, epoch=0)
    with pytest.raises(ValueError):
        ht.loss_for(model, ctx, spec, sub, np.array([3, 2]), device)

    ctx_unk = _make_ctx(_all_relations(sp))
    ctx_unk.tx_val_labeled[11] = True
    with pytest.raises(ValueError):
        ht.exact(model, ctx_unk, spec, device)


def test_sampled_step10_invariance_both_tasks_and_relation_sets():
    sp = ht.specs()
    assert len(sp["T1"].relations) == 4
    assert len(sp["A1"].relations) == 4
    assert len(sp["T2"].relations) == 6
    assert len(sp["A2"].relations) == 6

    rels = _all_relations(sp)
    ctx_base = _make_ctx(rels, future_edge_bump=0, future_feat_bump=0.0)
    ctx_pert = _make_ctx(rels, future_edge_bump=3, future_feat_bump=5.0)
    device = torch.device("cpu")

    for code in ("T1", "T2", "A1", "A2"):
        spec = sp[code]
        steps = ctx_base.tx_steps if spec.task == "transaction" else ctx_base.addr_first_step
        mask = (
            ctx_base.tx_train_labeled if spec.task == "transaction" else ctx_base.addr_train_labeled
        )
        seed_ids = np.flatnonzero(mask & (steps == 10))
        assert seed_ids.size > 0

        sub_base = ht.sample(ctx_base, spec, 10, seed_ids, seed=1, epoch=0)
        sub_pert = ht.sample(ctx_pert, spec, 10, seed_ids, seed=1, epoch=0)
        assert sub_base.num_seed_targets == len(seed_ids)
        assert sub_pert.num_seed_targets == len(seed_ids)
        assert set(sub_base.edge_index_dict.keys()) == set(sub_pert.edge_index_dict.keys())
        for et in spec.relations:
            assert np.array_equal(sub_base.edge_index_dict[et], sub_pert.edge_index_dict[et])

        torch.manual_seed(5)
        model = HGT({"transaction": 18, "address": 19}, spec.relations, spec.task, uniform=False)
        model.eval()
        with torch.no_grad():
            logits_base, _ = ht.loss_for(model, ctx_base, spec, sub_base, seed_ids, device)
            logits_pert, _ = ht.loss_for(model, ctx_pert, spec, sub_pert, seed_ids, device)
        assert torch.equal(logits_base, logits_pert)
