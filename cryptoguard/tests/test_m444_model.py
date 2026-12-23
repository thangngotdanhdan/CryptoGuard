import sys
from pathlib import Path
from types import SimpleNamespace

_DIR = Path(__file__).resolve().parent
for _p in (_DIR, _DIR.parent / "scripts", _DIR / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hgt_temporal as t
import m444_model as m
import numpy as np
import pytest
import run_heterogeneous_graphsage as h
import torch

_DEV, _SEEDS = torch.device("cpu"), np.array([2, 3], np.int64)
_STEPS = np.array([1, 1, 5, 5, 5, 6, 32, 30, 30, 34, 31, 35], np.int64)
_LABELS = np.array([0, 1, 0, 1, -1, 0, 1, 0, 1, 0, -1, 1], np.int64)


class _Bank:
    def __init__(self):
        self.calls = []

    def extra(self, kind, ci, gids, mode, seed):
        self.calls.append((kind, ci, tuple(gids.tolist()), mode, seed))
        off = (1.0 if mode == "C1" else -2.0) + (0.1 if kind == "transaction" else 0.2)
        return (off + 0.01 * ci + 0.001 * seed + 0.05 * gids[:, None] + 0.02 * np.arange(6)).astype(
            np.float32
        )


def _edges(rels, gids):
    def _e(ns, nd):
        k = max(ns, nd) if (ns and nd) else 0
        return (
            np.stack([np.arange(k, dtype=np.int64) % ns, np.arange(k, dtype=np.int64) % nd])
            if k
            else np.zeros((2, 0), np.int64)
        )

    return {r: _e(gids[r[0]].size, gids[r[2]].size) for r in rels}


def _ctx():
    rng = np.random.default_rng(7)
    x_np = {
        "transaction": rng.standard_normal((12, 18)).astype(np.float32),
        "address": rng.standard_normal((12, 19)).astype(np.float32),
    }
    probe = SimpleNamespace(
        global_node_ids_by_type={
            "transaction": np.array([0], np.int64),
            "address": np.array([0], np.int64),
        },
        edge_index_dict={},
    )
    try:
        h._subgraph_to_device_tensors(probe, x_np, _DEV)
        xb = x_np
    except (TypeError, AttributeError):
        xb = {k: torch.from_numpy(v) for k, v in x_np.items()}
    known = (_LABELS == 0) | (_LABELS == 1)
    tr, va = (_STEPS <= 29) & known, (_STEPS >= 30) & (_STEPS <= 34) & known
    return SimpleNamespace(
        tx_steps=_STEPS.copy(),
        y_tx=_LABELS.copy(),
        tx_train_labeled=tr.copy(),
        tx_val_labeled=va.copy(),
        addr_first_step=_STEPS.copy(),
        y_addr=_LABELS.copy(),
        addr_train_labeled=tr.copy(),
        addr_val_labeled=va.copy(),
        store={"transaction": _STEPS.copy(), "address": _STEPS.copy()},
        x_dict_for_variant=lambda _s: xb,
    )


def _sub(spec, seeds=_SEEDS, cutoff=5, tx=(0, 1, 4), addr=(0, 1, 4), edges=None):
    gids = {"transaction": np.asarray(tx, np.int64), "address": np.asarray(addr, np.int64)}
    gids[spec.task] = np.concatenate([np.asarray(seeds, np.int64), gids[spec.task]])
    return SimpleNamespace(
        cutoff=cutoff,
        num_seed_targets=len(seeds),
        global_node_ids_by_type=gids,
        edge_index_dict=_edges(spec.relations, gids) if edges is None else edges,
    )


def _patch_sampler(monkeypatch, *, leak=False, reverse=False):
    def _sample(store, target_node_type, seed_targets, edge_types, cutoff, **_kw):
        s = np.asarray(seed_targets, np.int64)
        so = s[::-1].copy() if reverse and s.size > 1 else s
        gids = {}
        for nt in ("transaction", "address"):
            v = np.flatnonzero((store[nt] >= 1) & (store[nt] <= cutoff)).astype(np.int64)
            v = np.append(v, 11) if leak and nt == target_node_type else v
            gids[nt] = np.concatenate([so, v[~np.isin(v, so)]]) if nt == target_node_type else v
        return SimpleNamespace(
            cutoff=cutoff,
            num_seed_targets=int(s.size),
            global_node_ids_by_type=gids,
            edge_index_dict=_edges(edge_types, gids),
        )

    monkeypatch.setattr(h, "sample_k_hop_hetero_subgraph", _sample)


def test_c0_equivalence_hgt_temporal(monkeypatch):
    _patch_sampler(monkeypatch)
    ctx, bank = _ctx(), _Bank()
    for code in ("GS_T1_C0_BASE", "GS_A1_C0_BASE", "HGT_T1_C0_BASE", "HGT_A1_C0_BASE"):
        torch.manual_seed(5)
        model, spec = m.make(code, _DEV)
        sub = _sub(spec)
        torch.manual_seed(11)
        l_m, ls_m = m.loss_for(model, ctx, bank, sub, _SEEDS, code, None, _DEV)
        torch.manual_seed(11)
        l_t, ls_t = t.loss_for(model, ctx, spec, sub, _SEEDS, _DEV)
        assert torch.equal(l_m, l_t) and torch.equal(ls_m, ls_t) and not bank.calls
        assert (
            all(
                np.array_equal(a, b)
                for a, b in zip(
                    m.exact(model, ctx, bank, code, None, _DEV), t.exact(model, ctx, spec, _DEV)
                )
            )
            and not bank.calls
        )


def test_c1_c2_counts_rng_and_tensors():
    assert len(m.codes()) == 12 and all(
        sum(p.numel() for p in m.make(c, _DEV)[0].parameters() if p.requires_grad)
        == m.analytical(c)
        for c in m.codes()
    )
    for fam, var in (("GS", "T1"), ("GS", "A1"), ("HGT", "T1"), ("HGT", "A1")):
        c0, c1, c2 = f"{fam}_{var}_C0_BASE", f"{fam}_{var}_C1_DSE", f"{fam}_{var}_C2_NOISE"
        assert m.analytical(c1) == m.analytical(c2) > m.analytical(c0)
        torch.manual_seed(42)
        s0 = torch.get_rng_state()
        m1, _ = m.make(c1, _DEV)
        r1 = torch.get_rng_state()
        torch.manual_seed(42)
        m2, _ = m.make(c2, _DEV)
        r2 = torch.get_rng_state()
        assert (
            not torch.equal(s0, r1)
            and torch.equal(r1, r2)
            and all(torch.equal(m1.state_dict()[k], m2.state_dict()[k]) for k in m1.state_dict())
        )
    ctx, bank, sub = _ctx(), _Bank(), _sub(t.specs()["T1"])
    x0, x1, x2 = (
        m.tensors(ctx, b, sub, c, s, _DEV)[0]
        for b, c, s in (
            (None, "GS_T1_C0_BASE", None),
            (bank, "GS_T1_C1_DSE", 9),
            (bank, "GS_T1_C2_NOISE", 9),
        )
    )
    assert (
        x1["transaction"].shape == (5, 24)
        and x1["address"].shape == (3, 25)
        and x2["transaction"].shape == (5, 24)
    )
    assert torch.equal(x1["transaction"][:, :18], x0["transaction"]) and not torch.equal(
        x1["transaction"][:, 18:], x2["transaction"][:, 18:]
    )
    assert [c[3] for c in bank.calls] == ["C1", "C1", "C2", "C2"]
    for b, s in ((bank, None), (None, 9)):
        pytest.raises(TypeError, m.tensors, ctx, b, sub, "GS_T1_C1_DSE", s, _DEV)


def test_future_seed_ordering_and_unknown_masks(monkeypatch):
    ctx, (model, spec) = _ctx(), m.make("HGT_T1_C0_BASE", _DEV)
    sub, bad_cnt = _sub(spec), _sub(spec)
    bad_cnt.num_seed_targets = 1
    z = np.array([[0], [0]], np.int64)
    for bad in (
        _sub(
            spec,
            tx=(5,),
            addr=(0, 1),
            edges={
                r: np.array([[2], [0]], np.int64) if r[0] == r[2] == "transaction" else z
                for r in spec.relations
            },
        ),
        _sub(
            spec,
            tx=(0,),
            addr=(0, 5),
            edges={
                r: np.array([[1], [0]], np.int64)
                if (r[0], r[2]) == ("address", "transaction")
                else z
                for r in spec.relations
            },
        ),
        _sub(
            spec,
            tx=(0, 5),
            addr=(0, 1),
            edges={
                r: np.array([[2, 3], [0, 2]], np.int64) if r[0] == r[2] == "transaction" else z
                for r in spec.relations
            },
        ),
        _sub(
            spec,
            tx=(0,),
            addr=(0, 5),
            edges={
                r: np.array([[2], [0]], np.int64)
                if r[0] == r[2] == "transaction"
                else (
                    np.array([[1], [2]], np.int64)
                    if (r[0], r[2]) == ("address", "transaction")
                    else z
                )
                for r in spec.relations
            },
        ),
    ):
        pytest.raises(ValueError, m.tensors, ctx, None, bad, "HGT_T1_C0_BASE", None, _DEV)
        pytest.raises(
            ValueError, m.loss_for, model, ctx, None, bad, _SEEDS, "HGT_T1_C0_BASE", None, _DEV
        )
    for s_obj, ids in (
        (sub, _SEEDS[::-1]),
        (_sub(spec, seeds=[4], tx=(0, 1)), [4]),
        (bad_cnt, _SEEDS),
    ):
        pytest.raises(
            ValueError, m.loss_for, model, ctx, None, s_obj, ids, "HGT_T1_C0_BASE", None, _DEV
        )
    _patch_sampler(monkeypatch)
    assert np.array_equal(
        m.exact(model, ctx, None, "HGT_T1_C0_BASE", None, _DEV)[0], np.array([6, 7, 8, 9], np.int64)
    )
    for attr, idx, val in (
        ("tx_train_labeled", 4, True),
        ("tx_val_labeled", 10, True),
        ("tx_train_labeled", 2, False),
        ("tx_val_labeled", 11, True),
    ):
        bad_ctx = _ctx()
        getattr(bad_ctx, attr)[idx] = val
        pytest.raises(
            ValueError, m.loss_for, model, bad_ctx, None, sub, _SEEDS, "HGT_T1_C0_BASE", None, _DEV
        )
        pytest.raises(ValueError, m.exact, model, bad_ctx, None, "HGT_T1_C0_BASE", None, _DEV)
    for kw in ({"leak": True}, {"reverse": True}):
        _patch_sampler(monkeypatch, **kw)
        pytest.raises(ValueError, m.exact, model, ctx, None, "HGT_T1_C0_BASE", None, _DEV)


def test_finite_loss_backward_determinism_and_save_load(monkeypatch, tmp_path):
    _patch_sampler(monkeypatch)
    ctx, bank = _ctx(), _Bank()
    for code in m.codes():
        b, sd = (None, None) if code.endswith("C0_BASE") else (bank, 13)
        torch.manual_seed(3)
        model, spec = m.make(code, _DEV)
        sub = _sub(spec)
        logits, loss = m.loss_for(model, ctx, b, sub, _SEEDS, code, sd, _DEV)
        assert (
            logits.shape == (2,)
            and torch.isfinite(logits).all()
            and loss.ndim == 0
            and torch.isfinite(loss)
        )
        model.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert (
            grads
            and all(torch.isfinite(g).all() for g in grads)
            and any(g.abs().sum() > 0 for g in grads)
        )
        if code in ("GS_T1_C0_BASE", "GS_A1_C1_DSE", "HGT_T1_C2_NOISE", "HGT_A1_C0_BASE"):
            model.eval()
            l1, ls1 = m.loss_for(model, ctx, b, sub, _SEEDS, code, sd, _DEV)
            e1 = m.exact(model, ctx, b, code, sd, _DEV)
            ckpt = tmp_path / f"{code}.pt"
            torch.save(model.state_dict(), ckpt)
            torch.manual_seed(99)
            m2, _ = m.make(code, _DEV)
            m2.load_state_dict(torch.load(ckpt, map_location=_DEV, weights_only=True))
            m2.eval()
            for mm in (model, m2):
                l_, ls_ = m.loss_for(mm, ctx, b, sub, _SEEDS, code, sd, _DEV)
                assert (
                    torch.equal(l1, l_)
                    and torch.equal(ls1, ls_)
                    and all(
                        np.array_equal(a, x)
                        for a, x in zip(e1, m.exact(mm, ctx, b, code, sd, _DEV))
                    )
                )
