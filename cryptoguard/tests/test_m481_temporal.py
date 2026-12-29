"""Synthetic chronology and reuse checks without fitting."""

import numpy as np
import pytest
import torch
from m48_graph import v
from m481_temporal import FOLDS, TASKS, batches, factory, ids, infer, inputs, prefix, stack, weights
from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp


def data(**kw):
    ds = _make_synthetic_elliptic_pp(**kw)
    for x in [
        ds.transactions.time_step,
        ds.addresses.first_seen_step,
        ds.addresses.last_seen_step,
        ds.address_time.time_step,
        *[s.time_step for s in ds.relations.values()],
    ]:
        if x is not None:
            orig = x.copy()
            for a, b in [(29, 20), (30, 25), (33, 30)]:
                x[orig == a] = b
    return inputs(ds)


@pytest.mark.parametrize("t", TASKS)
def test_window_contract(t):
    w = data()
    seq = []
    for i, (end, lo, hi) in enumerate(FOLDS, 1):
        tr = ids(w, t, 1, end)
        gen = ids(w, t, lo, hi)
        assert len(tr) and len(gen) and not set(tr) & set(gen)
        seq.extend(gen)
        assert sorted(np.concatenate([a for _, a in batches(w, t, end, 42, 7)])) == sorted(tr)
        prefix(w, end)
        net, spec = factory(t, "sage", 42, "cpu")
        with pytest.raises(ValueError):
            infer(w, t, end, net.eval(), spec, "cpu", max(1, i - 1) if i > 1 else 0)
        clock = v.fields(w.ctx, t)[1]
        other = w.raw[t].copy()
        before = w.features[end][t][tr].copy()
        w.raw[t][clock > end] += 55
        prefix(w, end)
        np.testing.assert_array_equal(w.features[end][t][tr], before)
        w.raw[t] = other
    np.testing.assert_array_equal(ids(w, t, 15, 34), seq)
    with pytest.raises(ValueError):
        ids(w, t, 30, 35)
    with pytest.raises(ValueError):
        prefix(w, 15)


@pytest.mark.parametrize("t", TASKS)
@pytest.mark.parametrize("kind", ["sage", "mlp"])
def test_future_and_frozen(t, kind, tmp_path):
    w = data()
    u = data(extra_future_edges_on_past_nodes=True, mutate_val_test_tx_features=True)
    for z in [u, w]:
        prefix(z, 14)
    net, spec = factory(t, kind, 42, "cpu")
    net.eval()
    pin = weights(net)
    early = infer(w, t, 14, net, spec, "cpu", 1)
    if kind == "sage":
        late = infer(w, t, 14, net, spec, "cpu", 4)
        assert set(early["ids"].tolist()).isdisjoint(late["ids"].tolist())
    else:
        with pytest.raises(ValueError):
            infer(w, t, 14, net, spec, "cpu", 4)
    alt = infer(u, t, 14, net, spec, "cpu", 1)
    assert torch.equal(early["logits"], alt["logits"]) and weights(net) == pin


@pytest.mark.parametrize("task", TASKS)
def test_stack_alignment(task):
    w = data()
    blocks = {}
    pins = {i: str(i) * 64 for i in range(1, 5)}
    for i, (_, lo, hi) in enumerate(FOLDS, 1):
        ix = ids(w, task, lo, hi)
        blocks[i] = (task, 42, "sage", i, pins[i], ix, np.arange(len(ix), dtype=np.float32))
    for val in [False, True]:
        selected = {i: b for i, b in blocks.items() if (i == 4) == val}
        d = stack(w, task, 42, "D", selected, pins, val)
        e = stack(w, task, 42, "E", selected, pins, val)
        np.testing.assert_array_equal(d[0], e[0])
        np.testing.assert_array_equal(d[1][:, 0], e[1][:, -1])
        with pytest.raises(ValueError):
            stack(w, task, 123, "D", selected, pins, val)
        with pytest.raises(ValueError):
            stack(w, task, 42, "H", selected, pins, val)
        frozen = {i: (task, 42, "sage", 1, pins[1], *b[-2:]) for i, b in selected.items()}
        stack(w, task, 42, "H", frozen, pins, val)
