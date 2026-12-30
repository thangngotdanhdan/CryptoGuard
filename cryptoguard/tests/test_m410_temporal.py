"""Negative controls use generated observations only."""

import numpy as np
import pytest
import torch
from m410_history import shuffle, validate
from m410_model import ARMS, Context, gains, graph, logits, loss
from m481_temporal import TASKS, factory, h, ids, prefix, v
from test_m481_temporal import data


def test_hand():
    g = gains(torch.tensor([0, 1, 4, 8, 100000]), torch.float64)
    np.testing.assert_allclose(g.numpy(), [1, 1 + 2 ** (-0.25), 1.5, 1.25, 1])
    with pytest.raises(ValueError):
        gains(torch.tensor([-1]), torch.float64)
    a = np.arange(16)
    d = np.ones((16, 2), int)
    s = shuffle(a, d, 16, 42)
    assert not np.array_equal(s, a)
    np.testing.assert_array_equal(np.sort(s), a)
    assert not np.array_equal(shuffle(a, d, 16, 123), s)


def test_clocks():
    w = data()
    validate(w)
    for rel in [h.REL_ADDR_INPUT_TO_TX, h.REL_TX_REV_INPUT_TO_ADDR]:
        bad = data()
        u, d, t = bad.edges[rel]
        a = t.copy()
        a[0] = 35
        bad.edges[rel] = (u, d, a)
        with pytest.raises(ValueError):
            validate(bad)
    a = Context(w, 42)
    with pytest.raises(ValueError):
        a.select(30, np.array([0]), 42, "T1")
    with pytest.raises(ValueError):
        a.select(1, np.array([0]), 123, "T1")
    with pytest.raises(ValueError):
        ids(w, "address", 34, 35)


@pytest.mark.parametrize("task", TASKS)
def test_propagation(task):
    w = data()
    prefix(w, 29)
    a = Context(w, 42, 34)
    b = Context(w, 42, 34, True)
    assert a.pin == b.pin
    net, spec = factory(task, "sage", 42, "cpu")
    net.eval()
    iv = ids(w, task, 30, 34)
    with pytest.raises(ValueError):
        loss(a, net, spec, 42, "T1", 30, iv, "cpu", 1)
    ix = ids(w, task, 1, 29)
    clock, _y = v.fields(w.ctx, task)[1:3]
    found = False
    for c in np.unique(clock[ix]):
        q = ix[clock[ix] == c]
        x, e, pos, _ad = graph(w, spec, int(c), q, 29, "cpu")
        ref = net(x, e)[pos]
        for arm in ARMS:
            p = logits(a, net, spec, 42, arm, int(c), q, "cpu")
            z = logits(b, net, spec, 42, arm, int(c), q, "cpu")
            assert torch.equal(p, z)
            if arm == "T0":
                assert torch.equal(p, ref)
            if arm == "T1" and not torch.equal(p, ref):
                found = True
        with pytest.raises(ValueError):
            graph(w, spec, int(c) - 1, q, 29, "cpu")
    assert found


@pytest.mark.parametrize("task", TASKS)
def test_prefix_invariance(task):
    w = data()
    future = data(extra_future_edges_on_past_nodes=True)
    for k in TASKS:
        future.raw[k][v.fields(future.ctx, k)[1] > 29] += 55
    for obj in [w, future]:
        prefix(obj, 29)
    a, b = [Context(obj, 42) for obj in (w, future)]
    assert a.pin == b.pin
    net, spec = factory(task, "sage", 42, "cpu")
    net.eval()
    ix = ids(w, task, 1, 29)
    clock, y = v.fields(w.ctx, task)[1:3]
    for c in np.unique(clock[ix]):
        q = ix[clock[ix] == c]
        for arm in ARMS:
            p = logits(a, net, spec, 42, arm, int(c), q, "cpu")
            z = logits(b, net, spec, 42, arm, int(c), q, "cpu")
            assert torch.equal(p, z)
    q = ix[clock[ix] == clock[ix][-1]]
    net.train()
    c = int(clock[ix][-1])
    torch.manual_seed(42)
    before = loss(a, net, spec, 42, "T1", c, q, "cpu", 1)
    y[clock >= 30] = 1 - y[clock >= 30]
    torch.manual_seed(42)
    assert torch.equal(before, loss(a, net, spec, 42, "T1", c, q, "cpu", 1))
    y[q[0]] = -1
    with pytest.raises(ValueError):
        loss(a, net, spec, 42, "T1", c, q, "cpu", 1)


def test_multi_hop_and_degree():
    w = data()
    prefix(w, 29)
    q = ids(w, "address", 1, 29)
    c = int(v.fields(w.ctx, "address")[1][q[0]])
    ix = q[:1]
    net, spec = factory("address", "sage", 42, "cpu")
    net.eval()
    a = Context(w, 42)
    p = logits(a, net, spec, 42, "T2", c, ix, "cpu")
    r = h.REL_ADDR_INPUT_TO_TX
    u, z, t = w.edges[r]
    w.edges[r] = (np.append(u, u[0]), np.append(z, z[0]), np.append(t, c + 1))
    with pytest.raises(ValueError):
        Context(w, 42)
    w.edges[r] = (u, z, t)
    # A future source cannot be forced into a past snapshot.
    late = np.flatnonzero(v.fields(w.ctx, "address")[1] > c)
    with pytest.raises(ValueError):
        a.select(c, late[:1], 42, "T1")
    assert torch.equal(p, logits(a, net, spec, 42, "T2", c, ix, "cpu"))


def test_detect_injected_degree_and_second_hop(monkeypatch):
    import m410_model as model

    w = data()
    prefix(w, 29)
    c = next(i for i in range(1, 30) if len(model.activity(w, i)[0]))
    active, _, _degree = model.activity(w, c)
    assert len(active)
    # A separate reverse-edge census must reject an all-time degree added at the first step.
    original = model.activity

    def contaminated(obj, step):
        a, g, d = original(obj, step)
        if step == c:
            d[0, 0] += 1
        return a, g, d

    monkeypatch.setattr(model, "activity", contaminated)
    with pytest.raises(ValueError):
        model.Context(w, 42, 29, True)
    monkeypatch.setattr(model, "activity", original)
    _, spec = factory("address", "sage", 42, "cpu")
    q = ids(w, "address", 1, 29)[:1]
    c = int(v.fields(w.ctx, "address")[1][q[0]])
    real = model.scan

    def injected(*args):
        nodes, pairs = real(*args)
        nodes["address"] = np.union1d(
            nodes["address"], np.flatnonzero(v.fields(w.ctx, "address")[1] > c)[:1]
        )
        return nodes, pairs

    monkeypatch.setattr(model, "scan", injected)
    with pytest.raises(ValueError, match="future features"):
        model.graph(w, spec, c, q, 29, "cpu", True)
