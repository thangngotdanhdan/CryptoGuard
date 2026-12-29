import copy
import sqlite3

import numpy as np
import pytest
import torch
from m445_core import TASKS, WEIGHTS, gradient_pair, masked, objective, schedule
from m445_fit import factory, fit_fixture, selection
from m445_review import batch, c0, cohorts, compare, exact, guard, v
from m445_state import Ledger, gpu_lock, restore
from rgcn_v2_core import setup
from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp


@pytest.fixture(autouse=True)
def seed():
    setup(42)


def make(**kw):
    return c0.h.prepare_hetero_context(
        dataset_override=_make_synthetic_elliptic_pp(**kw), include_projected_addr_control=False
    )


@pytest.fixture(scope="module")
def ctx():
    return make()


@pytest.mark.parametrize("arm", WEIGHTS)
def test_gradient(arm):
    z = torch.tensor([0.2, 0.1, -0.7, 0.3], dtype=torch.double, requires_grad=True)
    y = torch.tensor([0, 1, -1, 0])
    a = masked(z, y, torch.tensor([True, True, True, False]))
    b = masked(z, 1 - y, torch.tensor([True, True, False, False]))
    losses = dict(zip(TASKS, (a, b)))
    before = torch.get_rng_state()
    d = gradient_pair(losses, [z])
    assert d["conflict"] and z.grad is None and torch.equal(before, torch.get_rng_state())
    w, u = WEIGHTS[arm]
    objective(losses, (w, u)).backward()
    torch.testing.assert_close(
        z.grad[:2], (w * (z[:2].sigmoid() - y[:2]) + u * (z[:2].sigmoid() - 1 + y[:2])) / 2
    )
    assert not z.grad[2:].any()
    assert masked(z, y, torch.zeros_like(y, dtype=torch.bool)) is None
    assert objective({}, (w, u)) is None
    assert objective({TASKS[0]: a}, (0.5, 0.5)) == a / 2


def test_undefined():
    x, y = torch.tensor(2.0, requires_grad=True), torch.tensor(3.0, requires_grad=True)
    for b in [x * 0, y, None]:
        assert gradient_pair(dict(zip(TASKS, (x, b))), [x, y])["cosine"] is None


def test_capacity(ctx):
    model = factory()
    assert sum(p.numel() for p in model.parameters()) == 52034
    assert sum(p.numel() for p in model.shared()) == 27200
    for t in TASKS:
        ids = cohorts(ctx)[t][5]
        x, e, _ = batch(ctx, t, 5, ids, 42, 1, "cpu")
        model.zero_grad(set_to_none=True)
        model.eval()
        z = model(x, e, t)
        assert torch.equal(z, model(x, {r: i.flip(1) for r, i in e.items()})[t])
        z.sum().backward()
        assert sum(p.numel() for p in model.parameters() if p.grad is not None) == 39617
        other = next(q for q in TASKS if q != t)
        assert all(p.grad is None for p in model.heads[other].parameters())


def test_matched_schedule(ctx):
    g = cohorts(ctx)
    for t in TASKS:
        a = schedule(g, 42, 1, 7)
        b = schedule({s: g[s] if s == t else {} for s in TASKS}, 42, 1, 7)
        for x, y in zip(a, b, strict=True):
            assert [(c, i.tolist()) for c, i in x[t]] == [(c, i.tolist()) for c, i in y[t]]
        chunks = [np.concatenate([ids for _, ids in s[t]]) for s in a]
        ids = np.concatenate(chunks)
        assert np.array_equal(np.sort(ids), np.flatnonzero(v.fields(ctx, t)[3]))
        assert np.isclose(np.mean([7 / len(ids) * np.sum(i**2) for i in chunks]), np.mean(ids**2))
        assert max(map(len, chunks)) - min(map(len, chunks)) <= 1


@pytest.mark.parametrize("t", TASKS)
def test_leakage(ctx, t):
    ids = cohorts(ctx)[t][5]
    x, e, _ = batch(ctx, t, 5, ids, 42, 1, "cpu")
    for mutant in (
        make(mutate_addr_labels=True, mutate_tx_labels=True),
        make(mutate_val_test_tx_features=True, extra_future_edges_on_past_nodes=True),
    ):
        x2, e2, _ = batch(mutant, t, 5, ids, 42, 1, "cpu")
        assert all(torch.equal(x[k], x2[k]) for k in x)
        assert all(torch.equal(e[k], e2[k]) for k in e)
    for c in (6, 30, 35):
        with pytest.raises(ValueError):
            guard(ctx, t, c, ids, True)
    _, clock, _, _, va = v.fields(ctx, t)
    val = np.flatnonzero(va)
    with pytest.raises(ValueError):
        batch(ctx, t, 5, val[:1], 42, 1, "cpu")
    with pytest.raises(ValueError):
        guard(ctx, t, int(clock[val[0]]), np.repeat(val[0], 2), False)
    damaged = copy.deepcopy(ctx)
    csr = next(s for rel, s in damaged.store.relations.items() if rel[2] == t and len(s.edge_ts))
    bad = csr.edge_ts.copy()
    bad[0] = 35
    object.__setattr__(csr, "edge_ts", bad)
    with pytest.raises(ValueError):
        v.inventory(damaged)
    changed = copy.deepcopy(ctx)
    for task in TASKS:
        features = changed.x_dict_for_variant(c0._get_spec("T1"))[task]
        features[v.fields(changed, task)[1] > 5] = 999.0
    assert all(torch.equal(z, batch(changed, t, 5, ids, 42, 1, "cpu")[0][k]) for k, z in x.items())
    with pytest.raises(ValueError):
        guard(ctx, t, 5, np.flatnonzero(v.fields(ctx, t)[2] == -1)[:1], True)


def test_checkpoint(tmp_path, ctx):
    p = tmp_path / "trial"

    def fit(path, **kw):
        return fit_fixture(ctx, "MT-EQUAL", 42, path, "test", **kw)

    ref = fit(tmp_path / "baseline", diagnose=False)
    assert fit(p, stop_after=2) is None
    resumed = fit(p, resume=True)
    assert ref["history"] == resumed["history"]
    assert all(torch.equal(z, resumed["state"][k]) for k, z in ref["state"].items())
    for t in TASKS:
        assert resumed["audit"][t]["independent"]["optimal"]["flips"] == 0
        assert resumed["audit"][t]["reload_2"]["max_probability_error"] == 0
    with pytest.raises(ValueError):
        fit(p)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        restore(p, None, None, "test")


def test_lock_and_ledger(tmp_path):
    p = tmp_path / "lock"
    with gpu_lock(p), pytest.raises(OSError), gpu_lock(p):
        pass
    with gpu_lock(p):
        pass
    ledger = Ledger(tmp_path / "runs")
    ledger.claim("a", "pin")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.claim("a", "pin")
    ledger.transition("a", "running", "interrupted", "pin")
    with pytest.raises(ValueError):
        ledger.claim("a", "wrong", True)
    ledger.claim("a", "pin", True)
    ledger.transition("a", "running", "done", "pin")
    with pytest.raises(ValueError):
        ledger.claim("a", "pin", True)
    ledger.db.close()


def test_metric_rejection(ctx):
    net = factory()
    saved = exact(ctx, net, TASKS[0])
    for k in ("ids", "logits", "labels", "probabilities"):
        other = copy.deepcopy(saved)
        other[k][0] += 1
        with pytest.raises(ValueError):
            compare(saved, other, "native")
    assert selection("MT-TX75", {"transaction": 0.2, "address": 0.8}) == 0.5


def test_statistical_controls():
    from m445_analysis import aggregate, paired, pareto
    from m445_supervisor import eligible, matrix

    assert paired([-1.0, -2.0, 1.0], [-1.0, -2.0, 1.0])["direction"] == "negative"
    assert paired([1.0, 2.0, 3.0], [-0.1, 2.0, 3.0])["direction"] == "inconclusive"
    assert paired([1.0, 2.0, 3.0], None)["direction"] == "inconclusive"
    assert pareto([-0.5, 1]) == "trade-off"
    pilots = {x["id"]: True for x in matrix()[:5]}
    assert eligible(pilots) is None and eligible(pilots, True) == "MT-TX-123"
    with pytest.raises(ValueError):
        eligible({"bogus": True})
    sample = []
    for r in matrix():
        ap = {t: 0.5 if "75" in r["arm"] else 0.4 for t in TASKS}
        sample.append({**r, "ap": ap, "fp64": ap, "seconds": 1.0, "verified": True})
    assert len(aggregate(sample)) == 10
    with pytest.raises(ValueError):
        aggregate(sample[:-1])


def test_supervisor(ctx, tmp_path):
    from m445_supervisor import supervise_fixture

    assert supervise_fixture(ctx, tmp_path, "MT-TX", 42, "fixture", stop_after=1) is None
    receipt = supervise_fixture(ctx, tmp_path, "MT-TX", 42, "fixture", resume=True)
    assert (
        receipt["summary"]["updates"] == 6
        and receipt["summary"]["transaction"]["exposures"] == 2 * ctx.tx_train_labeled.sum()
    )
    with pytest.raises(sqlite3.IntegrityError):
        supervise_fixture(ctx, tmp_path, "MT-TX", 42, "fixture")


@pytest.mark.parametrize("arm", list(WEIGHTS)[1:])
def test_replays(ctx, tmp_path, arm):
    result = fit_fixture(ctx, arm, 123, tmp_path / "run", "fixture", epochs=1)
    assert set(result["archive"]) == {t for t, w in zip(TASKS, WEIGHTS[arm], strict=True) if w}
    for t in result["archive"]:
        assert result["audit"][t]["reload_2"]["optimal"]["flips"] == 0
