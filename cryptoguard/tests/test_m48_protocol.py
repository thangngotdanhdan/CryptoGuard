"""Independent regression oracles using the repository's synthetic graph only."""

import copy

import numpy as np
import pytest
import torch
from m48_cache import design, load_cache, matrix, provenance, validate, write_cache
from m48_graph import TASKS, cohort, graph, model, prepare, transform, v, weights
from m48_neural import fit_fixture, infer, scope, verify_repr
from rgcn_v2_core import setup
from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp


def fixture():
    ds = _make_synthetic_elliptic_pp()
    for x in [
        ds.transactions.time_step,
        ds.addresses.first_seen_step,
        ds.address_time.time_step,
        *[s.time_step for s in ds.relations.values()],
    ]:
        if x is not None:
            x[x == 5] = 12
    return prepare(ds)


@pytest.fixture
def view():
    setup(42)
    return fixture()


def test_schedule():
    rows = matrix()
    assert len(rows) == len({x["op"] for x in rows}) == 42
    assert sum(x["reported"] for x in rows) == 36
    assert sum(x["stage"] == "A" for x in rows) == 14
    assert all(
        not x["depends"] or x["depends"] in [v["op"] for v in rows[:i]] for i, x in enumerate(rows)
    )


@pytest.mark.parametrize("task", TASKS)
def test_label_and_future_independence(view, task):
    net, spec = model(task, "cpu")
    net.eval()
    a = infer(view, net, spec, "P", "G", "cpu")
    b = infer(view, net, spec, "P", "G", "cpu", True)
    verify_repr(a, b, False)
    key = scope(view, task, 42, "P")
    for t in TASKS:
        _, time, y, _, _ = v.fields(view.ctx, t)
        mask = ((time >= 15) | (t != task)) & np.isin(y, [0, 1])
        y[mask] = 1 - y[mask]
        view.features["P"][t][time >= 30] += 99
    for rel, (u, w, clock) in view.edges.items():
        view.edges[rel] = (np.append(u, u[0]), np.append(w, w[0]), np.append(clock, 34))
    verify_repr(a, infer(view, net, spec, "P", "G", "cpu", True), True)
    verify_repr(a, infer(view, net, spec, "P", "G", "cpu"), True)
    assert scope(view, task, 42, "P") != key
    with pytest.raises(ValueError):
        graph(view, spec, 15, a["ids"].numpy()[:1], "P", "cpu", training=(42, 1))
    with pytest.raises(ValueError):
        infer(view, net, spec, "P", "P", "cpu")


@pytest.mark.parametrize("phase", ["P", "G"])
def test_preprocessing(phase):
    times = np.array([1, 11, 12, 15, 16, 29, 30, 34])
    raw = np.arange(16, dtype=float).reshape(8, 2)
    raw[0, 1] = np.nan
    x, p = transform(raw, times, phase, True)
    cut = 11 if phase == "P" else 29
    raw[times > cut] = 1000
    y, q = transform(raw, times, phase, True)
    assert p == q and np.array_equal(x[times <= cut], y[times <= cut])
    with pytest.raises(ValueError):
        transform(raw, times, "validation", True)


@pytest.mark.parametrize(
    "k",
    [
        "task",
        "seed",
        "train",
        "selection",
        "blocks",
        "graph",
        "feature",
        "checkpoint",
        "weights",
        "plan",
        "prefix",
    ],
)
def test_reject_contamination(view, k):
    good = provenance(view, "transaction", 42, "checkpoint", "weights", "plan")
    with pytest.raises(ValueError):
        validate(view, "transaction", 42, {**good, k: "invalid"}, good)


@pytest.mark.parametrize("task", TASKS)
def test_resume_cache_and_replay(view, tmp_path, task):
    path = tmp_path / "state"
    base, _ = fit_fixture(view, task, 42, "P", tmp_path / "direct")
    assert fit_fixture(view, task, 42, "P", path, stop=1) is None
    with pytest.raises(ValueError):
        fit_fixture(view, task, 123, "P", path)
    with pytest.raises(ValueError):
        fit_fixture(view, task, 42, "G", path)
    p, (refs, fp, audit) = fit_fixture(view, task, 42, "P", path)
    assert base["weight_sha"] == p["weight_sha"] and base["history"] == p["history"]
    assert audit["independent"]["optimal"]["flips"] == 0
    meta = provenance(view, task, 42, "abc", p["weight_sha"], "test")
    cp = tmp_path / "cache"
    pin = write_cache(cp, view, meta, refs, fp)
    cache = load_cache(cp, pin, view, task, 42, meta, meta)
    for part in ("G", "validation"):
        for arm in ("X", "Z", "XZ", "XN", "XS"):
            ids, x, n = design(view, task, 42, arm, part, cache)
            assert np.array_equal(ids, cohort(view.ctx, task, part))
            assert len(n) == x.shape[1]
    for change in [lambda a: a[::-1], lambda a: a[:-1], lambda a: np.repeat(a[0], len(a))]:
        original, z = cache["G", "native"]
        with pytest.raises(ValueError):
            design(view, task, 42, "XZ", "G", {("G", "native"): (change(original), z)})
    cp.write_bytes(cp.read_bytes()[:-1])
    with pytest.raises(ValueError):
        load_cache(cp, pin, view, task, 42, meta, meta)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        fit_fixture(view, task, 42, "P", path)


@pytest.mark.parametrize("task", TASKS)
def test_reference(view, task, tmp_path):
    p, _ = fit_fixture(view, task, 42, "G", tmp_path / "G")
    assert p["selected"] == 2 and len(p["history"]) == 1


def test_boundaries():
    from m48_evaluation import score, verify_predictions

    y = np.array([0, 1, 1, 0])
    p = np.array([0.5, 0.7, 0.5, 0.1], np.float32)
    assert score(y, p)["threshold_opt"] == 0.5
    q = p.copy()
    q[2] = np.nextafter(q[2], np.float32(0))
    with pytest.raises(ValueError):
        verify_predictions(y, p, q)
    assert verify_predictions(y, p, q, False)["fixed"]["flips"] == 1
    with pytest.raises(ValueError):
        score(y, np.full(4, np.nan))


def test_frozen_scope_and_time(view):
    task = "transaction"
    net, spec = model(task, "cpu")
    ids = cohort(view.ctx, task, "G")
    cut = 15
    with pytest.raises(ValueError):
        graph(view, spec, cut, ids[-1:], "P", "cpu")
    with pytest.raises(ValueError):
        graph(view, spec, 35, ids[:1], "P", "cpu")
    with pytest.raises(ValueError):
        infer(view, net, spec, "P", "G", "cpu")
    before = weights(net)
    ref = infer(view, net.eval(), spec, "P", "G", "cpu")
    assert before == weights(net)
    ref2 = copy.deepcopy(ref)
    ref2["z"][0, 0] += 1
    with pytest.raises(ValueError):
        verify_repr(ref, ref2, True)
    ref2["z"] = ref["z"].clone()
    ref2["ids"] = ref2["ids"].flip(0)
    with pytest.raises(ValueError):
        verify_repr(ref, ref2, False)
    net.head.weight.data.zero_()
    assert weights(net) != before


def test_labels_never_enter_representation(view):
    for t in TASKS:
        net, spec = model(t, "cpu")
        net.eval()
        seed = scope(view, t, 42, "P")
        a = infer(view, net, spec, "P", "validation", "cpu")
        for k in TASKS:
            _, clock, y, _, _ = v.fields(view.ctx, k)
            mask = (clock >= 15) & (clock <= 34) & np.isin(y, [0, 1])
            y[mask] = np.roll(y[mask], 1)
        assert scope(view, t, 42, "P") == seed
        verify_repr(a, infer(view, net, spec, "P", "validation", "cpu"), True)


def test_cross_task_and_preprocessing(view):
    for task in TASKS:
        key = scope(view, task, 42, "P")
        other = next(t for t in TASKS if t != task)
        y = v.fields(view.ctx, other)[2]
        ids = cohort(view.ctx, other, "P")
        y[ids] = 1 - y[ids]
        assert key == scope(view, task, 42, "P")
        view.features["P"][task], prior = view.features["G"][task], view.features["P"][task]
        assert key != scope(view, task, 42, "P")
        view.features["P"][task] = prior


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_independent_resume(view, tmp_path):
    from pathlib import Path

    from m445_state import gpu_lock

    with gpu_lock(Path("../build/codex-agy/gpu.lock")):
        for t in TASKS:

            def fit(name, pause=None, t=t):
                return fit_fixture(
                    view, t, 42, "P", tmp_path / (name + t), device="cuda:0", stop=pause
                )

            p, (refs, _, _) = fit("clean")
            assert fit("restart", 1) is None
            q, (again, _, _) = fit("restart")
            assert p["history"] == q["history"] and p["weight_sha"] == q["weight_sha"]
            for k in refs:
                verify_repr(refs[k], again[k], True)


def test_train_selection_and_cross_task_injection(view):
    for task in TASKS:
        other = next(t for t in TASKS if t != task)
        net, spec = model(task, "cpu")
        net.eval()
        a = infer(view, net, spec, "P", "G", "cpu")
        ids = cohort(view.ctx, task, "select")
        with pytest.raises(ValueError):
            graph(view, spec, 12, ids, "P", "cpu", training=(42, 1))
        with pytest.raises(ValueError):
            infer(view, net, model(other, "cpu")[1], "P", "G", "cpu")
        net.train()
        with pytest.raises(ValueError):
            infer(view, net, spec, "P", "G", "cpu")
        net.eval()
        ids = cohort(view.ctx, task, "validation")
        with pytest.raises(ValueError):
            graph(view, spec, 30, ids[:1], "G", "cpu", training=(42, 1))
        with pytest.raises(ValueError):
            graph(view, spec, 30, ids[:1], "P", "cpu", training=(42, 1))
        q = copy.deepcopy(a)
        q["z"][0, 0] = torch.nan
        with pytest.raises(ValueError):
            verify_repr(a, q, False)


def test_shifted_future_raw_and_edges():
    from test_heterogeneous_graphsage import _make_synthetic_elliptic_pp

    a = prepare(_make_synthetic_elliptic_pp())
    b = prepare(
        _make_synthetic_elliptic_pp(
            mutate_val_test_tx_features=True, extra_future_edges_on_past_nodes=True
        )
    )
    setup(42)
    for task in TASKS:
        net, spec = model(task, "cpu")
        net.eval()
        verify_repr(
            infer(a, net, spec, "P", "G", "cpu"), infer(b, net, spec, "P", "G", "cpu"), True
        )
        for arm in ("X", "XN", "XS"):
            _, x, names = design(a, task, 42, arm, "G")
            _, y, other = design(b, task, 42, arm, "G")
            assert names == other and np.array_equal(x, y)


def test_structural_oracle(view):
    from m48_cache import structure
    from m48_graph import incidences

    for task in TASKS:
        ids = cohort(view.ctx, task, "G")
        clock = v.fields(view.ctx, task)[1]
        manual = []
        for n in ids:
            vals = {"in": [], "out": []}
            for k, target, peer, edge_time in incidences(view, task):
                vals[k].extend(peer[(target == n) & (edge_time <= clock[n])])
            manual.append([len(vals[k]) for k in vals] + [len(set(vals[k])) for k in vals])
        np.testing.assert_allclose(structure(view, task, ids), np.log1p(manual), atol=1e-6)
