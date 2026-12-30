import numpy as np
import pytest
import torch
from m410_math import address_groups, group_stats, paired, weighted
from m410_model import ARMS, propagate
from m481_temporal import SEEDS, TASKS, factory, h, ids
from test_m481_temporal import data


@pytest.mark.parametrize("device", ["cpu"])
def test_reference(device):
    x = torch.tensor([[2.0], [6.0], [7.0]], device=device, dtype=torch.double, requires_grad=True)
    dst = torch.tensor([0, 0, 1], device=device)
    age = torch.tensor([0, 2, 100000], device=device)

    def fn(x):
        return weighted(x, dst, age, 3, np.log(2))

    assert torch.autograd.gradcheck(fn, (x,))
    np.testing.assert_allclose(fn(x).detach().cpu().flatten(), [2.8, 7, 0])
    assert torch.equal(fn(x), weighted(x.flip(0), dst.flip(0), age.flip(0) + 100000, 3, np.log(2)))
    assert torch.equal(weighted(x, dst, age, 3, 0), weighted(x, dst, age * 0, 3, 10000))
    assert torch.isfinite(weighted(x, dst, age, 3, 1e100)).all()
    with pytest.raises(ValueError):
        weighted(x, dst, age - 1, 3, 1)


@pytest.mark.parametrize("task", TASKS)
def test_path(task):
    net, spec = factory(task, "sage", 42, "cpu")
    net.double().eval()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.input_projs["address"].weight[0, 0] = 1
        net.head.weight[0, 0] = 1
        for layer in net.layers:
            for lin in layer.rel_lins.values():
                lin.weight[0, 0] = 1
        if task == "transaction":
            net.layers[0].root_lins["address"].weight[0, 0] = 1
            net.layers[1].root_lins["transaction"].weight[0, 0] = 1
    x = {
        "address": torch.zeros((3, 19), dtype=torch.double),
        "transaction": torch.zeros((2, 18), dtype=torch.double),
    }
    x["address"][:, 0] = torch.tensor([2, 4, 0])
    e = {r: torch.empty((2, 0), dtype=torch.long) for r in spec.relations}
    e[h.REL_ADDR_INPUT_TO_TX] = torch.tensor([[0, 1], [0, 0]])
    e[h.REL_TX_REV_INPUT_TO_ADDR] = torch.tensor([[0, 0], [0, 1]])
    gate = torch.tensor([1.0, 1.5, 1.0], dtype=torch.double, requires_grad=True)

    def fn(g):
        return propagate(net, x, e, g)

    assert torch.autograd.gradcheck(fn, (gate,))
    assert fn(gate)[0] == (4 if task == "address" else 8)
    assert fn(gate)[-1] == 0
    assert fn(gate.detach() * 0 + 1)[0] == (3 if task == "address" else 6)


def test_diagnostics():
    y = np.array([0, 1, 1, 0, 1, 1])
    x = np.array([0, 0, 0, 1, 1, 2])[:, None]
    p = np.array([0.5, 0.5, 1, 0.9, 0.1, 0.3])
    r = group_stats(x, y, p)
    assert (
        r["pairs"] == 3 and r["concordance"] == 0.5 and r["macro"] == 0.375 and r["excluded"] == 1
    )
    assert group_stats(x, y * 0, p)["concordance"] is None
    assert (
        len(
            paired(
                [
                    {"task": t, "seed": seed, "arm": arm, "ap": 0.5}
                    for t in TASKS
                    for seed in SEEDS
                    for arm in ARMS
                ]
            )
        )
        == 4
    )
    w = data()
    ix = ids(w, "address", 30, 34)
    from m481_temporal import v

    assert address_groups(w, ix, v.fields(w.ctx, "address")[2][ix], np.zeros(len(ix)))["pooled"][
        "n"
    ] == len(ix)


def test_calibration():
    from m410_math import ece

    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0
    assert ece(np.array([0, 1]), np.array([1.0, 0.0])) == 1
