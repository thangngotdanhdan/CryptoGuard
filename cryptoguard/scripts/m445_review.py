"""Independent temporal and numerical checks. Never dispatch a fit."""

import copy

import m444_model as c0
import numpy as np
import rgcn_temporal as temporal
import torch
import verify_m441 as v
from rgcn_v2_core import boundary, threshold
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

TASKS = ("transaction", "address")
VAR = dict(zip(TASKS, ("T1", "A1"), strict=True))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cohorts(ctx):
    result = {}
    for task in TASKS:
        _, clock, y, tr, va = v.fields(ctx, task)
        known = np.isin(y, [0, 1])
        require(np.array_equal(tr, known & (clock >= 1) & (clock <= 29)), "training mask")
        require(np.array_equal(va, known & (clock >= 30) & (clock <= 34)), "validation mask")
        result[task] = {
            c: np.flatnonzero(tr & (clock == c)) for c in range(1, 30) if (tr & (clock == c)).any()
        }
    return result


def guard(ctx, task, c, ids, train):
    _, clock, y, tr, va = v.fields(ctx, task)
    require(1 <= c <= 29 if train else 30 <= c <= 34, "cutoff")
    require(
        ids.ndim == 1
        and ids.dtype == np.int64
        and len(ids) > 0
        and (ids >= 0).all()
        and (ids < len(clock)).all()
        and len(np.unique(ids)) == len(ids),
        "identity",
    )
    require(
        (clock[ids] == c).all()
        and (tr if train else va)[ids].all()
        and np.isin(y[ids], [0, 1]).all(),
        "eligibility",
    )
    if not train:
        require(np.array_equal(ids, np.flatnonzero(va & (clock == c))), "validation order")


def batch(ctx, task, c, ids, seed, epoch, device):
    guard(ctx, task, c, ids, True)
    spec = c0._get_spec(VAR[task])
    sub = temporal.sample(ctx, spec, c, ids, seed, epoch)
    x, e = c0.tensors(ctx, None, sub, "GS_" + VAR[task] + "_C0_BASE", seed, device)
    return x, e, torch.as_tensor(v.fields(ctx, task)[2][ids], device=device, dtype=torch.float32)


def scan(ctx, inventory, spec, c, ids):
    """Two reverse dependency passes using a full edge scan, independent of the CSR sampler."""
    picked = {t: np.zeros(len(v.fields(ctx, t)[1]), bool) for t in TASKS}
    picked[spec.task][ids] = True
    for _ in range(2):
        before = {t: m.copy() for t, m in picked.items()}
        pairs = {}
        for rel in spec.relations:
            src, _, dst = rel
            u, w, time = inventory[rel]
            keep = before[dst][w] & (time <= c)
            pairs[rel] = (u[keep], w[keep])
            picked[src][u[keep]] = True
    nodes = {t: np.flatnonzero(m) for t, m in picked.items()}
    for t, idx in nodes.items():
        steps = v.fields(ctx, t)[1][idx]
        require(((steps >= 1) & (steps <= c)).all(), "future node")
    return nodes, pairs


def validation_graph(ctx, task, c, ids, device, inventory=None, dtype=torch.float32):
    guard(ctx, task, c, ids, False)
    spec = c0._get_spec(VAR[task])
    if inventory is None:
        sub = c0.h.sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=task,
            seed_targets=ids,
            edge_types=spec.relations,
            cutoff=c,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
            temporal_mode="cumulative_prefix",
            seed=0,
            epoch=0,
        )
        require(sub.cutoff == c, "prefix")
        c0._validate_seed_prefix(sub, task, ids)
        x, e = c0.tensors(ctx, None, sub, "GS_" + VAR[task] + "_C0_BASE", 42, device)
        inverse = {}
        for t, z in x.items():
            gids = sub.global_node_ids_by_type[t]
            require(len(np.unique(gids)) == len(gids), "duplicate node")
            order = torch.tensor(np.argsort(gids), device=device, dtype=torch.long)
            x[t] = z.index_select(0, order).to(dtype)
            inverse[t] = torch.argsort(order)
        edges = {
            r: torch.stack([inverse[r[0]][idx[0]], inverse[r[2]][idx[1]]]) for r, idx in e.items()
        }
        return x, edges, inverse[task][: len(ids)]
    nodes, pairs = scan(ctx, inventory, spec, c, ids)
    x = {
        t: torch.as_tensor(z[nodes[t]], device=device, dtype=dtype)
        for t, z in ctx.x_dict_for_variant(spec).items()
    }
    e = {
        r: torch.as_tensor(
            np.stack([np.searchsorted(nodes[r[0]], u), np.searchsorted(nodes[r[2]], w)]),
            device=device,
        )
        for r, (u, w) in pairs.items()
    }
    return x, e, torch.as_tensor(np.searchsorted(nodes[task], ids), device=device)


@torch.no_grad()
def exact(ctx, model, task, inventory=None):
    p = next(model.parameters())
    model.eval()
    _, clock, labels, _, va = v.fields(ctx, task)
    ids = np.flatnonzero(va)
    require(len(ids) > 0 and np.isin(clock[ids], range(30, 35)).all(), "validation steps")
    out = torch.full((len(ids),), float("nan"), dtype=p.dtype)
    for c in range(30, 35):
        sel = np.flatnonzero(clock[ids] == c)
        if not len(sel):
            continue
        x, e, pos = validation_graph(ctx, task, c, ids[sel], p.device, inventory, p.dtype)
        out[sel] = model(x, e, task)[pos].cpu()
    require(torch.isfinite(out).all(), "finite logits")
    return {
        "ids": torch.from_numpy(ids),
        "labels": torch.tensor(labels[ids]),
        "logits": out,
        "probabilities": out.sigmoid(),
    }


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    require(np.unique(y).tolist() == [0, 1], "two classes")
    t = threshold(y, p)
    d = p >= t
    return {
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1_05": float(f1_score(y, p >= 0.5)),
        "f1_opt": float(f1_score(y, d)),
        "precision_opt": float(precision_score(y, d)),
        "recall_opt": float(recall_score(y, d)),
        "mcc_opt": float(matthews_corrcoef(y, d)),
        "threshold_opt": t,
        "brier": float(np.mean((y - p) ** 2)),
    }


def compare(saved, other, mode):
    require(mode in ("native", "independent", "fp64"), "mode")
    for k in ("ids", "labels"):
        require(
            saved[k].dtype == other[k].dtype and torch.equal(saved[k], other[k]), "target identity"
        )
    if mode == "native":
        for k in ("logits", "probabilities"):
            require(
                torch.equal(saved[k].view(torch.uint8), other[k].view(torch.uint8)), "native bytes"
            )
    y = saved["labels"].numpy()
    p, q = [z["probabilities"].double().numpy() for z in (saved, other)]
    a = metrics(y, p)
    b = v.score(y, q)
    b["brier"] = float(np.mean((q - y) ** 2))
    err = float(np.max(np.abs(p - q)))
    drift = max(abs(a[k] - b[k]) for k in a)
    report = {
        "max_probability_error": err,
        "max_metric_error": float(drift),
        "metrics": b,
        "threshold_drift": float(b["threshold_opt"] - a["threshold_opt"]),
    }
    for key, t in [("fixed", 0.5), ("optimal", a["threshold_opt"])]:
        flips = int(np.sum((p >= t) != (q >= t)))
        report[key] = {
            "flips": flips,
            "boundary": boundary(y, q, t),
            "adjacent_changes": [
                int(np.sum((q >= t) != (q >= np.nextafter(dt(t), dt(dest)))))
                for dt in (np.float32, np.float64)
                for dest in (-np.inf, np.inf)
            ],
        }
        if mode != "fp64":
            require(flips == 0 and np.array_equal(p == t, q == t), "native decisions or ties")
    if mode != "fp64":
        require(err <= 1e-5 and drift <= 1e-10, "native tolerance")
    return report


def audit(ctx, factory, state, archives, device):
    inventory = v.inventory(ctx)
    reports = {}
    for i in range(3):
        net = factory().to(device)
        net.load_state_dict(state(), strict=True)
        for t, ref in archives.items():
            reports.setdefault(t, {})[f"reload_{i}"] = compare(ref, exact(ctx, net, t), "native")
    fp = copy.deepcopy(net).cpu().double()
    for t, ref in archives.items():
        reports[t]["independent"] = compare(ref, exact(ctx, net, t, inventory), "independent")
        reports[t]["fp64"] = compare(ref, exact(ctx, fp, t, inventory), "fp64")
    return reports
