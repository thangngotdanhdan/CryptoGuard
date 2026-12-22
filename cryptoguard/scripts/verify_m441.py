"""Validation and temporal controls extracted for public use. Excludes private audit orchestration."""

import numpy as np
import run_heterogeneous_graphsage as r
import torch
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEVICE = torch.device("cuda")
T, A = "transaction", "address"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def score(y, p):
    """Exhaustive distinct thresholds, largest within 1e-12 of the maximum."""
    order = np.argsort(-p, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    f = 2 * np.cumsum(y[order])[end] / (1 + end + y.sum())
    threshold = p[order[end[np.flatnonzero(f >= f.max() - 1e-12)[0]]]]
    pred = p >= threshold
    return {
        "ap": ap(y, p),
        "roc_auc": roc_auc_score(y, p),
        "f1_05": f1_score(y, p >= 0.5),
        "f1_opt": f1_score(y, pred),
        "precision_opt": precision_score(y, pred),
        "recall_opt": recall_score(y, pred),
        "mcc_opt": matthews_corrcoef(y, pred),
        "threshold_opt": threshold,
    }


def fields(ctx, nt):
    if nt == T:
        return ctx.tx_ids, ctx.tx_steps, ctx.y_tx, ctx.tx_train_labeled, ctx.tx_val_labeled
    return (
        ctx.addr_ids,
        ctx.addr_first_step,
        ctx.y_addr,
        ctx.addr_train_labeled,
        ctx.addr_val_labeled,
    )


def inventory(ctx):
    """Expand destination CSR and verify time against node availability."""
    edges = {}
    for et, csr in ctx.store.relations.items():
        u = csr.src_neighbors
        v = np.repeat(np.arange(csr.num_dst, dtype=np.int32), np.diff(csr.indptr))
        ts = csr.edge_ts
        a = fields(ctx, et[0])[1][u]
        b = fields(ctx, et[2])[1][v]
        check(((a >= 1) & (b >= 1) & (a <= ts) & (b <= ts) & (ts <= 34)).all(), str(et))
        if T in (et[0], et[2]):
            check(np.array_equal(ts, a if et[0] == T else b), "transaction clock")
        edges[et] = (u, v, ts)
    return edges


def full(ctx, edges, spec, model, c, targets, snapshot=False):
    """Scan every timestamped edge twice. Retain just rows that can influence targets."""
    # No production sampler, frontier cache or CSR binary search in this reference.
    selected = {nt: np.zeros(len(fields(ctx, nt)[1]), bool) for nt in (A, T)}
    selected[spec.task][targets] = True
    chosen = {}
    for _ in range(2):
        prev = {nt: mask.copy() for nt, mask in selected.items()}
        for et in spec.relations:
            u, v, t = edges[et]
            keep = prev[et[2]][v] & ((t == c) if snapshot else (t <= c))
            chosen[et] = (u[keep], v[keep])
            selected[et[0]][u[keep]] = True
    ids = {nt: np.flatnonzero(mask) for nt, mask in selected.items()}
    xs = {
        nt: torch.as_tensor(x[ids[nt]], device=DEVICE)
        for nt, x in ctx.x_dict_for_variant(spec).items()
    }
    ei = {}
    for et, (u, v) in chosen.items():
        loc = np.stack((np.searchsorted(ids[et[0]], u), np.searchsorted(ids[et[2]], v)))
        ei[et] = torch.as_tensor(loc, device=DEVICE)
    return (
        model(xs, ei)[np.searchsorted(ids[spec.task], targets)]
        .sigmoid()
        .cpu()
        .numpy()
        .astype(float)
    )


def perturb(ctx, spec, model, c, targets, baseline):
    """Future feature mutation on development-only rows and a positive control."""
    x = ctx.x_dict_for_variant(spec)

    mutated = {**x, T: x[T].copy()}
    future = (ctx.tx_steps > c) & (ctx.tx_steps <= 34)
    check(future.any(), "missing later development transactions")
    mutated[T][future] = 25

    def predict(limit, mutate):
        sub = r.sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=T,
            seed_targets=targets,
            edge_types=spec.relations,
            cutoff=limit,
            fanouts=(10**9, 10**9),
            fanout_policy="per_relation",
        )
        xs, ei = r._subgraph_to_device_tensors(sub, mutated if mutate else x, DEVICE)
        later = ctx.tx_steps[sub.global_node_ids_by_type[T]] > c
        check((ctx.tx_steps[sub.global_node_ids_by_type[T]] <= limit).all(), "cutoff")
        return model(xs, ei)[: len(targets)].sigmoid().cpu().numpy(), int(later.sum())

    clean, n = predict(c, True)
    check(n == 0 and np.max(abs(clean - baseline)) <= 1e-5, "future contamination")
    # Only a deliberately invalid development graph exposes the later nodes.
    corrupt, n = predict(c + 1, True)
    raw, _ = predict(c + 1, False)
    return {
        "cutoff": c,
        "future_nodes": n,
        "clean_error": max(abs(clean - baseline)),
        "changed_if_future_allowed": int((abs(corrupt - raw) > 1e-5).sum()),
        "max_change": max(abs(corrupt - raw)),
    }
