"""In-memory temporal graph adapters. No dataset access or training entry point."""

import numpy as np
import torch
from m48_graph import canonicalize_edge_index, digest, h, model, prepare, require, v, weights
from m445_review import c0, scan
from m481_stack import FOLDS, MLP, SEEDS, TASKS, assemble, preprocess, sage_logits, validate_block
from rgcn_v2_core import setup

BATCH = 1024


def inputs(dataset):
    require(dataset is not None, "in-memory dataset required")
    w = prepare(dataset)
    ctx = w.ctx
    tx = h.select_transaction_feature_set(dataset.transactions, "tx_provenance_restricted_18")
    ai = np.flatnonzero(ctx.addr_permitted_mask)
    topo = h.extract_historical_topology_features(
        addr_tx=dataset.relations[h.REL_ADDR_INPUT_TO_TX],
        tx_addr=dataset.relations[h.REL_TX_OUTPUT_TO_ADDR],
        num_addresses=len(ctx.addr_ids),
        target_addr_indices=ai,
        target_cutoffs=ctx.addr_first_step[ai],
        cutoff_policy="first_appearance_step_close",
    )
    w.raw = {}
    for t, mask, x in [
        ("transaction", ctx.tx_permitted_mask, tx.x[ctx.tx_permitted_mask]),
        ("address", ctx.addr_permitted_mask, topo.x),
    ]:
        clock = v.fields(ctx, t)[1]
        require(np.array_equal(mask, (clock >= 1) & (clock <= 34)), "sealed mask")
        w.raw[t] = np.zeros((len(clock), x.shape[1]), dtype=np.float64)
        w.raw[t][mask] = x
    return w


def ids(w, t, lo, hi):
    require(t in TASKS and 1 <= lo <= hi <= 34, "typed interval")
    _, clock, y, _, _ = v.fields(w.ctx, t)
    ix = np.flatnonzero((clock >= lo) & (clock <= hi) & np.isin(y, [0, 1]))
    return ix[np.lexsort((ix, clock[ix]))].astype(np.int64)


def graph(
    view, spec, cut, ids, phase, device, independent=False, training=None, dtype=torch.float32
):
    ctx = view.ctx
    t = spec.task
    require(
        1 <= cut <= 34
        and phase in (14, 19, 24, 29)
        and len(ids) > 0
        and ids.ndim == 1
        and ids.dtype == np.int64,
        "scope",
    )
    clock = v.fields(ctx, t)[1]
    require(
        len(np.unique(ids)) == len(ids)
        and ids.min() >= 0
        and ids.max() < len(clock)
        and (clock[ids] == cut).all(),
        "time or duplicate",
    )
    if training is not None:
        require(
            cut <= phase and np.isin(v.fields(ctx, t)[2][ids], [0, 1]).all(),
            "supervision",
        )
    if independent:
        nodes, pairs = scan(ctx, view.edges, spec, cut, ids)
        edges = {
            r: torch.as_tensor(
                np.stack([np.searchsorted(nodes[r[0]], u), np.searchsorted(nodes[r[2]], w)]),
                dtype=torch.long,
                device=device,
            )
            for r, (u, w) in pairs.items()
        }
    else:
        sub = h.sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=t,
            seed_targets=ids,
            edge_types=spec.relations,
            cutoff=cut,
            fanouts=(15, 10) if training else (10**9, 10**9),
            fanout_policy="per_relation" if not training else "total_budget_waterfill",
            temporal_mode="cumulative_prefix",
            seed=0 if not training else training[0],
            epoch=0 if not training else training[1],
        )
        c0._validate_seed_prefix(sub, t, ids)
        nodes = {k: np.sort(a) for k, a in sub.global_node_ids_by_type.items()}
        inv = {
            k: torch.as_tensor(np.argsort(np.argsort(a)), device=device)
            for k, a in sub.global_node_ids_by_type.items()
        }
        edges = {
            r: torch.stack([inv[r[0]][e[0]], inv[r[2]][e[1]]])
            for r, e in sub.edge_index_dict.items()
        }
    x = {}
    for k, a in nodes.items():
        steps = v.fields(ctx, k)[1][a]
        require(
            ((steps >= 1) & (steps <= cut)).all() and len(np.unique(a)) == len(a), "future features"
        )
        x[k] = torch.as_tensor(view.features[phase][k][a], device=device, dtype=dtype)
        require(torch.isfinite(x[k]).all(), "feature")
    pos = np.searchsorted(nodes[t], ids)
    require(np.array_equal(nodes[t][pos], ids), "missing")
    return (
        x,
        {k: canonicalize_edge_index(e) for k, e in edges.items()},
        torch.as_tensor(pos, device=device),
    )


def prefix(w, end):
    require(end in [f[0] for f in FOLDS], "end")
    features = {}
    pins = {}
    for t in TASKS:
        clock = v.fields(w.ctx, t)[1]
        features[t], pins[t] = preprocess(w.raw[t], clock, end)
        x = w.raw[t]
        fit = (clock >= 1) & (clock <= end)
        valid = (clock >= 1) & (clock <= 34)
        med = np.nanmedian(x[fit], 0)
        q = np.where(np.isnan(x), med, x)
        mu = q[fit].mean(0)
        sd = q[fit].std(0)
        ref = (q[valid] - mu) / np.where(sd == 0, 1, sd)
        require(np.allclose(features[t][valid], ref, rtol=1e-5, atol=1e-5), "fit interval")
    w.features[end] = features
    w.pins[end] = pins
    return digest(end, pins)


def batches(w, t, end, seed, epoch):
    clock = v.fields(w.ctx, t)[1]
    train = ids(w, t, 1, end)
    rng = np.random.default_rng([seed, epoch])
    for c in np.unique(clock[train]):
        sub = rng.permutation(train[clock[train] == c])
        for j in range(0, len(sub), BATCH):
            yield int(c), sub[j : j + BATCH]


def factory(t, kind, seed, device):
    require(t in TASKS and kind in ["sage", "mlp"] and seed in SEEDS, "identity")
    setup(seed)
    if kind == "sage":
        return model(t, device)
    return MLP(18 if t == "transaction" else 19).to(device), None


def forward(w, t, end, net, spec, device, c, index, training=None, alt=False):
    dtype = next(net.parameters()).dtype
    require(
        1 <= c <= 34
        and (training is None or c <= end)
        and np.all(v.fields(w.ctx, t)[1][index] == c),
        "clock",
    )
    if spec is None:
        x = torch.as_tensor(w.features[end][t][index], device=device, dtype=dtype)
        z = net(x).reshape(-1)
    else:
        require(spec.task == t, "head")
        x, e, pos = graph(w, spec, c, index, end, device, alt, training, dtype)
        z = sage_logits(net, x, e, pos)
    require(z.shape == (len(index),) and torch.isfinite(z).all(), "scalar")
    return z


def loss(w, t, end, net, spec, device, c, index, seed, epoch):
    z = forward(w, t, end, net, spec, device, c, index, (seed, epoch))
    y = torch.as_tensor(v.fields(w.ctx, t)[2][index], device=device, dtype=z.dtype)
    require(torch.all((y == 0) | (y == 1)), "known targets")
    return torch.nn.functional.binary_cross_entropy_with_logits(z, y)


@torch.no_grad()
def infer(w, t, end, net, spec, device, fold, alt=False):
    require(fold in range(1, 5) and not net.training, "eval")
    _, lo, hi = FOLDS[fold - 1]
    require(
        end < lo and (end == FOLDS[fold - 1][0] or (end == 14 and spec is not None)),
        "future supervision",
    )
    ix = ids(w, t, lo, hi)
    clock = v.fields(w.ctx, t)[1]
    before = weights(net)
    pieces = [
        forward(w, t, end, net, spec, device, int(c), ix[clock[ix] == c], alt=alt).cpu()
        for c in np.unique(clock[ix])
    ]
    require(pieces and before == weights(net), "empty or mutated")
    logits = torch.cat(pieces)
    return {"ids": torch.from_numpy(ix), "logits": logits, "probabilities": logits.sigmoid()}


def stack(view, task, seed, arm, blocks, expected, validation=False):
    """Assemble one registered new tree arm from typed, provenance-bound score blocks.

    Each cache maps its scoring fold to (task, seed, kind, source_fold,
    checkpoint, target_ids, logits). Expected fingerprints are supplied
    independently by the caller for each source fold.
    """
    require(task in TASKS and seed in SEEDS and arm in ("B", "D", "E", "G", "H"), "identity")
    wanted = set() if arm == "B" else ({4} if validation else {1, 2, 3})
    require(set(blocks) == wanted, "coverage")
    clock = v.fields(view.ctx, task)[1]
    ix = ids(view, task, 30, 34) if validation else ids(view, task, 1 if arm == "B" else 15, 29)
    raw = (
        preprocess(view.raw[task], clock, 29, False)[0] if arm == "B" else view.features["X"][task]
    )
    pieces = []
    for dest in sorted(wanted):
        t, s, kind, src, pin, order, score = blocks[dest]
        require(
            (t, s, kind, src)
            == (task, seed, "mlp" if arm == "G" else "sage", 1 if arm == "H" else dest),
            "foreign cache",
        )
        _, lo, hi = FOLDS[dest - 1]
        trained = ids(view, task, 1, FOLDS[src - 1][0])
        correct = ids(view, task, lo, hi)
        require(np.array_equal(correct, order), "row order")
        validate_block(
            task,
            seed,
            kind,
            dest,
            order,
            clock[correct],
            score,
            correct,
            trained,
            pin,
            expected[src],
        )
        pieces.append((order, score))
    matrix, names = assemble(arm, raw[ix], ix, pieces)
    return ix, matrix, names
