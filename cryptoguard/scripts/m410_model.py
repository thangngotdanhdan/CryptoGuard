"""Snapshot-close recency on address-origin messages of the accepted bipartite encoder."""

import numpy as np
import torch
from m410_history import AD, activity, relations, shuffle, validate
from m481_temporal import SEEDS, c0, digest, h, ids, require, scan, v
from rgcn_v2_core import canonicalize_edge_index
from torch.nn import functional as F

from cryptoguard.models.gnn.hetero_graphsage import canonical_edge_key

ARMS = ("T0", "T1", "T2")


def history_reference(w, c):
    """Rebuild from economic incidences using a sorted last-event lookup."""
    latest = np.zeros(len(w.ctx.addr_ids), dtype=int)
    degrees = []
    for r in relations(w):
        if r[0] != AD:
            continue
        source = (
            h.REL_TX_OUTPUT_TO_ADDR
            if r == h.REL_ADDR_REV_OUTPUT_TO_TX
            else h.REL_TX_REV_INPUT_TO_ADDR
        )
        _, a, t = w.edges[source]
        current = a[t == c]
        degrees.append(np.bincount(current, minlength=len(latest)))
        kept = t < c
        earlier = a[kept]
        order = np.lexsort((t[kept], earlier))
        uni, last = np.unique(earlier[order][::-1], return_index=True)
        latest[uni] = np.maximum(latest[uni], t[kept][order][::-1][last])
    active = np.flatnonzero(degrees[0] + degrees[1])
    return (
        active,
        np.where(latest[active] == 0, 0, c - latest[active]),
        np.column_stack(degrees)[active],
    )


def histories(w, seed, through=29, independent=False):
    require(seed in SEEDS and through in (29, 34), "history scope")
    validate(w)
    result = {}
    for c in range(1, through + 1):
        a, g, d = (history_reference if independent else activity)(w, c)
        z = shuffle(g, d, c, seed)
        require((g >= 0).all() and (g < c).all(), "negative or future lag")
        if independent:
            require(
                all(np.array_equal(x, y) for x, y in zip((a, g, d), activity(w, c), strict=True)),
                "independent lag or degree",
            )
            # Construct the same conditional permutation with an independent grouping order.
            keys = np.random.default_rng([410, seed, c]).permutation(len(g))
            group = d[:, 0] * (d[:, 1].max(initial=0) + 1) + d[:, 1]
            left = np.argsort(group, kind="stable")
            ordered = np.argsort(keys)
            right = ordered[np.argsort(group[ordered], kind="stable")]
            require(np.array_equal(g[right], z[left]), "permutation")
        arrays = (a, g, z)
        for x in arrays:
            x.flags.writeable = False
        result[c] = arrays
    return result


class Context:
    def __init__(self, w, seed, through=29, independent=False):
        self.w = w
        self.seed = seed
        self.independent = independent
        self.data = histories(w, seed, through, independent)
        self.pin = digest(seed, through, *(x for row in self.data.values() for x in row))

    def select(self, c, idx, seed, arm):
        require(seed == self.seed and arm in ARMS and c in self.data, "cache scope")
        a, g, z = self.data[c]
        ix = np.searchsorted(a, idx)
        require((ix < len(a)).all() and np.array_equal(a[ix], idx), "inactive source")
        return (np.zeros_like(g) if arm == "T0" else g if arm == "T1" else z)[ix]


def gains(lag, dtype):
    require(torch.all(lag >= 0), "lag")
    return 1 + torch.where(lag > 0, torch.exp2(-lag.to(dtype) / 4), 0)


def propagate(net, x, edges, gate):
    hidden = {k: net.input_projs[k](x[k]) for k in net.reachability.active_input_node_types}
    for layer in net.layers:
        new = {}
        for dst in layer.active_dst_types:
            root = hidden[dst]
            if not len(root):
                new[dst] = torch.empty_like(root)
                continue
            total = torch.zeros_like(root)
            count = root.new_zeros((len(root), 1))
            for r in layer._rels_by_dst[dst]:
                i, j = edges[r]
                if not len(j):
                    continue
                m = hidden[r[0]][i]
                if r[0] == AD:
                    m = m * gate[i, None]
                deg = root.new_zeros(len(root)).index_add_(0, j, root.new_ones(len(j)))
                mean = torch.zeros_like(root).index_add_(0, j, m) / deg.clamp(min=1)[:, None]
                total = total + layer.rel_lins[canonical_edge_key(r)](mean)
                count = count + (deg > 0).to(root.dtype)[:, None]
            new[dst] = layer.dropout(
                F.relu(layer.root_lins[dst](root) + total / count.clamp(min=1) + layer.biases[dst])
            )
        hidden = new
    return net.head(hidden[net.target_node_type]).squeeze(-1)


def logits(context, net, spec, seed, arm, c, ix, device, epoch=None):
    w = context.w
    require(net.training == (epoch is not None) and (epoch is None or 1 <= epoch <= 30), "mode")
    require(
        spec.task == net.target_node_type and set(spec.relations) == set(relations(w)),
        "typed scope",
    )
    dtype = next(net.parameters()).dtype
    x, e, pos, ad = graph(
        w,
        spec,
        c,
        ix,
        29,
        device,
        context.independent,
        None if epoch is None else (seed, epoch),
        dtype,
    )
    lag = context.select(c, ad, seed, arm)
    gate = gains(torch.tensor(lag, device=device), dtype)
    z = propagate(net, x, e, gate)[pos]
    require(z.shape == (len(ix),) and torch.isfinite(z).all(), "logits")
    return z


def loss(context, net, spec, seed, arm, c, ix, device, epoch):
    require(c <= 29 and not context.independent, "supervision")
    z = logits(context, net, spec, seed, arm, c, ix, device, epoch)
    y = torch.as_tensor(v.fields(context.w.ctx, spec.task)[2][ix], device=device, dtype=z.dtype)
    require(((y == 0) | (y == 1)).all(), "labels")
    return F.binary_cross_entropy_with_logits(z, y)


@torch.no_grad()
def predict(context, net, spec, seed, arm, device):
    w = context.w
    ix = ids(w, spec.task, 30, 34)
    clock, y = v.fields(w.ctx, spec.task)[1:3]
    net.eval()
    z = torch.cat(
        [
            logits(context, net, spec, seed, arm, int(c), ix[clock[ix] == c], device).cpu()
            for c in np.unique(clock[ix])
        ]
    )
    return {
        "ids": torch.from_numpy(ix),
        "labels": torch.as_tensor(y[ix]),
        "logits": z,
        "probabilities": z.sigmoid(),
    }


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
        nodes[AD],
    )
