"""Snapshot-level temporal support. The standard input adapter seals the graph at 34."""

import numpy as np
from m481_temporal import TASKS, h, ids, require, v

TX, AD = "transaction", "address"


def relations(w):
    return tuple(sorted(k for k in w.edges if k[0] != k[2]))


def validate(w):
    rel = relations(w)
    require(len(rel) == 4, "typed relations")
    for r in rel:
        u, d, t = w.edges[r]
        tx = u if r[0] == TX else d
        ad = d if r[0] == TX else u
        require(
            np.array_equal(t, v.fields(w.ctx, TX)[1][tx])
            and np.all(v.fields(w.ctx, AD)[1][ad] <= t)
            and np.all((t >= 1) & (t <= 34)),
            "transaction timestamp",
        )
        if r[0] == AD:
            a = np.sort(tx.astype(np.int64) * len(w.ctx.addr_ids) + ad)
            k = (
                h.REL_TX_REV_INPUT_TO_ADDR
                if r == h.REL_ADDR_INPUT_TO_TX
                else h.REL_TX_OUTPUT_TO_ADDR
            )
            require(
                np.array_equal(
                    a, np.sort(w.edges[k][0].astype(np.int64) * len(w.ctx.addr_ids) + w.edges[k][1])
                ),
                "reverse mapping",
            )
    return rel


def activity(w, c):
    require(1 <= c <= 34, "cut")
    hist = np.zeros(len(w.ctx.addr_ids), np.int16)
    deg = []
    for r in relations(w):
        if r[0] != AD:
            continue
        a, _, ts = w.edges[r]
        past = ts < c
        np.maximum.at(hist, a[past], ts[past])
        deg.append(np.bincount(a[ts == c], minlength=len(hist)))
    active = np.flatnonzero(deg[0] + deg[1])
    return (
        active,
        np.where(hist[active] > 0, c - hist[active], 0).astype(np.int64),
        np.stack([x[active] for x in deg], axis=1),
    )


def shuffle(lag, degree, c, seed):
    # Sort by degree pair and random key within each exact stratum.
    keys = np.arange(len(lag))
    a, b = degree.T
    original = np.lexsort((keys, b, a))
    rng = np.random.default_rng([410, seed, c])
    perm = np.lexsort((rng.permutation(len(keys)), b, a))
    require(np.array_equal(degree[original], degree[perm]), "strata")
    shuffled = lag.copy()
    shuffled[original] = lag[perm]
    return shuffled


def describe(store, key, dest, age):
    from collections import Counter

    item = store.setdefault(key, {"age_hist": Counter(), "distinct_ages": Counter()})
    item["age_hist"].update({i: int(n) for i, n in enumerate(np.bincount(age)) if n})
    pairs = np.unique(dest.astype(np.int64) * 64 + age)
    d, cnt = np.unique(pairs // 64, return_counts=True)
    item["distinct_ages"].update({i: int(n) for i, n in enumerate(np.bincount(cnt)) if n})
    return d[cnt > 1]


def audit(w):
    from collections import Counter

    result = {}
    rel = validate(w)
    for t in TASKS:
        info = result[t] = {"counts": Counter(), "relations": {}, "lag": Counter()}
        cnt = info["counts"]
        for c in range(1, 30):
            ix = ids(w, t, c, c)
            if not len(ix):
                continue
            cnt["targets"] += len(ix)
            active, lag, degree = activity(w, c)
            shifts = {s: shuffle(lag, degree, c, s) for s in (42, 123, 2024)}
            first = []
            neigh = []
            for r in rel:
                if r[2] != t:
                    continue
                u, d, ts = w.edges[r]
                keep = (ts <= c) & np.isin(d, ix)
                src, dst = u[keep], d[keep]
                require(np.all(ts[keep] == c), "first appearance")
                describe(info["relations"], "hop1 " + str(r), dst, c - ts[keep])
                first.append((src, dst))
                neigh.append(src)
            neighbors = np.unique(np.concatenate(neigh))
            dests = np.unique(np.concatenate([y for _, y in first]))
            cnt["connected"] += len(dests)
            cnt["first_hop_variable"] += 0
            var = []
            prior = []
            tx = ix if t == TX else neighbors
            source_edges = []
            for r in rel:
                u, d, ts = w.edges[r]
                if r[0] == AD:
                    keep = (ts == c) & np.isin(d, tx)
                    source_edges.append((np.searchsorted(active, u[keep]), d[keep]))
                if r[2] == t:
                    continue
                keep = (ts <= c) & np.isin(d, neighbors)
                var.append(describe(info["relations"], "hop2 " + str(r), d[keep], c - ts[keep]))
                prior.append(d[keep & (ts < c)])

            def through(keys, first=first):
                return np.unique(np.concatenate([d[np.isin(u, keys)] for u, d in first]))

            cnt["variable_hop2"] += len(through(np.unique(np.concatenate(var))))
            cnt["prior_edge_hop2"] += len(through(np.unique(np.concatenate(prior))))
            ai = np.unique(np.concatenate([x for x, _ in source_edges]))
            info["lag"].update({i: int(n) for i, n in enumerate(np.bincount(lag[ai])) if n})
            for label, flag in [
                ("prior_context", lag > 0),
                *[(f"permuted_{s}", lag != z) for s, z in shifts.items()],
            ]:
                affected = np.unique(np.concatenate([d[flag[x]] for x, d in source_edges]))
                cnt[label] += len(affected if t == TX else through(affected))
            if t == AD:
                require(all(np.all(lag[np.searchsorted(active, q)] == 0) for _, q in first), "cold")
            cnt["cold_targets"] += len(ix)
            cnt["snapshot_address_incidents"] += len(ai)
            cnt["reused_address_incidents"] += int((lag[ai] > 0).sum())
        for stat in info["relations"].values():
            a = stat["age_hist"]
            stat["historical_fraction"] = 1 - a[0] / sum(a.values())
        info["normalized_mean_equivalent"] = 1 - cnt["variable_hop2"] / cnt["targets"]
    return result
