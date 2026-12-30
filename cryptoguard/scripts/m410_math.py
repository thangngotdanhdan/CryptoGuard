"""Reference kernel for the rejected normalized age mechanism and prospective diagnostics."""

import math

import numpy as np
import torch
from m410_history import AD, activity, relations
from m481_temporal import SEEDS, TASKS, require
from sklearn.metrics import average_precision_score


def weighted(x, dst, age, size, rate):
    require(
        x.ndim == 2
        and x.is_floating_point()
        and torch.isfinite(x).all()
        and dst.shape == age.shape == (len(x),)
        and dst.dtype == age.dtype == torch.long
        and size >= 0
        and (age >= 0).all()
        and (dst >= 0).all()
        and (dst < size).all()
        and math.isfinite(rate)
        and rate >= 0,
        "domain",
    )
    result = []
    for i in range(size):
        keep = dst == i
        a = age[keep]
        rows = x[keep]
        if len(a):
            wt = torch.exp(-(a - a.min()).double() * rate)
            result.append((wt[:, None] * rows.double()).sum(0).to(x.dtype) / wt.sum().to(x.dtype))
        else:
            result.append(rows.sum(0))
    return torch.stack(result) if size else x[:0]


def group_stats(raw, y, p, **descriptors):
    require(
        raw.ndim == 2
        and y.shape == p.shape == (len(raw),)
        and len(y) > 0
        and np.isfinite(raw).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all(),
        "group cohort",
    )
    _, idx, counts = np.unique(raw, axis=0, return_inverse=True, return_counts=True)
    groups = np.split(np.argsort(idx, kind="stable"), counts.cumsum()[:-1])
    pairs = []
    values = []
    obs = []
    ap = []
    for q in groups:
        pos = p[q][y[q] == 1]
        neg = np.sort(p[q][y[q] == 0])
        n = len(pos) * len(neg)
        if not n:
            continue
        pairs.append(n)
        obs.append(len(q))
        values.append(
            float(
                (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).sum()
                / (2 * n)
            )
        )
        ap.append(average_precision_score(y[q], p[q]))

    def avg(a, w=None):
        return float(np.average(a, weights=w)) if pairs else None

    diversity = {}
    for k, x in descriptors.items():
        require(len(x) == len(y), "unaligned")
        sizes = [len(np.unique(x[q], axis=0)) for q in groups]
        diversity[k] = {
            "groups_varying": sum(n > 1 for n in sizes),
            "observations_varying": sum(
                len(q) for n, q in zip(sizes, groups, strict=True) if n > 1
            ),
        }
    return {
        "n": len(y),
        "groups": len(groups),
        "duplicate_fraction": 1 - len(groups) / len(y),
        "singletons": int(sum(counts == 1)),
        "pure_repeated": int(sum(counts > 1)) - len(obs),
        "mixed": len(obs),
        "eligible": sum(obs),
        "excluded": len(y) - sum(obs),
        "coverage": sum(obs) / len(y),
        "pairs": sum(pairs),
        "concordance": avg(values, pairs),
        "macro": avg(values),
        "observation_weighted": avg(values, obs),
        "mixed_macro_ap": avg(ap),
        "diversity": diversity,
    }


def address_groups(w, ix, y, p):
    from m481_temporal import digest, ids, v

    require(
        np.array_equal(ix, ids(w, AD, 30, 34)) and np.array_equal(y, v.fields(w.ctx, AD)[2][ix]),
        "typed cohort",
    )
    clock = v.fields(w.ctx, AD)[1][ix]
    raw = w.raw[AD][ix]
    raw = np.column_stack([np.where(np.isnan(raw), 0, raw), np.isnan(raw)])
    topology = []
    neighborhood = []
    temporal = []
    for c in np.unique(clock):
        active, g, _ = activity(w, int(c))
        txs = {}
        lag = {}
        for r in relations(w):
            if r[0] != AD:
                continue
            a, b, t = w.edges[r]
            for u, z in zip(a[t == c], b[t == c], strict=True):
                txs.setdefault(u, []).append((str(r), int(z)))
                lag.setdefault(z, []).append((str(r), int(g[np.searchsorted(active, u)])))
        for u in ix[clock == c]:
            items = txs.get(u, [])
            neighborhood.append(digest(sorted(items)))
            topology.append(digest(sorted((r, len(lag[z])) for r, z in items)))
            temporal.append(digest(sorted((r, sorted(lag[z])) for r, z in items)))
    desc = {
        "structure": np.array(topology),
        "neighbors": np.array(neighborhood),
        "lags": np.array(temporal),
    }
    return {
        k: group_stats(x, y, p, **desc)
        for k, x in [("pooled", raw), ("within_step", np.column_stack([raw, clock]))]
    }


def paired(rows):
    keys = {(r["task"], r["seed"], r["arm"]): float(r["ap"]) for r in rows}
    require(len(keys) == len(rows) == 18 and all(0 <= x <= 1 for x in keys.values()), "complete AP")
    out = {}
    for t in TASKS:
        for control in ("T0", "T2"):
            delta = np.array([keys[t, s, "T1"] - keys[t, s, control] for s in SEEDS])
            out[t + " T1-" + control] = {
                "deltas": delta.tolist(),
                "mean": float(delta.mean()),
                "sd": float(delta.std(ddof=1)),
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
            }
    return out


def ece(y, p):
    require(
        y.shape == p.shape
        and len(y) > 0
        and np.isin(y, [0, 1]).all()
        and ((0 <= p) & (p <= 1)).all(),
        "calibration",
    )
    bins = np.minimum(9, (10 * p).astype(int))
    return float(np.abs(np.bincount(bins, weights=y - p)).sum() / len(y))
