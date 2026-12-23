"""Private aggregate feature diagnostics. No outcome or label supplied to the design analysis."""

import numpy as np
from scipy.stats import rankdata


def describe(raw):
    x = np.log1p(raw)
    isolated = raw[:, 0] + raw[:, 3] == 0
    if raw[isolated].any():
        raise ArithmeticError("Walk starting or ending on isolate")
    peak = int(raw.max(initial=0))
    out = {
        "n": len(x),
        "max_walk": peak,
        "isolates": int(isolated.sum()),
        "missing": int(np.isnan(x).sum()),
        "nonfinite": int((~np.isfinite(x)).sum()),
        "headroom": 2**53 / max(1, peak),
    }
    if len(x):
        out.update(
            min=x.min(0).tolist(),
            max=x.max(0).tolist(),
            mean=x.mean(0).tolist(),
            sd=x.std(0).tolist(),
            quantiles=np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0).tolist(),
            zero=(raw == 0).mean(0).tolist(),
            constant=(np.ptp(x, axis=0) == 0).tolist(),
        )
    return out


def _norm(x):
    z = x - x.mean(0)
    norm = np.linalg.norm(z, axis=0)
    return z / np.where(norm == 0, 1, norm)


def redundancy(x, deg, dse, labels):
    names = list(labels) + ["in1", "in2", "in3", "out1", "out2", "out3"]
    all_x = np.column_stack([x, deg, dse])
    out = {"columns": names, "high_correlations": [], "exact_duplicates": [], "constant": []}
    for j, n in enumerate(names):
        if np.ptp(all_x[:, j]) == 0:
            out["constant"].append(n)
        for i in range(j):
            if np.array_equal(all_x[:, i], all_x[:, j]):
                out["exact_duplicates"].append([names[i], n])
    for method in ["pearson", "spearman"]:
        z = _norm(all_x if method == "pearson" else rankdata(all_x, axis=0))
        gram = z.T @ z
        out[method] = [
            [
                None if (a in out["constant"] or b in out["constant"]) else float(r)
                for b, r in zip(names, row)
            ]
            for a, row in zip(names, gram)
        ]
        for j in range(len(names)):
            for i in range(j):
                if abs(gram[i, j]) >= 0.90:
                    out["high_correlations"].append([method, names[i], names[j], float(gram[i, j])])
    for key, matrix in [
        ("base", x),
        ("augmented", np.column_stack((x, dse))),
        ("with_degrees", all_x),
    ]:
        z = _norm(matrix.astype(float))
        singular = np.linalg.svd(z, compute_uv=False)
        pos = singular[singular > singular[0] * max(z.shape) * np.finfo(float).eps]
        p = pos / pos.sum()
        out[key] = {
            "rank": len(pos),
            "entropy_rank": float(np.exp(-p @ np.log(p))),
            "singular": singular.tolist(),
        }
    z = _norm(all_x)
    for key, n in [("base", x.shape[1]), ("with_degrees", x.shape[1] + deg.shape[1])]:
        design = z[:, :n]
        coef = np.linalg.lstsq(design, z[:, -6:], rcond=None)[0]
        out[key]["relative_residual"] = np.linalg.norm(z[:, -6:] - design @ coef, axis=0).tolist()
    return out


def audit(ctx, bank):
    report = {}
    for kind, steps, x, names in [
        ("transaction", ctx.tx_steps, ctx.x_tx_scaled, ctx.tx_feature_names),
        ("address", ctx.addr_first_step, ctx.x_addr_scaled, ctx.addr_feature_names),
    ]:
        rels = sorted(r for r in ctx.store.relations if r[0] != r[2] and r[2] == kind)
        first = np.zeros((len(steps), 6))
        deg = np.zeros((len(steps), len(rels)))
        r = report[kind] = {"context": [], "first": []}
        for c in range(1, 35):
            ids = np.flatnonzero((steps >= 1) & (steps <= c))
            raw = bank.raw(kind, c, ids)
            r["context"].append(describe(raw))
            own = ids[steps[ids] == c]
            first[own] = raw[steps[ids] == c]
            r["first"].append(describe(first[own]))
            if c <= 29:
                edge = ctx.store.materialize_cutoff_edge_index_dict(
                    cutoff=c, edge_types=tuple(rels)
                )
                for j, et in enumerate(rels):
                    deg[own, j] = np.bincount(edge[et][1], minlength=len(steps))[own]
        train = (steps > 0) & (steps <= 29)
        val = (steps >= 30) & (steps <= 34)
        r["train"] = describe(first[train])
        r["validation"] = describe(first[val])
        r["mean_shift"] = (np.array(r["validation"]["mean"]) - r["train"]["mean"]).tolist()
        r["redundancy"] = redundancy(
            x[train],
            deg[train],
            np.log1p(first[train]),
            list(names) + ["degree:" + a[1] for a in rels],
        )
    return report
