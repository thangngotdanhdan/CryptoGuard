"""Paired metric, boundary and numerical replay gates."""

import numpy as np
from m48_graph import cohort, v
from m445_review import metrics, require


def independent(y, p):
    # Grouped rank sums, ascending cumulative negatives for AUC.
    y = y.astype(np.int64)
    vals, inv = np.unique(p, return_inverse=True)
    pos = np.bincount(inv, weights=y)
    neg = np.bincount(inv, weights=1 - y)
    area = (pos * (np.cumsum(neg) - 0.5 * neg)).sum() / pos.sum() / neg.sum()
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    ap = (pos[::-1] * tp / (tp + fp)).sum() / pos.sum()
    f = 2 * tp / (tp + fp + pos.sum())
    cut = vals[::-1][np.flatnonzero(f >= max(f) - 1e-12)[0]]

    def stats(t):
        pred = p >= t
        a, b, c, e = [float(n) for n in np.bincount(y * 2 + pred, minlength=4)]
        den = ((e + b) * (e + c) * (a + b) * (a + c)) ** 0.5
        return (
            2 * e / (2 * e + b + c),
            e / (e + b) if e + b else 0,
            e / (e + c),
            (e * a - b * c) / den if den else 0,
        )

    f1, prec, rec, mcc = stats(cut)
    return {
        "ap": ap,
        "roc_auc": area,
        "f1_05": stats(0.5)[0],
        "precision_opt": prec,
        "recall_opt": rec,
        "mcc_opt": mcc,
        "f1_opt": f1,
        "brier": np.mean((p - y) ** 2),
        "threshold_opt": cut,
    }


def score(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    require(
        y.ndim == 1
        and p.shape == y.shape
        and np.isin(y, [0, 1]).all()
        and np.isfinite(p).all()
        and ((0 <= p) & (p <= 1)).all(),
        "scores",
    )
    a = metrics(y, p)
    b = independent(y, p)
    require(
        a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-10 for k in a), "metric disagreement"
    )
    return {k: float(x) for k, x in a.items()}


def verify_predictions(y, p, q, native=True):
    p = np.asarray(p)
    q = np.asarray(q)
    a = score(y, p)
    b = score(y, q)
    if native:
        require(p.dtype == q.dtype and p.tobytes() == q.tobytes(), "prediction bits")
    drift = float(np.max(abs(p.astype(float) - q.astype(float))))
    out = {
        "max_probability_error": drift,
        "threshold_drift": b["threshold_opt"] - a["threshold_opt"],
        "metrics": b,
    }
    for name, t in [("fixed", 0.5), ("optimal", a["threshold_opt"])]:
        x = p.astype(float)
        z = q.astype(float)
        out[name] = {
            "flips": int(((x >= t) != (z >= t)).sum()),
            "ties": int((z == t).sum()),
            "adjacent": [
                int(((z >= t) != (z >= np.nextafter(dt(t), dt(direction)))).sum())
                for dt in (np.float32, np.float64)
                for direction in (-np.inf, np.inf)
            ],
        }
        if native:
            require(out[name]["flips"] == 0 and np.array_equal(x == t, z == t), "decisions")
    return out


def labeled_rows(view, task, part, ids):
    require(
        part in ("G", "validation") and np.array_equal(ids, cohort(view.ctx, task, part)),
        "tree rows",
    )
    return v.fields(view.ctx, task)[2][ids].copy()


def per_step(view, task, ids, y, p):
    clock = v.fields(view.ctx, task)[1][ids]
    return {
        int(c): score(y[clock == c], p[clock == c])["ap"]
        if len(np.unique(y[clock == c])) == 2
        else None
        for c in np.unique(clock)
    }


def outcomes(y, p, alt):
    from m48_stats import calibration

    return {
        "metrics": score(y, p),
        "calibration": calibration(y, p),
        "sensitivity": verify_predictions(y, p, alt, False),
    }


def tree_audit(payload, x, names, y, x64):
    from m48_tree import gain, predict, replay

    p = predict(payload, x, names)
    require(replay(payload, x, names)["inplace_bitwise_same"], "independent tree replay")
    for _ in range(3):
        verify_predictions(y, p, predict(payload, x, names))
    imp = gain(payload, names)
    require(len(imp) == len(names) and np.isfinite(imp).all(), "importance")
    alt = predict(payload, x64, names)
    summary = outcomes(y, p, alt)
    summary["total_gain"] = {
        key: float(sum(float(v) for col, v in zip(names, imp, strict=True) if col.startswith(key)))
        for key in ("X", "Z", "N", "S")
    }
    return p, alt, summary
