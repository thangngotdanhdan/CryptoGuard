"""Matched, task-specific descriptive analysis. Only verified results may be reported."""

import math
from statistics import mean, median, stdev

from m445_core import TASKS, WEIGHTS

SEEDS = (42, 123, 2024)
ARMS = tuple(WEIGHTS)


def sign(x):
    return (x > 0) - (x < 0)


def paired(delta, fp):
    if len(delta) != 3 or any(not math.isfinite(x) for x in delta):
        raise ValueError("incomplete effect")
    stable = fp is not None and len(fp) == 3 and all(math.isfinite(x) for x in fp)
    if stable:
        stable = all(
            sign(a) == sign(b) for a, b in zip([*delta, mean(delta)], [*fp, mean(fp)], strict=True)
        )
    return {
        "mean": mean(delta),
        "sd": stdev(delta),
        "median": median(delta),
        "range": [min(delta), max(delta)],
        "positive": sum(x > 0 for x in delta),
        "negative": sum(x < 0 for x in delta),
        "ties": delta.count(0),
        "direction": (
            "inconclusive"
            if not stable
            else {1: "positive", 0: "tie", -1: "negative"}[sign(mean(delta))]
        ),
    }


def diagnostics(progress):
    rows = progress["chunks"]
    d = [r["diagnostics"] for r in rows if "diagnostics" in r]
    defined = [x for x in d if x["cosine"] is not None]
    summary = {
        "undefined": len(d) - len(defined),
        "defined": len(defined),
        "conflict_frequency": mean(int(x["conflict"]) for x in defined) if defined else None,
        "updates": progress["updates"],
        "best_epoch": progress["best_epoch"],
    }
    for t in progress["archive"]:
        records = [r[t] for r in rows if t in r]
        n = sum(r["n"] for r in records)
        summary[t] = {
            "exposures": n,
            "effective_batch": n / progress["updates"],
            "mean_bce": sum(x["loss_sum"] for x in records) / n,
            "forward_seconds": sum(x["forward_seconds"] for x in records),
            "ap_curve": [x["metrics"][t]["ap"] for x in progress["history"]],
        }
    return summary


def pareto(effects):
    if len(effects) != 2:
        raise ValueError("two tasks required")
    if min(effects) >= 0 and max(effects) > 0:
        return "dominates"
    if max(effects) <= 0 and min(effects) < 0:
        return "dominated"
    return "tie" if all(x == 0 for x in effects) else "trade-off"


def aggregate(records):
    grid = {(r["arm"], r["seed"]): r for r in records}
    if len(records) != 15 or set(grid) != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError("missing or repeated seed")
    for (arm, _), r in grid.items():
        if r["verified"] is not True or not 0 < r["seconds"] < math.inf:
            raise ValueError("unverified record")
        for task, w in zip(TASKS, WEIGHTS[arm], strict=True):
            if w and not 0 <= r["ap"][task] <= 1:
                raise ValueError("invalid AP")
    out = []
    for arm in ARMS[2:]:
        primary = []
        for t, control in zip(TASKS, ARMS[:2], strict=True):
            for base in [control] if arm == "MT-EQUAL" else [control, "MT-EQUAL"]:

                def diff(field, t=t, base=base, arm=arm):
                    return [
                        100.0 * (grid[arm, s][field][t] - grid[base, s][field][t]) for s in SEEDS
                    ]

                try:
                    fp = diff("fp64")
                except (KeyError, TypeError):
                    fp = None
                effect = paired(diff("ap"), fp)
                if base == control:
                    primary.append(effect)
                out.append({"arm": arm, "task": t, "reference": base, **effect})
        ratio = mean(
            grid[arm, s]["seconds"] / (grid[ARMS[0], s]["seconds"] + grid[ARMS[1], s]["seconds"])
            for s in SEEDS
        )
        for row in out:
            if row["arm"] == arm:
                row["joint_cost_ratio"] = ratio
                row["pareto_vs_controls"] = (
                    "inconclusive"
                    if any(x["direction"] == "inconclusive" for x in primary)
                    else pareto([x["mean"] for x in primary])
                )
    return out
