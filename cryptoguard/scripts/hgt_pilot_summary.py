"""Pure pilot summary aggregator for seed-42 HGT runs and GraphSAGE baselines."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import hgt_study

_SEED = 42
_ASSUMPTION = (
    "Estimated as 2 * sum(pilot seconds) across all 6 cells with no pruning, "
    "assuming similar per-cell runtimes for the remaining two repeats."
)


def _num(val: Any) -> float:
    if isinstance(val, bool):
        raise TypeError("Expected finite number")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError("Expected finite number")
    return x


def _opt(val: Any) -> float | None:
    return None if val is None else _num(val)


def _task(code: str) -> str:
    tag = code.split("-", 1)[1]
    if tag.startswith("T"):
        return "transaction"
    if tag.startswith("A"):
        return "address"
    raise ValueError(f"Unknown task for {code!r}")


def _flips(blk: Mapping[str, Any]) -> int:
    ge, gt = blk["at_ge"], blk["strict_gt"]
    return abs(int(ge["tp"]) - int(gt["tp"])) + abs(int(ge["fp"]) - int(gt["fp"]))


def summarize(bundles: Mapping[str, Any], baseline: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize verified seed-42 HGT pilot bundles against GraphSAGE baselines."""
    if set(bundles) != set(hgt_study.CODES):
        raise ValueError("bundles keys must match hgt_study.CODES")
    runs: dict[str, dict[str, Any]] = {}
    meta: dict[str, tuple[str, int, int, float, float]] = {}
    for code in hgt_study.CODES:
        root = Path(bundles[code])
        m = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        ver = json.loads((root / "verification.json").read_text(encoding="utf-8"))
        hist = [
            json.loads(s)
            for s in (root / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
        if ver.get("passed") is not True or not hist:
            raise ValueError(f"Invalid or unverified bundle for {code}")
        rep = ver["replay"]
        ckpt, coh, cpu, ind = (
            rep["checkpoint"],
            rep["cohort"],
            rep["cpu_fp64"],
            rep["independent_cuda"],
        )
        n, n_pos = int(m["n"]), int(m["n_pos"])
        if int(ckpt["seed"]) != _SEED or (n, n_pos) != (int(coh["n"]), int(coh["n_pos"])):
            raise ValueError(f"Seed or cohort mismatch for {code}")
        ap, cpu_ap, a5, ao = _num(m["ap"]), _num(cpu["ap"]), m["at_0_5"], m["at_opt"]
        runs[code] = {
            "ap": ap,
            "roc_auc": _opt(m["roc_auc"]),
            "at_0_5": {
                "f1": _opt(a5["at_ge"]["f1"]),
                "mcc": _opt(a5["at_ge"]["mcc"]),
                "strict_vs_inclusive_flips": _flips(a5),
            },
            "at_opt": {
                "threshold": _num(ao["threshold"]),
                "ties": {"pos": int(ao["ties"]["pos"]), "neg": int(ao["ties"]["neg"])},
                "f1": _opt(ao["at_ge"]["f1"]),
                "mcc": _opt(ao["at_ge"]["mcc"]),
                "strict_vs_inclusive_flips": _flips(ao),
            },
            "cpu_fp64": {
                "ap": cpu_ap,
                "flips_at_frozen_opt": int(cpu["flips"]["at_frozen_opt"]),
                "flips_at_0_5": int(cpu["flips"]["at_0_5"]),
                "max_abs_prob_drift": _num(cpu["prob_drift"]["max_abs"]),
            },
            "independent_cuda": {
                "max_abs_prob_diff": _num(ind["max_abs_prob_diff"]),
                "flips_at_opt": int(ind["flips_at_opt"]),
                "flips_at_0_5": int(ind["flips_at_0_5"]),
            },
            "best_epoch": int(ckpt["epoch"]),
            "total_epochs": len(hist),
            "updates": sum(int(r["updates"]) for r in hist),
            "fit_seconds": _num(ver["timings"]["fit_s"]),
            "total_seconds": _num(ver["seconds"]),
            "max_allocated_mib": max(
                [_num(ver["peak_allocated_mib"]), *(_num(r["peak_allocated_mib"]) for r in hist)]
            ),
            "max_reserved_mib": max(
                [_num(ver["peak_reserved_mib"]), *(_num(r["peak_reserved_mib"]) for r in hist)]
            ),
        }
        meta[code] = (_task(code), n, n_pos, ap, cpu_ap)

    needed = {c for pair in hgt_study.PAIRS for c in pair if c not in meta}
    for row in baseline:
        raw = str(row["code"]).strip().upper()
        bcode = raw if raw.startswith("G-") else f"G-{raw}"
        if bcode not in needed or str(row["seed"]).strip() != str(_SEED):
            continue
        if bcode in meta:
            raise ValueError(f"Duplicate baseline row for {bcode}")
        ap = _num(row["ap"])
        meta[bcode] = (
            str(row["task"]).strip().lower(),
            int(str(row["n"]).strip()),
            int(str(row["positive"]).strip()),
            ap,
            ap,
        )

    contrasts: dict[str, dict[str, Any]] = {}
    for lhs, rhs in hgt_study.PAIRS:
        if lhs not in meta or rhs not in meta or meta[lhs][:3] != meta[rhs][:3]:
            raise ValueError(f"Missing or mismatched cohort for ({lhs}, {rhs})")
        d_pp, c_pp = 100.0 * (meta[lhs][3] - meta[rhs][3]), 100.0 * (meta[lhs][4] - meta[rhs][4])
        rev = (d_pp > 0.0 and c_pp < 0.0) or (d_pp < 0.0 and c_pp > 0.0)
        contrasts[f"{lhs} - {rhs}"] = {
            "lhs": lhs,
            "rhs": rhs,
            "delta_pp": d_pp,
            "cpu_fp64_delta_pp": c_pp,
            "sign_reversal": rev,
            "inconclusive": rev,
            "prune": False,
        }

    out = {
        "runs": runs,
        "contrasts": contrasts,
        "remaining_seconds": 2.0 * sum(r["total_seconds"] for r in runs.values()),
        "remaining_seconds_assumption": _ASSUMPTION,
    }
    json.dumps(out, allow_nan=False)
    return out
