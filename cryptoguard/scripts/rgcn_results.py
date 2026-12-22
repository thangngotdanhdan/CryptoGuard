"""Pure aggregate-only statistical analysis for RGCN study results."""

from __future__ import annotations

import math
import statistics
from typing import Any

import rgcn_study

SEEDS = (42, 123, 2024)
INDEPENDENT_CODES = ("T0", "T1", "T2", "T2c", "A0", "A1", "A2", "A1c")
TIED_BASIS_CODES = ("T2", "A2")
FROZEN_CODE_MAP = {code.lower(): code for code in INDEPENDENT_CODES}
SECONDARY_METRICS = (
    "roc_auc",
    "f1_05",
    "f1_opt",
    "precision_opt",
    "recall_opt",
    "mcc_opt",
    "threshold_opt",
)
SUMMARY_NUMERIC_FIELDS = (
    "parameters",
    "best_epoch",
    "epochs",
    "updates",
    "seconds",
    "peak_cpu_mib",
    "peak_cuda_mib",
    "reserved_mib",
    "ap",
    *SECONDARY_METRICS,
)
FROZEN_NUMERIC_FIELDS = (
    "ap",
    "parameters",
    "train_duration_sec",
    "peak_cuda_mb",
    "peak_cpu_rss_mb",
    "total_epochs",
    "optimizer_steps",
)


def _expected_conditions() -> list[tuple[str, str]]:
    """Return the 12 expected (code, mode) pairs in deterministic order."""
    conditions = [(code, "independent") for code in INDEPENDENT_CODES]
    for code in TIED_BASIS_CODES:
        conditions.append((code, "tied"))
        conditions.append((code, "basis"))
    return conditions


def _condition_name(code: str, mode: str) -> str:
    """Format condition key as '<CODE>_<mode>'."""
    return f"{code}_{mode}"


def _require_finite(value: Any, label: str) -> float:
    """Convert value to float and ensure it is finite."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric, got bool")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return num


def _sample_sd(values: list[float]) -> float:
    """Compute sample standard deviation (ddof=1)."""
    if len(values) < 2:
        raise ValueError("Sample SD requires at least 2 values")
    return float(statistics.stdev(values))


def _validate_plan(plan: dict[str, Any]) -> dict[str, tuple[str, str, int]]:
    """Validate plan structure and return run_id -> (code, mode, seed)."""
    if not isinstance(plan, dict):
        raise TypeError("plan must be a dict")
    runs = plan.get("runs")
    pairs = plan.get("pairs")
    protocol = plan.get("protocol")
    if not isinstance(runs, list) or len(runs) != 36:
        raise ValueError(
            f"plan['runs'] must have 36 entries, got {len(runs) if isinstance(runs, list) else type(runs)}"
        )
    if not isinstance(pairs, list) or len(pairs) != 16:
        raise ValueError(
            f"plan['pairs'] must have 16 entries, got {len(pairs) if isinstance(pairs, list) else type(pairs)}"
        )
    if not isinstance(protocol, dict) or not isinstance(protocol.get("matched_references"), dict):
        raise TypeError("plan['protocol']['matched_references'] must be a dict")

    expected_keys = {(code, mode, seed) for code, mode in _expected_conditions() for seed in SEEDS}
    run_map: dict[str, tuple[str, str, int]] = {}
    seen_keys: set[tuple[str, str, int]] = set()

    for run in runs:
        run_id = run.get("run_id")
        cfg = run.get("config", {})
        code = cfg.get("code")
        mode = cfg.get("mode")
        seed = cfg.get("seed")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"Invalid run_id in plan: {run_id!r}")
        if run_id in run_map:
            raise ValueError(f"Duplicate run_id in plan: {run_id}")
        key = (code, mode, seed)
        if key not in expected_keys:
            raise ValueError(f"Unexpected run config in plan: {key!r}")
        if key in seen_keys:
            raise ValueError(f"Duplicate run config in plan: {key!r}")
        seen_keys.add(key)
        run_map[run_id] = key

    if seen_keys != expected_keys:
        raise ValueError(
            "plan['runs'] does not cover all 36 expected (code, mode, seed) combinations"
        )

    return run_map


def _validate_summaries(
    summaries: list[dict[str, Any]],
    run_map: dict[str, tuple[str, str, int]],
) -> dict[tuple[str, str], dict[int, dict[str, Any]]]:
    """Validate 36 summary rows and index them by (code, mode) -> seed -> row."""
    if not isinstance(summaries, list) or len(summaries) != 36:
        raise ValueError(
            f"summaries must have 36 entries, got {len(summaries) if isinstance(summaries, list) else type(summaries)}"
        )

    seen_run_ids: set[str] = set()
    by_condition: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}

    for row in summaries:
        run_id = row.get("run_id")
        if run_id not in run_map:
            raise ValueError(f"Summary run_id {run_id!r} not in plan")
        if run_id in seen_run_ids:
            raise ValueError(f"Duplicate summary run_id: {run_id}")
        seen_run_ids.add(run_id)

        exp_code, exp_mode, exp_seed = run_map[run_id]
        if (row.get("code"), row.get("mode"), row.get("seed")) != (exp_code, exp_mode, exp_seed):
            raise ValueError(
                f"Summary identity mismatch for {run_id}: "
                f"expected {(exp_code, exp_mode, exp_seed)}, "
                f"got {(row.get('code'), row.get('mode'), row.get('seed'))}"
            )

        if row.get("held_out_evaluated") is not False:
            raise ValueError(f"held_out_evaluated must be False for {run_id}")

        for field in SUMMARY_NUMERIC_FIELDS:
            if field not in row:
                raise ValueError(f"Missing field {field!r} in summary {run_id}")
            _require_finite(row[field], f"{run_id}.{field}")

        cond_key = (exp_code, exp_mode)
        by_condition.setdefault(cond_key, {})[exp_seed] = row

    if len(seen_run_ids) != 36:
        raise ValueError("summaries did not cover all 36 runs")

    return by_condition


def _validate_frozen(
    frozen: list[dict[str, Any]],
    matched_refs: dict[str, dict[str, float]],
) -> dict[str, dict[int, dict[str, float]]]:
    """Validate 24 frozen CSV rows against protocol.matched_references."""
    if not isinstance(frozen, list) or len(frozen) != 24:
        raise ValueError(
            f"frozen must have 24 rows, got {len(frozen) if isinstance(frozen, list) else type(frozen)}"
        )

    by_code: dict[str, dict[int, dict[str, float]]] = {}
    for row in frozen:
        raw_code = str(row.get("code", "")).strip().lower()
        if raw_code not in FROZEN_CODE_MAP:
            raise ValueError(f"Unexpected frozen code: {row.get('code')!r}")
        code = FROZEN_CODE_MAP[raw_code]

        seed_float = _require_finite(row.get("seed"), f"frozen.{code}.seed")
        seed = int(seed_float)
        if seed not in SEEDS or seed != seed_float:
            raise ValueError(f"Unexpected frozen seed for {code}: {row.get('seed')!r}")

        if code in by_code and seed in by_code[code]:
            raise ValueError(f"Duplicate frozen row for ({code}, {seed})")

        parsed: dict[str, float] = {}
        for field in FROZEN_NUMERIC_FIELDS:
            if field not in row:
                raise ValueError(f"Missing field {field!r} in frozen ({code}, {seed})")
            parsed[field] = _require_finite(row[field], f"frozen.{code}.{seed}.{field}")

        ref_map = matched_refs.get(code, {})
        if str(seed) not in ref_map:
            raise ValueError(f"Missing matched_reference for ({code}, {seed})")
        ref_ap = _require_finite(ref_map[str(seed)], f"matched_references.{code}.{seed}")
        if abs(parsed["ap"] - ref_ap) > 1e-10:
            raise ValueError(
                f"Frozen AP mismatch for ({code}, {seed}): "
                f"got {parsed['ap']}, expected {ref_ap} within 1e-10"
            )

        by_code.setdefault(code, {})[seed] = parsed

    for code in INDEPENDENT_CODES:
        if code not in by_code or set(by_code[code].keys()) != set(SEEDS):
            raise ValueError(f"Incomplete frozen coverage for {code}")

    return by_code


def analyze(
    plan: dict[str, Any],
    summaries: list[dict[str, Any]],
    frozen: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run aggregate-only statistical analysis on RGCN study results."""
    run_map = _validate_plan(plan)
    by_condition = _validate_summaries(summaries, run_map)
    frozen_by_code = _validate_frozen(frozen, plan["protocol"]["matched_references"])

    scores: dict[str, dict[int, float]] = {}
    conditions_out: list[dict[str, Any]] = []

    for code, mode in _expected_conditions():
        cond_name = _condition_name(code, mode)
        seed_rows = [by_condition[(code, mode)][seed] for seed in SEEDS]
        aps = [float(r["ap"]) for r in seed_rows]
        scores[cond_name] = {seed: float(by_condition[(code, mode)][seed]["ap"]) for seed in SEEDS}

        cond_entry: dict[str, Any] = {
            "condition": cond_name,
            "ap_mean": float(statistics.mean(aps)),
            "ap_sd": _sample_sd(aps),
            "ap_by_seed": aps,
            "parameters": int(seed_rows[0]["parameters"]),
            "seconds_total": float(sum(float(r["seconds"]) for r in seed_rows)),
            "cuda_max": float(max(float(r["peak_cuda_mib"]) for r in seed_rows)),
            "rss_max": float(max(float(r["peak_cpu_mib"]) for r in seed_rows)),
            "reserved_max": float(max(float(r["reserved_mib"]) for r in seed_rows)),
            "epochs_total": int(sum(int(r["epochs"]) for r in seed_rows)),
            "updates_total": int(sum(int(r["updates"]) for r in seed_rows)),
        }

        for metric in SECONDARY_METRICS:
            vals = [float(r[metric]) for r in seed_rows]
            cond_entry[f"{metric}_mean"] = float(statistics.mean(vals))
            cond_entry[f"{metric}_sd"] = _sample_sd(vals)

        if mode == "independent":
            f_rows = [frozen_by_code[code][seed] for seed in SEEDS]
            cond_entry["frozen_seconds_total"] = float(sum(r["train_duration_sec"] for r in f_rows))
            cond_entry["frozen_cuda_max"] = float(max(r["peak_cuda_mb"] for r in f_rows))
            cond_entry["frozen_rss_max"] = float(max(r["peak_cpu_rss_mb"] for r in f_rows))
            cond_entry["frozen_parameters"] = int(f_rows[0]["parameters"])

        conditions_out.append(cond_entry)

    for code in INDEPENDENT_CODES:
        scores[f"{code}_frozen"] = {seed: float(frozen_by_code[code][seed]["ap"]) for seed in SEEDS}

    pairs_out = rgcn_study.paired_ap(scores, plan["pairs"])
    if not isinstance(pairs_out, list) or len(pairs_out) != 16:
        raise ValueError(
            f"Expected 16 paired_ap results, got {len(pairs_out) if isinstance(pairs_out, list) else type(pairs_out)}"
        )

    all_frozen_rows = [frozen_by_code[code][seed] for code in INDEPENDENT_CODES for seed in SEEDS]
    resources_out = {
        "seconds_total": float(sum(float(r["seconds"]) for r in summaries)),
        "cuda_max": float(max(float(r["peak_cuda_mib"]) for r in summaries)),
        "rss_max": float(max(float(r["peak_cpu_mib"]) for r in summaries)),
        "reserved_max": float(max(float(r["reserved_mib"]) for r in summaries)),
        "epochs_total": int(sum(int(r["epochs"]) for r in summaries)),
        "updates_total": int(sum(int(r["updates"]) for r in summaries)),
        "frozen_seconds_total": float(sum(r["train_duration_sec"] for r in all_frozen_rows)),
        "frozen_cuda_max": float(max(r["peak_cuda_mb"] for r in all_frozen_rows)),
        "frozen_rss_max": float(max(r["peak_cpu_rss_mb"] for r in all_frozen_rows)),
    }

    return {
        "pairs": pairs_out,
        "conditions": conditions_out,
        "resources": resources_out,
    }
