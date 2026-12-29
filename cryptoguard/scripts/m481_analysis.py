# ruff: noqa: TRY004 -- one ValueError contract for malformed scientific records.
"""Deterministic summary and paired sensitivity analysis for M481 evaluation rows."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

_EXPECTED_ROW_COUNT = 48
_ARMS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
_ARM_SET: frozenset[str] = frozenset(_ARMS)
_CANONICAL_TASK_ORDER: tuple[str, ...] = ("transaction", "address")
_COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("E-G", "E", "G", "primary"),
    ("E-A", "E", "A", "primary"),
    ("E-H", "E", "H", "secondary"),
    ("E-D", "E", "D", "secondary"),
    ("D-F", "D", "F", "secondary"),
    ("B-A", "B", "A", "secondary"),
    ("E-B", "E", "B", "secondary"),
    ("G-A", "G", "A", "secondary"),
)


def _clean_float(value: float) -> float:
    """Validate finiteness and normalize -0.0 to 0.0 for JSON safety."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value encountered: {value!r}.")
    return 0.0 if value == 0.0 else float(value)


def _coerce_finite_float(value: object, *, label: str) -> float:
    """Validate that value is a finite real number (excluding bool) and return float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return _clean_float(result)


def _sign(value: float) -> int:
    """Return -1, 0, or 1 for negative, zero, or positive finite values."""
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _ordered_tasks(tasks: Iterable[str]) -> list[str]:
    """Order known tasks canonically followed by any additional tasks sorted."""
    task_set = set(tasks)
    ordered = [task for task in _CANONICAL_TASK_ORDER if task in task_set]
    remaining = sorted(task_set - set(ordered))
    return ordered + remaining


def _ordered_metric_names(names: Iterable[str]) -> list[str]:
    """Order ap, ap64 first followed by all remaining metric names alphabetically."""
    name_set = set(names)
    ordered: list[str] = []
    for preferred in ("ap", "ap64"):
        if preferred in name_set:
            ordered.append(preferred)
    remaining = sorted(name_set - set(ordered))
    return ordered + remaining


def _summarize_values(values: list[float]) -> dict[str, Any]:
    """Compute JSON-safe mean, sample standard deviation, and non-missing count."""
    count = len(values)
    if count == 0:
        return {"mean": None, "sd": None, "n": 0}
    mean_val = _clean_float(statistics.fmean(values))
    sd_val = _clean_float(statistics.stdev(values)) if count >= 2 else None
    return {"mean": mean_val, "sd": sd_val, "n": count}


def _validate_and_index_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[int, dict[str, dict[str, float | None]]]]:
    """Validate 48 evaluation rows and index them by task -> seed -> arm -> metrics."""
    if isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise TypeError("rows must be an iterable of 48 row mappings.")

    row_list = list(rows)
    if len(row_list) != _EXPECTED_ROW_COUNT:
        raise ValueError(f"Expected exactly {_EXPECTED_ROW_COUNT} rows, got {len(row_list)}.")

    indexed: dict[str, dict[int, dict[str, dict[str, float | None]]]] = {}
    for idx, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {idx} must be a mapping, got {type(row).__name__}.")

        for required_key in ("task", "seed", "arm", "metrics"):
            if required_key not in row:
                raise ValueError(f"Row {idx} is missing required key {required_key!r}.")

        task = row["task"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Row {idx} 'task' must be a non-empty string, got {task!r}.")

        seed = row["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Row {idx} 'seed' must be an integer, got {seed!r}.")

        arm = row["arm"]
        if not isinstance(arm, str) or arm not in _ARM_SET:
            raise ValueError(f"Row {idx} 'arm' must be one of {_ARMS}, got {arm!r}.")

        raw_metrics = row["metrics"]
        if not isinstance(raw_metrics, Mapping):
            raise ValueError(
                f"Row {idx} 'metrics' must be a mapping, got {type(raw_metrics).__name__}."
            )

        if "ap" not in raw_metrics or raw_metrics["ap"] is None:
            raise ValueError(f"Row {idx} ({task}, {seed}, {arm}) is missing numeric 'ap'.")

        parsed_metrics: dict[str, float | None] = {}
        for metric_name, metric_val in raw_metrics.items():
            if not isinstance(metric_name, str) or not metric_name:
                raise ValueError(f"Row {idx} contains invalid metric key {metric_name!r}.")
            if metric_val is None:
                if metric_name == "ap":
                    raise ValueError(f"Row {idx} ({task}, {seed}, {arm}) 'ap' must not be None.")
                parsed_metrics[metric_name] = None
            else:
                parsed_metrics[metric_name] = _coerce_finite_float(
                    metric_val,
                    label=f"Row {idx} ({task}, {seed}, {arm}) metric {metric_name!r}",
                )

        if "ap64" not in parsed_metrics:
            parsed_metrics["ap64"] = None

        task_bucket = indexed.setdefault(task, {})
        seed_bucket = task_bucket.setdefault(seed, {})
        if arm in seed_bucket:
            raise ValueError(f"Duplicate row detected for task={task!r}, seed={seed}, arm={arm!r}.")
        seed_bucket[arm] = parsed_metrics

    for task, seed_map in indexed.items():
        if len(seed_map) < 2:
            raise ValueError(
                f"Task {task!r} must have at least 2 seeds for sample SD, got {len(seed_map)}."
            )
        for seed, arm_map in seed_map.items():
            missing_arms = [arm for arm in _ARMS if arm not in arm_map]
            if missing_arms:
                raise ValueError(f"Task {task!r}, seed {seed} is missing arms: {missing_arms}.")

    return indexed


def _summarize_comparison(
    seed_map: dict[int, dict[str, dict[str, float | None]]],
    seeds: list[int],
    *,
    left: str,
    right: str,
    tier: str,
) -> dict[str, Any]:
    """Compute paired AP diffs in pp, AP64 sensitivity, and verdict status."""
    ap_diffs_by_seed: dict[str, float] = {}
    ap_diff_values: list[float] = []
    for seed in seeds:
        left_ap = seed_map[seed][left]["ap"]
        right_ap = seed_map[seed][right]["ap"]
        assert left_ap is not None and right_ap is not None
        diff_pp = _clean_float((left_ap - right_ap) * 100.0)
        ap_diffs_by_seed[str(seed)] = diff_pp
        ap_diff_values.append(diff_pp)

    mean_pp = _clean_float(statistics.fmean(ap_diff_values))
    sd_pp = _clean_float(statistics.stdev(ap_diff_values))
    wins = sum(1 for value in ap_diff_values if value > 0.0)

    ap64_diffs_by_seed: dict[str, float | None] = {}
    ap64_diff_values: list[float] = []
    missing_seeds: list[str] = []
    flipped_seeds: list[str] = []

    for seed in seeds:
        seed_key = str(seed)
        left_ap64 = seed_map[seed][left].get("ap64")
        right_ap64 = seed_map[seed][right].get("ap64")
        if left_ap64 is None or right_ap64 is None:
            ap64_diffs_by_seed[seed_key] = None
            missing_seeds.append(seed_key)
        else:
            diff64_pp = _clean_float((left_ap64 - right_ap64) * 100.0)
            ap64_diffs_by_seed[seed_key] = diff64_pp
            ap64_diff_values.append(diff64_pp)
            if _sign(ap_diffs_by_seed[seed_key]) != _sign(diff64_pp):
                flipped_seeds.append(seed_key)

    missing_ap64 = bool(missing_seeds)
    seed_direction_flip = bool(flipped_seeds)

    if not missing_ap64:
        ap64_mean_pp: float | None = _clean_float(statistics.fmean(ap64_diff_values))
        ap64_sd_pp: float | None = _clean_float(statistics.stdev(ap64_diff_values))
        mean_direction_flip = _sign(mean_pp) != _sign(ap64_mean_pp)
    else:
        ap64_mean_pp = None
        ap64_sd_pp = None
        mean_direction_flip = False

    direction_flip = seed_direction_flip or mean_direction_flip
    stable = (not missing_ap64) and (not direction_flip)

    all_positive = all(value > 0.0 for value in ap_diff_values)
    all_negative = all(value < 0.0 for value in ap_diff_values)

    if missing_ap64:
        status = "inconclusive"
        reason = "missing_ap64"
    elif direction_flip:
        status = "inconclusive"
        reason = "direction_flip"
    elif all_positive and stable:
        status = "favorable"
        reason = "all_positive_and_stable"
    elif all_negative and stable:
        status = "unfavorable"
        reason = "all_negative_and_stable"
    else:
        status = "inconclusive"
        reason = "not_unanimously_signed"

    return {
        "left": left,
        "right": right,
        "tier": tier,
        "by_seed": ap_diffs_by_seed,
        "mean": mean_pp,
        "sd": sd_pp,
        "wins": wins,
        "n_seeds": len(seeds),
        "sensitivity": {
            "available": not missing_ap64,
            "missing_ap64": missing_ap64,
            "missing_seeds": missing_seeds,
            "by_seed": ap64_diffs_by_seed,
            "mean": ap64_mean_pp,
            "sd": ap64_sd_pp,
            "seed_direction_flip": seed_direction_flip,
            "mean_direction_flip": mean_direction_flip,
            "direction_flip": direction_flip,
            "flipped_seeds": flipped_seeds,
            "stable": stable,
        },
        "status": status,
        "reason": reason,
    }


def summarize(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize 48 evaluation rows into JSON-safe metric stats and paired AP comparisons."""
    indexed = _validate_and_index_rows(rows)
    tasks_output: dict[str, Any] = {}

    for task in _ordered_tasks(indexed.keys()):
        seed_map = indexed[task]
        seeds = sorted(seed_map.keys())

        arm_metrics_summary: dict[str, dict[str, dict[str, Any]]] = {}
        for arm in _ARMS:
            metric_keys: set[str] = {"ap", "ap64"}
            for seed in seeds:
                metric_keys.update(seed_map[seed][arm].keys())

            arm_summary: dict[str, dict[str, Any]] = {}
            for metric_name in _ordered_metric_names(metric_keys):
                valid_values = [
                    value
                    for seed in seeds
                    if (value := seed_map[seed][arm].get(metric_name)) is not None
                ]
                arm_summary[metric_name] = _summarize_values(valid_values)
            arm_metrics_summary[arm] = arm_summary

        comparisons_output: dict[str, dict[str, Any]] = {}
        for pair_name, left, right, tier in _COMPARISONS:
            comparisons_output[pair_name] = _summarize_comparison(
                seed_map,
                seeds,
                left=left,
                right=right,
                tier=tier,
            )

        tasks_output[task] = {
            "seeds": seeds,
            "metrics": arm_metrics_summary,
            "comparisons": comparisons_output,
        }

    return {
        "row_count": _EXPECTED_ROW_COUNT,
        "tasks": tasks_output,
    }
