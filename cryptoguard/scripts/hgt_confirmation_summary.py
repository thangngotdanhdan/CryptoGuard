"""Summarize verified HGT confirmation/pilot bundles against frozen GraphSAGE baselines."""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import hgt_study
import numpy as np

_BASELINE_CODES: tuple[str, ...] = ("G-T1", "G-A1", "G-T2", "G-A2")
_BASELINE_CODE_MAP: dict[str, str] = {
    "t1": "G-T1",
    "a1": "G-A1",
    "t2": "G-T2",
    "a2": "G-A2",
    "g-t1": "G-T1",
    "g-a1": "G-A1",
    "g-t2": "G-T2",
    "g-a2": "G-A2",
}
_METRICS: tuple[str, ...] = ("ap", "roc_auc", "f1_05", "mcc_05", "f1_opt", "mcc_opt")


def _as_int(value: Any, label: str, *, allow_str: bool = False) -> int:
    if isinstance(value, bool):
        raise TypeError(f"Expected int for {label}, got bool")
    if isinstance(value, numbers.Integral):
        return int(value)
    if allow_str and isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"Expected int for {label}, got {value!r}") from exc
    raise ValueError(f"Expected int for {label}, got {type(value).__name__}")


def _as_nonneg_int(value: Any, label: str, *, allow_str: bool = False) -> int:
    out = _as_int(value, label, allow_str=allow_str)
    if out < 0:
        raise ValueError(f"Expected non-negative int for {label}, got {out}")
    return out


def _as_float(value: Any, label: str, *, allow_str: bool = False) -> float:
    if isinstance(value, bool):
        raise TypeError(f"Expected float for {label}, got bool")
    if isinstance(value, numbers.Real):
        out = float(value)
    elif allow_str and isinstance(value, str):
        try:
            out = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"Expected float for {label}, got {value!r}") from exc
    else:
        raise ValueError(f"Expected float for {label}, got {type(value).__name__}")
    if not math.isfinite(out):
        raise ValueError(f"Expected finite float for {label}, got {out!r}")
    return out


def _as_nonneg_float(value: Any, label: str, *, allow_str: bool = False) -> float:
    out = _as_float(value, label, allow_str=allow_str)
    if out < 0.0:
        raise ValueError(f"Expected non-negative float for {label}, got {out}")
    return out


def _as_optional_float(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _as_float(value, label)


def _require_mapping(obj: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected mapping for {label}, got {type(obj).__name__}")
    return obj


def _require_key(mapping: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing key {key!r} in {label}")
    return mapping[key]


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Missing {label}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read {label}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {label}")
    return data


def _read_jsonl_objects(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing {label}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise TypeError(f"Expected JSON object at line {line_no} of {label}")
                rows.append(item)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read {label}") from exc
    if not rows:
        raise ValueError(f"Empty {label}")
    return rows


def _is_sign_reversal(primary: float, diagnostic: float) -> bool:
    return (primary > 0.0 and diagnostic < 0.0) or (primary < 0.0 and diagnostic > 0.0)


def _mean_sd(values: list[float | None]) -> tuple[float | None, float | None]:
    if any(v is None for v in values):
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def _normalize_bundles(
    bundles: Mapping[tuple[str, int], PathLike[str] | str],
) -> dict[tuple[str, int], Path]:
    if not isinstance(bundles, Mapping):
        raise TypeError("bundles must be a mapping of (code, seed) to Path")
    expected_keys = {(code, seed) for code in hgt_study.CODES for seed in hgt_study.SEEDS}
    normalized: dict[tuple[str, int], Path] = {}
    for key, raw_path in bundles.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Invalid bundle key: {key!r}")
        k_code, k_seed = key
        if (
            not isinstance(k_code, str)
            or isinstance(k_seed, bool)
            or not isinstance(k_seed, numbers.Integral)
        ):
            raise TypeError(f"Invalid bundle key: {key!r}")
        norm_key = (k_code, int(k_seed))
        if norm_key in normalized:
            raise ValueError(f"Duplicate bundle key: {norm_key!r}")
        if not isinstance(raw_path, (str, PathLike)):
            raise TypeError(f"Invalid bundle path type for {norm_key!r}")
        bundle_dir = Path(raw_path)
        if not bundle_dir.is_dir():
            raise ValueError(f"Bundle directory missing for {norm_key!r}")
        normalized[norm_key] = bundle_dir

    missing = expected_keys - normalized.keys()
    extra = normalized.keys() - expected_keys
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing={sorted(missing)}")
        if extra:
            parts.append(f"unexpected={sorted(extra)}")
        raise ValueError("Bundle key mismatch: " + ", ".join(parts))
    return normalized


def _parse_parameters(parameters: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping of code to active parameter count")
    parsed: dict[str, int] = {}
    for code in hgt_study.CODES:
        if code not in parameters:
            raise ValueError(f"Missing active parameter count for code {code!r}")
        count = _as_int(parameters[code], f"parameters[{code!r}]")
        if count <= 0:
            raise ValueError(f"Active parameter count must be positive for code {code!r}")
        parsed[code] = count
    return parsed


def _parse_baselines(
    baseline: Iterable[Mapping[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    if isinstance(baseline, (str, bytes, Mapping)) or not isinstance(baseline, Iterable):
        raise TypeError("baseline must be an iterable of row mappings")

    matched: dict[tuple[str, int], dict[str, Any]] = {}
    for idx, raw_row in enumerate(baseline):
        row = _require_mapping(raw_row, f"baseline[{idx}]")
        raw_code = str(_require_key(row, "code", f"baseline[{idx}]")).strip().lower()
        g_code = _BASELINE_CODE_MAP.get(raw_code)
        if g_code is None:
            continue

        seed = _as_int(
            _require_key(row, "seed", f"baseline[{idx}]"), f"baseline[{idx}].seed", allow_str=True
        )
        if seed not in hgt_study.SEEDS:
            continue
        key = (g_code, seed)
        if key in matched:
            raise ValueError(f"Duplicate baseline entry for ({g_code}, {seed})")

        ctx = f"baseline ({g_code}, {seed})"
        task = str(_require_key(row, "task", ctx)).strip()
        if not task:
            raise ValueError(f"Empty task in {ctx}")
        n = _as_int(_require_key(row, "n", ctx), f"{ctx}.n", allow_str=True)
        if n <= 0:
            raise ValueError(f"Expected positive n in {ctx}, got {n}")
        n_pos = _as_nonneg_int(
            _require_key(row, "positive", ctx), f"{ctx}.positive", allow_str=True
        )
        if n_pos > n:
            raise ValueError(f"positive exceeds n in {ctx}: {n_pos} > {n}")
        ap = _as_float(_require_key(row, "ap", ctx), f"{ctx}.ap", allow_str=True)
        params = _as_int(_require_key(row, "parameters", ctx), f"{ctx}.parameters", allow_str=True)
        if params <= 0:
            raise ValueError(f"Expected positive parameters in {ctx}, got {params}")
        train_dur = _as_nonneg_float(
            _require_key(row, "train_duration_sec", ctx),
            f"{ctx}.train_duration_sec",
            allow_str=True,
        )

        matched[key] = {
            "code": g_code,
            "seed": seed,
            "task": task,
            "n": n,
            "n_pos": n_pos,
            "ap": ap,
            "parameters": params,
            "train_s": train_dur,
            "train_duration_sec": train_dur,
        }

    expected = {(g_code, seed) for g_code in _BASELINE_CODES for seed in hgt_study.SEEDS}
    missing = expected - matched.keys()
    if missing:
        raise ValueError(f"Missing matched baseline entries: {sorted(missing)}")

    ordered: list[dict[str, Any]] = []
    for g_code in _BASELINE_CODES:
        supports = {
            (matched[(g_code, seed)]["n"], matched[(g_code, seed)]["n_pos"])
            for seed in hgt_study.SEEDS
        }
        if len(supports) != 1:
            raise ValueError(f"Inconsistent baseline support across seeds for {g_code}")
        for seed in hgt_study.SEEDS:
            ordered.append(matched[(g_code, seed)])

    return matched, ordered


def _cohort_key(code: str, n: int, n_pos: int) -> str:
    task_suffix = code.split("-", 1)[1]
    return f"{task_suffix[0]}:{n}:{n_pos}"


def summarize(
    bundles: Mapping[tuple[str, int], PathLike[str] | str],
    baseline: Iterable[Mapping[str, Any]],
    parameters: Mapping[str, int],
) -> dict[str, Any]:
    """Build a JSON-ready validation summary for all 18 runs, 6 models, and 8 paired contrasts."""
    bundle_map = _normalize_bundles(bundles)
    param_map = _parse_parameters(parameters)
    baseline_map, baselines = _parse_baselines(baseline)

    gpu_table: dict[tuple[str, int], tuple[str, float]] = {}
    cpu_table: dict[tuple[str, int], tuple[str, float]] = {}

    for g_code in _BASELINE_CODES:
        for seed in hgt_study.SEEDS:
            base = baseline_map[(g_code, seed)]
            cohort = _cohort_key(g_code, base["n"], base["n_pos"])
            gpu_table[(g_code, seed)] = (cohort, base["ap"])
            cpu_table[(g_code, seed)] = (cohort, base["ap"])

    runs: list[dict[str, Any]] = []
    runs_by_code: dict[str, list[dict[str, Any]]] = {code: [] for code in hgt_study.CODES}

    for code in hgt_study.CODES:
        task_suffix = code.split("-", 1)[1]
        matched_g = f"G-{task_suffix}"
        for seed in hgt_study.SEEDS:
            bundle_dir = bundle_map[(code, seed)]
            ctx = f"({code}, {seed})"

            metrics = _read_json_object(bundle_dir / "metrics.json", f"metrics.json for {ctx}")
            verification = _read_json_object(
                bundle_dir / "verification.json",
                f"verification.json for {ctx}",
            )
            history = _read_jsonl_objects(bundle_dir / "history.jsonl", f"history.jsonl for {ctx}")

            if _require_key(verification, "passed", f"verification.json for {ctx}") is not True:
                raise ValueError(f"Verification did not pass for {ctx}")

            n = _as_int(
                _require_key(metrics, "n", f"metrics.json for {ctx}"), f"metrics.n for {ctx}"
            )
            n_pos = _as_nonneg_int(
                _require_key(metrics, "n_pos", f"metrics.json for {ctx}"),
                f"metrics.n_pos for {ctx}",
            )
            if "n_neg" in metrics:
                n_neg = _as_nonneg_int(metrics["n_neg"], f"metrics.n_neg for {ctx}")
                if n_pos + n_neg != n:
                    raise ValueError(f"Inconsistent support counts in metrics.json for {ctx}")

            base = baseline_map[(matched_g, seed)]
            if n != base["n"] or n_pos != base["n_pos"]:
                raise ValueError(
                    f"Support mismatch for {ctx}: "
                    f"metrics (n={n}, n_pos={n_pos}) != baseline {matched_g} (n={base['n']}, n_pos={base['n_pos']})"
                )

            ap = _as_float(
                _require_key(metrics, "ap", f"metrics.json for {ctx}"), f"metrics.ap for {ctx}"
            )
            roc_auc = _as_optional_float(
                _require_key(metrics, "roc_auc", f"metrics.json for {ctx}"),
                f"metrics.roc_auc for {ctx}",
            )

            at_0_5 = _require_mapping(
                _require_key(metrics, "at_0_5", f"metrics.json for {ctx}"),
                f"metrics.at_0_5 for {ctx}",
            )
            at_0_5_ge = _require_mapping(
                _require_key(at_0_5, "at_ge", f"metrics.at_0_5 for {ctx}"),
                f"metrics.at_0_5.at_ge for {ctx}",
            )
            f1_05 = _as_optional_float(
                _require_key(at_0_5_ge, "f1", f"metrics.at_0_5.at_ge for {ctx}"), f"f1_05 for {ctx}"
            )
            mcc_05 = _as_optional_float(
                _require_key(at_0_5_ge, "mcc", f"metrics.at_0_5.at_ge for {ctx}"),
                f"mcc_05 for {ctx}",
            )

            at_opt = _require_mapping(
                _require_key(metrics, "at_opt", f"metrics.json for {ctx}"),
                f"metrics.at_opt for {ctx}",
            )
            at_opt_ge = _require_mapping(
                _require_key(at_opt, "at_ge", f"metrics.at_opt for {ctx}"),
                f"metrics.at_opt.at_ge for {ctx}",
            )
            f1_opt = _as_optional_float(
                _require_key(at_opt_ge, "f1", f"metrics.at_opt.at_ge for {ctx}"),
                f"f1_opt for {ctx}",
            )
            mcc_opt = _as_optional_float(
                _require_key(at_opt_ge, "mcc", f"metrics.at_opt.at_ge for {ctx}"),
                f"mcc_opt for {ctx}",
            )

            at_opt_ties = _require_mapping(
                _require_key(at_opt, "ties", f"metrics.at_opt for {ctx}"),
                f"metrics.at_opt.ties for {ctx}",
            )
            ties_opt = _as_nonneg_int(
                _require_key(at_opt_ties, "pos", f"at_opt.ties for {ctx}"), f"ties_pos for {ctx}"
            ) + _as_nonneg_int(
                _require_key(at_opt_ties, "neg", f"at_opt.ties for {ctx}"),
                f"ties_neg for {ctx}",
            )

            seconds = _as_nonneg_float(
                _require_key(verification, "seconds", f"verification.json for {ctx}"),
                f"seconds for {ctx}",
            )
            peak_cpu_mib = _as_nonneg_float(
                _require_key(verification, "peak_cpu_mib", f"verification.json for {ctx}"),
                f"peak_cpu_mib for {ctx}",
            )
            peak_reserved_mib = _as_nonneg_float(
                _require_key(verification, "peak_reserved_mib", f"verification.json for {ctx}"),
                f"verification.peak_reserved_mib for {ctx}",
            )
            peak_allocated_mib = _as_nonneg_float(
                _require_key(verification, "peak_allocated_mib", f"verification.json for {ctx}"),
                f"verification.peak_allocated_mib for {ctx}",
            )

            replay = _require_mapping(
                _require_key(verification, "replay", f"verification.json for {ctx}"),
                f"replay for {ctx}",
            )
            checkpoint = _require_mapping(
                _require_key(replay, "checkpoint", f"replay for {ctx}"), f"checkpoint for {ctx}"
            )
            ckpt_seed = _as_int(
                _require_key(checkpoint, "seed", f"checkpoint for {ctx}"),
                f"checkpoint.seed for {ctx}",
            )
            if ckpt_seed != seed:
                raise ValueError(f"Checkpoint seed mismatch for {ctx}: got {ckpt_seed}")
            best_epoch = _as_nonneg_int(
                _require_key(checkpoint, "epoch", f"checkpoint for {ctx}"), f"best_epoch for {ctx}"
            )

            cpu_fp64 = _require_mapping(
                _require_key(replay, "cpu_fp64", f"replay for {ctx}"), f"cpu_fp64 for {ctx}"
            )
            cpu_ap = _as_float(
                _require_key(cpu_fp64, "ap", f"cpu_fp64 for {ctx}"), f"cpu_ap for {ctx}"
            )
            flips = _require_mapping(
                _require_key(cpu_fp64, "flips", f"cpu_fp64 for {ctx}"), f"cpu_fp64.flips for {ctx}"
            )
            cpu_flips_05 = _as_nonneg_int(
                _require_key(flips, "at_0_5", f"cpu_fp64.flips for {ctx}"),
                f"cpu_flips_05 for {ctx}",
            )
            cpu_flips_opt = _as_nonneg_int(
                _require_key(flips, "at_frozen_opt", f"cpu_fp64.flips for {ctx}"),
                f"cpu_flips_opt for {ctx}",
            )
            prob_drift = _require_mapping(
                _require_key(cpu_fp64, "prob_drift", f"cpu_fp64 for {ctx}"),
                f"cpu_fp64.prob_drift for {ctx}",
            )
            cpu_max_error = _as_nonneg_float(
                _require_key(prob_drift, "max_abs", f"cpu_fp64.prob_drift for {ctx}"),
                f"cpu_max_error for {ctx}",
            )

            train_times: list[float] = []
            inference_times: list[float] = []
            updates = 0
            exposure = 0
            sampled_edges = 0
            truncated_edges = 0

            for ep_idx, ep_row in enumerate(history):
                ep_ctx = f"history.jsonl[{ep_idx}] for {ctx}"
                train_times.append(
                    _as_nonneg_float(
                        _require_key(ep_row, "train_s", ep_ctx), f"train_s in {ep_ctx}"
                    )
                )
                inference_times.append(
                    _as_nonneg_float(
                        _require_key(ep_row, "inference_s", ep_ctx), f"inference_s in {ep_ctx}"
                    )
                )
                updates += _as_nonneg_int(
                    _require_key(ep_row, "updates", ep_ctx), f"updates in {ep_ctx}"
                )
                ep_alloc = _as_nonneg_float(
                    _require_key(ep_row, "peak_allocated_mib", ep_ctx),
                    f"peak_allocated_mib in {ep_ctx}",
                )
                ep_res = _as_nonneg_float(
                    _require_key(ep_row, "peak_reserved_mib", ep_ctx),
                    f"peak_reserved_mib in {ep_ctx}",
                )
                peak_allocated_mib = max(peak_allocated_mib, ep_alloc)
                peak_reserved_mib = max(peak_reserved_mib, ep_res)
                sampled_edges += _as_nonneg_int(
                    _require_key(ep_row, "sampled_edges", ep_ctx),
                    f"sampled_edges in {ep_ctx}",
                )
                truncated_edges += _as_nonneg_int(
                    _require_key(ep_row, "truncated_edges", ep_ctx),
                    f"truncated_edges in {ep_ctx}",
                )
                exp_map = _require_mapping(
                    _require_key(ep_row, "exposure_total", ep_ctx),
                    f"exposure_total in {ep_ctx}",
                )
                for node_type, count in exp_map.items():
                    exposure += _as_nonneg_int(count, f"exposure_total[{node_type!r}] in {ep_ctx}")

            run_row: dict[str, Any] = {
                "code": code,
                "seed": int(seed),
                "ap": ap,
                "roc_auc": roc_auc,
                "f1_05": f1_05,
                "mcc_05": mcc_05,
                "f1_opt": f1_opt,
                "mcc_opt": mcc_opt,
                "parameters": param_map[code],
                "best_epoch": best_epoch,
                "epochs": len(history),
                "updates": updates,
                "seconds": seconds,
                "train_s": float(math.fsum(train_times)),
                "inference_s": float(math.fsum(inference_times)),
                "peak_reserved_mib": peak_reserved_mib,
                "peak_allocated_mib": peak_allocated_mib,
                "peak_cpu_mib": peak_cpu_mib,
                "exposure": exposure,
                "sampled_edges": sampled_edges,
                "truncated_edges": truncated_edges,
                "ties_opt": ties_opt,
                "cpu_flips_opt": cpu_flips_opt,
                "cpu_flips_05": cpu_flips_05,
                "cpu_max_error": cpu_max_error,
                "cpu_ap": cpu_ap,
            }
            runs.append(run_row)
            runs_by_code[code].append(run_row)

            cohort = _cohort_key(code, n, n_pos)
            gpu_table[(code, seed)] = (cohort, ap)
            cpu_table[(code, seed)] = (cohort, cpu_ap)

    models: list[dict[str, Any]] = []
    for code in hgt_study.CODES:
        code_runs = runs_by_code[code]
        model_row: dict[str, Any] = {
            "code": code,
            "parameters": param_map[code],
        }
        for metric in _METRICS:
            mean_val, sd_val = _mean_sd([row[metric] for row in code_runs])
            model_row[f"{metric}_mean"] = mean_val
            model_row[f"{metric}_sd"] = sd_val
        model_row["seconds_mean"] = float(
            np.mean(np.asarray([row["seconds"] for row in code_runs], dtype=np.float64))
        )
        models.append(model_row)

    pairs = hgt_study.paired(gpu_table)
    cpu_pairs = hgt_study.paired(cpu_table)

    sign_reversals: list[dict[str, Any]] = []
    for lhs, rhs in hgt_study.PAIRS:
        pair_name = f"{lhs} - {rhs}"
        gpu_entry = pairs[pair_name]
        cpu_entry = cpu_pairs[pair_name]
        seed_reversals = [
            {
                "seed": int(seed),
                "delta_pp": float(d_gpu),
                "cpu_delta_pp": float(d_cpu),
            }
            for seed, d_gpu, d_cpu in zip(
                hgt_study.SEEDS,
                gpu_entry["deltas_pp"],
                cpu_entry["deltas_pp"],
            )
            if _is_sign_reversal(d_gpu, d_cpu)
        ]
        mean_reversal = _is_sign_reversal(gpu_entry["mean_pp"], cpu_entry["mean_pp"])
        if seed_reversals or mean_reversal:
            scopes: list[str] = []
            if seed_reversals:
                scopes.append("seed")
            if mean_reversal:
                scopes.append("mean")
            sign_reversals.append(
                {
                    "pair": pair_name,
                    "lhs": lhs,
                    "rhs": rhs,
                    "status": "inconclusive",
                    "scopes": scopes,
                    "mean_reversal": mean_reversal,
                    "mean_pp": float(gpu_entry["mean_pp"]),
                    "cpu_mean_pp": float(cpu_entry["mean_pp"]),
                    "seed_reversals": seed_reversals,
                }
            )

    result: dict[str, Any] = {
        "runs": runs,
        "models": models,
        "pairs": pairs,
        "cpu_pairs": cpu_pairs,
        "sign_reversals": sign_reversals,
        "baselines": baselines,
    }
    json.dumps(result, allow_nan=False)
    return result
