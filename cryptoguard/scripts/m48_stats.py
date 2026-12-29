"""Pure-NumPy statistics for embedding diagnostics, calibration, and arm summaries."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

EMBEDDING_DIM = 64
DRIFT_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("15-19", 15, 19),
    ("20-24", 20, 24),
    ("25-29", 25, 29),
    ("30-34", 30, 34),
)
CALIBRATION_BINS = 10
TASKS: tuple[str, ...] = ("transaction", "address")
ARMS: tuple[str, ...] = ("X", "Z", "XZ", "XN", "XS", "G")
OTHER_ARMS: tuple[str, ...] = ("X", "Z", "XN", "XS", "G")
SEEDS: tuple[int, ...] = (42, 123, 2024)
EXPECTED_ROW_COUNT = len(TASKS) * len(ARMS) * len(SEEDS)


class SchemaError(ValueError):
    """Rejected input record, tensor or schema. Treat as an invalid fixture or artifact."""


def _clean_float(value: float) -> float:
    """Convert scalar to finite Python float without negative zero."""
    out = float(value)
    if not math.isfinite(out):
        raise SchemaError(f"Non-finite statistic produced: {value!r}")
    return 0.0 if out == 0.0 else out


def _reject_non_numeric_dtype(raw: np.ndarray, name: str, *, allow_bool: bool = False) -> None:
    """Reject complex, string, datetime, and disallowed boolean array dtypes."""
    if np.iscomplexobj(raw):
        raise SchemaError(f"{name} must be real-valued, not complex")
    if not allow_bool and raw.dtype == np.bool_:
        raise SchemaError(f"{name} must be numeric, not boolean")
    if raw.dtype.kind in ("U", "S", "M", "m"):
        raise SchemaError(f"{name} must contain numeric values")
    if raw.dtype == object:
        for item in raw.flat:
            if item is None:
                continue
            if isinstance(item, (str, bytes, complex, np.complexfloating)):
                raise SchemaError(f"{name} must contain real numeric values")
            if not allow_bool and isinstance(item, (bool, np.bool_)):
                raise SchemaError(f"{name} must be numeric, not boolean")


def _validate_2d_real_finite(data: Any, name: str) -> np.ndarray:
    """Validate a 2D non-empty finite real NumPy float64 matrix."""
    raw = np.asarray(data)
    _reject_non_numeric_dtype(raw, name, allow_bool=False)
    if raw.ndim != 2:
        raise SchemaError(f"{name} must be 2D, got {raw.ndim}D")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise SchemaError(f"{name} must be non-empty, got shape {raw.shape}")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{name} must contain numeric values") from exc
    nonfinite = int(np.sum(~np.isfinite(arr)))
    if nonfinite > 0:
        raise SchemaError(f"{name} contains {nonfinite} non-finite value(s)")
    return arr


def _validate_steps(steps: Any, expected_len: int) -> np.ndarray:
    """Validate 1D finite integer time steps matching sample count."""
    raw = np.asarray(steps)
    _reject_non_numeric_dtype(raw, "steps", allow_bool=False)
    if raw.ndim != 1:
        raise SchemaError(f"steps must be 1D, got {raw.ndim}D")
    if raw.shape[0] != expected_len:
        raise SchemaError(f"steps length {raw.shape[0]} does not match sample count {expected_len}")
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.int64, copy=False)
    try:
        arr_f = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaError("steps must contain integer values") from exc
    nonfinite = int(np.sum(~np.isfinite(arr_f)))
    if nonfinite > 0:
        raise SchemaError(f"steps contains {nonfinite} non-finite value(s)")
    if not np.all(np.floor(arr_f) == arr_f):
        raise SchemaError("steps must contain integer values")
    return arr_f.astype(np.int64)


def _summarize_1d(values: np.ndarray) -> dict[str, float]:
    """Return quantile, mean, and sample standard deviation summary of a 1D array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise SchemaError("Cannot summarize an empty array")
    if arr.size == 1 or bool(np.all(arr == arr[0])):
        val = _clean_float(arr[0])
        return {
            "min": val,
            "p05": val,
            "p25": val,
            "median": val,
            "p75": val,
            "p95": val,
            "max": val,
            "mean": val,
            "std": 0.0,
        }
    p05, p25, med, p75, p95 = np.percentile(arr, [5.0, 25.0, 50.0, 75.0, 95.0])
    return {
        "min": _clean_float(np.min(arr)),
        "p05": _clean_float(p05),
        "p25": _clean_float(p25),
        "median": _clean_float(med),
        "p75": _clean_float(p75),
        "p95": _clean_float(p95),
        "max": _clean_float(np.max(arr)),
        "mean": _clean_float(np.mean(arr)),
        "std": _clean_float(np.std(arr, ddof=1)),
    }


def _center_matrix(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center columns while clamping exact-constant columns to exact zero."""
    const_mask = np.all(arr == arr[0:1, :], axis=0)
    centered = arr - np.mean(arr, axis=0)
    if np.any(const_mask):
        centered[:, const_mask] = 0.0
    return centered, const_mask


def _per_dim_variance(arr: np.ndarray) -> np.ndarray:
    """Compute sample variance per column (0.0 when n <= 1 or column is constant)."""
    n, d = arr.shape
    if n <= 1:
        return np.zeros(d, dtype=np.float64)
    const_mask = np.all(arr == arr[0:1, :], axis=0)
    var = np.maximum(np.var(arr, axis=0, ddof=1), 0.0)
    if np.any(const_mask):
        var = var.copy()
        var[const_mask] = 0.0
    return var


def _norm_summary(arr: np.ndarray) -> dict[str, Any]:
    """Summarize row-wise L2 and L1 norms."""
    l2 = np.linalg.norm(arr, axis=1)
    l1 = np.linalg.norm(arr, ord=1, axis=1)
    zero_norm_count = int(np.sum(l2 == 0.0))
    return {
        "l2": _summarize_1d(l2),
        "l1": _summarize_1d(l1),
        "zero_norm_count": zero_norm_count,
        "zero_norm_rate": _clean_float(zero_norm_count / arr.shape[0]),
    }


def _zero_summary(arr: np.ndarray) -> dict[str, Any]:
    """Summarize exact-zero prevalence globally, per dimension, and per row."""
    zero_mask = arr == 0.0
    total_count = int(np.sum(zero_mask))
    per_dim_rate = np.mean(zero_mask, axis=0)
    all_zero_dims = [int(i) for i in np.flatnonzero(np.all(zero_mask, axis=0))]
    all_zero_row_count = int(np.sum(np.all(zero_mask, axis=1)))
    return {
        "total_count": total_count,
        "total_rate": _clean_float(total_count / arr.size),
        "per_dim_rate": [_clean_float(v) for v in per_dim_rate],
        "per_dim_rate_summary": {
            "min": _clean_float(np.min(per_dim_rate)),
            "median": _clean_float(np.median(per_dim_rate)),
            "max": _clean_float(np.max(per_dim_rate)),
            "mean": _clean_float(np.mean(per_dim_rate)),
        },
        "all_zero_dims": all_zero_dims,
        "all_zero_dim_count": len(all_zero_dims),
        "all_zero_row_count": all_zero_row_count,
        "all_zero_row_rate": _clean_float(all_zero_row_count / arr.shape[0]),
    }


def _variance_and_near_constants(
    arr: np.ndarray, near_const_std: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-dimension sample variance and exact/near-constant indices."""
    var = _per_dim_variance(arr)
    std = np.sqrt(var)
    const_dims = [int(i) for i in np.flatnonzero(var == 0.0)]
    near_const_dims = [int(i) for i in np.flatnonzero(std <= near_const_std)]
    dim = arr.shape[1]
    variance_dict = {
        "per_dim": [_clean_float(v) for v in var],
        "summary": _summarize_1d(var),
        "total_variance": _clean_float(np.sum(var)),
    }
    near_const_dict = {
        "constant_dims": const_dims,
        "constant_count": len(const_dims),
        "constant_rate": _clean_float(len(const_dims) / dim),
        "near_constant_dims": near_const_dims,
        "near_constant_count": len(near_const_dims),
        "near_constant_rate": _clean_float(len(near_const_dims) / dim),
    }
    return variance_dict, near_const_dict


def _effective_rank_summary(arr: np.ndarray) -> dict[str, Any]:
    """Compute centered Roy-Vetterli effective rank and spectral summaries."""
    n, d = arr.shape
    max_rank = min(max(n - 1, 0), d)
    centered, _ = _center_matrix(arr)
    if max_rank == 0 or not np.any(centered):
        return {
            "effective_rank": 0.0,
            "covariance_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "numerical_rank": 0,
            "max_possible_rank": int(max_rank),
            "normalized_effective_rank": 0.0,
            "top1_variance_ratio": 0.0,
            "top5_variance_ratio": 0.0,
        }
    singular_values = np.linalg.svd(centered, compute_uv=False)
    s_max = float(singular_values[0]) if singular_values.size > 0 else 0.0
    if s_max <= 0.0:
        return {
            "effective_rank": 0.0,
            "covariance_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "numerical_rank": 0,
            "max_possible_rank": int(max_rank),
            "normalized_effective_rank": 0.0,
            "top1_variance_ratio": 0.0,
            "top5_variance_ratio": 0.0,
        }
    tol = max(n, d) * np.finfo(np.float64).eps * s_max
    s_pos = singular_values[singular_values > tol]
    if s_pos.size == 0:
        return {
            "effective_rank": 0.0,
            "covariance_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "numerical_rank": 0,
            "max_possible_rank": int(max_rank),
            "normalized_effective_rank": 0.0,
            "top1_variance_ratio": 0.0,
            "top5_variance_ratio": 0.0,
        }
    p_sv = s_pos / np.sum(s_pos)
    h_sv = max(0.0, float(-np.sum(p_sv * np.log(p_sv))))
    erank = _clean_float(math.exp(h_sv))

    eig = s_pos * s_pos
    total_eig = float(np.sum(eig))
    p_eig = eig / total_eig
    h_eig = max(0.0, float(-np.sum(p_eig * np.log(p_eig))))
    cov_erank = _clean_float(math.exp(h_eig))
    part_ratio = _clean_float((total_eig * total_eig) / float(np.sum(eig * eig)))

    return {
        "effective_rank": erank,
        "covariance_effective_rank": cov_erank,
        "participation_ratio": part_ratio,
        "numerical_rank": int(s_pos.size),
        "max_possible_rank": int(max_rank),
        "normalized_effective_rank": _clean_float(erank / max_rank),
        "top1_variance_ratio": _clean_float(float(eig[0]) / total_eig),
        "top5_variance_ratio": _clean_float(float(np.sum(eig[:5])) / total_eig),
    }


def _within_correlations(arr: np.ndarray, redundancy_corr: float) -> dict[str, Any]:
    """Compute pairwise within-matrix correlations and feature redundancy."""
    _, d = arr.shape
    total_pairs = int(d * (d - 1) // 2)
    centered, const_mask = _center_matrix(arr)
    norms = np.linalg.norm(centered, axis=0)
    valid = (~const_mask) & (norms > 0.0)
    k = int(np.sum(valid))
    if k < 2:
        return {
            "valid_dim_count": k,
            "constant_dim_count": int(d - k),
            "total_pair_count": total_pairs,
            "defined_pair_count": 0,
            "mean_abs_corr": None,
            "median_abs_corr": None,
            "p95_abs_corr": None,
            "max_abs_corr": None,
            "mean_max_abs_corr": None,
            "redundant_pair_count": 0,
            "redundant_pair_rate": 0.0,
            "highly_correlated_dim_count": 0,
            "highly_correlated_dim_rate": 0.0,
            "redundant_dim_count": 0,
            "redundant_dim_rate": 0.0,
        }
    unit = centered[:, valid] / norms[valid]
    corr = np.clip(unit.T @ unit, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    abs_corr = np.abs(corr)
    tri_i, tri_j = np.triu_indices(k, k=1)
    off_abs = abs_corr[tri_i, tri_j]

    abs_no_diag = abs_corr.copy()
    np.fill_diagonal(abs_no_diag, -1.0)
    row_max = np.max(abs_no_diag, axis=1)

    redundant_pair_count = int(np.sum(off_abs >= redundancy_corr))
    highly_corr_dims = int(np.sum(row_max >= redundancy_corr))

    kept: list[int] = []
    for idx in range(k):
        if any(abs_corr[idx, prev] >= redundancy_corr for prev in kept):
            continue
        kept.append(idx)
    redundant_dim_count = k - len(kept)

    return {
        "valid_dim_count": k,
        "constant_dim_count": int(d - k),
        "total_pair_count": total_pairs,
        "defined_pair_count": int(off_abs.size),
        "mean_abs_corr": _clean_float(np.mean(off_abs)),
        "median_abs_corr": _clean_float(np.median(off_abs)),
        "p95_abs_corr": _clean_float(np.percentile(off_abs, 95.0)),
        "max_abs_corr": _clean_float(np.max(off_abs)),
        "mean_max_abs_corr": _clean_float(np.mean(row_max)),
        "redundant_pair_count": redundant_pair_count,
        "redundant_pair_rate": _clean_float(redundant_pair_count / off_abs.size),
        "highly_correlated_dim_count": highly_corr_dims,
        "highly_correlated_dim_rate": _clean_float(highly_corr_dims / d),
        "redundant_dim_count": int(redundant_dim_count),
        "redundant_dim_rate": _clean_float(redundant_dim_count / d),
    }


def _cross_correlations(raw: np.ndarray, z: np.ndarray, redundancy_corr: float) -> dict[str, Any]:
    """Compute cross-correlations and linear redundancy between raw X and z."""
    d_raw = raw.shape[1]
    d_z = z.shape[1]
    total_pairs = int(d_raw * d_z)

    raw_c, raw_const = _center_matrix(raw)
    z_c, z_const = _center_matrix(z)
    raw_norms = np.linalg.norm(raw_c, axis=0)
    z_norms = np.linalg.norm(z_c, axis=0)
    raw_valid = (~raw_const) & (raw_norms > 0.0)
    z_valid = (~z_const) & (z_norms > 0.0)
    k_raw = int(np.sum(raw_valid))
    k_z = int(np.sum(z_valid))
    defined_pairs = int(k_raw * k_z)
    if defined_pairs == 0:
        return {
            "raw_valid_dim_count": k_raw,
            "z_valid_dim_count": k_z,
            "total_pair_count": total_pairs,
            "defined_pair_count": 0,
            "mean_abs_corr": None,
            "median_abs_corr": None,
            "p95_abs_corr": None,
            "max_abs_corr": None,
            "mean_max_abs_corr_per_z": None,
            "mean_max_abs_corr_per_raw": None,
            "redundant_pair_count": 0,
            "redundant_pair_rate": 0.0,
            "z_redundant_with_raw_count": 0,
            "z_redundant_with_raw_rate": 0.0,
        }
    u_raw = raw_c[:, raw_valid] / raw_norms[raw_valid]
    u_z = z_c[:, z_valid] / z_norms[z_valid]
    cross = np.abs(np.clip(u_raw.T @ u_z, -1.0, 1.0))
    flat = cross.ravel()
    max_per_z = np.max(cross, axis=0)
    max_per_raw = np.max(cross, axis=1)
    redundant_pair_count = int(np.sum(flat >= redundancy_corr))
    z_red_count = int(np.sum(max_per_z >= redundancy_corr))
    return {
        "raw_valid_dim_count": k_raw,
        "z_valid_dim_count": k_z,
        "total_pair_count": total_pairs,
        "defined_pair_count": defined_pairs,
        "mean_abs_corr": _clean_float(np.mean(flat)),
        "median_abs_corr": _clean_float(np.median(flat)),
        "p95_abs_corr": _clean_float(np.percentile(flat, 95.0)),
        "max_abs_corr": _clean_float(np.max(flat)),
        "mean_max_abs_corr_per_z": _clean_float(np.mean(max_per_z)),
        "mean_max_abs_corr_per_raw": _clean_float(np.mean(max_per_raw)),
        "redundant_pair_count": redundant_pair_count,
        "redundant_pair_rate": _clean_float(redundant_pair_count / defined_pairs),
        "z_redundant_with_raw_count": z_red_count,
        "z_redundant_with_raw_rate": _clean_float(z_red_count / d_z),
    }


def _ks_and_w1_1d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute exact 1D two-sample KS and 1-Wasserstein distances."""
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    all_vals = np.sort(np.concatenate([a_sorted, b_sorted]))
    cdf_a = np.searchsorted(a_sorted, all_vals, side="right") / float(a_sorted.size)
    cdf_b = np.searchsorted(b_sorted, all_vals, side="right") / float(b_sorted.size)
    diff = np.abs(cdf_a - cdf_b)
    ks = _clean_float(np.max(diff))
    deltas = np.diff(all_vals)
    w1 = _clean_float(np.sum(diff[:-1] * deltas)) if deltas.size > 0 else 0.0
    return ks, w1


def _window_matrix_stats(arr: np.ndarray) -> dict[str, Any]:
    """Summarize a matrix slice within a single time-step window."""
    l2 = np.linalg.norm(arr, axis=1)
    centroid = np.mean(arr, axis=0)
    var = _per_dim_variance(arr)
    erank = _effective_rank_summary(arr)["effective_rank"]
    return {
        "mean_norm_l2": _clean_float(np.mean(l2)),
        "std_norm_l2": 0.0
        if l2.size <= 1 or bool(np.all(l2 == l2[0]))
        else _clean_float(np.std(l2, ddof=1)),
        "centroid_norm_l2": _clean_float(np.linalg.norm(centroid)),
        "mean_dim_variance": _clean_float(np.mean(var)),
        "effective_rank": erank,
    }


def _pair_drift(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compute distribution drift metrics from window a to window b."""
    dim = a.shape[1]
    mu_a = np.mean(a, axis=0)
    mu_b = np.mean(b, axis=0)
    delta_mu = mu_b - mu_a
    if np.array_equal(mu_a, mu_b):
        delta_mu = np.zeros(dim, dtype=np.float64)

    centroid_l2 = _clean_float(np.linalg.norm(delta_mu))
    centroid_l2_rms = _clean_float(centroid_l2 / math.sqrt(dim))
    mean_abs_shift = _clean_float(np.mean(np.abs(delta_mu)))

    norm_a = float(np.linalg.norm(mu_a))
    norm_b = float(np.linalg.norm(mu_b))
    if norm_a == 0.0 or norm_b == 0.0:
        cosine_dist: float | None = None
    elif np.array_equal(mu_a, mu_b):
        cosine_dist = 0.0
    else:
        cos_sim = float(np.clip(np.dot(mu_a, mu_b) / (norm_a * norm_b), -1.0, 1.0))
        cosine_dist = _clean_float(max(0.0, 1.0 - cos_sim))

    var_a = _per_dim_variance(a)
    var_b = _per_dim_variance(b)
    std_a = np.sqrt(var_a)
    std_b = np.sqrt(var_b)
    pooled_std = np.sqrt(0.5 * (var_a + var_b))

    smd_vals: list[float] = []
    degenerate_shifted = 0
    for j in range(dim):
        if pooled_std[j] > 0.0:
            smd_vals.append(float(abs(delta_mu[j]) / pooled_std[j]))
        elif delta_mu[j] == 0.0:
            smd_vals.append(0.0)
        else:
            degenerate_shifted += 1
    mean_smd: float | None = _clean_float(float(np.mean(smd_vals))) if smd_vals else None

    ks_vals = np.empty(dim, dtype=np.float64)
    w1_vals = np.empty(dim, dtype=np.float64)
    for j in range(dim):
        ks_vals[j], w1_vals[j] = _ks_and_w1_1d(a[:, j], b[:, j])

    l2_a = np.linalg.norm(a, axis=1)
    l2_b = np.linalg.norm(b, axis=1)
    norm_ks, norm_w1 = _ks_and_w1_1d(l2_a, l2_b)

    return {
        "centroid_l2": centroid_l2,
        "centroid_l2_rms": centroid_l2_rms,
        "centroid_cosine_distance": cosine_dist,
        "mean_abs_shift": mean_abs_shift,
        "mean_standardized_shift": mean_smd,
        "degenerate_shifted_dim_count": int(degenerate_shifted),
        "variance_l2_diff": _clean_float(np.linalg.norm(var_b - var_a)),
        "std_l2_diff": _clean_float(np.linalg.norm(std_b - std_a)),
        "mean_ks": _clean_float(np.mean(ks_vals)),
        "max_ks": _clean_float(np.max(ks_vals)),
        "mean_wasserstein1": _clean_float(np.mean(w1_vals)),
        "max_wasserstein1": _clean_float(np.max(w1_vals)),
        "norm_l2_mean_diff": _clean_float(np.mean(l2_b) - np.mean(l2_a)),
        "norm_l2_ks": norm_ks,
        "norm_l2_wasserstein1": norm_w1,
    }


def _drift_summary(raw: np.ndarray, z: np.ndarray, steps: np.ndarray) -> dict[str, Any]:
    """Compute per-window stats and adjacent/baseline drift across step windows."""
    slices_raw: dict[str, np.ndarray] = {}
    slices_z: dict[str, np.ndarray] = {}
    windows_out: dict[str, Any] = {}
    present_windows: list[str] = []
    missing_windows: list[str] = []
    in_window_mask = np.zeros(steps.shape[0], dtype=bool)

    for label, start, end in DRIFT_WINDOWS:
        mask = (steps >= start) & (steps <= end)
        in_window_mask |= mask
        count = int(np.sum(mask))
        if count > 0:
            r_sub = raw[mask]
            z_sub = z[mask]
            slices_raw[label] = r_sub
            slices_z[label] = z_sub
            present_windows.append(label)
            windows_out[label] = {
                "start_step": int(start),
                "end_step": int(end),
                "count": count,
                "present": True,
                "raw": _window_matrix_stats(r_sub),
                "z": _window_matrix_stats(z_sub),
            }
        else:
            missing_windows.append(label)
            windows_out[label] = {
                "start_step": int(start),
                "end_step": int(end),
                "count": 0,
                "present": False,
                "raw": None,
                "z": None,
            }

    labels = [w[0] for w in DRIFT_WINDOWS]

    def _compare(src: str, dst: str) -> dict[str, Any]:
        if src in slices_raw and dst in slices_raw:
            return {
                "from": src,
                "to": dst,
                "comparable": True,
                "raw": _pair_drift(slices_raw[src], slices_raw[dst]),
                "z": _pair_drift(slices_z[src], slices_z[dst]),
            }
        return {
            "from": src,
            "to": dst,
            "comparable": False,
            "raw": None,
            "z": None,
        }

    adjacent = {
        f"{labels[i]}->{labels[i + 1]}": _compare(labels[i], labels[i + 1])
        for i in range(len(labels) - 1)
    }
    baseline_label = labels[0]
    vs_baseline = {f"{baseline_label}->{dst}": _compare(baseline_label, dst) for dst in labels[1:]}

    def _rollup(key: str) -> dict[str, float | None]:
        adj_items = [v[key] for v in adjacent.values() if v["comparable"]]
        last_key = f"{labels[0]}->{labels[-1]}"
        last_item = vs_baseline[last_key][key] if vs_baseline[last_key]["comparable"] else None
        return {
            "max_adjacent_centroid_l2": max(
                (item["centroid_l2"] for item in adj_items), default=None
            ),
            "max_adjacent_mean_ks": max((item["mean_ks"] for item in adj_items), default=None),
            "max_adjacent_mean_wasserstein1": max(
                (item["mean_wasserstein1"] for item in adj_items), default=None
            ),
            "baseline_to_last_centroid_l2": (
                last_item["centroid_l2"] if last_item is not None else None
            ),
            "baseline_to_last_mean_ks": (last_item["mean_ks"] if last_item is not None else None),
            "baseline_to_last_mean_wasserstein1": (
                last_item["mean_wasserstein1"] if last_item is not None else None
            ),
        }

    in_window_count = int(np.sum(in_window_mask))
    return {
        "window_labels": labels,
        "in_window_count": in_window_count,
        "out_of_window_count": int(steps.shape[0] - in_window_count),
        "present_windows": present_windows,
        "missing_windows": missing_windows,
        "windows": windows_out,
        "adjacent": adjacent,
        "vs_baseline": vs_baseline,
        "summary": {
            "raw": _rollup("raw"),
            "z": _rollup("z"),
        },
    }


def diagnostics(
    raw: Any,
    z: Any,
    steps: Any,
    *,
    near_const_std: float = 1e-6,
    redundancy_corr: float = 0.95,
) -> dict[str, Any]:
    """Compute JSON-ready diagnostics for raw X, Nx64 embedding z, and time steps."""
    if isinstance(near_const_std, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise SchemaError(f"near_const_std must be finite and >= 0, got {near_const_std!r}")
    try:
        near_std_raw = float(near_const_std)
    except (TypeError, ValueError) as exc:
        raise SchemaError(
            f"near_const_std must be finite and >= 0, got {near_const_std!r}"
        ) from exc
    if not math.isfinite(near_std_raw) or near_std_raw < 0.0:
        raise SchemaError(f"near_const_std must be finite and >= 0, got {near_const_std!r}")

    if isinstance(redundancy_corr, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise SchemaError(f"redundancy_corr must be finite and in (0, 1], got {redundancy_corr!r}")
    try:
        red_thr_raw = float(redundancy_corr)
    except (TypeError, ValueError) as exc:
        raise SchemaError(
            f"redundancy_corr must be finite and in (0, 1], got {redundancy_corr!r}"
        ) from exc
    if not math.isfinite(red_thr_raw) or not (0.0 < red_thr_raw <= 1.0):
        raise SchemaError(f"redundancy_corr must be finite and in (0, 1], got {redundancy_corr!r}")

    raw_arr = _validate_2d_real_finite(raw, "raw")
    z_arr = _validate_2d_real_finite(z, "z")
    if z_arr.shape[1] != EMBEDDING_DIM:
        raise SchemaError(f"z must have {EMBEDDING_DIM} columns, got shape {z_arr.shape}")
    if z_arr.shape[0] != raw_arr.shape[0]:
        raise SchemaError(f"Row count mismatch: raw has {raw_arr.shape[0]}, z has {z_arr.shape[0]}")
    steps_arr = _validate_steps(steps, raw_arr.shape[0])

    near_std = _clean_float(near_std_raw)
    red_thr = _clean_float(red_thr_raw)

    raw_var, raw_near = _variance_and_near_constants(raw_arr, near_std)
    z_var, z_near = _variance_and_near_constants(z_arr, near_std)

    return {
        "n_samples": int(raw_arr.shape[0]),
        "raw_dim": int(raw_arr.shape[1]),
        "z_dim": EMBEDDING_DIM,
        "missingness": {
            "raw": {"nonfinite_count": 0, "nonfinite_rate": 0.0, "all_finite": True},
            "z": {"nonfinite_count": 0, "nonfinite_rate": 0.0, "all_finite": True},
            "steps": {"nonfinite_count": 0, "nonfinite_rate": 0.0, "all_finite": True},
        },
        "norms": {
            "raw": _norm_summary(raw_arr),
            "z": _norm_summary(z_arr),
        },
        "zeros": {
            "raw": _zero_summary(raw_arr),
            "z": _zero_summary(z_arr),
        },
        "variance": {
            "raw": raw_var,
            "z": z_var,
        },
        "near_constants": {
            "std_threshold": near_std,
            "raw": raw_near,
            "z": z_near,
        },
        "effective_rank": {
            "raw": _effective_rank_summary(raw_arr),
            "z": _effective_rank_summary(z_arr),
        },
        "correlations": {
            "redundancy_threshold": red_thr,
            "raw": _within_correlations(raw_arr, red_thr),
            "z": _within_correlations(z_arr, red_thr),
            "raw_z": _cross_correlations(raw_arr, z_arr, red_thr),
        },
        "drift": _drift_summary(raw_arr, z_arr, steps_arr),
    }


def calibration(y: Any, p: Any) -> dict[str, Any]:
    """Compute fixed 10-bin reliability diagram and ECE for binary labels y and probs p."""
    y_raw = np.asarray(y)
    _reject_non_numeric_dtype(y_raw, "y", allow_bool=True)
    if y_raw.ndim != 1 or y_raw.size == 0:
        raise SchemaError(f"y must be a non-empty 1D array, got shape {y_raw.shape}")
    try:
        y_arr = y_raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaError("y must contain binary values in {0, 1}") from exc
    if not np.all(np.isfinite(y_arr)):
        raise SchemaError("y contains non-finite values")
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise SchemaError("y must contain only binary values 0 or 1")

    p_raw = np.asarray(p)
    _reject_non_numeric_dtype(p_raw, "p", allow_bool=False)
    if p_raw.ndim != 1 or p_raw.size == 0:
        raise SchemaError(f"p must be a non-empty 1D array, got shape {p_raw.shape}")
    if p_raw.shape != y_arr.shape:
        raise SchemaError(f"Shape mismatch: y has {y_arr.shape}, p has {p_raw.shape}")
    try:
        p_arr = np.asarray(p_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaError("p must contain numeric probabilities in [0, 1]") from exc
    if not np.all(np.isfinite(p_arr)):
        raise SchemaError("p contains non-finite values")
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise SchemaError("p values must lie within [0, 1]")

    n = int(y_arr.size)
    edges = [k / float(CALIBRATION_BINS) for k in range(CALIBRATION_BINS + 1)]

    bins_out: list[dict[str, Any]] = []
    ece_terms: list[float] = []
    abs_gaps: list[float] = []
    nonempty_bins = 0

    for idx in range(CALIBRATION_BINS):
        lower = edges[idx]
        upper = edges[idx + 1]
        right_inclusive = idx == CALIBRATION_BINS - 1
        if right_inclusive:
            mask = (p_arr >= lower) & (p_arr <= upper)
        else:
            mask = (p_arr >= lower) & (p_arr < upper)
        count = int(np.sum(mask))
        weight = count / float(n)
        if count > 0:
            nonempty_bins += 1
            mean_pred = _clean_float(np.mean(p_arr[mask]))
            emp_rate = _clean_float(np.mean(y_arr[mask]))
            gap = _clean_float(mean_pred - emp_rate)
            abs_gap = _clean_float(abs(gap))
            contrib = _clean_float(weight * abs_gap)
            ece_terms.append(contrib)
            abs_gaps.append(abs_gap)
            bins_out.append(
                {
                    "bin_index": idx,
                    "lower": _clean_float(lower),
                    "upper": _clean_float(upper),
                    "right_inclusive": right_inclusive,
                    "count": count,
                    "weight": _clean_float(weight),
                    "mean_pred": mean_pred,
                    "empirical_rate": emp_rate,
                    "gap": gap,
                    "abs_gap": abs_gap,
                    "ece_contribution": contrib,
                }
            )
        else:
            bins_out.append(
                {
                    "bin_index": idx,
                    "lower": _clean_float(lower),
                    "upper": _clean_float(upper),
                    "right_inclusive": right_inclusive,
                    "count": 0,
                    "weight": 0.0,
                    "mean_pred": None,
                    "empirical_rate": None,
                    "gap": None,
                    "abs_gap": None,
                    "ece_contribution": 0.0,
                }
            )

    ece = _clean_float(math.fsum(ece_terms))
    mce = _clean_float(max(abs_gaps))
    mean_p = _clean_float(np.mean(p_arr))
    pos_rate = _clean_float(np.mean(y_arr))
    signed_ece = _clean_float(np.mean(p_arr - y_arr))
    brier = _clean_float(np.mean((p_arr - y_arr) ** 2))

    return {
        "n_samples": n,
        "n_bins": CALIBRATION_BINS,
        "nonempty_bins": nonempty_bins,
        "ece": ece,
        "mce": mce,
        "signed_ece": signed_ece,
        "brier_score": brier,
        "positive_rate": pos_rate,
        "mean_predicted_prob": mean_p,
        "bin_edges": [_clean_float(e) for e in edges],
        "bins": bins_out,
    }


def _validate_unit_scalar(value: Any, label: str) -> float:
    """Validate a finite real scalar in [0, 1], rejecting bools and strings."""
    if isinstance(value, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise SchemaError(f"{label} must be a real number in [0, 1], got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{label} must be a real number in [0, 1]") from exc
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise SchemaError(f"{label} must be finite and in [0, 1], got {value!r}")
    return 0.0 if out == 0.0 else out


def _validate_seed(value: Any) -> int:
    """Validate an integer seed in {42, 123, 2024}."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise SchemaError(f"seed must be an integer in {SEEDS}, got {value!r}")
    seed = int(value)
    if seed not in SEEDS:
        raise SchemaError(f"Unexpected seed {seed!r}; expected one of {SEEDS}")
    return seed


def _sign(value: float) -> int:
    """Return ternary sign (-1, 0, 1) including exact ties."""
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _sample_sd(values: Sequence[float]) -> float:
    """Compute sample standard deviation (ddof=1), returning exact 0.0 on constants."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1 or bool(np.all(arr == arr[0])):
        return 0.0
    return _clean_float(np.std(arr, ddof=1))


def summarize(rows: Any) -> dict[str, Any]:
    """Summarize full 36-row (2 tasks x 6 arms x 3 seeds) AP and FP64 sensitivity."""
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise SchemaError("rows must be an iterable of row mappings")
    row_list = list(rows)

    indexed: dict[tuple[str, str, int], tuple[float, float | None]] = {}
    for idx, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            raise SchemaError(f"Row at index {idx} must be a dict/mapping")
        for req in ("task", "arm", "seed", "ap"):
            if req not in row:
                raise SchemaError(f"Row at index {idx} missing required key {req!r}")
        task = row["task"]
        if not isinstance(task, str) or task not in TASKS:
            raise SchemaError(
                f"Row at index {idx} has invalid task {task!r}; expected one of {TASKS}"
            )
        arm = row["arm"]
        if not isinstance(arm, str) or arm not in ARMS:
            raise SchemaError(f"Row at index {idx} has invalid arm {arm!r}; expected one of {ARMS}")
        seed = _validate_seed(row["seed"])
        ap = _validate_unit_scalar(row["ap"], f"row[{idx}].ap")
        raw_ap64 = row.get("ap64", None)
        ap64 = None if raw_ap64 is None else _validate_unit_scalar(raw_ap64, f"row[{idx}].ap64")
        key = (task, arm, seed)
        if key in indexed:
            raise SchemaError(f"Duplicate (task, arm, seed) entry: {key!r}")
        indexed[key] = (ap, ap64)

    expected_keys = {(t, a, s) for t in TASKS for a in ARMS for s in SEEDS}
    missing_keys = sorted(expected_keys - set(indexed.keys()))
    if missing_keys or len(indexed) != EXPECTED_ROW_COUNT:
        raise SchemaError(
            f"Expected {EXPECTED_ROW_COUNT} unique combinations; "
            f"got {len(indexed)}, missing {len(missing_keys)} (e.g. {missing_keys[:3]})"
        )

    missing_fp64_count = sum(1 for _, ap64 in indexed.values() if ap64 is None)
    tasks_out: dict[str, Any] = {}
    all_inconclusive: list[dict[str, Any]] = []

    for task in TASKS:
        arms_out: dict[str, Any] = {}
        task_fp64_complete = True

        for arm in ARMS:
            ap_vals = [indexed[(task, arm, s)][0] for s in SEEDS]
            ap64_vals = [indexed[(task, arm, s)][1] for s in SEEDS]
            missing_seeds = [s for s, v in zip(SEEDS, ap64_vals) if v is None]
            arm_fp64_complete = len(missing_seeds) == 0
            if not arm_fp64_complete:
                task_fp64_complete = False
            ap64_present = [v for v in ap64_vals if v is not None]
            arms_out[arm] = {
                "individual_ap": {str(s): v for s, v in zip(SEEDS, ap_vals)},
                "mean_ap": _clean_float(math.fsum(sorted(ap_vals)) / len(SEEDS)),
                "sample_sd_ap": _sample_sd(ap_vals),
                "individual_ap64": {str(s): v for s, v in zip(SEEDS, ap64_vals)},
                "ap64_complete": arm_fp64_complete,
                "missing_ap64_seeds": missing_seeds,
                "mean_ap64": (
                    _clean_float(math.fsum(sorted(ap64_present)) / len(SEEDS))
                    if arm_fp64_complete
                    else None
                ),
                "sample_sd_ap64": (_sample_sd(ap64_present) if arm_fp64_complete else None),
            }

        paired_out: dict[str, Any] = {}
        task_inconclusive_arms: list[str] = []
        xz_ap = [indexed[(task, "XZ", s)][0] for s in SEEDS]
        xz_ap64 = [indexed[(task, "XZ", s)][1] for s in SEEDS]

        for other in OTHER_ARMS:
            other_ap = [indexed[(task, other, s)][0] for s in SEEDS]
            other_ap64 = [indexed[(task, other, s)][1] for s in SEEDS]

            deltas_ap = [_clean_float(a - b) for a, b in zip(xz_ap, other_ap)]
            deltas_pp = [_clean_float(100.0 * d) for d in deltas_ap]
            mean_delta_ap = _clean_float(
                (math.fsum(sorted(xz_ap)) - math.fsum(sorted(other_ap))) / len(SEEDS)
            )
            sd_delta_ap = _sample_sd(deltas_ap)
            mean_delta_pp = _clean_float(100.0 * mean_delta_ap)
            sd_delta_pp = _clean_float(100.0 * sd_delta_ap)

            seed_signs_ap = [_sign(d) for d in deltas_ap]
            wins = sum(1 for sg in seed_signs_ap if sg > 0)
            losses = sum(1 for sg in seed_signs_ap if sg < 0)
            ties = sum(1 for sg in seed_signs_ap if sg == 0)
            mean_sign_ap = _sign(mean_delta_ap)

            deltas_ap64: list[float | None] = []
            deltas_pp64: list[float | None] = []
            missing_pair_seeds: list[int] = []
            seed_signs_ap64: list[int | None] = []
            seed_sign_changed: dict[str, bool | None] = {}
            changed_seeds: list[int] = []

            for seed, a64, b64, s_ap in zip(SEEDS, xz_ap64, other_ap64, seed_signs_ap):
                if a64 is None or b64 is None:
                    missing_pair_seeds.append(seed)
                    deltas_ap64.append(None)
                    deltas_pp64.append(None)
                    seed_signs_ap64.append(None)
                    seed_sign_changed[str(seed)] = None
                else:
                    d64 = _clean_float(a64 - b64)
                    deltas_ap64.append(d64)
                    deltas_pp64.append(_clean_float(100.0 * d64))
                    s64 = _sign(d64)
                    seed_signs_ap64.append(s64)
                    changed = s_ap != s64
                    seed_sign_changed[str(seed)] = changed
                    if changed:
                        changed_seeds.append(seed)

            pair_fp64_complete = len(missing_pair_seeds) == 0
            if pair_fp64_complete:
                xz64_f = [v for v in xz_ap64 if v is not None]
                other64_f = [v for v in other_ap64 if v is not None]
                deltas_ap64_f = [v for v in deltas_ap64 if v is not None]
                signs64_f = [v for v in seed_signs_ap64 if v is not None]
                mean_delta_ap64: float | None = _clean_float(
                    (math.fsum(sorted(xz64_f)) - math.fsum(sorted(other64_f))) / len(SEEDS)
                )
                sd_delta_ap64: float | None = _sample_sd(deltas_ap64_f)
                mean_delta_pp64: float | None = _clean_float(100.0 * mean_delta_ap64)
                sd_delta_pp64: float | None = _clean_float(100.0 * sd_delta_ap64)
                wins_ap64: int | None = sum(1 for sg in signs64_f if sg > 0)
                losses_ap64: int | None = sum(1 for sg in signs64_f if sg < 0)
                ties_ap64: int | None = sum(1 for sg in signs64_f if sg == 0)
                win_rate_ap64: float | None = _clean_float(wins_ap64 / len(SEEDS))
                mean_sign_ap64: int | None = _sign(mean_delta_ap64)
                mean_sign_changed: bool | None = mean_sign_ap != mean_sign_ap64
                unanimous_ap64: bool | None = len(set(signs64_f)) == 1
            else:
                mean_delta_ap64 = None
                sd_delta_ap64 = None
                mean_delta_pp64 = None
                sd_delta_pp64 = None
                wins_ap64 = None
                losses_ap64 = None
                ties_ap64 = None
                win_rate_ap64 = None
                mean_sign_ap64 = None
                mean_sign_changed = None
                unanimous_ap64 = None

            any_seed_change = len(changed_seeds) > 0
            reasons: list[str] = []
            if not pair_fp64_complete:
                reasons.append("missing_fp64")
            if any_seed_change:
                reasons.append("seed_sign_change")
            if mean_sign_changed is True:
                reasons.append("mean_sign_change")

            inconclusive = len(reasons) > 0
            if inconclusive:
                task_inconclusive_arms.append(other)
                all_inconclusive.append(
                    {"task": task, "other_arm": other, "reasons": list(reasons)}
                )
                status = "inconclusive"
                direction = "inconclusive"
            else:
                status = "conclusive"
                if mean_sign_ap > 0:
                    direction = "positive"
                elif mean_sign_ap < 0:
                    direction = "negative"
                else:
                    direction = "tie"

            paired_out[other] = {
                "other_arm": other,
                "per_seed_delta_ap": {str(s): d for s, d in zip(SEEDS, deltas_ap)},
                "per_seed_delta_pp": {str(s): d for s, d in zip(SEEDS, deltas_pp)},
                "mean_delta_ap": mean_delta_ap,
                "sample_sd_delta_ap": sd_delta_ap,
                "mean_delta_pp": mean_delta_pp,
                "sample_sd_delta_pp": sd_delta_pp,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "win_rate": _clean_float(wins / len(SEEDS)),
                "ap64_complete": pair_fp64_complete,
                "missing_ap64_seeds": missing_pair_seeds,
                "per_seed_delta_ap64": {str(s): d for s, d in zip(SEEDS, deltas_ap64)},
                "per_seed_delta_pp64": {str(s): d for s, d in zip(SEEDS, deltas_pp64)},
                "mean_delta_ap64": mean_delta_ap64,
                "sample_sd_delta_ap64": sd_delta_ap64,
                "mean_delta_pp64": mean_delta_pp64,
                "sample_sd_delta_pp64": sd_delta_pp64,
                "wins_ap64": wins_ap64,
                "losses_ap64": losses_ap64,
                "ties_ap64": ties_ap64,
                "win_rate_ap64": win_rate_ap64,
                "sign_sensitivity": {
                    "seed_signs_ap": {str(s): sg for s, sg in zip(SEEDS, seed_signs_ap)},
                    "seed_signs_ap64": {str(s): sg for s, sg in zip(SEEDS, seed_signs_ap64)},
                    "seed_sign_changed": seed_sign_changed,
                    "seed_sign_changed_seeds": changed_seeds,
                    "seed_sign_change_count": len(changed_seeds),
                    "any_seed_sign_change": any_seed_change,
                    "seed_sign_unanimous_ap": len(set(seed_signs_ap)) == 1,
                    "seed_sign_unanimous_ap64": unanimous_ap64,
                    "mean_sign_ap": mean_sign_ap,
                    "mean_sign_ap64": mean_sign_ap64,
                    "mean_sign_changed": mean_sign_changed,
                },
                "inconclusive": inconclusive,
                "inconclusive_reasons": reasons,
                "status": status,
                "direction": direction,
            }

        tasks_out[task] = {
            "fp64_complete": task_fp64_complete,
            "any_inconclusive": len(task_inconclusive_arms) > 0,
            "inconclusive_comparisons": task_inconclusive_arms,
            "arms": arms_out,
            "paired_xz_minus_other": paired_out,
        }

    return {
        "n_rows": EXPECTED_ROW_COUNT,
        "expected_tasks": list(TASKS),
        "expected_arms": list(ARMS),
        "expected_seeds": list(SEEDS),
        "fp64_complete": missing_fp64_count == 0,
        "missing_fp64_count": missing_fp64_count,
        "any_inconclusive": len(all_inconclusive) > 0,
        "inconclusive_comparisons": all_inconclusive,
        "tasks": tasks_out,
    }
