"""Vectorized schema, dtype, label, duplicate, and integrity validation for Elliptic++."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cryptoguard.data.elliptic_pp.schema import (
    ELLIPTIC_PP_LABEL_MAPPING,
    MAX_TIME_STEP,
    MIN_TIME_STEP,
)
from cryptoguard.data.validation import validate_strict_int64

_INVALID_ADDR_TOKENS = frozenset({"", "nan", "none", "null"})


def require_columns(
    actual_columns: Sequence[str],
    required_columns: Sequence[str],
    *,
    source_name: str,
) -> None:
    """Ensure all required header columns exist in ``actual_columns``."""
    actual_set = set(actual_columns)
    missing = [col for col in required_columns if col not in actual_set]
    if missing:
        raise ValueError(
            f"Malformed {source_name}: missing required column(s) {missing}; "
            f"found columns {list(actual_columns)[:10]}..."
        )


def parse_elliptic_pp_labels(
    raw_labels: Any,
    *,
    source_name: str = "class",
) -> np.ndarray:
    """Vectorized mapping of Elliptic++ labels ('1'->1, '2'->0, '3'/'unknown'->-1).

    Rejects missing, empty, or unexpected label tokens rather than silently coercing.
    """
    s = pd.Series(raw_labels)
    if len(s) == 0:
        return np.empty(0, dtype=np.int8)
    if bool(s.isna().any()):
        raise ValueError(f"Invalid {source_name}: missing/NaN label detected.")

    norm = s.astype(str).str.strip().str.lower()
    norm = norm.str.replace(r"^([123])\.0$", r"\1", regex=True)
    mapped = norm.map(ELLIPTIC_PP_LABEL_MAPPING)
    if bool(mapped.isna().any()):
        bad = norm[mapped.isna()].unique()[:5].tolist()
        raise ValueError(
            f"Invalid {source_name}: unexpected label token(s) {bad}; "
            f"expected one of {sorted(ELLIPTIC_PP_LABEL_MAPPING)}."
        )
    return mapped.to_numpy(dtype=np.int8, copy=True)


def validate_elliptic_pp_time_steps(
    raw_steps: Any,
    *,
    min_step: int = MIN_TIME_STEP,
    max_step: int = MAX_TIME_STEP,
    source_name: str = "Time step",
) -> np.ndarray:
    """Validate discrete integer time steps in ``[min_step, max_step]`` -> int16.

    Uses a vectorized fast path for clean string/integer Series and falls back to
    ``validate_strict_int64`` for strict error diagnostics on malformed inputs.
    """
    s = pd.Series(raw_steps)
    if len(s) == 0:
        return np.empty(0, dtype=np.int16)

    if not bool(s.isna().any()):
        if pd.api.types.is_integer_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
            arr = s.to_numpy(dtype=np.int64)
            if int(arr.min()) >= min_step and int(arr.max()) <= max_step:
                return arr.astype(np.int16, copy=True)
        elif pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
            str_s = s.astype(str).str.strip()
            if bool(str_s.str.fullmatch(r"[0-9]+").all()):
                arr = str_s.to_numpy(dtype=np.int64)
                if int(arr.min()) >= min_step and int(arr.max()) <= max_step:
                    return arr.astype(np.int16, copy=True)

    # Strict fallback for floats, edge cases, or informative error messages
    steps = validate_strict_int64(
        raw_steps,
        name=source_name,
        min_value=min_step,
        max_value=max_step,
        allow_integral_floats=True,
    )
    return steps.astype(np.int16, copy=False)


def validate_elliptic_pp_tx_ids(
    raw_ids: Any,
    *,
    source_name: str = "txId",
) -> np.ndarray:
    """Vectorized fast-path strict int64 txId validation with strict fallback."""
    s = pd.Series(raw_ids)
    if len(s) == 0:
        return np.empty(0, dtype=np.int64)
    if not bool(s.isna().any()):
        if pd.api.types.is_integer_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
            return s.to_numpy(dtype=np.int64, copy=True)
        if pd.api.types.is_string_dtype(s.dtype) or s.dtype == object:
            str_s = s.astype(str).str.strip()
            # Base-10 integer tokens up to 18 digits strictly fit int64 without overflow
            if bool(str_s.str.fullmatch(r"[0-9]{1,18}").all()):
                return str_s.to_numpy(dtype=np.int64, copy=True)
    return validate_strict_int64(raw_ids, name=source_name, allow_integral_floats=False)


def validate_nonempty_addresses(
    raw_addresses: Any,
    *,
    source_name: str = "address",
) -> np.ndarray:
    """Vectorized validation that Bitcoin address strings are non-empty and non-null."""
    s = pd.Series(raw_addresses)
    if len(s) == 0:
        return np.empty(0, dtype=object)
    if bool(s.isna().any()):
        bad_idx = int(np.flatnonzero(s.isna().to_numpy())[0])
        raise ValueError(f"Invalid {source_name}: missing/NaN address at row {bad_idx}.")

    cleaned = s.astype(str).str.strip()
    bad_mask = cleaned.str.lower().isin(_INVALID_ADDR_TOKENS)
    if bool(bad_mask.any()):
        bad_idx = int(np.flatnonzero(bad_mask.to_numpy())[0])
        raise ValueError(
            f"Invalid {source_name}: empty/null address {s.iloc[bad_idx]!r} at row {bad_idx}."
        )
    return cleaned.to_numpy(dtype=object, copy=True)


def inspect_feature_matrix_health(
    x: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """Return ``(nan_counts, inf_counts, constant_cols)`` without modifying ``x``."""
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
    if arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature matrix has {arr.shape[1]} columns, but {len(feature_names)} names given."
        )

    nan_per_col = np.sum(np.isnan(arr), axis=0)
    inf_per_col = np.sum(np.isinf(arr), axis=0)

    nan_counts = {
        str(name): int(cnt) for name, cnt in zip(feature_names, nan_per_col) if int(cnt) > 0
    }
    inf_counts = {
        str(name): int(cnt) for name, cnt in zip(feature_names, inf_per_col) if int(cnt) > 0
    }

    constant_cols: list[str] = []
    if arr.shape[0] > 0:
        for col_idx, name in enumerate(feature_names):
            col = arr[:, col_idx]
            finite_vals = col[np.isfinite(col)]
            if len(finite_vals) == 0 or float(np.min(finite_vals)) == float(np.max(finite_vals)):
                constant_cols.append(str(name))

    return nan_counts, inf_counts, constant_cols


def count_duplicate_directed_edges(src: np.ndarray, dst: np.ndarray) -> int:
    """Count duplicate directed ``(src, dst)`` pairs via vectorized 64-bit key packing."""
    if len(src) <= 1:
        return 0
    keys = (src.astype(np.int64) << 32) | (dst.astype(np.int64) & 0xFFFFFFFF)
    keys_sorted = np.sort(keys)
    return int(np.sum(keys_sorted[1:] == keys_sorted[:-1]))


def require_file_exists(path: Path, *, description: str) -> Path:
    """Verify a required CSV file exists and is non-empty."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required Elliptic++ {description}: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Malformed Elliptic++ {description} (empty file): {path}")
    return path


__all__ = [
    "count_duplicate_directed_edges",
    "inspect_feature_matrix_health",
    "parse_elliptic_pp_labels",
    "require_columns",
    "require_file_exists",
    "validate_elliptic_pp_time_steps",
    "validate_elliptic_pp_tx_ids",
    "validate_nonempty_addresses",
]
