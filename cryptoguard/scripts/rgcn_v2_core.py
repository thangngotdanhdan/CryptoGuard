"""Deterministic heterogeneous R-GCN wrapper, RNG/environment setup, and threshold audit."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from cryptoguard.models.gnn.rgcn import RGCN, EdgeType

REQUIRED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
REQUIRED_PYTHONHASHSEED = "0"
F1_TIE_TOLERANCE = 1e-12


def _validate_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**32):
        raise ValueError(f"seed must be an int in [0, 2**32), got {seed!r}")
    return seed


def _require_process_env() -> None:
    cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cublas_cfg != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "Process environment requires "
            f"CUBLAS_WORKSPACE_CONFIG={REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}, got {cublas_cfg!r}"
        )
    hash_seed = os.environ.get("PYTHONHASHSEED")
    if hash_seed != REQUIRED_PYTHONHASHSEED:
        raise RuntimeError(
            "Process environment requires "
            f"PYTHONHASHSEED={REQUIRED_PYTHONHASHSEED!r}, got {hash_seed!r}"
        )


def assert_deterministic(
    *,
    require_cuda_guards: bool | None = None,
    require_low_precision_guards: bool = False,
) -> None:
    """Fail closed if strict determinism or no-fast-math guards are violated."""
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("torch deterministic algorithms must be enabled")
    if torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("torch deterministic algorithms warn-only mode is forbidden")
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("CUDA matmul TF32 must be disabled")
    if (
        hasattr(torch, "get_float32_matmul_precision")
        and torch.get_float32_matmul_precision() != "highest"
    ):
        raise RuntimeError(
            "float32 matmul precision must be 'highest', "
            f"got {torch.get_float32_matmul_precision()!r}"
        )
    if torch.backends.cudnn.benchmark:
        raise RuntimeError("cuDNN benchmark mode must be disabled")
    if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        raise RuntimeError("CUDA matmul fp16 accumulation must be disabled")
    if (
        hasattr(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed")
        and torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    ):
        raise RuntimeError("CUDA fp16/bf16 reduced-precision math SDP must be disabled")

    check_cuda = torch.cuda.is_available() if require_cuda_guards is None else require_cuda_guards
    if check_cuda:
        if torch.backends.cudnn.allow_tf32:
            raise RuntimeError("cuDNN TF32 must be disabled")
        if not torch.backends.cudnn.deterministic:
            raise RuntimeError("cuDNN deterministic mode must be enabled")
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if cublas_cfg != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
            raise RuntimeError(
                f"CUBLAS_WORKSPACE_CONFIG must be {REQUIRED_CUBLAS_WORKSPACE_CONFIG!r}, "
                f"got {cublas_cfg!r}"
            )
    if require_low_precision_guards:
        if getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False):
            raise RuntimeError("CUDA fp16 reduced-precision reduction must be disabled")
        if getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False):
            raise RuntimeError("CUDA bf16 reduced-precision reduction must be disabled")


def setup(seed: int) -> None:
    """Validate required process env, enforce strict determinism before CUDA init, and seed RNGs."""
    validated_seed = _validate_seed(seed)
    _require_process_env()

    # Enforce strict deterministic and no-fast-math settings prior to any CUDA initialization.
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    if hasattr(torch.backends.cuda, "allow_fp16_bf16_reduction_math_sdp"):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.set_num_threads(1)

    random.seed(validated_seed)
    np.random.seed(validated_seed)
    torch.manual_seed(validated_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(validated_seed)
        torch.cuda.manual_seed_all(validated_seed)


def capture_rng() -> dict[str, Any]:
    """Capture an isolated snapshot of Python, NumPy, torch CPU, and torch CUDA RNG states."""
    np_state = np.random.get_state()
    np_snapshot = (np_state[0], np_state[1].copy(), np_state[2], np_state[3], np_state[4])
    cuda_snapshot: list[Tensor] | None = None
    if torch.cuda.is_available():
        cuda_snapshot = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np_snapshot,
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": cuda_snapshot,
    }


def restore_rng(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, torch CPU, and torch CUDA RNG states without mutating state."""
    if not isinstance(state, Mapping):
        raise TypeError(f"RNG state must be a mapping, got {type(state).__name__}")
    required_keys = ("python", "numpy", "torch_cpu", "torch_cuda")
    missing = [k for k in required_keys if k not in state]
    if missing:
        raise ValueError(f"RNG state missing required keys: {missing!r}")

    np_state = state["numpy"]
    if not isinstance(np_state, tuple) or len(np_state) != 5:
        raise ValueError("Invalid NumPy RNG state")
    torch_cpu = state["torch_cpu"]
    if not isinstance(torch_cpu, Tensor):
        raise TypeError("torch_cpu RNG state must be a Tensor")
    torch_cuda = state["torch_cuda"]
    if torch_cuda is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Cannot restore CUDA RNG state when CUDA is unavailable")
        if not isinstance(torch_cuda, list) or not all(isinstance(s, Tensor) for s in torch_cuda):
            raise TypeError("torch_cuda RNG state must be a list of Tensors or None")

    random.setstate(state["python"])
    np.random.set_state(
        (np_state[0], np.array(np_state[1], copy=True), np_state[2], np_state[3], np_state[4])
    )
    torch.set_rng_state(torch_cpu.detach().to(device="cpu", dtype=torch.uint8).clone())
    if torch_cuda is not None:
        torch.cuda.set_rng_state_all(
            [s.detach().to(device="cpu", dtype=torch.uint8).clone() for s in torch_cuda]
        )


def canonicalize_edge_index(edge_index: Tensor) -> Tensor:
    """Stable-sort a (2, E) integer edge_index by destination then source, keeping duplicates."""
    if not isinstance(edge_index, Tensor):
        raise TypeError(f"edge_index must be a Tensor, got {type(edge_index).__name__}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}")
    if edge_index.is_floating_point() or edge_index.is_complex() or edge_index.dtype == torch.bool:
        raise ValueError(f"edge_index must have integer dtype, got {edge_index.dtype}")
    if edge_index.shape[1] == 0:
        return edge_index
    idx = edge_index if edge_index.dtype == torch.long else edge_index.to(dtype=torch.long)
    if idx.shape[1] == 1:
        return idx
    _, order_src = torch.sort(idx[0], dim=0, stable=True)
    dst_by_src = idx[1].index_select(0, order_src)
    _, order_dst = torch.sort(dst_by_src, dim=0, stable=True)
    order = order_src.index_select(0, order_dst)
    return idx.index_select(1, order)


def _canonicalize_edge_index_dict(
    edge_index_dict: Mapping[EdgeType, Tensor],
    edge_types: Iterable[EdgeType],
) -> dict[EdgeType, Tensor]:
    canonical: dict[EdgeType, Tensor] = {}
    for et in edge_types:
        raw = edge_index_dict.get(et)
        if raw is None:
            continue
        if (
            isinstance(raw, Tensor)
            and raw.ndim == 2
            and raw.shape[0] == 2
            and not (raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool)
        ):
            canonical[et] = canonicalize_edge_index(raw)
        else:
            canonical[et] = raw
    return canonical


def _inspect_execution_context(
    module: nn.Module,
    x_dict: object,
    edge_index_dict: object,
) -> tuple[bool, bool]:
    uses_cuda = False
    uses_low_precision = False
    lowp_dtypes = (torch.float16, torch.bfloat16)

    for tensor in module.parameters():
        if tensor.is_cuda:
            uses_cuda = True
        if tensor.dtype in lowp_dtypes:
            uses_low_precision = True
    for tensor in module.buffers():
        if tensor.is_cuda:
            uses_cuda = True
        if tensor.dtype in lowp_dtypes:
            uses_low_precision = True
    if isinstance(x_dict, Mapping):
        for value in x_dict.values():
            if isinstance(value, Tensor):
                if value.is_cuda:
                    uses_cuda = True
                if value.dtype in lowp_dtypes:
                    uses_low_precision = True
    if isinstance(edge_index_dict, Mapping):
        for value in edge_index_dict.values():
            if isinstance(value, Tensor) and value.is_cuda:
                uses_cuda = True
    return uses_cuda, uses_low_precision


class DeterministicRGCN(RGCN):
    """RGCN preserving exact init/keys/sharing/architecture with canonical edge ordering."""

    def forward(
        self,
        x_dict: Mapping[str, Tensor],
        edge_index_dict: Mapping[EdgeType, Tensor],
    ) -> Tensor:
        uses_cuda, uses_lowp = _inspect_execution_context(self, x_dict, edge_index_dict)
        assert_deterministic(
            require_cuda_guards=uses_cuda,
            require_low_precision_guards=uses_cuda and uses_lowp,
        )
        if not isinstance(x_dict, Mapping):
            raise TypeError("x_dict must be a mapping")
        if not isinstance(edge_index_dict, Mapping):
            raise TypeError("edge_index_dict must be a mapping")

        used_edge_types = tuple(dict.fromkeys((*self.layer1_edge_types, *self.layer2_edge_types)))
        canonical_edges = _canonicalize_edge_index_dict(edge_index_dict, used_edge_types)
        out = super().forward(x_dict, canonical_edges)

        if out.requires_grad:

            def _backward_guard(_grad: Tensor) -> None:
                assert_deterministic(
                    require_cuda_guards=uses_cuda,
                    require_low_precision_guards=uses_cuda and uses_lowp,
                )

            out.register_hook(_backward_guard)

        return out


def _to_numpy_1d(values: object, name: str) -> np.ndarray:
    if isinstance(values, Tensor):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return arr


def _validate_binary_and_scores(y: object, p: object) -> tuple[np.ndarray, np.ndarray]:
    y_raw = _to_numpy_1d(y, "y")
    p_raw = _to_numpy_1d(p, "p")
    if y_raw.shape != p_raw.shape:
        raise ValueError(f"y and p must have matching shape, got {y_raw.shape} vs {p_raw.shape}")

    if y_raw.dtype == np.bool_:
        y_arr = y_raw.astype(np.int64)
    elif np.issubdtype(y_raw.dtype, np.integer):
        if not np.all((y_raw == 0) | (y_raw == 1)):
            raise ValueError("y must contain only binary 0/1 values")
        y_arr = y_raw.astype(np.int64)
    elif np.issubdtype(y_raw.dtype, np.floating):
        if not np.all(np.isfinite(y_raw)) or not np.all((y_raw == 0.0) | (y_raw == 1.0)):
            raise ValueError("y must contain only finite binary 0/1 values")
        y_arr = y_raw.astype(np.int64)
    else:
        raise ValueError(f"y must contain binary 0/1 values, got dtype {y_raw.dtype}")

    if p_raw.dtype == np.bool_ or not (
        np.issubdtype(p_raw.dtype, np.floating) or np.issubdtype(p_raw.dtype, np.integer)
    ):
        raise ValueError(f"p must contain real numeric scores, got dtype {p_raw.dtype}")
    p_arr = p_raw.astype(np.float64, copy=True)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("p must contain only finite float64 values")
    p_arr[p_arr == 0.0] = 0.0
    return y_arr, p_arr


def _validate_threshold(t: object) -> float:
    if isinstance(t, Tensor):
        if t.ndim != 0:
            raise ValueError(f"t must be a scalar, got shape {tuple(t.shape)}")
        t = t.detach().cpu().item()
    if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating)):
        raise TypeError(f"t must be a real scalar, got {t!r}")
    t_val = float(t)
    if not math.isfinite(t_val):
        raise ValueError(f"t must be finite, got {t!r}")
    return 0.0 if t_val == 0.0 else t_val


def _confusion_dict(y_arr: np.ndarray, pred: np.ndarray) -> dict[str, int | float]:
    pos_mask = y_arr == 1
    neg_mask = ~pos_mask
    tp = int(np.sum(pred & pos_mask))
    fp = int(np.sum(pred & neg_mask))
    fn = int(np.sum((~pred) & pos_mask))
    tn = int(np.sum((~pred) & neg_mask))
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 0.0
    return {
        "predicted_positive": tp + fp,
        "predicted_negative": tn + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": float(f1),
    }


def threshold(y: object, p: object) -> float:
    """Return the highest distinct score within 1e-12 of maximum pooled F1 (exact p >= t)."""
    y_arr, p_arr = _validate_binary_and_scores(y, p)

    order = np.argsort(p_arr, kind="mergesort")[::-1]
    p_desc = p_arr[order]
    y_desc = y_arr[order]

    is_group_end = np.empty(p_desc.shape[0], dtype=bool)
    is_group_end[:-1] = p_desc[:-1] != p_desc[1:]
    is_group_end[-1] = True
    end_idx = np.flatnonzero(is_group_end)

    distinct_scores = p_desc[end_idx]
    tp = np.cumsum(y_desc, dtype=np.int64)[end_idx]
    pred_pos = end_idx + 1
    total_pos = int(y_desc.sum(dtype=np.int64))
    denom = total_pos + pred_pos
    f1 = (2.0 * tp.astype(np.float64)) / denom.astype(np.float64)

    max_f1 = float(np.max(f1))
    within_tol = f1 >= max_f1 - F1_TIE_TOLERANCE
    best_idx = int(np.flatnonzero(within_tol)[0])
    chosen = float(distinct_scores[best_idx])
    return 0.0 if chosen == 0.0 else chosen


def boundary(y: object, p: object, t: float) -> dict[str, Any]:
    """Return JSON-safe tie, adjacent float64, and strict (>) vs inclusive (>=) audit counts."""
    y_arr, p_arr = _validate_binary_and_scores(y, p)
    t_val = _validate_threshold(t)

    tie_mask = p_arr == t_val
    below_mask = p_arr < t_val
    above_mask = p_arr > t_val
    inclusive_mask = p_arr >= t_val

    t_f64 = np.float64(t_val)
    prev_raw = float(np.nextafter(t_f64, np.float64(-np.inf)))
    next_raw = float(np.nextafter(t_f64, np.float64(np.inf)))

    prev_f64: float | None = prev_raw if math.isfinite(prev_raw) else None
    next_f64: float | None = next_raw if math.isfinite(next_raw) else None
    below_ulp_count = int(np.sum(p_arr == prev_f64)) if prev_f64 is not None else 0
    above_ulp_count = int(np.sum(p_arr == next_f64)) if next_f64 is not None else 0

    nearest_below: float | None = (
        float(np.max(p_arr[below_mask])) if bool(np.any(below_mask)) else None
    )
    nearest_above: float | None = (
        float(np.min(p_arr[above_mask])) if bool(np.any(above_mask)) else None
    )

    n_total = int(y_arr.size)
    n_pos = int(np.sum(y_arr == 1))
    tie_pos = int(np.sum(tie_mask & (y_arr == 1)))
    tie_neg = int(np.sum(tie_mask & (y_arr == 0)))

    return {
        "threshold": t_val,
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_total - n_pos,
        "tie_count": tie_pos + tie_neg,
        "tie_pos_count": tie_pos,
        "tie_neg_count": tie_neg,
        "adjacent_float64": {
            "below": prev_f64,
            "above": next_f64,
            "below_count": below_ulp_count,
            "above_count": above_ulp_count,
            "nearest_observed_below": nearest_below,
            "nearest_observed_above": nearest_above,
        },
        "inclusive": _confusion_dict(y_arr, inclusive_mask),
        "strict": _confusion_dict(y_arr, above_mask),
    }


__all__ = [
    "F1_TIE_TOLERANCE",
    "REQUIRED_CUBLAS_WORKSPACE_CONFIG",
    "REQUIRED_PYTHONHASHSEED",
    "DeterministicRGCN",
    "assert_deterministic",
    "boundary",
    "canonicalize_edge_index",
    "capture_rng",
    "restore_rng",
    "setup",
    "threshold",
]
