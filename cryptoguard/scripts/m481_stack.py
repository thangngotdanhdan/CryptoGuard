# ruff: noqa: TRY004 -- one ValueError contract for malformed scientific records.
"""Leakage-safe temporal stacking utilities for transaction and address tasks."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

FOLDS: tuple[tuple[int, int, int], ...] = (
    (14, 15, 19),
    (19, 20, 24),
    (24, 25, 29),
    (29, 30, 34),
)
TASKS: tuple[str, ...] = ("transaction", "address")
SEEDS: tuple[int, ...] = (42, 123, 2024)
KINDS: tuple[str, ...] = ("sage", "mlp")
ARMS: tuple[str, ...] = ("B", "D", "E", "G", "H")

_MIN_STEP: int = 1
_MAX_STEP: int = 34
_FLOAT32_MAX: float = float(np.finfo(np.float32).max)

__all__ = [
    "ARMS",
    "FOLDS",
    "KINDS",
    "MLP",
    "SEEDS",
    "TASKS",
    "assemble",
    "preprocess",
    "rows",
    "sage_logits",
    "validate_block",
]


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_1d_int_array(arr: Any, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a 1D integer numpy array, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {arr.dtype}")
    return arr


def _require_1d_int64_array(arr: Any, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a 1D int64 numpy array, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.dtype != np.int64:
        raise ValueError(f"{name} must have dtype int64, got {arr.dtype}")
    return arr


def _require_1d_finite_float_array(arr: Any, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a 1D float numpy array, got {type(arr).__name__}")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} must have floating-point dtype, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _canonical_f64_bytes(arr: np.ndarray) -> bytes:
    clean = np.asarray(arr, dtype=np.float64)
    clean = np.where(clean == 0.0, 0.0, clean)
    return np.ascontiguousarray(clean, dtype="<f8").tobytes()


class MLP(nn.Module):
    """Target-only MLP: Linear(width->64)+ReLU, two 64->64+ReLU+Dropout(0.3), scalar head."""

    def __init__(self, width: int) -> None:
        super().__init__()
        width_int = _require_int(width, "width")
        if width_int <= 0:
            raise ValueError(f"width must be positive, got {width_int}")
        self.width: int = width_int
        self.net = nn.Sequential(
            nn.Linear(width_int, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError(
                f"MLP expects a 2D torch.Tensor of target raw features, got {type(x).__name__}"
            )
        if x.ndim != 2:
            raise ValueError(
                f"MLP expects a 2D tensor (N, {self.width}), got shape {tuple(x.shape)}"
            )
        if x.shape[1] != self.width:
            raise ValueError(f"MLP expected feature width {self.width}, got {x.shape[1]}")
        if not x.is_floating_point():
            raise ValueError(f"MLP expects a floating-point tensor, got dtype {x.dtype}")
        if x.numel() > 0 and not bool(torch.isfinite(x).all().item()):
            raise ValueError("MLP input contains non-finite values")
        return self.net(x).reshape(-1)


def sage_logits(
    net: Callable[[Any, Any], torch.Tensor],
    x_dict: Any,
    edge_dict: Any,
    pos: Any,
) -> torch.Tensor:
    """Evaluate GraphSAGE net on (x_dict, edge_dict), slice [pos], flatten to 1D, validate finite."""
    if not callable(net):
        raise ValueError(f"net must be callable, got {type(net).__name__}")
    if pos is None:
        raise ValueError("pos must not be None")

    raw_out = net(x_dict, edge_dict)
    if not isinstance(raw_out, torch.Tensor):
        raise ValueError(
            f"net(x_dict, edge_dict) must return a torch.Tensor, got {type(raw_out).__name__}"
        )
    if raw_out.ndim == 0 or raw_out.ndim > 2 or (raw_out.ndim == 2 and raw_out.shape[1] != 1):
        raise ValueError(
            f"Expected 1D or (N, 1) tensor from net(x_dict, edge_dict), got shape {tuple(raw_out.shape)}"
        )

    idx: Any = pos
    if isinstance(pos, np.ndarray):
        if pos.ndim != 1:
            raise ValueError(f"pos array must be 1D, got shape {pos.shape}")
        if pos.dtype == np.bool_:
            idx = torch.as_tensor(np.array(pos, copy=True), dtype=torch.bool, device=raw_out.device)
        elif np.issubdtype(pos.dtype, np.integer):
            idx = torch.as_tensor(
                np.array(pos, dtype=np.int64, copy=True),
                dtype=torch.long,
                device=raw_out.device,
            )
        else:
            raise ValueError(f"pos array must have integer or boolean dtype, got {pos.dtype}")
    elif isinstance(pos, torch.Tensor):
        if pos.ndim > 1:
            raise ValueError(f"pos tensor must be 0D or 1D, got shape {tuple(pos.shape)}")
        if pos.is_floating_point() or pos.is_complex():
            raise ValueError(f"pos tensor must have integer or boolean dtype, got {pos.dtype}")
        if pos.dtype == torch.bool:
            if pos.ndim == 0:
                raise ValueError("pos must not be a scalar boolean tensor")
            idx = pos.to(device=raw_out.device)
        else:
            idx = pos.to(device=raw_out.device, dtype=torch.long)
    elif isinstance(pos, (bool, np.bool_)):
        raise ValueError("pos must not be a scalar boolean")
    elif isinstance(pos, (float, np.floating, str, bytes, dict)):
        raise ValueError(f"Invalid pos type {type(pos).__name__}")

    selected = raw_out[idx]
    logits = selected.reshape(-1)
    if not logits.is_floating_point():
        raise ValueError(f"sage_logits expected floating-point logits, got dtype {logits.dtype}")
    if logits.numel() > 0 and not bool(torch.isfinite(logits).all().item()):
        raise ValueError("sage_logits produced non-finite logits")
    return logits


def preprocess(
    x: np.ndarray,
    steps: np.ndarray,
    end: int,
    scale: bool = True,
) -> tuple[np.ndarray, str]:
    """Fit median imputation (and optional population scaling) on 1..end; transform 1..34, others 0."""
    if not isinstance(x, np.ndarray):
        raise ValueError(f"x must be a 2D numpy array, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {x.shape}")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"x must be non-empty, got shape {x.shape}")
    if x.dtype == np.bool_ or not (
        np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.integer)
    ):
        raise ValueError(f"x must have real numeric dtype, got {x.dtype}")

    steps_arr = _require_1d_int_array(steps, "steps")
    if steps_arr.shape[0] != x.shape[0]:
        raise ValueError(
            f"steps length ({steps_arr.shape[0]}) does not match x row count ({x.shape[0]})"
        )

    end_int = _require_int(end, "end")
    if end_int < _MIN_STEP or end_int > _MAX_STEP:
        raise ValueError(f"end must be in {_MIN_STEP}..{_MAX_STEP}, got {end_int}")

    if not isinstance(scale, (bool, np.bool_)):
        raise ValueError(f"scale must be a bool, got {scale!r}")
    scale_flag = bool(scale)

    active_mask = (steps_arr >= _MIN_STEP) & (steps_arr <= _MAX_STEP)
    fit_mask = (steps_arr >= _MIN_STEP) & (steps_arr <= end_int)
    if not np.any(fit_mask):
        raise ValueError(f"No rows found in fit interval {_MIN_STEP}..{end_int}")

    x_active = x[active_mask].astype(np.float64, copy=False)
    if np.any(np.isinf(x_active)):
        raise ValueError(f"Input x contains +/-inf in active rows (steps {_MIN_STEP}..{_MAX_STEP})")

    x_fit = x[fit_mask].astype(np.float64, copy=False)
    all_missing = np.all(np.isnan(x_fit), axis=0)
    if np.any(all_missing):
        bad_cols = np.flatnonzero(all_missing).tolist()
        raise ValueError(
            f"All-missing column(s) in fit interval {_MIN_STEP}..{end_int}: {bad_cols}"
        )

    medians = np.nanmedian(x_fit, axis=0)
    if not np.all(np.isfinite(medians)):
        raise ValueError("Fitted medians contain non-finite values")

    x_active_imp = np.where(np.isnan(x_active), medians, x_active)

    hasher = hashlib.sha256()
    hasher.update(b"m481_preprocess_v1|")
    hasher.update(struct.pack("<q?q", end_int, scale_flag, x.shape[1]))
    hasher.update(_canonical_f64_bytes(medians))

    if scale_flag:
        x_fit_imp = np.where(np.isnan(x_fit), medians, x_fit)
        col_min = np.min(x_fit_imp, axis=0)
        col_max = np.max(x_fit_imp, axis=0)
        is_const = col_min == col_max
        with np.errstate(over="ignore"):
            means = np.where(is_const, col_min, np.mean(x_fit_imp, axis=0))
            stds = np.where(is_const, 0.0, np.std(x_fit_imp, axis=0, ddof=0))
        if not (np.all(np.isfinite(means)) and np.all(np.isfinite(stds))):
            raise ValueError("Fitted scaling statistics contain non-finite values")
        safe_stds = np.where(stds == 0.0, 1.0, stds)
        with np.errstate(over="ignore"):
            transformed = (x_active_imp - means) / safe_stds
        if not np.all(np.isfinite(transformed)):
            raise ValueError("Scaled active rows produced non-finite values")
        hasher.update(_canonical_f64_bytes(means))
        hasher.update(_canonical_f64_bytes(stds))
    else:
        transformed = x_active_imp

    if np.any(np.abs(transformed) > _FLOAT32_MAX):
        raise ValueError("Preprocessed output exceeds float32 finite range")

    out = np.zeros(x.shape, dtype=np.float32)
    out[active_mask] = transformed.astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Preprocessed output contains non-finite values after float32 conversion")

    return out, hasher.hexdigest()


def rows(steps: np.ndarray, y: np.ndarray, start: int, end: int) -> np.ndarray:
    """Return int64 indices in start..end with known binary labels {0,1}, chronological then ascending."""
    steps_arr = _require_1d_int_array(steps, "steps")
    y_arr = _require_1d_int_array(y, "y")
    if y_arr.shape != steps_arr.shape:
        raise ValueError(
            f"y length ({y_arr.shape[0]}) does not match steps length ({steps_arr.shape[0]})"
        )

    start_int = _require_int(start, "start")
    end_int = _require_int(end, "end")
    if start_int < _MIN_STEP or end_int > _MAX_STEP or start_int > end_int:
        raise ValueError(
            f"Invalid step interval [{start_int}, {end_int}]; expected {_MIN_STEP} <= start <= end <= {_MAX_STEP}"
        )

    valid_labels = (y_arr == -1) | (y_arr == 0) | (y_arr == 1)
    if not np.all(valid_labels):
        raise ValueError("y must contain only binary labels {0, 1} and unknown sentinel -1")

    mask = (steps_arr >= start_int) & (steps_arr <= end_int) & ((y_arr == 0) | (y_arr == 1))
    indices = np.flatnonzero(mask).astype(np.int64)
    if indices.size <= 1:
        return indices
    order = np.argsort(steps_arr[indices], kind="stable")
    return np.ascontiguousarray(indices[order], dtype=np.int64)


def validate_block(
    task: str,
    seed: int,
    kind: str,
    fold: int,
    ids: np.ndarray,
    steps: np.ndarray,
    logits: np.ndarray,
    expected_ids: np.ndarray,
    trained_ids: np.ndarray,
    checkpoint: str,
    expected_checkpoint: str,
) -> None:
    """Validate an out-of-fold logit block and raise ValueError on any contract violation."""
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {TASKS}")

    seed_int = _require_int(seed, "seed")
    if seed_int not in SEEDS:
        raise ValueError(f"Invalid seed {seed_int}; expected one of {SEEDS}")

    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"Invalid kind {kind!r}; expected one of {KINDS}")

    fold_int = _require_int(fold, "fold")
    if fold_int < 1 or fold_int > len(FOLDS):
        raise ValueError(f"Invalid fold {fold_int}; expected integer in 1..{len(FOLDS)}")

    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("checkpoint must be a non-empty string")
    if not isinstance(expected_checkpoint, str) or not expected_checkpoint.strip():
        raise ValueError("expected_checkpoint must be a non-empty string")
    if checkpoint != expected_checkpoint:
        raise ValueError(
            f"checkpoint mismatch: got {checkpoint!r}, expected {expected_checkpoint!r}"
        )

    ids_arr = _require_1d_int64_array(ids, "ids")
    if ids_arr.size == 0:
        raise ValueError("ids must be non-empty")
    if np.unique(ids_arr).size != ids_arr.size:
        raise ValueError("ids contains duplicate values")

    expected_arr = _require_1d_int64_array(expected_ids, "expected_ids")
    if expected_arr.size == 0:
        raise ValueError("expected_ids must be non-empty")
    if np.unique(expected_arr).size != expected_arr.size:
        raise ValueError("expected_ids contains duplicate values")
    if ids_arr.shape != expected_arr.shape or not np.array_equal(ids_arr, expected_arr):
        raise ValueError("ids do not exactly match expected_ids in order")

    steps_arr = _require_1d_int_array(steps, "steps")
    if steps_arr.shape != ids_arr.shape:
        raise ValueError(
            f"steps length ({steps_arr.shape[0]}) does not match ids length ({ids_arr.shape[0]})"
        )
    _, val_start, val_end = FOLDS[fold_int - 1]
    if np.any((steps_arr < val_start) | (steps_arr > val_end)):
        raise ValueError(f"Fold {fold_int} steps must fall within {val_start}..{val_end}")

    logits_arr = _require_1d_finite_float_array(logits, "logits")
    if logits_arr.shape != ids_arr.shape:
        raise ValueError(
            f"logits length ({logits_arr.shape[0]}) does not match ids length ({ids_arr.shape[0]})"
        )

    trained_arr = _require_1d_int64_array(trained_ids, "trained_ids")
    overlap = np.intersect1d(ids_arr, trained_arr)
    if overlap.size > 0:
        raise ValueError(
            f"Emitted ids overlap with trained_ids ({overlap.size} shared ID(s), first={int(overlap[0])})"
        )


def assemble(
    arm: str,
    raw: np.ndarray,
    ids: np.ndarray,
    blocks: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[str]]:
    """Assemble aligned float32 feature matrix and ordered column names for stacking arm."""
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError(f"Invalid arm {arm!r}; expected one of {ARMS}")

    if not isinstance(raw, np.ndarray):
        raise ValueError(f"raw must be a 2D float32 numpy array, got {type(raw).__name__}")
    if raw.ndim != 2:
        raise ValueError(f"raw must be 2D, got shape {raw.shape}")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"raw must be non-empty, got shape {raw.shape}")
    if raw.dtype != np.float32:
        raise ValueError(f"raw must have dtype float32, got {raw.dtype}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw contains non-finite values")

    ids_arr = _require_1d_int64_array(ids, "ids")
    if ids_arr.size == 0:
        raise ValueError("ids must be non-empty")
    if ids_arr.shape[0] != raw.shape[0]:
        raise ValueError(
            f"ids length ({ids_arr.shape[0]}) does not match raw row count ({raw.shape[0]})"
        )
    if np.unique(ids_arr).size != ids_arr.size:
        raise ValueError("ids contains duplicate values")

    if not isinstance(blocks, (list, tuple)):
        raise ValueError(
            f"blocks must be a list or tuple of (block_ids, block_logits) tuples, got {type(blocks).__name__}"
        )

    raw_names = [f"X{i:02d}" for i in range(raw.shape[1])]

    if arm == "B":
        if len(blocks) != 0:
            raise ValueError(f"Arm 'B' requires empty blocks, got {len(blocks)} block(s)")
        return np.array(raw, dtype=np.float32, copy=True), raw_names

    if len(blocks) == 0:
        raise ValueError(f"Arm {arm!r} requires at least one block")

    block_ids_parts: list[np.ndarray] = []
    block_logits_parts: list[np.ndarray] = []
    for idx, block in enumerate(blocks):
        if not isinstance(block, tuple) or len(block) != 2:
            raise ValueError(f"blocks[{idx}] must be a (block_ids, block_logits) 2-tuple")
        b_ids_raw, b_logits_raw = block
        b_ids = _require_1d_int64_array(b_ids_raw, f"blocks[{idx}].block_ids")
        if b_ids.size == 0:
            raise ValueError(f"blocks[{idx}].block_ids must be non-empty")
        if np.unique(b_ids).size != b_ids.size:
            raise ValueError(f"blocks[{idx}].block_ids contains duplicate values")
        b_logits = _require_1d_finite_float_array(b_logits_raw, f"blocks[{idx}].block_logits")
        if b_logits.shape != b_ids.shape:
            raise ValueError(
                f"blocks[{idx}] length mismatch: block_ids has {b_ids.shape[0]}, "
                f"block_logits has {b_logits.shape[0]}"
            )
        if np.any(np.abs(b_logits) > _FLOAT32_MAX):
            raise ValueError(f"blocks[{idx}].block_logits contains values that overflow float32")
        b_logits_f32 = b_logits.astype(np.float32, copy=False)
        if not np.all(np.isfinite(b_logits_f32)):
            raise ValueError(f"blocks[{idx}].block_logits contains values that overflow float32")
        block_ids_parts.append(b_ids)
        block_logits_parts.append(b_logits_f32)

    concat_ids = np.concatenate(block_ids_parts)
    if np.unique(concat_ids).size != concat_ids.size:
        raise ValueError("Overlapping IDs detected across blocks")
    if concat_ids.shape != ids_arr.shape:
        raise ValueError(
            f"Concatenated block IDs length ({concat_ids.shape[0]}) does not match "
            f"ids length ({ids_arr.shape[0]})"
        )
    if not np.array_equal(concat_ids, ids_arr):
        raise ValueError("Concatenated block IDs do not exactly match ids in order")

    concat_logits = np.concatenate(block_logits_parts).reshape(-1, 1)
    if arm == "D":
        return np.array(concat_logits, dtype=np.float32, copy=True), ["L"]

    matrix = np.ascontiguousarray(np.concatenate([raw, concat_logits], axis=1), dtype=np.float32)
    return matrix, [*raw_names, "L"]
