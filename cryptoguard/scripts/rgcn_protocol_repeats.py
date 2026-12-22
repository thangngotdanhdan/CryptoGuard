from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _validate_determinism_and_eval(model: nn.Module) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("torch deterministic algorithms must be enabled")
    if torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("torch deterministic algorithms warn_only must be False")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    for mod in model.modules():
        if mod.training:
            raise RuntimeError("all model modules must be in eval mode")
    for param in model.parameters():
        if param.dtype != torch.float32:
            raise ValueError("all model parameters must be float32")
        if not torch.isfinite(param).all():
            raise ValueError("all model parameters must be finite")


def _validate_inputs(
    x: dict[str, torch.Tensor],
    ei: dict[tuple[str, str, str], torch.Tensor],
    target_positions: np.ndarray,
) -> None:
    if not isinstance(x, dict):
        raise TypeError("x must be a dict")
    for feat in x.values():
        if not isinstance(feat, torch.Tensor) or feat.dtype != torch.float32:
            raise ValueError("all x values must be float32 tensors")
        if not torch.isfinite(feat).all():
            raise ValueError("all x values must be finite")

    if not isinstance(ei, dict):
        raise TypeError("ei must be a dict")
    for edge_index in ei.values():
        if (
            not isinstance(edge_index, torch.Tensor)
            or edge_index.dtype != torch.int64
            or edge_index.ndim != 2
            or edge_index.shape[0] != 2
        ):
            raise ValueError("all ei values must be [2, E] int64 tensors")

    if not isinstance(target_positions, np.ndarray):
        raise TypeError("target_positions must be a numpy ndarray")
    if target_positions.ndim != 1 or not np.issubdtype(target_positions.dtype, np.integer):
        raise ValueError("target_positions must be a 1D integer numpy array")
    if len(np.unique(target_positions)) != len(target_positions):
        raise ValueError("target_positions must contain distinct positions")
    if target_positions.size > 0 and (target_positions < 0).any():
        raise ValueError("target_positions must be non-negative")


def _extract_repeat(
    model: nn.Module,
    x: dict[str, torch.Tensor],
    ei: dict[tuple[str, str, str], torch.Tensor],
    target_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    out = model(x, ei)
    if not isinstance(out, torch.Tensor) or out.ndim != 1:
        raise ValueError("model output must be a 1D tensor")
    if out.dtype != torch.float32:
        raise ValueError("model output must be float32")
    if target_positions.size > 0 and (target_positions >= out.shape[0]).any():
        raise ValueError("target_positions must be less than output length")

    idx = torch.as_tensor(target_positions, dtype=torch.long, device=out.device)
    logits_t = out[idx]
    probs_t = torch.sigmoid(logits_t)

    if not torch.isfinite(logits_t).all():
        raise ValueError("extracted logits must be finite")
    if not torch.isfinite(probs_t).all():
        raise ValueError("computed probabilities must be finite")

    logits_np = logits_t.detach().cpu().contiguous().numpy().copy()
    probs_np = probs_t.detach().cpu().contiguous().numpy().copy()
    return logits_np, probs_np


def repeat(
    model: nn.Module,
    x: dict[str, torch.Tensor],
    ei: dict[tuple[str, str, str], torch.Tensor],
    target_positions: np.ndarray,
) -> dict[str, np.ndarray]:
    _validate_determinism_and_eval(model)
    _validate_inputs(x, ei, target_positions)

    logits_rows: list[np.ndarray] = []
    probs_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for _ in range(3):
            logits_np, probs_np = _extract_repeat(model, x, ei, target_positions)
            logits_rows.append(logits_np)
            probs_rows.append(probs_np)

    return {
        "logits": np.stack(logits_rows, axis=0),
        "p": np.stack(probs_rows, axis=0),
    }


def identical(a: np.ndarray) -> bool:
    if not isinstance(a, np.ndarray):
        raise TypeError("a must be a numpy ndarray")
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError("a must have shape [3, N]")

    r0 = np.ascontiguousarray(a[0]).tobytes()
    r1 = np.ascontiguousarray(a[1]).tobytes()
    r2 = np.ascontiguousarray(a[2]).tobytes()
    return r0 == r1 and r0 == r2
