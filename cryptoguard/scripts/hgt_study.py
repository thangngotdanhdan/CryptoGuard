"""Prospective HGT study configuration, optimizer factory, and evaluation utilities."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

CODES: tuple[str, ...] = ("H-T1", "H-A1", "H-T2", "H-A2", "U-T1", "U-A1")
SEEDS: tuple[int, ...] = (42, 123, 2024)
PAIRS: tuple[tuple[str, str], ...] = (
    ("H-T1", "G-T1"),
    ("H-A1", "G-A1"),
    ("H-T2", "G-T2"),
    ("H-A2", "G-A2"),
    ("H-T1", "U-T1"),
    ("H-A1", "U-A1"),
    ("H-T2", "H-T1"),
    ("H-A2", "H-A1"),
)


def config(code: str, seed: int) -> dict[str, Any]:
    """Return a JSON-safe prospective training configuration for (code, seed)."""
    if code not in CODES:
        raise ValueError(f"Unknown code: {code!r}")
    if seed not in SEEDS:
        raise ValueError(f"Unknown seed: {seed!r}")
    family, task = code.split("-", 1)
    cfg: dict[str, Any] = {
        "code": code,
        "seed": int(seed),
        "family": family,
        "task": task,
        "optimizer": "Adam",
        "lr": 0.001,
        "weight_decay": 0.0005,
        "loss": "BCEWithLogits",
        "loss_weighted": False,
        "selection_metric": "ap_first_maximum",
        "max_epochs": 200,
        "patience": 20,
        "batch_size": 1024,
        "neighbor_sampling": "total_budget_waterfill",
        "neighbor_fanout": [15, 10],
        "exact_validation": True,
        "width": 64,
        "heads": 4,
        "layers": 2,
        "dropout": 0.3,
    }
    json.dumps(cfg)
    return cfg


def optimizer(model: Any) -> Any:
    """Return an Adam optimizer for model without fitting."""
    import torch

    return torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005)


def _confusion_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Compute confusion counts and derived metrics with None on zero denominators."""
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & (~pred)))
    tn = int(np.sum((y == 0) & (~pred)))

    f1_den = 2 * tp + fp + fn
    prec_den = tp + fp
    rec_den = tp + fn
    mcc_den_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": float(2 * tp / f1_den) if f1_den > 0 else None,
        "precision": float(tp / prec_den) if prec_den > 0 else None,
        "recall": float(tp / rec_den) if rec_den > 0 else None,
        "mcc": float((tp * tn - fp * fn) / math.sqrt(mcc_den_sq)) if mcc_den_sq > 0 else None,
    }


def _threshold_block(y: np.ndarray, p: np.ndarray, thr: np.floating) -> dict[str, Any]:
    """Evaluate >= thr, strict > thr, adjacent representable thresholds, ties, and margins."""
    dtype = p.dtype
    t = dtype.type(thr)
    below = p[p < t]
    above = p[p > t]
    t_prev = np.nextafter(t, dtype.type(-np.inf))
    t_next = np.nextafter(t, dtype.type(np.inf))

    block: dict[str, Any] = {
        "threshold": float(t),
        "ties": {
            "pos": int(np.sum((p == t) & (y == 1))),
            "neg": int(np.sum((p == t) & (y == 0))),
        },
        "nearest_margin_below": float(t - np.max(below)) if below.size > 0 else None,
        "nearest_margin_above": float(np.min(above) - t) if above.size > 0 else None,
        "at_ge": _confusion_metrics(y, p >= t),
        "strict_gt": _confusion_metrics(y, p > t),
        "prev_representable": {
            "threshold": float(t_prev),
            **_confusion_metrics(y, p >= t_prev),
        },
        "next_representable": {
            "threshold": float(t_next),
            **_confusion_metrics(y, p >= t_next),
        },
    }
    return block


def _opt_threshold(y: np.ndarray, p: np.ndarray) -> np.floating:
    """Find highest distinct score within 1e-12 of maximum F1 via grouped descending sort."""
    n = y.size
    n_pos = int(np.sum(y == 1))
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]

    tp_cum = np.cumsum(y_sorted, dtype=np.int64)
    pred_pos = np.arange(1, n + 1, dtype=np.int64)

    is_end = np.empty(n, dtype=bool)
    is_end[:-1] = p_sorted[:-1] != p_sorted[1:]
    is_end[-1] = True

    scores = p_sorted[is_end]
    tps = tp_cum[is_end]
    preds = pred_pos[is_end]
    denom = preds + n_pos
    f1s = np.where(denom > 0, (2.0 * tps) / denom, 0.0)
    max_f1 = float(np.max(f1s))
    qual = scores[f1s >= max_f1 - 1e-12]
    return p.dtype.type(qual[0])


def metrics(y: Any, probs: Any) -> dict[str, Any]:
    """Compute pooled validation metrics, threshold diagnostics, and native-dtype margins."""
    y_arr = np.asarray(y)
    p_arr = np.asarray(probs)
    if y_arr.ndim != 1 or p_arr.ndim != 1 or y_arr.size != p_arr.size or y_arr.size == 0:
        raise ValueError("y and probs must be non-empty 1D arrays of equal length")
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("y must contain only binary 0/1 labels")
    if not np.issubdtype(p_arr.dtype, np.floating):
        p_arr = p_arr.astype(np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("probs must be finite")
    if not np.all((p_arr >= 0.0) & (p_arr <= 1.0)):
        raise ValueError("probs must be within [0, 1]")

    y_bin = y_arr.astype(np.int64, copy=False)
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(y_bin.size - n_pos)

    ap = float(average_precision_score(y_bin, p_arr)) if n_pos > 0 else None
    roc_auc = float(roc_auc_score(y_bin, p_arr)) if (n_pos > 0 and n_neg > 0) else None

    t_half = p_arr.dtype.type(0.5)
    t_opt = _opt_threshold(y_bin, p_arr)

    return {
        "n": int(y_bin.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "dtype": str(p_arr.dtype),
        "ap": ap,
        "roc_auc": roc_auc,
        "at_0_5": _threshold_block(y_bin, p_arr, t_half),
        "at_opt": _threshold_block(y_bin, p_arr, t_opt),
    }


def paired(table: dict[tuple[str, int], tuple[str, float]]) -> dict[str, Any]:
    """Compute paired AP delta statistics (percentage points), failing closed on mismatches."""
    results: dict[str, Any] = {}
    for lhs, rhs in PAIRS:
        deltas: list[float] = []
        for seed in SEEDS:
            if (lhs, seed) not in table or (rhs, seed) not in table:
                raise ValueError(f"Missing entry for pair ({lhs}, {rhs}) seed {seed}")
            h_lhs, ap_lhs = table[(lhs, seed)]
            h_rhs, ap_rhs = table[(rhs, seed)]
            if h_lhs != h_rhs:
                raise ValueError(
                    f"Cohort hash mismatch for ({lhs}, {rhs}) seed {seed}: {h_lhs!r} != {h_rhs!r}"
                )
            deltas.append(float((ap_lhs - ap_rhs) * 100.0))

        arr = np.asarray(deltas, dtype=np.float64)
        results[f"{lhs} - {rhs}"] = {
            "lhs": lhs,
            "rhs": rhs,
            "deltas_pp": deltas,
            "mean_pp": float(np.mean(arr)),
            "sd_pp": float(np.std(arr, ddof=1)),
            "median_pp": float(np.median(arr)),
            "range_pp": [float(np.min(arr)), float(np.max(arr))],
            "favorable": int(sum(1 for d in deltas if d > 0.0)),
        }
    return results
