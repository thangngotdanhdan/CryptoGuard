"""Model-agnostic classification, calibration, and ranking metrics.

Illicit (1) is the positive class; unknown (-1) labels must be excluded.
Uses lazy scikit-learn imports with NumPy fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    UNKNOWN_LABEL,
    _validate_unknown_label,
    validate_strict_int64,
)

DEFAULT_TOP_K: tuple[int, ...] = (100, 500)
DEFAULT_TOP_PCT: tuple[float, ...] = (0.01, 0.05)


def _lazy_sklearn_metrics() -> Any | None:
    try:
        from sklearn import metrics as sk_metrics
    except ImportError:
        return None
    return sk_metrics


def _validate_probabilities(y_prob: ArrayLike, *, expected_len: int) -> np.ndarray:
    if np.ma.isMaskedArray(y_prob):
        if np.ma.is_masked(y_prob):
            masked_count = int(np.sum(np.ma.getmaskarray(y_prob)))
            raise ValueError(f"y_prob contains {masked_count} masked/missing value(s).")
        arr = np.asarray(y_prob.data)
    else:
        arr = np.asarray(y_prob)

    if arr.ndim != 1:
        raise ValueError(f"y_prob must be a 1D array, got shape {arr.shape}.")
    if len(arr) != expected_len:
        raise ValueError(
            f"Input length mismatch: y_prob has length {len(arr)}, expected {expected_len}."
        )
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"y_prob must contain real numeric probabilities, got dtype {arr.dtype}.")

    probs = np.array(arr, dtype=np.float64, copy=True, order="C")
    if not np.isfinite(probs).all():
        raise ValueError("y_prob contains NaN or infinite values.")
    if np.any((probs < 0.0) | (probs > 1.0)):
        min_p = float(np.min(probs))
        max_p = float(np.max(probs))
        raise ValueError(f"y_prob values must lie in [0, 1], got range [{min_p}, {max_p}].")
    return probs


def validate_threshold(threshold: float) -> float:
    """Validate that ``threshold`` is a finite non-boolean probability scalar in ``[0, 1]``."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(  # noqa: TRY004
            f"threshold must be a real number in [0, 1], got {threshold!r}."
        )
    val = float(threshold)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"threshold must be finite and in [0, 1], got {val!r}.")
    return val


def _validate_optional_context(
    *,
    expected_len: int,
    time_steps: ArrayLike | None,
    tx_ids: ArrayLike | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    validated_steps: np.ndarray | None = None
    if time_steps is not None:
        validated_steps = validate_strict_int64(
            time_steps,
            name="time_steps",
            allow_integral_floats=False,
            allow_strings=False,
        )
        if len(validated_steps) != expected_len:
            raise ValueError(
                f"Input length mismatch: time_steps has length {len(validated_steps)}, "
                f"expected {expected_len}."
            )

    validated_tx_ids: np.ndarray | None = None
    if tx_ids is not None:
        validated_tx_ids = validate_strict_int64(
            tx_ids,
            name="tx_ids",
            allow_integral_floats=False,
            allow_strings=False,
        )
        if len(validated_tx_ids) != expected_len:
            raise ValueError(
                f"Input length mismatch: tx_ids has length {len(validated_tx_ids)}, "
                f"expected {expected_len}."
            )
        if len(validated_tx_ids) > 1 and len(np.unique(validated_tx_ids)) != len(validated_tx_ids):
            raise ValueError("tx_ids contains duplicate transaction IDs.")

    return validated_steps, validated_tx_ids


def filter_supervised_inputs(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    time_steps: ArrayLike | None = None,
    tx_ids: ArrayLike | None = None,
    unknown_label: int = UNKNOWN_LABEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Filter out unknown-label rows consistently across all aligned evaluation inputs.

    Validates lengths, probabilities, label domain, and transaction-ID uniqueness
    prior to removing ``unknown_label`` rows. Length validation verifies array
    alignment only and does not independently prove external transaction identity.
    """
    sentinel = _validate_unknown_label(unknown_label)
    labels = validate_strict_int64(
        y_true,
        name="y_true",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(labels) == 0:
        raise ValueError("y_true must not be empty.")

    allowed = np.array([sentinel, LICIT_LABEL, ILLICIT_LABEL], dtype=np.int64)
    if not np.all(np.isin(labels, allowed)):
        bad = np.unique(labels[~np.isin(labels, allowed)])[:5].tolist()
        raise ValueError(
            f"y_true contains invalid label values: {bad}; expected {allowed.tolist()}."
        )

    probs = _validate_probabilities(y_prob, expected_len=len(labels))
    steps, ids = _validate_optional_context(
        expected_len=len(labels),
        time_steps=time_steps,
        tx_ids=tx_ids,
    )

    sup_mask = labels != sentinel
    if not np.any(sup_mask):
        raise ValueError("No labeled samples remain after excluding unknown_label rows.")

    return (
        labels[sup_mask].copy(),
        probs[sup_mask].copy(),
        steps[sup_mask].copy() if steps is not None else None,
        ids[sup_mask].copy() if ids is not None else None,
    )


def validate_evaluation_inputs(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float | None = None,
    time_steps: ArrayLike | None = None,
    tx_ids: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Validate aligned binary evaluation inputs (strictly excluding unknown labels).

    Note: Shape and length validation cannot independently prove that externally
    constructed arrays correspond to the same transaction ordering.
    """
    labels = validate_strict_int64(
        y_true,
        name="y_true",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(labels) == 0:
        raise ValueError("y_true must not be empty.")

    if np.any(labels == UNKNOWN_LABEL):
        n_unknown = int(np.sum(labels == UNKNOWN_LABEL))
        raise ValueError(
            f"y_true contains {n_unknown} unknown label(s) ({UNKNOWN_LABEL}). "
            "Unknown transactions must never be treated as licit; filter supervised "
            "rows explicitly using supervised masks or filter_supervised_inputs()."
        )

    allowed = np.array([LICIT_LABEL, ILLICIT_LABEL], dtype=np.int64)
    if not np.all(np.isin(labels, allowed)):
        bad = np.unique(labels[~np.isin(labels, allowed)])[:5].tolist()
        raise ValueError(
            f"y_true must contain binary labels {allowed.tolist()}, got invalid values: {bad}."
        )

    probs = _validate_probabilities(y_prob, expected_len=len(labels))
    if threshold is not None:
        validate_threshold(threshold)

    steps, ids = _validate_optional_context(
        expected_len=len(labels),
        time_steps=time_steps,
        tx_ids=tx_ids,
    )
    return labels, probs, steps, ids


def _average_precision_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact step-function Average Precision matching scikit-learn's definition."""
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    # Group tied scores so every score threshold yields identical precision/recall steps.
    distinct_idx = np.flatnonzero(np.diff(p_sorted))
    threshold_idx = np.concatenate([distinct_idx, [len(p_sorted) - 1]])

    tps = np.cumsum(y_sorted == ILLICIT_LABEL, dtype=np.float64)[threshold_idx]
    fps = (threshold_idx + 1).astype(np.float64) - tps
    total_pos = tps[-1]

    precision = tps / (tps + fps)
    recall = tps / total_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def _roc_auc_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via average-rank Mann-Whitney U statistic (handles ties)."""
    order = np.argsort(y_prob, kind="mergesort")
    p_sorted = y_prob[order]
    y_sorted = y_true[order]
    n = len(p_sorted)

    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_mask = y_sorted == ILLICIT_LABEL
    n_pos = float(np.sum(pos_mask))
    n_neg = float(n) - n_pos
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    return float((rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _log_loss_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = float(np.finfo(np.float64).eps)
    p = np.clip(y_prob, eps, 1.0 - eps)
    y = y_true.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int]:
    """Compute binary confusion matrix counts with illicit (``1``) as positive class."""
    pos_true = y_true == ILLICIT_LABEL
    pos_pred = y_pred == ILLICIT_LABEL
    tp = int(np.sum(pos_true & pos_pred))
    fp = int(np.sum((~pos_true) & pos_pred))
    tn = int(np.sum((~pos_true) & (~pos_pred)))
    fn = int(np.sum(pos_true & (~pos_pred)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def compute_ranking_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    tx_ids: ArrayLike | None = None,
    top_k: Sequence[int] = DEFAULT_TOP_K,
    top_pct: Sequence[float] = DEFAULT_TOP_PCT,
) -> dict[str, dict[str, Any]]:
    """Compute Precision@K, Recall@K, and Lift@K over the labeled evaluation population.

    Ordering is deterministic: descending ``y_prob``, with ties broken by ascending
    ``tx_ids`` when supplied (otherwise original index order). Percentage budgets
    use ceiling rounding clamped to ``[1, n]``; absolute ``K > n`` is clamped to
    ``n`` with ``truncated=True`` reported explicitly.

    Note: Metrics computed on labeled nodes measure labeled-population ranking
    quality, not operational triage across unlabeled transactions.
    """
    labels, probs, _, ids = validate_evaluation_inputs(y_true, y_prob, tx_ids=tx_ids)
    n = len(labels)
    n_pos = int(np.sum(labels == ILLICIT_LABEL))
    prevalence = n_pos / n

    tie_key = ids if ids is not None else np.arange(n, dtype=np.int64)
    tie_breaking = "tx_id_asc" if ids is not None else "index_asc"
    order = np.lexsort((tie_key, -probs))
    y_ranked = (labels[order] == ILLICIT_LABEL).astype(np.int64)
    cum_hits = np.cumsum(y_ranked, dtype=np.int64)

    results: dict[str, dict[str, Any]] = {}

    for k in top_k:
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
            raise ValueError(f"top_k budgets must be positive integers, got {k!r}.")
        k_req = int(k)
        k_eff = min(k_req, n)
        hits = int(cum_hits[k_eff - 1])
        prec = hits / k_eff
        rec = (hits / n_pos) if n_pos > 0 else None
        lift = (prec / prevalence) if prevalence > 0.0 else None
        results[f"top_{k_req}"] = {
            "budget_type": "count",
            "requested_k": k_req,
            "effective_k": k_eff,
            "truncated": k_req > n,
            "illicit_hits": hits,
            "precision_at_k": float(prec),
            "recall_at_k": float(rec) if rec is not None else None,
            "lift_at_k": float(lift) if lift is not None else None,
            "tie_breaking": tie_breaking,
            "evaluation_scope": "labeled_population_only",
        }

    for pct in top_pct:
        if (
            isinstance(pct, (bool, np.bool_))
            or not isinstance(pct, (int, float, np.integer, np.floating))
            or not math.isfinite(float(pct))
            or float(pct) <= 0.0
            or float(pct) > 1.0
        ):
            raise ValueError(f"top_pct budgets must be finite values in (0, 1], got {pct!r}.")
        pct_val = float(pct)
        k_eff = min(n, max(1, math.ceil(pct_val * n)))
        hits = int(cum_hits[k_eff - 1])
        prec = hits / k_eff
        rec = (hits / n_pos) if n_pos > 0 else None
        lift = (prec / prevalence) if prevalence > 0.0 else None
        pct_label = f"{pct_val * 100.0:g}pct"
        results[f"top_{pct_label}"] = {
            "budget_type": "percentage",
            "requested_pct": pct_val,
            "rounding_policy": "ceil_clamped_1_to_n",
            "effective_k": k_eff,
            "truncated": False,
            "illicit_hits": hits,
            "precision_at_k": float(prec),
            "recall_at_k": float(rec) if rec is not None else None,
            "lift_at_k": float(lift) if lift is not None else None,
            "tie_breaking": tie_breaking,
            "evaluation_scope": "labeled_population_only",
        }

    return results


def compute_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float = 0.5,
    *,
    tx_ids: ArrayLike | None = None,
    top_k: Sequence[int] = DEFAULT_TOP_K,
    top_pct: Sequence[float] = DEFAULT_TOP_PCT,
    include_ranking: bool = True,
) -> dict[str, Any]:
    """Compute threshold-independent, threshold-dependent, and ranking metrics.

    Uses the explicit decision rule ``y_pred = (y_prob >= threshold).astype(int)``.
    Average Precision (AP) is computed as the step-function average precision
    (distinct from trapezoidal PR-AUC) and serves as the primary ranking metric.
    Mathematically undefined metrics return ``None`` with explanatory entries in
    ``undefined_metrics``.
    """
    labels, probs, _, ids = validate_evaluation_inputs(
        y_true,
        y_prob,
        threshold=threshold,
        tx_ids=tx_ids,
    )
    thresh = validate_threshold(threshold)

    n = len(labels)
    n_pos = int(np.sum(labels == ILLICIT_LABEL))
    n_neg = n - n_pos
    y_pred = (probs >= thresh).astype(np.int64)
    cm = compute_confusion_matrix(labels, y_pred)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]

    undefined: dict[str, str] = {}
    sk_metrics = _lazy_sklearn_metrics()

    # Threshold-independent metrics
    if n_pos == 0:
        average_precision: float | None = None
        undefined["average_precision"] = "Undefined: no positive (illicit) samples in y_true."
    elif sk_metrics is not None:
        average_precision = float(sk_metrics.average_precision_score(labels, probs))
    else:
        average_precision = _average_precision_numpy(labels, probs)

    if n_pos == 0 or n_neg == 0:
        roc_auc: float | None = None
        undefined["roc_auc"] = "Undefined: only one class present in y_true."
    elif sk_metrics is not None:
        roc_auc = float(sk_metrics.roc_auc_score(labels, probs))
    else:
        roc_auc = _roc_auc_numpy(labels, probs)

    if sk_metrics is not None:
        brier_score = float(sk_metrics.brier_score_loss(labels, probs, pos_label=ILLICIT_LABEL))
        log_loss_val = float(
            sk_metrics.log_loss(labels, probs, labels=[LICIT_LABEL, ILLICIT_LABEL])
        )
    else:
        brier_score = float(np.mean((probs - labels.astype(np.float64)) ** 2))
        log_loss_val = _log_loss_numpy(labels, probs)

    # Threshold-dependent metrics
    accuracy = float((tp + tn) / n)

    if (tp + fp) == 0:
        precision: float | None = None
        undefined["precision"] = "Undefined: zero predicted positive (illicit) samples."
    else:
        precision = float(tp / (tp + fp))

    if (tp + fn) == 0:
        recall: float | None = None
        undefined["recall"] = "Undefined: zero actual positive (illicit) samples."
    else:
        recall = float(tp / (tp + fn))

    if (2 * tp + fp + fn) == 0:
        f1: float | None = None
        undefined["f1"] = "Undefined: zero actual and zero predicted positive samples."
    else:
        f1 = float((2 * tp) / (2 * tp + fp + fn))

    if (tn + fp) == 0:
        specificity: float | None = None
        fpr: float | None = None
        undefined["specificity"] = "Undefined: zero actual negative (licit) samples."
        undefined["fpr"] = "Undefined: zero actual negative (licit) samples."
    else:
        specificity = float(tn / (tn + fp))
        fpr = float(fp / (tn + fp))

    if recall is None or specificity is None:
        balanced_accuracy: float | None = None
        undefined["balanced_accuracy"] = "Undefined: only one class present in y_true."
    else:
        balanced_accuracy = float(0.5 * (recall + specificity))

    mcc_denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if mcc_denom_sq == 0:
        mcc: float | None = None
        undefined["mcc"] = "Undefined: at least one confusion-matrix marginal sum is zero."
    else:
        mcc = float((tp * tn - fp * fn) / math.sqrt(float(mcc_denom_sq)))

    metrics: dict[str, float | None] = {
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "brier_score": brier_score,
        "log_loss": log_loss_val,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "specificity": specificity,
        "fpr": fpr,
    }

    ranking_metrics: dict[str, dict[str, Any]] = {}
    if include_ranking:
        ranking_metrics = compute_ranking_metrics(
            labels,
            probs,
            tx_ids=ids,
            top_k=top_k,
            top_pct=top_pct,
        )

    return {
        "n_samples": n,
        "n_illicit": n_pos,
        "n_licit": n_neg,
        "illicit_prevalence": float(n_pos / n),
        "threshold": thresh,
        "metrics": metrics,
        "undefined_metrics": undefined,
        "confusion_matrix": cm,
        "ranking_metrics": ranking_metrics,
    }


__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_PCT",
    "compute_confusion_matrix",
    "compute_metrics",
    "compute_ranking_metrics",
    "filter_supervised_inputs",
    "validate_evaluation_inputs",
    "validate_threshold",
]
