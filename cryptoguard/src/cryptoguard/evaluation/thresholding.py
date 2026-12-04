"""Classification threshold selection over exact score boundaries.

Use validation predictions and labels only, never test data.
Split provenance must be enforced by the calling workflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from cryptoguard.data.validation import ILLICIT_LABEL
from cryptoguard.evaluation.metrics import (
    compute_confusion_matrix,
    validate_evaluation_inputs,
    validate_threshold,
)

ThresholdObjective = Literal["fixed", "f1", "fbeta", "recall_at_precision"]
_TIE_TOL = 1e-12


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Reproducible record of a validation-based threshold selection."""

    threshold: float | None
    objective: ThresholdObjective
    objective_value: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    strategy: str
    feasible: bool = True
    beta: float | None = None
    min_precision: float | None = None
    n_samples: int = 0
    n_positive: int = 0
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "objective": self.objective,
            "objective_value": self.objective_value,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "strategy": self.strategy,
            "feasible": self.feasible,
            "beta": self.beta,
            "min_precision": self.min_precision,
            "n_samples": self.n_samples,
            "n_positive": self.n_positive,
            "note": self.note,
        }


def _evaluate_exact_boundaries(
    labels: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (thresholds_desc, tp, fp, fn) at every unique prediction score."""
    order = np.argsort(-probs, kind="mergesort")
    p_sorted = probs[order]
    y_sorted = (labels[order] == ILLICIT_LABEL).astype(np.int64)

    distinct_idx = np.flatnonzero(np.diff(p_sorted))
    boundary_idx = np.concatenate([distinct_idx, [len(p_sorted) - 1]])

    thresholds_desc = p_sorted[boundary_idx]
    tp = np.cumsum(y_sorted, dtype=np.int64)[boundary_idx]
    pred_pos = boundary_idx + 1
    fp = pred_pos - tp
    n_pos = int(tp[-1])
    fn = n_pos - tp
    return thresholds_desc, tp, fp, fn


def select_threshold(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    objective: ThresholdObjective = "f1",
    *,
    beta: float = 2.0,
    min_precision: float | None = None,
    fixed_threshold: float = 0.5,
) -> ThresholdSelectionResult:
    """Select a classification threshold from validation labels and probabilities.

    Searches exact unique probability boundaries under ``y_pred = (y_prob >= t)``
    so tied prediction scores are handled deterministically without an arbitrary
    grid. When multiple thresholds achieve the same objective value (within
    ``1e-12``), the **higher threshold** is selected.

    Supported objectives:
    - ``"fixed"``: evaluate and return ``fixed_threshold`` (default ``0.5``).
    - ``"f1"``: maximize illicit-class F1-score.
    - ``"fbeta"``: maximize illicit-class F-beta score (configurable ``beta``).
    - ``"recall_at_precision"``: maximize illicit recall subject to
      ``precision >= min_precision``; reports ``feasible=False`` and
      ``threshold=None`` if the constraint cannot be satisfied.
    """
    if objective not in ("fixed", "f1", "fbeta", "recall_at_precision"):
        raise ValueError(
            f"Unsupported objective {objective!r}; expected one of "
            "['fixed', 'f1', 'fbeta', 'recall_at_precision']."
        )

    labels, probs, _, _ = validate_evaluation_inputs(y_true, y_prob)
    n_samples = len(labels)
    n_pos = int(np.sum(labels == ILLICIT_LABEL))

    if objective == "fixed":
        thresh = validate_threshold(fixed_threshold)
        y_pred = (probs >= thresh).astype(np.int64)
        cm = compute_confusion_matrix(labels, y_pred)
        tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        return ThresholdSelectionResult(
            threshold=thresh,
            objective="fixed",
            objective_value=f1,
            precision=prec,
            recall=rec,
            f1=f1,
            strategy="fixed_threshold",
            feasible=True,
            n_samples=n_samples,
            n_positive=n_pos,
        )

    if objective == "fbeta":
        if (
            isinstance(beta, (bool, np.bool_))
            or not isinstance(beta, (int, float, np.integer, np.floating))
            or not math.isfinite(float(beta))
            or float(beta) <= 0.0
        ):
            raise ValueError(f"beta must be a finite positive number, got {beta!r}.")
        beta_val = float(beta)
    else:
        beta_val = None

    if objective == "recall_at_precision":
        if (
            min_precision is None
            or isinstance(min_precision, (bool, np.bool_))
            or not isinstance(min_precision, (int, float, np.integer, np.floating))
            or not math.isfinite(float(min_precision))
            or float(min_precision) <= 0.0
            or float(min_precision) > 1.0
        ):
            raise ValueError(
                f"min_precision must be a finite number in (0, 1], got {min_precision!r}."
            )
        min_prec_val = float(min_precision)
    else:
        min_prec_val = None

    if n_pos == 0:
        return ThresholdSelectionResult(
            threshold=None,
            objective=objective,
            objective_value=None,
            precision=None,
            recall=None,
            f1=None,
            strategy="exact_score_boundaries_higher_threshold_tiebreak",
            feasible=False,
            beta=beta_val,
            min_precision=min_prec_val,
            n_samples=n_samples,
            n_positive=0,
            note="Infeasible: validation set contains zero positive (illicit) samples.",
        )

    thresholds_desc, tp, fp, fn = _evaluate_exact_boundaries(labels, probs)
    pred_pos = tp + fp
    precision_arr = tp.astype(np.float64) / pred_pos.astype(np.float64)
    recall_arr = tp.astype(np.float64) / float(n_pos)
    f1_arr = (2.0 * tp.astype(np.float64)) / (2.0 * tp + fp + fn).astype(np.float64)

    if objective == "f1":
        obj_arr = f1_arr
        feasible_mask = np.ones(len(thresholds_desc), dtype=bool)
    elif objective == "fbeta":
        assert beta_val is not None
        b2 = beta_val * beta_val
        denom = (
            (1.0 + b2) * tp.astype(np.float64) + b2 * fn.astype(np.float64) + fp.astype(np.float64)
        )
        obj_arr = ((1.0 + b2) * tp.astype(np.float64)) / denom
        feasible_mask = np.ones(len(thresholds_desc), dtype=bool)
    else:
        assert min_prec_val is not None
        feasible_mask = precision_arr >= min_prec_val
        if not np.any(feasible_mask):
            max_prec = float(np.max(precision_arr))
            return ThresholdSelectionResult(
                threshold=None,
                objective="recall_at_precision",
                objective_value=None,
                precision=None,
                recall=None,
                f1=None,
                strategy="exact_score_boundaries_higher_threshold_tiebreak",
                feasible=False,
                min_precision=min_prec_val,
                n_samples=n_samples,
                n_positive=n_pos,
                note=(
                    f"Infeasible: maximum achievable validation precision ({max_prec:.6f}) "
                    f"is below min_precision ({min_prec_val:.6f})."
                ),
            )
        obj_arr = recall_arr

    # thresholds_desc is sorted strictly descending, so the smallest index among
    # ties selects the highest threshold deterministically.
    candidate_indices = np.flatnonzero(feasible_mask)
    candidate_scores = obj_arr[candidate_indices]
    max_score = float(np.max(candidate_scores))
    best_rel = int(np.flatnonzero(candidate_scores >= max_score - _TIE_TOL)[0])
    best_idx = int(candidate_indices[best_rel])

    return ThresholdSelectionResult(
        threshold=float(thresholds_desc[best_idx]),
        objective=objective,
        objective_value=float(obj_arr[best_idx]),
        precision=float(precision_arr[best_idx]),
        recall=float(recall_arr[best_idx]),
        f1=float(f1_arr[best_idx]),
        strategy="exact_score_boundaries_higher_threshold_tiebreak",
        feasible=True,
        beta=beta_val,
        min_precision=min_prec_val,
        n_samples=n_samples,
        n_positive=n_pos,
    )


__all__ = [
    "ThresholdObjective",
    "ThresholdSelectionResult",
    "select_threshold",
]
