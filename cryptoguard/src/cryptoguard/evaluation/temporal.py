"""Per-timestep evaluation with pooled and macro-average metrics.

Uses a fixed threshold across all snapshots without re-optimization.
Macro-averages are unweighted across valid snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cryptoguard.evaluation.metrics import (
    compute_metrics,
    validate_evaluation_inputs,
    validate_threshold,
)

TEMPORAL_METRIC_KEYS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "mcc",
)


@dataclass(frozen=True)
class TimestepMetrics:
    """Evaluation metrics for a single chronological snapshot."""

    time_step: int
    n_samples: int
    n_illicit: int
    n_licit: int
    illicit_prevalence: float
    average_precision: float | None
    roc_auc: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    mcc: float | None
    confusion_matrix: dict[str, int]
    undefined_metrics: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_step": self.time_step,
            "n_samples": self.n_samples,
            "n_illicit": self.n_illicit,
            "n_licit": self.n_licit,
            "illicit_prevalence": self.illicit_prevalence,
            "average_precision": self.average_precision,
            "roc_auc": self.roc_auc,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mcc": self.mcc,
            "confusion_matrix": dict(self.confusion_matrix),
            "undefined_metrics": dict(self.undefined_metrics),
        }


@dataclass(frozen=True)
class TemporalEvaluationResult:
    """Chronological evaluation combining per-snapshot, pooled, and macro metrics."""

    threshold: float
    n_timesteps: int
    per_timestep: list[TimestepMetrics]
    pooled_metrics: dict[str, float | None]
    macro_metrics: dict[str, float | None]
    macro_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "n_timesteps": self.n_timesteps,
            "per_timestep": [row.to_dict() for row in self.per_timestep],
            "pooled_metrics": dict(self.pooled_metrics),
            "macro_metrics": dict(self.macro_metrics),
            "macro_counts": dict(self.macro_counts),
        }


def evaluate_by_timestep(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    time_steps: ArrayLike,
    threshold: float,
    *,
    tx_ids: ArrayLike | None = None,
) -> TemporalEvaluationResult:
    """Evaluate predictions per chronological snapshot using a single frozen threshold.

    Results are returned in strictly ascending ``time_step`` order. Single-class
    snapshots retain ``None`` for undefined metrics and are excluded from the
    corresponding macro-averages, with exact contributing snapshot counts reported
    in ``macro_counts``. Pooled metrics are computed over the complete population
    and are never interchanged with macro-averages across snapshots.
    """
    labels, probs, steps, _ = validate_evaluation_inputs(
        y_true,
        y_prob,
        threshold=threshold,
        time_steps=time_steps,
        tx_ids=tx_ids,
    )
    assert steps is not None
    thresh = validate_threshold(threshold)

    pooled = compute_metrics(labels, probs, threshold=thresh, include_ranking=False)
    pooled_metrics = {key: pooled["metrics"][key] for key in TEMPORAL_METRIC_KEYS}

    unique_steps = np.unique(steps)
    per_timestep: list[TimestepMetrics] = []
    for step_val in unique_steps.tolist():
        mask = steps == step_val
        snap = compute_metrics(labels[mask], probs[mask], threshold=thresh, include_ranking=False)
        snap_m = snap["metrics"]
        snap_undef = {
            k: v for k, v in snap["undefined_metrics"].items() if k in TEMPORAL_METRIC_KEYS
        }
        per_timestep.append(
            TimestepMetrics(
                time_step=int(step_val),
                n_samples=int(snap["n_samples"]),
                n_illicit=int(snap["n_illicit"]),
                n_licit=int(snap["n_licit"]),
                illicit_prevalence=float(snap["illicit_prevalence"]),
                average_precision=snap_m["average_precision"],
                roc_auc=snap_m["roc_auc"],
                precision=snap_m["precision"],
                recall=snap_m["recall"],
                f1=snap_m["f1"],
                mcc=snap_m["mcc"],
                confusion_matrix=snap["confusion_matrix"],
                undefined_metrics=snap_undef,
            )
        )

    macro_metrics: dict[str, float | None] = {}
    macro_counts: dict[str, int] = {}
    for key in TEMPORAL_METRIC_KEYS:
        vals = [getattr(row, key) for row in per_timestep if getattr(row, key) is not None]
        macro_counts[key] = len(vals)
        macro_metrics[key] = float(np.mean(vals)) if vals else None

    return TemporalEvaluationResult(
        threshold=thresh,
        n_timesteps=len(per_timestep),
        per_timestep=per_timestep,
        pooled_metrics=pooled_metrics,
        macro_metrics=macro_metrics,
        macro_counts=macro_counts,
    )


__all__ = [
    "TEMPORAL_METRIC_KEYS",
    "TemporalEvaluationResult",
    "TimestepMetrics",
    "evaluate_by_timestep",
]
