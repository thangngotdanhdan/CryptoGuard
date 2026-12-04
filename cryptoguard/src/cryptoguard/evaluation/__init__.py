"""Shared, model-agnostic evaluation framework for CryptoGuard++.

Exports NumPy-based metrics, validation-only threshold selection, temporal
evaluation, and JSON/CSV serialization eagerly; plotting utilities are exposed
lazily via ``__getattr__`` so ``matplotlib`` is never loaded during metric
computation.
"""

from __future__ import annotations

from typing import Any

from cryptoguard.evaluation.evaluator import (
    PREDICTIONS_CSV_COLUMNS,
    TEMPORAL_CSV_COLUMNS,
    EvaluationResult,
    evaluate,
    export_evaluation_json,
    export_predictions_csv,
    export_temporal_metrics_csv,
)
from cryptoguard.evaluation.metrics import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_PCT,
    compute_confusion_matrix,
    compute_metrics,
    compute_ranking_metrics,
    filter_supervised_inputs,
    validate_evaluation_inputs,
    validate_threshold,
)
from cryptoguard.evaluation.temporal import (
    TEMPORAL_METRIC_KEYS,
    TemporalEvaluationResult,
    TimestepMetrics,
    evaluate_by_timestep,
)
from cryptoguard.evaluation.thresholding import (
    ThresholdObjective,
    ThresholdSelectionResult,
    select_threshold,
)

_LAZY_PLOTTING_EXPORTS = frozenset(
    {
        "plot_confusion_matrix",
        "plot_pr_curve",
        "plot_roc_curve",
        "plot_roc_curves",
        "plot_temporal_metric",
        "plot_threshold_curves",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_PLOTTING_EXPORTS:
        from cryptoguard.evaluation import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_PCT",
    "PREDICTIONS_CSV_COLUMNS",
    "TEMPORAL_CSV_COLUMNS",
    "TEMPORAL_METRIC_KEYS",
    "EvaluationResult",
    "TemporalEvaluationResult",
    "ThresholdObjective",
    "ThresholdSelectionResult",
    "TimestepMetrics",
    "compute_confusion_matrix",
    "compute_metrics",
    "compute_ranking_metrics",
    "evaluate",
    "evaluate_by_timestep",
    "export_evaluation_json",
    "export_predictions_csv",
    "export_temporal_metrics_csv",
    "filter_supervised_inputs",
    "plot_confusion_matrix",
    "plot_pr_curve",
    "plot_roc_curve",
    "plot_roc_curves",
    "plot_temporal_metric",
    "plot_threshold_curves",
    "select_threshold",
    "validate_evaluation_inputs",
    "validate_threshold",
]
