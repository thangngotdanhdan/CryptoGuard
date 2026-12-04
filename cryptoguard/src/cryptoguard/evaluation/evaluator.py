"""Model-agnostic evaluation and reproducible result exports.

Never optimizes thresholds on evaluation labels.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cryptoguard.evaluation.metrics import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_PCT,
    compute_metrics,
    validate_evaluation_inputs,
    validate_threshold,
)
from cryptoguard.evaluation.temporal import TimestepMetrics, evaluate_by_timestep

TEMPORAL_CSV_COLUMNS: tuple[str, ...] = (
    "time_step",
    "n_samples",
    "n_illicit",
    "n_licit",
    "illicit_prevalence",
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "mcc",
    "tp",
    "fp",
    "tn",
    "fn",
)

PREDICTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "tx_id",
    "time_step",
    "y_true",
    "y_prob",
    "y_pred",
)


@dataclass(frozen=True)
class EvaluationResult:
    """Structured, JSON-serializable result for a single split evaluation."""

    n_samples: int
    n_illicit: int
    n_licit: int
    illicit_prevalence: float
    threshold: float
    metrics: dict[str, float | None]
    undefined_metrics: dict[str, str]
    confusion_matrix: dict[str, int]
    ranking_metrics: dict[str, dict[str, Any]]
    temporal_metrics: list[dict[str, Any]] | None = None
    temporal_macro_metrics: dict[str, float | None] | None = None
    temporal_macro_counts: dict[str, int] | None = None
    model: str | None = None
    feature_set: str | None = None
    seed: int | None = None
    split: str | None = None
    threshold_source: str | None = None
    threshold_objective: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "feature_set": self.feature_set,
            "seed": self.seed,
            "split": self.split,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "threshold_objective": self.threshold_objective,
            "n_samples": self.n_samples,
            "n_illicit": self.n_illicit,
            "n_licit": self.n_licit,
            "illicit_prevalence": self.illicit_prevalence,
            "metrics": dict(self.metrics),
            "undefined_metrics": dict(self.undefined_metrics),
            "confusion_matrix": dict(self.confusion_matrix),
            "ranking_metrics": dict(self.ranking_metrics),
            "temporal_metrics": (
                list(self.temporal_metrics) if self.temporal_metrics is not None else []
            ),
            "temporal_macro_metrics": (
                dict(self.temporal_macro_metrics)
                if self.temporal_macro_metrics is not None
                else None
            ),
            "temporal_macro_counts": (
                dict(self.temporal_macro_counts) if self.temporal_macro_counts is not None else None
            ),
        }


def export_evaluation_json(result: EvaluationResult, path: str | Path) -> Path:
    """Serialize an ``EvaluationResult`` to strict RFC 8259 JSON (``None`` -> ``null``)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result.to_dict(), indent=2, allow_nan=False)
    out_path.write_text(payload + "\n", encoding="utf-8")
    return out_path


def export_temporal_metrics_csv(
    temporal_rows: Sequence[TimestepMetrics | dict[str, Any]],
    path: str | Path,
) -> Path:
    """Export per-time-step metrics to CSV in deterministic chronological column order."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TEMPORAL_CSV_COLUMNS)
        writer.writeheader()
        for row in temporal_rows:
            data = row.to_dict() if isinstance(row, TimestepMetrics) else dict(row)
            cm = data["confusion_matrix"]
            writer.writerow(
                {
                    "time_step": data["time_step"],
                    "n_samples": data["n_samples"],
                    "n_illicit": data["n_illicit"],
                    "n_licit": data["n_licit"],
                    "illicit_prevalence": data["illicit_prevalence"],
                    "average_precision": (
                        "" if data["average_precision"] is None else data["average_precision"]
                    ),
                    "roc_auc": "" if data["roc_auc"] is None else data["roc_auc"],
                    "precision": "" if data["precision"] is None else data["precision"],
                    "recall": "" if data["recall"] is None else data["recall"],
                    "f1": "" if data["f1"] is None else data["f1"],
                    "mcc": "" if data["mcc"] is None else data["mcc"],
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "tn": cm["tn"],
                    "fn": cm["fn"],
                }
            )
    return out_path


def export_predictions_csv(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    path: str | Path,
    *,
    tx_ids: ArrayLike | None = None,
    time_steps: ArrayLike | None = None,
) -> Path:
    """Export aligned transaction-level predictions preserving exact row ordering."""
    labels, probs, steps, ids = validate_evaluation_inputs(
        y_true,
        y_prob,
        threshold=threshold,
        time_steps=time_steps,
        tx_ids=tx_ids,
    )
    thresh = validate_threshold(threshold)
    preds = (probs >= thresh).astype(np.int64)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTIONS_CSV_COLUMNS)
        for i in range(len(labels)):
            tx_val = "" if ids is None else int(ids[i])
            step_val = "" if steps is None else int(steps[i])
            writer.writerow([tx_val, step_val, int(labels[i]), float(probs[i]), int(preds[i])])
    return out_path


def evaluate(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    *,
    time_steps: ArrayLike | None = None,
    tx_ids: ArrayLike | None = None,
    top_k: Sequence[int] = DEFAULT_TOP_K,
    top_pct: Sequence[float] = DEFAULT_TOP_PCT,
    model: str | None = None,
    feature_set: str | None = None,
    seed: int | None = None,
    split: str | None = None,
    threshold_source: str | None = None,
    threshold_objective: str | None = None,
    output_dir: str | Path | None = None,
    export_predictions: bool = False,
) -> EvaluationResult:
    """Evaluate binary illicit-risk probabilities under a fixed frozen threshold.

    Coordinates input validation, overall classification/calibration/ranking
    metrics, optional per-timestep evaluation, and optional JSON/CSV exports.
    Never optimizes thresholds using evaluation labels and never fabricates
    metadata not explicitly supplied by the caller.
    """
    labels, probs, steps, ids = validate_evaluation_inputs(
        y_true,
        y_prob,
        threshold=threshold,
        time_steps=time_steps,
        tx_ids=tx_ids,
    )
    thresh = validate_threshold(threshold)

    overall = compute_metrics(
        labels,
        probs,
        threshold=thresh,
        tx_ids=ids,
        top_k=top_k,
        top_pct=top_pct,
        include_ranking=True,
    )

    temporal_rows: list[dict[str, Any]] | None = None
    temporal_macro: dict[str, float | None] | None = None
    temporal_counts: dict[str, int] | None = None
    if steps is not None:
        temporal_res = evaluate_by_timestep(
            labels,
            probs,
            steps,
            thresh,
            tx_ids=ids,
        )
        temporal_rows = [row.to_dict() for row in temporal_res.per_timestep]
        temporal_macro = dict(temporal_res.macro_metrics)
        temporal_counts = dict(temporal_res.macro_counts)

    result = EvaluationResult(
        n_samples=int(overall["n_samples"]),
        n_illicit=int(overall["n_illicit"]),
        n_licit=int(overall["n_licit"]),
        illicit_prevalence=float(overall["illicit_prevalence"]),
        threshold=thresh,
        metrics=overall["metrics"],
        undefined_metrics=overall["undefined_metrics"],
        confusion_matrix=overall["confusion_matrix"],
        ranking_metrics=overall["ranking_metrics"],
        temporal_metrics=temporal_rows,
        temporal_macro_metrics=temporal_macro,
        temporal_macro_counts=temporal_counts,
        model=model,
        feature_set=feature_set,
        seed=seed,
        split=split,
        threshold_source=threshold_source,
        threshold_objective=threshold_objective,
    )

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        export_evaluation_json(result, out_root / "evaluation_results.json")
        if temporal_rows is not None:
            export_temporal_metrics_csv(temporal_rows, out_root / "temporal_metrics.csv")
        if export_predictions:
            export_predictions_csv(
                labels,
                probs,
                thresh,
                out_root / "predictions.csv",
                tx_ids=ids,
                time_steps=steps,
            )

    return result


__all__ = [
    "PREDICTIONS_CSV_COLUMNS",
    "TEMPORAL_CSV_COLUMNS",
    "EvaluationResult",
    "evaluate",
    "export_evaluation_json",
    "export_predictions_csv",
    "export_temporal_metrics_csv",
]
