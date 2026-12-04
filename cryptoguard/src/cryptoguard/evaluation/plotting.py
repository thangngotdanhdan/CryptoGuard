"""Model-agnostic evaluation plots with lazy Matplotlib imports.

Supports optional axes, figure export, and undefined metric handling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from cryptoguard.data.validation import ILLICIT_LABEL
from cryptoguard.evaluation.metrics import compute_metrics, validate_evaluation_inputs
from cryptoguard.evaluation.temporal import TemporalEvaluationResult, TimestepMetrics
from cryptoguard.evaluation.thresholding import _evaluate_exact_boundaries

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _get_pyplot() -> Any:
    import matplotlib.pyplot as plt

    return plt


def _prepare_axes(ax: Axes | None, *, figsize: tuple[float, float]) -> tuple[Figure, Axes, bool]:
    plt = _get_pyplot()
    if ax is None:
        fig, created_ax = plt.subplots(figsize=figsize)
        return fig, created_ax, True
    return ax.figure, ax, False


def _finalize_figure(
    fig: Figure,
    *,
    created: bool,
    save_path: str | Path | None,
    close: bool,
) -> Figure:
    if created:
        fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
    if close:
        plt = _get_pyplot()
        plt.close(fig)
    return fig


def plot_pr_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    ax: Axes | None = None,
    label: str | None = None,
    show_baseline: bool = True,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot a Precision-Recall curve with optional positive-prevalence baseline."""
    labels, probs, _, _ = validate_evaluation_inputs(y_true, y_prob)
    fig, target_ax, created = _prepare_axes(ax, figsize=(6.5, 5.0))

    summary = compute_metrics(labels, probs, include_ranking=False)
    ap = summary["metrics"]["average_precision"]
    prevalence = summary["illicit_prevalence"]

    if ap is None:
        target_ax.text(
            0.5,
            0.5,
            "Precision-Recall curve undefined\n(no positive samples)",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        _, tp, fp, fn = _evaluate_exact_boundaries(labels, probs)
        precision = np.concatenate([[1.0], tp / (tp + fp)])
        recall = np.concatenate([[0.0], tp / (tp + fn)])
        curve_label = f"{label} (AP = {ap:.4f})" if label else f"AP = {ap:.4f}"
        # Use where="pre" so each interval (R_{n-1}, R_n] holds P_n and displayed area == AP.
        target_ax.step(recall, precision, where="pre", linewidth=1.8, label=curve_label)
        if show_baseline:
            target_ax.axhline(
                prevalence,
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                label=f"No-skill baseline (prevalence = {prevalence:.4f})",
            )
        target_ax.legend(loc="best", fontsize=9)

    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.05)
    target_ax.set_xlabel("Illicit Recall")
    target_ax.set_ylabel("Illicit Precision")
    target_ax.set_title(title or "Precision-Recall Curve", fontsize=11, fontweight="bold")
    target_ax.grid(alpha=0.25)
    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


def plot_roc_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    ax: Axes | None = None,
    label: str | None = None,
    show_diagonal: bool = True,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot a Receiver Operating Characteristic (ROC) curve."""
    labels, probs, _, _ = validate_evaluation_inputs(y_true, y_prob)
    fig, target_ax, created = _prepare_axes(ax, figsize=(6.5, 5.0))

    summary = compute_metrics(labels, probs, include_ranking=False)
    roc_auc = summary["metrics"]["roc_auc"]

    if roc_auc is None:
        target_ax.text(
            0.5,
            0.5,
            "ROC curve undefined\n(single-class evaluation population)",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        n_pos = int(np.sum(labels == ILLICIT_LABEL))
        n_neg = len(labels) - n_pos
        _, tp, fp, _ = _evaluate_exact_boundaries(labels, probs)
        tpr = np.concatenate([[0.0], tp / n_pos])
        fpr = np.concatenate([[0.0], fp / n_neg])
        curve_label = f"{label} (ROC-AUC = {roc_auc:.4f})" if label else f"ROC-AUC = {roc_auc:.4f}"
        target_ax.plot(fpr, tpr, linewidth=1.8, label=curve_label)
        if show_diagonal:
            target_ax.plot(
                [0.0, 1.0],
                [0.0, 1.0],
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                label="Random classifier (0.5000)",
            )
        target_ax.legend(loc="lower right", fontsize=9)

    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.05)
    target_ax.set_xlabel("False Positive Rate")
    target_ax.set_ylabel("True Positive Rate (Illicit Recall)")
    target_ax.set_title(title or "ROC Curve", fontsize=11, fontweight="bold")
    target_ax.grid(alpha=0.25)
    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


def plot_roc_curves(
    curves: Mapping[str, tuple[ArrayLike, ArrayLike]] | Sequence[tuple[str, ArrayLike, ArrayLike]],
    *,
    ax: Axes | None = None,
    show_diagonal: bool = True,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot multiple overlaid ROC curves with per-model ROC-AUC scores."""
    items: list[tuple[str, ArrayLike, ArrayLike]] = (
        [(str(lbl), yt, yp) for lbl, (yt, yp) in curves.items()]
        if isinstance(curves, Mapping)
        else [(str(lbl), yt, yp) for lbl, yt, yp in curves]
    )
    if len(items) == 0:
        raise ValueError("curves must contain at least one (label, y_true, y_prob) entry.")

    fig, target_ax, created = _prepare_axes(ax, figsize=(7.0, 5.2))
    has_defined_curve = False
    for label, y_true, y_prob in items:
        labels, probs, _, _ = validate_evaluation_inputs(y_true, y_prob)
        summary = compute_metrics(labels, probs, include_ranking=False)
        if summary["metrics"]["roc_auc"] is None:
            continue
        has_defined_curve = True
        plot_roc_curve(
            labels,
            probs,
            ax=target_ax,
            label=label,
            show_diagonal=False,
            title=title or "ROC Curve Comparison",
        )

    if not has_defined_curve:
        target_ax.text(
            0.5,
            0.5,
            "ROC curves undefined\n(single-class evaluation population)",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        if show_diagonal:
            target_ax.plot(
                [0.0, 1.0],
                [0.0, 1.0],
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                label="Random classifier (0.5000)",
            )
        target_ax.legend(loc="lower right", fontsize=8.5)

    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.05)
    target_ax.set_xlabel("False Positive Rate")
    target_ax.set_ylabel("True Positive Rate (Illicit Recall)")
    target_ax.set_title(title or "ROC Curve Comparison", fontsize=11, fontweight="bold")
    target_ax.grid(alpha=0.25)
    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


def plot_confusion_matrix(
    confusion_matrix: Mapping[str, int],
    *,
    ax: Axes | None = None,
    normalize: bool = False,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot a 2x2 binary confusion matrix (rows: true class, columns: predicted class)."""
    for key in ("tn", "fp", "fn", "tp"):
        if key not in confusion_matrix:
            raise ValueError(f"confusion_matrix is missing required key {key!r}.")

    raw = np.array(
        [
            [int(confusion_matrix["tn"]), int(confusion_matrix["fp"])],
            [int(confusion_matrix["fn"]), int(confusion_matrix["tp"])],
        ],
        dtype=np.float64,
    )
    if normalize:
        row_sums = raw.sum(axis=1, keepdims=True)
        display = np.divide(raw, row_sums, out=np.zeros_like(raw), where=row_sums > 0)
    else:
        display = raw

    fig, target_ax, created = _prepare_axes(ax, figsize=(5.2, 4.6))
    im = target_ax.imshow(display, cmap="Blues", aspect="equal")
    fig.colorbar(im, ax=target_ax, fraction=0.046, pad=0.04)

    class_labels = ["Licit (0)", "Illicit (1)"]
    target_ax.set_xticks([0, 1], labels=class_labels)
    target_ax.set_yticks([0, 1], labels=class_labels)
    target_ax.set_xlabel("Predicted Class")
    target_ax.set_ylabel("True Class")
    target_ax.set_title(
        title or ("Normalized Confusion Matrix" if normalize else "Confusion Matrix"),
        fontsize=11,
        fontweight="bold",
    )

    vmax = float(np.max(display)) if display.size > 0 else 0.0
    for i in range(2):
        for j in range(2):
            val = display[i, j]
            text = f"{val:.3f}" if normalize else f"{int(raw[i, j]):,}"
            color = "white" if vmax > 0 and val > 0.55 * vmax else "#111827"
            target_ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)

    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


def plot_threshold_curves(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    selected_threshold: float | None = None,
    split_label: str = "Validation",
    ax: Axes | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot Precision, Recall, and F1 versus exact decision thresholds.

    Intended strictly for validation-set threshold diagnostics. Never use
    test-set threshold curves to select thresholds or models.
    """
    labels, probs, _, _ = validate_evaluation_inputs(y_true, y_prob)
    fig, target_ax, created = _prepare_axes(ax, figsize=(7.0, 5.0))

    n_pos = int(np.sum(labels == ILLICIT_LABEL))
    if n_pos == 0:
        target_ax.text(
            0.5,
            0.5,
            "Threshold curves undefined\n(no positive samples)",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        thresholds_desc, tp, fp, fn = _evaluate_exact_boundaries(labels, probs)
        order = np.argsort(thresholds_desc)
        t_asc = thresholds_desc[order]
        tp_a = tp[order].astype(np.float64)
        fp_a = fp[order].astype(np.float64)
        fn_a = fn[order].astype(np.float64)

        precision = tp_a / (tp_a + fp_a)
        recall = tp_a / float(n_pos)
        f1 = (2.0 * tp_a) / (2.0 * tp_a + fp_a + fn_a)

        target_ax.plot(t_asc, precision, label="Illicit Precision", linewidth=1.6)
        target_ax.plot(t_asc, recall, label="Illicit Recall", linewidth=1.6)
        target_ax.plot(t_asc, f1, label="Illicit F1-score", linewidth=1.8)
        if selected_threshold is not None:
            target_ax.axvline(
                selected_threshold,
                color="#111827",
                linestyle="--",
                linewidth=1.3,
                label=f"Selected threshold ({selected_threshold:.4f})",
            )
        target_ax.legend(loc="best", fontsize=9)

    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.05)
    target_ax.set_xlabel("Classification Threshold")
    target_ax.set_ylabel("Score")
    target_ax.set_title(
        title or f"Precision, Recall, and F1 vs. Threshold ({split_label})",
        fontsize=11,
        fontweight="bold",
    )
    target_ax.grid(alpha=0.25)
    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


def plot_temporal_metric(
    temporal_result: TemporalEvaluationResult | Sequence[TimestepMetrics | Mapping[str, Any]],
    metric: str = "average_precision",
    *,
    ax: Axes | None = None,
    label: str | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    close: bool = False,
) -> Figure:
    """Plot a metric across chronological snapshots, skipping undefined snapshots cleanly."""
    valid_metrics = {
        "average_precision": "Average Precision (AP)",
        "roc_auc": "ROC-AUC",
        "precision": "Illicit Precision",
        "recall": "Illicit Recall",
        "f1": "Illicit F1-score",
        "mcc": "Matthews Correlation Coefficient (MCC)",
    }
    if metric not in valid_metrics:
        raise ValueError(
            f"Unsupported temporal metric {metric!r}; expected one of {sorted(valid_metrics)}."
        )

    rows = (
        temporal_result.per_timestep
        if isinstance(temporal_result, TemporalEvaluationResult)
        else temporal_result
    )
    if len(rows) == 0:
        raise ValueError("temporal_result contains no snapshots to plot.")

    steps: list[int] = []
    values: list[float] = []
    undefined_steps: list[int] = []
    for row in rows:
        data = row.to_dict() if isinstance(row, TimestepMetrics) else dict(row)
        step = int(data["time_step"])
        val = data.get(metric)
        steps.append(step)
        if val is None:
            values.append(float("nan"))
            undefined_steps.append(step)
        else:
            values.append(float(val))

    fig, target_ax, created = _prepare_axes(ax, figsize=(9.5, 4.5))
    arr_vals = np.array(values, dtype=np.float64)
    if np.all(np.isnan(arr_vals)):
        target_ax.text(
            0.5,
            0.5,
            f"{valid_metrics[metric]} is undefined for all snapshots",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        target_ax.plot(
            steps,
            arr_vals,
            marker="o",
            markersize=4.5,
            linewidth=1.7,
            label=label or valid_metrics[metric],
        )
        if undefined_steps:
            for u_step in undefined_steps:
                target_ax.axvline(u_step, color="#94a3b8", linestyle=":", linewidth=1.0, alpha=0.7)
        target_ax.legend(loc="best", fontsize=9)

    target_ax.set_xlabel("Time Step (Chronological Snapshot)")
    target_ax.set_ylabel(valid_metrics[metric])
    target_ax.set_title(
        title or f"Temporal {valid_metrics[metric]} by Snapshot",
        fontsize=11,
        fontweight="bold",
    )
    target_ax.grid(alpha=0.25)
    return _finalize_figure(fig, created=created, save_path=save_path, close=close)


__all__ = [
    "plot_confusion_matrix",
    "plot_pr_curve",
    "plot_roc_curve",
    "plot_roc_curves",
    "plot_temporal_metric",
    "plot_threshold_curves",
]
