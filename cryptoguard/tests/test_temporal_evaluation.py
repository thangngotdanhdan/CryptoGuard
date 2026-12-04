"""Unit tests for chronological per-timestep evaluation (cryptoguard.evaluation.temporal)."""

from __future__ import annotations

import numpy as np
import pytest

from cryptoguard.evaluation.temporal import evaluate_by_timestep


def test_temporal_grouping_chronological_order_and_single_class_snapshot() -> None:
    # Unsorted input timestamps across steps 37, 35, 36.
    # Step 35: 2 samples (1 illicit, 1 licit), perfect separation at t=0.5.
    # Step 36: 3 samples (all licit — single class; AP, ROC-AUC, recall, mcc undefined).
    # Step 37: 4 samples (2 illicit, 2 licit), 1 FP and 1 FN at t=0.5.
    time_steps = np.array([37, 35, 36, 37, 35, 36, 37, 36, 37], dtype=np.int64)
    y_true = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.6, 0.3, 0.1, 0.2])

    res = evaluate_by_timestep(y_true, y_prob, time_steps, threshold=0.5)

    assert res.n_timesteps == 3
    assert [row.time_step for row in res.per_timestep] == [35, 36, 37]
    assert res.threshold == pytest.approx(0.5)

    s35, s36, s37 = res.per_timestep
    assert s35.n_samples == 2 and s35.n_illicit == 1 and s35.n_licit == 1
    assert s35.average_precision == pytest.approx(1.0)
    assert s35.roc_auc == pytest.approx(1.0)
    assert s35.f1 == pytest.approx(1.0)
    assert s35.confusion_matrix == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}

    # Single-class snapshot (step 36: all licit)
    assert s36.n_samples == 3 and s36.n_illicit == 0 and s36.n_licit == 3
    assert s36.illicit_prevalence == pytest.approx(0.0)
    assert s36.average_precision is None
    assert s36.roc_auc is None
    assert s36.recall is None
    assert s36.mcc is None
    assert s36.confusion_matrix == {"tp": 0, "fp": 1, "tn": 2, "fn": 0}
    assert "average_precision" in s36.undefined_metrics
    assert "roc_auc" in s36.undefined_metrics

    # Step 37: y=[1,0,1,0], p=[0.9,0.7,0.3,0.2] -> pred=[1,1,0,0] -> tp=1, fp=1, tn=1, fn=1
    assert s37.confusion_matrix == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert s37.precision == pytest.approx(0.5)
    assert s37.recall == pytest.approx(0.5)
    assert s37.f1 == pytest.approx(0.5)

    # Macro-average counts exclude step 36 for AP/ROC-AUC/recall/mcc (only 2 valid snapshots)
    assert res.macro_counts["average_precision"] == 2
    assert res.macro_counts["roc_auc"] == 2
    assert res.macro_counts["recall"] == 2
    assert res.macro_counts["mcc"] == 2
    # Precision and F1 are defined on all 3 snapshots (step 36 has fp=1 -> precision=0.0, f1=0.0)
    assert res.macro_counts["precision"] == 3
    assert res.macro_counts["f1"] == 3

    expected_macro_f1 = (1.0 + 0.0 + 0.5) / 3.0
    assert res.macro_metrics["f1"] == pytest.approx(expected_macro_f1)
    # Pooled F1: tp=2, fp=2, tn=4, fn=1 -> 4 / (4 + 2 + 1) = 4/7 != macro_f1 (0.5)
    assert res.pooled_metrics["f1"] == pytest.approx(4.0 / 7.0)
    assert res.pooled_metrics["f1"] != pytest.approx(res.macro_metrics["f1"])


def test_temporal_evaluation_rejects_mismatched_and_unknown_inputs() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_by_timestep([0, 1], [0.2, 0.8], [35], threshold=0.5)
    with pytest.raises(ValueError, match="unknown"):
        evaluate_by_timestep([0, -1], [0.2, 0.8], [35, 35], threshold=0.5)
