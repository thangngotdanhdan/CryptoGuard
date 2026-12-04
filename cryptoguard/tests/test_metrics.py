"""Unit tests for cryptoguard.evaluation.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cryptoguard.evaluation.metrics import (
    _average_precision_numpy,
    _log_loss_numpy,
    _roc_auc_numpy,
    compute_metrics,
    compute_ranking_metrics,
    filter_supervised_inputs,
)


def test_metrics_match_sklearn_and_numpy_fallbacks() -> None:
    sk = pytest.importorskip("sklearn.metrics")

    y_true = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.92, 0.80, 0.80, 0.65, 0.50, 0.45, 0.30, 0.30, 0.15, 0.05])
    threshold = 0.50
    y_pred = (y_prob >= threshold).astype(np.int64)

    res = compute_metrics(y_true, y_prob, threshold=threshold, include_ranking=False)
    m = res["metrics"]

    assert res["confusion_matrix"] == {"tp": 3, "fp": 2, "tn": 4, "fn": 1}
    assert m["average_precision"] == pytest.approx(sk.average_precision_score(y_true, y_prob))
    assert m["roc_auc"] == pytest.approx(sk.roc_auc_score(y_true, y_prob))
    assert m["brier_score"] == pytest.approx(sk.brier_score_loss(y_true, y_prob, pos_label=1))
    assert m["log_loss"] == pytest.approx(sk.log_loss(y_true, y_prob, labels=[0, 1]))
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert m["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y_true, y_pred))
    assert m["precision"] == pytest.approx(sk.precision_score(y_true, y_pred))
    assert m["recall"] == pytest.approx(sk.recall_score(y_true, y_pred))
    assert m["f1"] == pytest.approx(sk.f1_score(y_true, y_pred))
    assert m["mcc"] == pytest.approx(sk.matthews_corrcoef(y_true, y_pred))
    assert m["specificity"] == pytest.approx(4 / 6)
    assert m["fpr"] == pytest.approx(2 / 6)
    assert res["undefined_metrics"] == {}

    # Verify NumPy fallback implementations match scikit-learn exactly (including ties)
    assert _average_precision_numpy(y_true, y_prob) == pytest.approx(
        sk.average_precision_score(y_true, y_prob), abs=1e-12
    )
    assert _roc_auc_numpy(y_true, y_prob) == pytest.approx(
        sk.roc_auc_score(y_true, y_prob), abs=1e-12
    )
    assert _log_loss_numpy(y_true, y_prob) == pytest.approx(
        sk.log_loss(y_true, y_prob, labels=[0, 1]), abs=1e-12
    )


def test_threshold_independent_metrics_invariant_to_threshold() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.7, 0.6, 0.55, 0.4, 0.35, 0.2, 0.1])

    r_low = compute_metrics(y_true, y_prob, threshold=0.2, include_ranking=False)
    r_mid = compute_metrics(y_true, y_prob, threshold=0.5, include_ranking=False)
    r_high = compute_metrics(y_true, y_prob, threshold=0.85, include_ranking=False)

    for key in ("average_precision", "roc_auc", "brier_score", "log_loss"):
        assert r_low["metrics"][key] == r_mid["metrics"][key] == r_high["metrics"][key]


def test_ranking_metrics_hand_calculated_and_deterministic_tie_breaking() -> None:
    # 5 samples, 2 illicit (prevalence = 0.4).
    # Scores: [0.9 (0), 0.7 (1), 0.7 (0), 0.7 (1), 0.1 (0)]
    # With tx_ids [10, 30, 20, 15, 5], tied 0.7 order by ascending tx_id is:
    # tx_id=15 (y=1), tx_id=20 (y=0), tx_id=30 (y=1).
    y_true = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.7, 0.7, 0.7, 0.1])
    tx_ids = np.array([10, 30, 20, 15, 5], dtype=np.int64)

    rank = compute_ranking_metrics(
        y_true,
        y_prob,
        tx_ids=tx_ids,
        top_k=(2, 10),
        top_pct=(0.25, 0.6),
    )

    # Top 2: tx_id 10 (y=0), tx_id 15 (y=1) -> hits=1, P@2=0.5, R@2=0.5, Lift@2=1.25
    assert rank["top_2"]["effective_k"] == 2
    assert rank["top_2"]["truncated"] is False
    assert rank["top_2"]["illicit_hits"] == 1
    assert rank["top_2"]["precision_at_k"] == pytest.approx(0.5)
    assert rank["top_2"]["recall_at_k"] == pytest.approx(0.5)
    assert rank["top_2"]["lift_at_k"] == pytest.approx(1.25)
    assert rank["top_2"]["tie_breaking"] == "tx_id_asc"
    assert rank["top_2"]["evaluation_scope"] == "labeled_population_only"

    # K=10 > n=5 -> truncated to 5
    assert rank["top_10"]["requested_k"] == 10
    assert rank["top_10"]["effective_k"] == 5
    assert rank["top_10"]["truncated"] is True
    assert rank["top_10"]["recall_at_k"] == pytest.approx(1.0)
    assert rank["top_10"]["lift_at_k"] == pytest.approx(1.0)

    # Percentage rounding: ceil(0.25 * 5) = 2, ceil(0.6 * 5) = 3
    assert rank["top_25pct"]["effective_k"] == math.ceil(0.25 * 5)
    assert rank["top_60pct"]["effective_k"] == math.ceil(0.6 * 5)

    # Row permutation invariance when tx_ids are provided
    perm = np.array([3, 1, 4, 0, 2])
    rank_perm = compute_ranking_metrics(
        y_true[perm],
        y_prob[perm],
        tx_ids=tx_ids[perm],
        top_k=(2, 10),
        top_pct=(0.25, 0.6),
    )
    assert rank_perm == rank


def test_edge_cases_perfect_constant_all_neg_all_pos_and_single_class() -> None:
    # Perfect predictions
    res_perf = compute_metrics([0, 0, 1, 1], [0.0, 0.1, 0.9, 1.0], threshold=0.5)
    assert res_perf["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert res_perf["metrics"]["average_precision"] == pytest.approx(1.0)
    assert res_perf["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert res_perf["metrics"]["f1"] == pytest.approx(1.0)
    assert res_perf["metrics"]["mcc"] == pytest.approx(1.0)

    # All-negative predictions on mixed labels (zero predicted positives)
    res_all_neg = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], threshold=0.5)
    assert res_all_neg["confusion_matrix"] == {"tp": 0, "fp": 0, "tn": 2, "fn": 2}
    assert res_all_neg["metrics"]["precision"] is None
    assert res_all_neg["metrics"]["mcc"] is None
    assert res_all_neg["metrics"]["recall"] == pytest.approx(0.0)
    assert res_all_neg["metrics"]["f1"] == pytest.approx(0.0)
    assert "precision" in res_all_neg["undefined_metrics"]

    # All-positive predictions on mixed labels
    res_all_pos = compute_metrics([0, 0, 1, 1], [0.6, 0.7, 0.8, 0.9], threshold=0.5)
    assert res_all_pos["confusion_matrix"] == {"tp": 2, "fp": 2, "tn": 0, "fn": 0}
    assert res_all_pos["metrics"]["recall"] == pytest.approx(1.0)
    assert res_all_pos["metrics"]["specificity"] == pytest.approx(0.0)
    assert res_all_pos["metrics"]["fpr"] == pytest.approx(1.0)
    assert res_all_pos["metrics"]["mcc"] is None

    # Constant probabilities
    res_const = compute_metrics([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], threshold=0.5)
    assert res_const["metrics"]["roc_auc"] == pytest.approx(0.5)
    assert res_const["metrics"]["average_precision"] == pytest.approx(0.5)

    # Single-class: zero actual positives (all licit)
    res_neg_only = compute_metrics([0, 0, 0], [0.1, 0.4, 0.8], threshold=0.5, top_k=(2,))
    assert res_neg_only["metrics"]["average_precision"] is None
    assert res_neg_only["metrics"]["roc_auc"] is None
    assert res_neg_only["metrics"]["recall"] is None
    assert res_neg_only["metrics"]["balanced_accuracy"] is None
    assert res_neg_only["metrics"]["mcc"] is None
    assert res_neg_only["metrics"]["brier_score"] == pytest.approx(
        float(np.mean(np.array([0.1, 0.4, 0.8]) ** 2))
    )
    assert res_neg_only["ranking_metrics"]["top_2"]["recall_at_k"] is None
    assert res_neg_only["ranking_metrics"]["top_2"]["lift_at_k"] is None
    assert "average_precision" in res_neg_only["undefined_metrics"]
    assert "roc_auc" in res_neg_only["undefined_metrics"]

    # Single-class: all illicit (zero actual negatives)
    res_pos_only = compute_metrics([1, 1, 1], [0.2, 0.6, 0.9], threshold=0.5)
    assert res_pos_only["metrics"]["roc_auc"] is None
    assert res_pos_only["metrics"]["specificity"] is None
    assert res_pos_only["metrics"]["fpr"] is None
    assert res_pos_only["metrics"]["balanced_accuracy"] is None
    assert res_pos_only["metrics"]["average_precision"] == pytest.approx(1.0)


def test_input_validation_and_supervised_filtering() -> None:
    # Unknown labels (-1) must never be silently treated as licit
    with pytest.raises(ValueError, match="unknown"):
        compute_metrics([0, 1, -1], [0.1, 0.9, 0.2], threshold=0.5)

    # Explicit supervised filtering preserves alignment across all arrays
    y_f, p_f, t_f, id_f = filter_supervised_inputs(
        [0, -1, 1, -1],
        [0.1, 0.4, 0.9, 0.8],
        time_steps=[35, 35, 36, 36],
        tx_ids=[101, 102, 103, 104],
    )
    assert y_f.tolist() == [0, 1]
    assert p_f.tolist() == [0.1, 0.9]
    assert t_f is not None and t_f.tolist() == [35, 36]
    assert id_f is not None and id_f.tolist() == [101, 103]

    # Empty, mismatched, out-of-range, non-finite, bad threshold, duplicate tx_ids
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([], [], threshold=0.5)
    with pytest.raises(ValueError, match="length mismatch"):
        compute_metrics([0, 1], [0.5], threshold=0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_metrics([0, 1], [-0.01, 0.5], threshold=0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_metrics([0, 1], [0.5, 1.01], threshold=0.5)
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_metrics([0, 1], [np.nan, 0.5], threshold=0.5)
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_metrics([0, 1], [np.inf, 0.5], threshold=0.5)
    with pytest.raises(ValueError, match="threshold"):
        compute_metrics([0, 1], [0.2, 0.8], threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        compute_metrics([0, 1], [0.2, 0.8], threshold=True)
    with pytest.raises(ValueError, match="duplicate"):
        compute_metrics([0, 1], [0.2, 0.8], threshold=0.5, tx_ids=[7, 7])
    with pytest.raises(ValueError, match="binary labels"):
        compute_metrics([0, 2], [0.2, 0.8], threshold=0.5)
