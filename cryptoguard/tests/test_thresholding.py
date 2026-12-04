"""Unit tests for validation-based threshold selection (cryptoguard.evaluation.thresholding)."""

from __future__ import annotations

import numpy as np
import pytest

from cryptoguard.evaluation.thresholding import select_threshold


def _bruteforce_fbeta(y_true: np.ndarray, y_prob: np.ndarray, beta: float) -> tuple[float, float]:
    """Exhaustive reference check over all unique probability boundaries."""
    unique_desc = np.unique(y_prob)[::-1]
    best_t = float(unique_desc[0])
    best_score = -1.0
    b2 = beta * beta
    for t in unique_desc:
        pred = (y_prob >= t).astype(np.int64)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        denom = (1.0 + b2) * tp + b2 * fn + fp
        score = ((1.0 + b2) * tp / denom) if denom > 0 else 0.0
        if score > best_score + 1e-12:
            best_score = score
            best_t = float(t)
    return best_t, best_score


def test_f1_and_fbeta_match_brute_force_over_exact_boundaries() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.binomial(1, 0.15, size=200).astype(np.int64)
    y_prob = np.round(rng.uniform(0.0, 1.0, size=200), 2)  # deliberate ties

    res_f1 = select_threshold(y_true, y_prob, objective="f1")
    bf_t1, bf_s1 = _bruteforce_fbeta(y_true, y_prob, beta=1.0)
    assert res_f1.feasible is True
    assert res_f1.threshold == pytest.approx(bf_t1)
    assert res_f1.objective_value == pytest.approx(bf_s1)
    assert res_f1.f1 == pytest.approx(bf_s1)

    res_f2 = select_threshold(y_true, y_prob, objective="fbeta", beta=2.0)
    bf_t2, bf_s2 = _bruteforce_fbeta(y_true, y_prob, beta=2.0)
    assert res_f2.feasible is True
    assert res_f2.beta == 2.0
    assert res_f2.threshold == pytest.approx(bf_t2)
    assert res_f2.objective_value == pytest.approx(bf_s2)
    # Recall-oriented beta=2 should never choose a strictly higher threshold than beta=0.5 here
    res_f05 = select_threshold(y_true, y_prob, objective="fbeta", beta=0.5)
    assert res_f2.threshold <= res_f05.threshold


def test_deterministic_tie_breaking_prefers_higher_threshold() -> None:
    # Threshold 0.8 -> tp=1, fp=0, fn=1 -> F1 = 2/3
    # Threshold 0.5 -> tp=2, fp=2, fn=0 -> F1 = 4/6 = 2/3 (exact tie!)
    # Policy must prefer the higher threshold (0.8).
    y_true = np.array([1, 0, 0, 1, 0], dtype=np.int64)
    y_prob = np.array([0.8, 0.5, 0.5, 0.5, 0.1])

    res = select_threshold(y_true, y_prob, objective="f1")
    assert res.feasible is True
    assert res.threshold == pytest.approx(0.8)
    assert res.f1 == pytest.approx(2.0 / 3.0)
    assert res.strategy == "exact_score_boundaries_higher_threshold_tiebreak"

    # Identical result regardless of input row permutation
    perm = np.array([4, 2, 0, 3, 1])
    res_perm = select_threshold(y_true[perm], y_prob[perm], objective="f1")
    assert res_perm == res


def test_fixed_threshold_and_recall_at_precision_constraint() -> None:
    y_true = np.array([1, 1, 0, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.95, 0.80, 0.70, 0.60, 0.30, 0.10])

    # Fixed 0.5 threshold
    fixed = select_threshold(y_true, y_prob, objective="fixed", fixed_threshold=0.5)
    assert fixed.feasible is True
    assert fixed.threshold == pytest.approx(0.5)
    assert fixed.precision == pytest.approx(3 / 4)
    assert fixed.recall == pytest.approx(1.0)
    assert fixed.strategy == "fixed_threshold"

    # Feasible precision constraint: >= 0.75 -> t=0.60 gives precision=3/4=0.75, recall=1.0
    feasible = select_threshold(
        y_true,
        y_prob,
        objective="recall_at_precision",
        min_precision=0.75,
    )
    assert feasible.feasible is True
    assert feasible.threshold == pytest.approx(0.60)
    assert feasible.precision == pytest.approx(0.75)
    assert feasible.recall == pytest.approx(1.0)
    assert feasible.objective_value == pytest.approx(1.0)

    # Infeasible precision constraint: max achievable precision is 0.5 when top score is tied
    y_tied_top = np.array([1, 0, 1, 0], dtype=np.int64)
    p_tied_top = np.array([0.9, 0.9, 0.5, 0.2])
    infeasible = select_threshold(
        y_tied_top,
        p_tied_top,
        objective="recall_at_precision",
        min_precision=0.80,
    )
    assert infeasible.feasible is False
    assert infeasible.threshold is None
    assert infeasible.objective_value is None
    assert infeasible.note is not None and "Infeasible" in infeasible.note


def test_boundary_cases_and_invalid_arguments() -> None:
    # No positive samples in validation -> infeasible for optimization objectives
    no_pos = select_threshold([0, 0, 0], [0.1, 0.5, 0.9], objective="f1")
    assert no_pos.feasible is False
    assert no_pos.threshold is None
    assert no_pos.note is not None

    # All-tied constant probabilities
    const_res = select_threshold([1, 0, 1, 0], [0.4, 0.4, 0.4, 0.4], objective="f1")
    assert const_res.feasible is True
    assert const_res.threshold == pytest.approx(0.4)
    assert const_res.recall == pytest.approx(1.0)

    # Invalid arguments rejected cleanly
    with pytest.raises(ValueError, match="Unsupported objective"):
        select_threshold([0, 1], [0.2, 0.8], objective="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="beta"):
        select_threshold([0, 1], [0.2, 0.8], objective="fbeta", beta=0.0)
    with pytest.raises(ValueError, match="min_precision"):
        select_threshold([0, 1], [0.2, 0.8], objective="recall_at_precision", min_precision=None)
    with pytest.raises(ValueError, match="unknown"):
        select_threshold([0, 1, -1], [0.2, 0.8, 0.5], objective="f1")
