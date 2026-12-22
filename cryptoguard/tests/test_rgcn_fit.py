import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import rgcn_fit as rf


def test_threshold_selection_ties_and_parity():
    y_true = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    y_score = np.array([0.9, 0.8, 0.8, 0.4, 0.4, 0.1], dtype=np.float64)

    thr = rf._select_best_threshold(y_true, y_score)
    pred = (y_score >= thr).astype(np.int64)
    f1_selected = f1_score(y_true, pred, zero_division=0)

    distinct = np.unique(y_score)
    f1s = [f1_score(y_true, (y_score >= t).astype(np.int64), zero_division=0) for t in distinct]
    max_f1 = max(f1s)
    expected_thr = max(t for t, f in zip(distinct, f1s) if f >= max_f1 - 1e-12)

    assert np.isclose(f1_selected, max_f1, atol=1e-12)
    assert np.isclose(thr, expected_thr, atol=1e-12)


def test_threshold_selection_tie_prefers_highest():
    y_true = np.array([1, 0, 1, 0], dtype=np.int64)
    y_score = np.array([0.9, 0.7, 0.5, 0.3], dtype=np.float64)

    # At thr=0.9: tp=1, fp=0, fn=1 -> f1 = 2/3
    # At thr=0.5: tp=2, fp=1, fn=0 -> f1 = 4/5 = 0.8
    # At thr=0.3: tp=2, fp=2, fn=0 -> f1 = 4/6
    thr = rf._select_best_threshold(y_true, y_score)
    assert np.isclose(thr, 0.5, atol=1e-12)

    # Construct exact F1 tie at two distinct thresholds:
    # thr=0.8 -> [1,0,0,0] tp=1, fp=0, fn=1 -> f1 = 2/3
    # thr=0.4 -> [1,1,1,0] tp=2, fp=1, fn=0 -> f1 = 4/5
    # With y_true=[1,0,0,1,0], scores=[0.9, 0.8, 0.7, 0.6, 0.1]:
    # thr=0.9 -> tp=1,fp=0,fn=1 -> f1=2/3
    # thr=0.6 -> tp=2,fp=2,fn=0 -> f1=4/6=2/3
    y_tie = np.array([1, 0, 0, 1, 0], dtype=np.int64)
    s_tie = np.array([0.9, 0.8, 0.7, 0.6, 0.1], dtype=np.float64)
    assert np.isclose(rf._select_best_threshold(y_tie, s_tie), 0.9, atol=1e-12)


def test_early_stopper_patience_and_invalid():
    model = torch.nn.Linear(4, 2)
    stopper = rf.EarlyStopper(patience=20)

    assert not stopper.step(1, 0.5, model)
    assert stopper.best_epoch == 1
    assert stopper.best_ap == 0.5

    # Equal score does not reset patience (first strict max)
    assert not stopper.step(2, 0.5, model)
    assert stopper.best_epoch == 1

    for ep in range(3, 21):
        assert not stopper.step(ep, 0.4, model)
    assert stopper.step(21, 0.4, model)

    with pytest.raises(ValueError):
        stopper.step(22, float("nan"), model)


def test_validate_eval_outputs_guards():
    val_indices = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    ids = np.array([f"id_{i}" for i in range(20)])
    steps = np.zeros(20, dtype=np.int64)
    steps[val_indices] = np.array([30, 31, 32, 33, 34], dtype=np.int64)
    probs = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)

    idx_out, p_out = rf._validate_eval_outputs(val_indices, probs, val_indices, ids, steps, 29, 34)
    assert np.array_equal(idx_out, val_indices)
    assert np.allclose(p_out, probs)

    # Permuted indices
    with pytest.raises(ValueError):
        rf._validate_eval_outputs(val_indices[::-1], probs, val_indices, ids, steps, 29, 34)

    # Duplicate validation IDs
    dup_ids = ids.copy()
    dup_ids[11] = dup_ids[10]
    with pytest.raises(ValueError):
        rf._validate_eval_outputs(val_indices, probs, val_indices, dup_ids, steps, 29, 34)

    # Probs out of [0, 1]
    bad_probs = probs.copy()
    bad_probs[0] = 1.01
    with pytest.raises(ValueError):
        rf._validate_eval_outputs(val_indices, bad_probs, val_indices, ids, steps, 29, 34)

    # Missing step coverage
    bad_steps = steps.copy()
    bad_steps[14] = 33
    with pytest.raises(ValueError):
        rf._validate_eval_outputs(val_indices, probs, val_indices, ids, bad_steps, 29, 34)
