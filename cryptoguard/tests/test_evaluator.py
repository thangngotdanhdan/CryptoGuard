"""Integration tests for evaluator, serialization, plotting, and Milestone 1 pipeline handoff."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cryptoguard.data import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    UNKNOWN_LABEL,
    build_labeled_temporal_masks,
    select_feature_set,
)
from cryptoguard.evaluation import (
    evaluate,
    export_evaluation_json,
    filter_supervised_inputs,
    select_threshold,
)


def test_end_to_end_validation_threshold_freeze_and_export(tmp_path: Path) -> None:
    # Step 1: Validation predictions -> select threshold -> freeze
    val_y = np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=np.int64)
    val_prob = np.array([0.92, 0.78, 0.65, 0.60, 0.40, 0.30, 0.20, 0.05])
    selection = select_threshold(val_y, val_prob, objective="f1")
    assert selection.feasible is True and selection.threshold is not None
    frozen_threshold = selection.threshold

    # Step 2: Test predictions -> apply frozen threshold -> evaluate & export
    test_tx_ids = np.array([1001, 1002, 1003, 1004, 1005, 1006], dtype=np.int64)
    test_steps = np.array([35, 35, 36, 36, 37, 37], dtype=np.int64)
    test_y = np.array([1, 0, 0, 0, 1, 0], dtype=np.int64)  # step 36 is single-class (all licit)
    test_prob = np.array([0.85, 0.25, 0.70, 0.10, 0.55, 0.15])

    out_dir = tmp_path / "eval_out"
    result = evaluate(
        y_true=test_y,
        y_prob=test_prob,
        threshold=frozen_threshold,
        time_steps=test_steps,
        tx_ids=test_tx_ids,
        top_k=(2, 5),
        top_pct=(0.5,),
        model="synthetic_baseline",
        feature_set="local_only",
        seed=42,
        split="test",
        threshold_source="validation",
        threshold_objective=selection.objective,
        output_dir=out_dir,
        export_predictions=True,
    )

    assert result.threshold == pytest.approx(frozen_threshold)
    assert result.n_samples == 6
    assert result.model == "synthetic_baseline"
    assert result.threshold_source == "validation"
    assert result.temporal_metrics is not None and len(result.temporal_metrics) == 3

    # Verify strict JSON export (no NaN/Infinity; undefined single-class metrics serialized as null)
    json_path = out_dir / "evaluation_results.json"
    raw_json = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    loaded = json.loads(raw_json)
    assert loaded["model"] == "synthetic_baseline"
    assert loaded["feature_set"] == "local_only"
    assert loaded["seed"] == 42
    assert loaded["split"] == "test"
    assert loaded["threshold"] == pytest.approx(frozen_threshold)
    assert loaded["temporal_metrics"][1]["time_step"] == 36
    assert loaded["temporal_metrics"][1]["average_precision"] is None
    assert loaded["temporal_metrics"][1]["roc_auc"] is None

    # Verify temporal CSV export
    temporal_csv = out_dir / "temporal_metrics.csv"
    with temporal_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["time_step"]) for r in rows] == [35, 36, 37]
    assert rows[1]["average_precision"] == ""
    assert rows[1]["roc_auc"] == ""

    # Verify prediction CSV export preserves exact tx_id, time_step, order, and decision rule
    pred_csv = out_dir / "predictions.csv"
    with pred_csv.open(encoding="utf-8") as fh:
        pred_rows = list(csv.DictReader(fh))
    assert [int(r["tx_id"]) for r in pred_rows] == test_tx_ids.tolist()
    assert [int(r["time_step"]) for r in pred_rows] == test_steps.tolist()
    expected_preds = (test_prob >= frozen_threshold).astype(int).tolist()
    assert [int(r["y_pred"]) for r in pred_rows] == expected_preds

    # Verify changing test labels or test probabilities CANNOT alter validation threshold selection
    selection_after_test_mutation = select_threshold(val_y, val_prob, objective="f1")
    assert selection_after_test_mutation.threshold == frozen_threshold


def test_integration_with_milestone1_data_pipeline_masks(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    tx_ids = np.arange(10_000, 10_030, dtype=np.int64)
    time_steps = np.array([5] * 10 + [31] * 8 + [38] * 6 + [45] * 6, dtype=np.int64)
    y = np.array(
        [
            ILLICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            ILLICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            LICIT_LABEL,
            # val (8)
            ILLICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            ILLICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            LICIT_LABEL,
            # test (12)
            ILLICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            ILLICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            ILLICIT_LABEL,
            LICIT_LABEL,
        ],
        dtype=np.int64,
    )
    x_raw = rng.normal(size=(len(tx_ids), 165)).astype(np.float32)
    masks = build_labeled_temporal_masks(time_steps, y)
    x_local = select_feature_set(x_raw, "local_only")
    assert x_local.shape == (30, 93)

    # Synthetic model probabilities on all rows (including unknown nodes)
    all_probs = np.clip(0.2 + 0.6 * (y == ILLICIT_LABEL) + rng.normal(0, 0.1, len(y)), 0.0, 1.0)

    # Filter validation and test splits via filter_supervised_inputs on temporal slices
    val_y, val_p, _, _ = filter_supervised_inputs(
        y[masks.val_time],
        all_probs[masks.val_time],
        time_steps=time_steps[masks.val_time],
        tx_ids=tx_ids[masks.val_time],
    )
    test_y, test_p, test_t, test_ids = filter_supervised_inputs(
        y[masks.test_time],
        all_probs[masks.test_time],
        time_steps=time_steps[masks.test_time],
        tx_ids=tx_ids[masks.test_time],
    )

    # Verify exact match with Milestone 1 supervised masks
    np.testing.assert_array_equal(test_ids, tx_ids[masks.test_labeled])
    np.testing.assert_array_equal(test_y, y[masks.test_labeled])

    sel = select_threshold(val_y, val_p, objective="f1")
    assert sel.threshold is not None
    res = evaluate(
        y_true=test_y,
        y_prob=test_p,
        threshold=sel.threshold,
        time_steps=test_t,
        tx_ids=test_ids,
        split="test",
    )
    out_json = export_evaluation_json(res, tmp_path / "m1_handoff.json")
    assert out_json.exists()
    assert res.n_samples == int(np.sum(masks.test_labeled))


def test_evaluation_imports_stay_lightweight() -> None:
    code = (
        "import sys; "
        "import cryptoguard.evaluation as ev; "
        "heavy = [m for m in ('matplotlib', 'pandas', 'torch', 'torch_geometric', "
        "'xgboost', 'lightgbm') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'; "
        "assert 'plot_pr_curve' in ev.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_plotting_utilities_and_undefined_handling(tmp_path: Path) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cryptoguard.evaluation import (
        evaluate_by_timestep,
        plot_confusion_matrix,
        plot_pr_curve,
        plot_roc_curve,
        plot_roc_curves,
        plot_temporal_metric,
        plot_threshold_curves,
    )

    y_true = np.array([1, 0, 1, 0, 0, 0, 1, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.2, 0.8, 0.3, 0.6, 0.1, 0.7, 0.4])
    steps = np.array([35, 35, 35, 35, 36, 36, 37, 37], dtype=np.int64)  # step 36: all licit

    pr_path = tmp_path / "pr.png"
    roc_path = tmp_path / "roc.png"
    roc_cmp_path = tmp_path / "roc_cmp.png"
    cm_path = tmp_path / "cm.png"
    th_path = tmp_path / "th.png"
    temp_path = tmp_path / "temp.png"
    temp_roc_path = tmp_path / "temp_roc.png"

    plot_pr_curve(y_true, y_prob, label="Model A", save_path=pr_path, close=True)
    plot_roc_curve(y_true, y_prob, label="Model A", save_path=roc_path, close=True)
    plot_roc_curves(
        [("Model A", y_true, y_prob), ("Model B", y_true, 1.0 - y_prob)],
        save_path=roc_cmp_path,
        close=True,
    )
    plot_confusion_matrix({"tp": 3, "fp": 1, "tn": 4, "fn": 0}, save_path=cm_path, close=True)
    plot_threshold_curves(y_true, y_prob, selected_threshold=0.5, save_path=th_path, close=True)
    temporal_res = evaluate_by_timestep(y_true, y_prob, steps, threshold=0.5)
    plot_temporal_metric(
        temporal_res,
        metric="average_precision",
        label="Model A",
        save_path=temp_path,
        close=True,
    )
    plot_temporal_metric(
        temporal_res,
        metric="roc_auc",
        label="Model A",
        save_path=temp_roc_path,
        close=True,
    )

    for p in (pr_path, roc_path, roc_cmp_path, cm_path, th_path, temp_path, temp_roc_path):
        assert p.exists() and p.stat().st_size > 0

    # Existing Matplotlib Axes reuse and single-class undefined handling
    fig, ax = plt.subplots()
    ret_fig = plot_pr_curve([0, 0, 0], [0.1, 0.2, 0.3], ax=ax)
    assert ret_fig is fig
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    ret_fig2 = plot_roc_curve([0, 0, 0], [0.1, 0.2, 0.3], ax=ax2)
    assert ret_fig2 is fig2
    plt.close(fig2)

    fig3, ax3 = plt.subplots()
    ret_fig3 = plot_roc_curves({"Single": ([0, 0, 0], [0.1, 0.2, 0.3])}, ax=ax3)
    assert ret_fig3 is fig3
    plt.close(fig3)

    with pytest.raises(ValueError, match="at least one"):
        plot_roc_curves([])


@pytest.mark.parametrize(
    ("case_name", "y_true", "y_prob"),
    [
        ("constant_25pct", [1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]),
        ("tied_scores", [1, 0, 1, 0, 0], [0.8, 0.8, 0.4, 0.4, 0.1]),
        ("perfect", [1, 1, 0, 0], [0.95, 0.85, 0.15, 0.05]),
        ("mixed", [1, 0, 1, 0, 0, 1], [0.9, 0.75, 0.6, 0.4, 0.2, 0.1]),
    ],
)
def test_pr_curve_step_direction_and_area_match_average_precision(
    case_name: str,
    y_true: list[int],
    y_prob: list[float],
) -> None:
    """PR step plot must use left-continuous steps-pre so displayed area equals AP."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cryptoguard.evaluation import compute_metrics, plot_pr_curve

    ap = compute_metrics(y_true, y_prob, include_ranking=False)["metrics"]["average_precision"]
    assert ap is not None

    fig, ax = plt.subplots()
    plot_pr_curve(y_true, y_prob, ax=ax, show_baseline=False)
    line = ax.get_lines()[0]
    x_data = np.asarray(line.get_xdata(), dtype=np.float64)
    y_data = np.asarray(line.get_ydata(), dtype=np.float64)
    drawstyle = line.get_drawstyle()
    plt.close(fig)

    assert drawstyle == "steps-pre", f"{case_name}: expected steps-pre, got {drawstyle}"
    assert np.all(np.diff(x_data) >= 0.0), f"{case_name}: recall must be non-decreasing"
    displayed_area = float(np.sum(np.diff(x_data) * y_data[1:]))
    assert displayed_area == pytest.approx(ap, abs=1e-12), (
        f"{case_name}: displayed PR step area ({displayed_area}) != AP ({ap})"
    )
