"""Integration, artifact-sync, and leakage-protection tests for tabular training."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
)
from cryptoguard.training.tabular_trainer import (
    _compute_artifact_hashes,
    load_tabular_config,
    load_validated_tabular_artifact,
    prepare_tabular_train_val_data,
    run_controlled_ablation,
    train_and_validate_tabular,
    tune_tabular_model,
)


def _make_synthetic_elliptic_tabular(
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = 60, 24, 30
    n = n_train + n_val + n_test

    tx_ids = np.arange(50_000, 50_000 + n, dtype=np.int64)
    train_steps = rng.integers(1, 30, size=n_train, dtype=np.int64)
    val_steps = np.repeat(np.array([30, 31, 32, 33, 34], dtype=np.int64), [5, 5, 5, 5, 4])
    test_steps = rng.integers(35, 50, size=n_test, dtype=np.int64)
    time_steps = np.concatenate([train_steps, val_steps, test_steps])

    y = np.full(n, UNKNOWN_LABEL, dtype=np.int64)
    y[:30] = LICIT_LABEL
    y[30:42] = ILLICIT_LABEL
    y[n_train : n_train + 14] = LICIT_LABEL
    y[n_train + 14 : n_train + 20] = ILLICIT_LABEL
    y[n_train + n_val : n_train + n_val + 15] = LICIT_LABEL
    y[n_train + n_val + 15 : n_train + n_val + 20] = ILLICIT_LABEL

    x = rng.normal(loc=0.0, scale=1.0, size=(n, NUM_TOTAL_FEATURES)).astype(np.float32)
    illicit_mask = y == ILLICIT_LABEL
    x[illicit_mask, :5] += 2.2
    x[illicit_mask, 93:98] += 1.8
    return x, y, time_steps, tx_ids


def test_prepare_tabular_train_val_excludes_unknown_and_test_rows() -> None:
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular()

    data_93 = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_only", scale=True, fit_on="train_time"
    )
    data_165 = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_plus_aggregated", scale=False
    )

    assert data_93.x_train.shape == (42, 93)
    assert data_93.x_val.shape == (20, 93)
    assert data_93.scaler is not None
    assert data_93.scaler.n_samples_seen_ == 60
    assert np.all(data_93.train_time_steps <= 29)
    assert np.all((data_93.val_time_steps >= 30) & (data_93.val_time_steps <= 34))
    assert UNKNOWN_LABEL not in data_93.y_train
    assert UNKNOWN_LABEL not in data_93.y_val

    assert data_165.x_train.shape == (42, 165)
    assert data_165.x_val.shape == (20, 165)
    assert data_165.scaler is None


def test_train_validate_artifacts_reload_and_staleness_detection(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular()

    lr_data = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_only", scale=True
    )
    lr_dir = tmp_path / "lr_local"
    lr_params = {"C": 1.0, "max_iter": 300}
    cli_run = train_and_validate_tabular(
        lr_data,
        "logistic_regression",
        seed=42,
        params=lr_params,
        experiment_type="ablation",
        output_dir=lr_dir,
        save_figures=False,
        verify_reload=True,
    )
    assert cli_run.reload_max_abs_diff is not None and cli_run.reload_max_abs_diff <= 1e-6
    for fname in (
        "config.json",
        "model.joblib",
        "scaler.joblib",
        "threshold.json",
        "validation_metrics.json",
        "validation_predictions.csv",
        "temporal_metrics.csv",
    ):
        assert (lr_dir / fname).exists()

    with (lr_dir / "validation_predictions.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["tx_id"]) for r in rows] == lr_data.val_tx_ids.tolist()
    assert [int(r["time_step"]) for r in rows] == lr_data.val_time_steps.tolist()

    # Notebook artifact-loading path must match CLI run exactly (predictions & metrics).
    loaded_run, trials = load_validated_tabular_artifact(
        lr_dir,
        data=lr_data,
        model_name="logistic_regression",
        experiment_type="ablation",
        seed=42,
        expected_params=lr_params,
    )
    assert trials is None
    np.testing.assert_allclose(
        loaded_run.val_probabilities, cli_run.val_probabilities, rtol=0.0, atol=1e-12
    )
    assert loaded_run.optimized_validation.metrics == cli_run.optimized_validation.metrics
    assert loaded_run.threshold_selection.threshold == cli_run.threshold_selection.threshold

    # Stale/incompatible artifact checks: changed hyperparams, seed, or experiment_type must fail.
    with pytest.raises(ValueError, match="Stale, incomplete, or tampered"):
        load_validated_tabular_artifact(
            lr_dir,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params={"C": 10.0, "max_iter": 300},
        )
    with pytest.raises(ValueError, match="Stale, incomplete, or tampered"):
        load_validated_tabular_artifact(
            lr_dir,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=99,
            expected_params=lr_params,
        )
    with pytest.raises(ValueError, match="Stale, incomplete, or tampered"):
        load_validated_tabular_artifact(
            lr_dir,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="tuned",
            seed=42,
        )

    # Mismatched scaling policy rejected cleanly.
    with pytest.raises(ValueError, match="Preprocessing mismatch"):
        train_and_validate_tabular(lr_data, "xgboost")


def test_controlled_ablation_and_tuning_for_implemented_models(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular()

    fast_params = {
        "dummy": {"strategy": "prior"},
        "logistic_regression": {"max_iter": 200},
        "xgboost": {"n_estimators": 10, "max_depth": 3, "n_jobs": 1},
    }
    ablation_runs = run_controlled_ablation(
        x,
        y,
        steps,
        tx_ids,
        models=("dummy", "logistic_regression", "xgboost"),
        model_params=fast_params,
        seed=42,
        output_root=tmp_path / "ablation",
        save_figures=False,
    )
    # Default implemented models: 1 shared dummy + 2 substantive models (LR, XGB) x 2 = 5 configs
    assert len(ablation_runs) == 5
    assert (tmp_path / "ablation" / "ablation_comparison.csv").exists()
    assert (tmp_path / "ablation" / "xgboost" / "local_only" / "model.json").exists()

    xgb_data = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_only", scale=False
    )
    cands = [
        {"n_estimators": 10, "max_depth": 3, "scale_pos_weight": 1.0, "n_jobs": 1},
        {"n_estimators": 10, "max_depth": 4, "scale_pos_weight": "auto", "n_jobs": 1},
    ]
    tuning_summary = tune_tabular_model(
        xgb_data,
        "xgboost",
        candidate_params=cands,
        seed=42,
        output_dir=tmp_path / "tuned_xgb",
    )
    assert len(tuning_summary.trials) == 2
    assert tuning_summary.selection_metric == "average_precision"
    assert (tmp_path / "tuned_xgb" / "tuning_trials.json").exists()
    assert tuning_summary.trials[1]["resolved_hyperparams"]["scale_pos_weight"] == pytest.approx(
        30.0 / 12.0
    )

    # Tuned artifact sync verification: matches CLI best_run, rejects altered candidates.
    loaded_tuned, loaded_trials = load_validated_tabular_artifact(
        tmp_path / "tuned_xgb",
        data=xgb_data,
        model_name="xgboost",
        experiment_type="tuned",
        seed=42,
        expected_tuning_candidates=cands,
    )
    assert loaded_trials is not None and len(loaded_trials) == 2
    np.testing.assert_allclose(
        loaded_tuned.val_probabilities,
        tuning_summary.best_run.val_probabilities,
        rtol=0.0,
        atol=1e-6,
    )
    assert (
        loaded_tuned.optimized_validation.metrics
        == tuning_summary.best_run.optimized_validation.metrics
    )

    with pytest.raises(ValueError, match="Stale, incomplete, or tampered"):
        load_validated_tabular_artifact(
            tmp_path / "tuned_xgb",
            data=xgb_data,
            model_name="xgboost",
            experiment_type="tuned",
            seed=42,
            expected_tuning_candidates=[cands[0]],
        )


def test_full_five_model_ablation_including_reserved_models(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular()
    runs = run_controlled_ablation(
        x,
        y,
        steps,
        tx_ids,
        models=("dummy", "logistic_regression", "random_forest", "xgboost", "mlp"),
        seed=42,
        output_root=tmp_path / "full_ablation",
    )
    assert len(runs) == 9


def test_counterfactual_test_set_mutation_cannot_affect_training_tuning_or_threshold() -> None:
    """Mutating held-out test features and labels must leave trained models/thresholds identical."""
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    x_clean, y_clean, steps, tx_ids = _make_synthetic_elliptic_tabular(seed=99)

    test_mask = steps >= 35
    x_corrupt = x_clean.copy()
    y_corrupt = y_clean.copy()
    x_corrupt[test_mask] = 1e4
    y_corrupt[test_mask] = ILLICIT_LABEL

    for model_name, scale, candidates in (
        (
            "logistic_regression",
            True,
            [{"C": 0.1, "max_iter": 200}, {"C": 1.0, "max_iter": 200}],
        ),
        (
            "xgboost",
            False,
            [{"n_estimators": 10, "max_depth": 3, "n_jobs": 1}],
        ),
    ):
        d_clean = prepare_tabular_train_val_data(
            x_clean, y_clean, steps, tx_ids, feature_set="local_only", scale=scale
        )
        d_corrupt = prepare_tabular_train_val_data(
            x_corrupt, y_corrupt, steps, tx_ids, feature_set="local_only", scale=scale
        )

        if d_clean.scaler is not None and d_corrupt.scaler is not None:
            np.testing.assert_array_equal(d_clean.scaler.mean_, d_corrupt.scaler.mean_)
            np.testing.assert_array_equal(d_clean.scaler.scale_, d_corrupt.scaler.scale_)

        t_clean = tune_tabular_model(d_clean, model_name, candidates, seed=42)  # type: ignore[arg-type]
        t_corrupt = tune_tabular_model(d_corrupt, model_name, candidates, seed=42)  # type: ignore[arg-type]

        assert t_clean.best_trial_index == t_corrupt.best_trial_index
        assert t_clean.best_run.hyperparams == t_corrupt.best_run.hyperparams
        assert (
            t_clean.best_run.threshold_selection.threshold
            == t_corrupt.best_run.threshold_selection.threshold
        )
        assert (
            t_clean.best_run.optimized_validation.metrics
            == t_corrupt.best_run.optimized_validation.metrics
        )
        assert json.loads(json.dumps(t_clean.best_run.optimized_validation.to_dict())) == (
            json.loads(json.dumps(t_corrupt.best_run.optimized_validation.to_dict()))
        )


def test_artifact_tampering_replaced_estimator_scaler_missing_files_and_tx_alignment(
    tmp_path: Path,
) -> None:
    """Verify strict artifact integrity checks reject tampering, missing files, and tx swaps."""
    pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular(seed=202)
    lr_data = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_only", scale=True
    )
    lr_params = {"C": 1.0, "max_iter": 300}

    def _fresh_dir(name: str) -> Path:
        d = tmp_path / name
        train_and_validate_tabular(
            lr_data,
            "logistic_regression",
            seed=42,
            params=lr_params,
            experiment_type="ablation",
            output_dir=d,
            save_figures=False,
            verify_reload=True,
        )
        return d

    # 1. Replaced estimator without updating hashes -> rejected by integrity hash
    d_rep = _fresh_dir("replaced_est")
    other_run_dir = tmp_path / "other_est"
    train_and_validate_tabular(
        lr_data,
        "logistic_regression",
        seed=42,
        params={"C": 0.01, "max_iter": 300},
        experiment_type="ablation",
        output_dir=other_run_dir,
        save_figures=False,
        verify_reload=True,
    )
    (d_rep / "model.joblib").write_bytes((other_run_dir / "model.joblib").read_bytes())
    with pytest.raises(ValueError, match="integrity hash mismatch"):
        load_validated_tabular_artifact(
            d_rep,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 1b. Even if attacker rewrites artifact_hashes after replacing estimator -> rejected by
    # live prediction divergence against saved validation_predictions.csv!
    cfg = json.loads((d_rep / "config.json").read_text(encoding="utf-8"))
    cfg["artifact_hashes"] = _compute_artifact_hashes(d_rep, "logistic_regression")
    (d_rep / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="diverged from saved validation_predictions.csv"):
        load_validated_tabular_artifact(
            d_rep,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 2. Modified scaler -> rejected by integrity hash
    d_scaler = _fresh_dir("modified_scaler")
    scaler = joblib.load(d_scaler / "scaler.joblib")
    scaler.mean_ = scaler.mean_ + 5.0
    joblib.dump(scaler, d_scaler / "scaler.joblib")
    with pytest.raises(ValueError, match="integrity hash mismatch"):
        load_validated_tabular_artifact(
            d_scaler,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 3. Missing validation_predictions.csv -> FileNotFoundError
    d_no_pred = _fresh_dir("missing_pred")
    (d_no_pred / "validation_predictions.csv").unlink()
    with pytest.raises(FileNotFoundError, match="validation_predictions.csv"):
        load_validated_tabular_artifact(
            d_no_pred,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 4. Missing threshold.json -> FileNotFoundError
    d_no_th = _fresh_dir("missing_threshold")
    (d_no_th / "threshold.json").unlink()
    with pytest.raises(FileNotFoundError, match="threshold.json"):
        load_validated_tabular_artifact(
            d_no_th,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 5. Swapped transaction IDs in validation_predictions.csv (even with rewritten hashes) -> ValueError
    d_tx = _fresh_dir("tx_swap")
    pred_path = d_tx / "validation_predictions.csv"
    lines = pred_path.read_text(encoding="utf-8").splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    pred_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg_tx = json.loads((d_tx / "config.json").read_text(encoding="utf-8"))
    cfg_tx["artifact_hashes"] = _compute_artifact_hashes(d_tx, "logistic_regression")
    (d_tx / "config.json").write_text(json.dumps(cfg_tx, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="tx_id order does not match"):
        load_validated_tabular_artifact(
            d_tx,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 6. Legacy unversioned config.json (missing schema_version) -> rejected explicitly
    d_legacy = _fresh_dir("legacy_schema")
    cfg_leg = json.loads((d_legacy / "config.json").read_text(encoding="utf-8"))
    cfg_leg.pop("schema_version", None)
    (d_legacy / "config.json").write_text(json.dumps(cfg_leg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_validated_tabular_artifact(
            d_legacy,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
        )

    # 7. Config file hash mismatch rejected when config_path is supplied
    cfg_yaml = tmp_path / "baselines_test.yaml"
    cfg_yaml.write_text("seed: 42\n", encoding="utf-8")
    d_cfg = tmp_path / "with_config_hash"
    train_and_validate_tabular(
        lr_data,
        "logistic_regression",
        seed=42,
        params=lr_params,
        experiment_type="ablation",
        output_dir=d_cfg,
        save_figures=False,
        config_path=cfg_yaml,
    )
    cfg_yaml.write_text("seed: 42\n# edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        load_validated_tabular_artifact(
            d_cfg,
            data=lr_data,
            model_name="logistic_regression",
            experiment_type="ablation",
            seed=42,
            expected_params=lr_params,
            config_path=cfg_yaml,
        )


def test_undefined_validation_ap_and_infeasible_threshold_fallback_provenance(
    tmp_path: Path,
) -> None:
    """All-negative validation must raise in tuning and log fallback threshold honestly."""
    pytest.importorskip("sklearn")
    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular(seed=303)
    # Remove all positive labels from validation window (30-34) -> AP & F1 selection infeasible
    val_mask = (steps >= 30) & (steps <= 34) & (y != UNKNOWN_LABEL)
    y_no_val_pos = y.copy()
    y_no_val_pos[val_mask] = LICIT_LABEL

    lr_data = prepare_tabular_train_val_data(
        x, y_no_val_pos, steps, tx_ids, feature_set="local_only", scale=True
    )

    run = train_and_validate_tabular(
        lr_data,
        "logistic_regression",
        seed=42,
        params={"max_iter": 200},
        output_dir=tmp_path / "no_val_pos",
    )
    assert run.threshold_selection.feasible is False
    assert run.threshold_selection.threshold is None
    assert run.optimized_validation.threshold == 0.5
    assert run.optimized_validation.threshold_source == "fixed_fallback_0.5_infeasible_validation"
    assert run.optimized_validation.threshold_objective == "fixed"

    # Reloading infeasible fallback artifact preserves exact fallback provenance cleanly
    loaded, _ = load_validated_tabular_artifact(
        tmp_path / "no_val_pos",
        data=lr_data,
        model_name="logistic_regression",
        experiment_type="ablation",
        seed=42,
        expected_params={"max_iter": 200},
    )
    assert (
        loaded.optimized_validation.threshold_source == "fixed_fallback_0.5_infeasible_validation"
    )

    with pytest.raises(ValueError, match="average_precision is undefined for all candidate"):
        tune_tabular_model(
            lr_data,
            "logistic_regression",
            candidate_params=[{"C": 0.1, "max_iter": 200}, {"C": 1.0, "max_iter": 200}],
            seed=42,
        )


def test_cli_model_selection_rejects_duplicates_unknown_and_protects_shared_artifacts(
    tmp_path: Path,
) -> None:
    """Reproduce duplicate-Dummy CLI bug and verify invalid selections never touch disk."""
    import importlib.util

    pytest.importorskip("yaml")
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_tabular.py"
    spec = importlib.util.spec_from_file_location("train_tabular_cli", script_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    configured = ["dummy", "logistic_regression", "random_forest", "xgboost", "mlp"]

    # Duplicate Dummy selection (Codex P1 reproduction) MUST be rejected and never full roster
    with pytest.raises(ValueError, match="Duplicate model"):
        cli.resolve_cli_models(["dummy", "dummy", "dummy", "dummy", "dummy"], configured)
    assert (
        cli.is_full_roster_run(["dummy", "dummy", "dummy", "dummy", "dummy"], configured) is False
    )
    assert cli.is_full_roster_run(["dummy", "logistic_regression", "xgboost"], configured) is False
    assert cli.is_full_roster_run(configured, configured) is True

    with pytest.raises(ValueError, match="at least one model"):
        cli.resolve_cli_models([], configured)
    with pytest.raises(ValueError, match="Unknown model"):
        cli.resolve_cli_models(["not_a_model"], configured)
    assert cli.resolve_cli_models(["random_forest"], configured) == (["random_forest"], [])
    assert cli.resolve_cli_models(["mlp"], configured) == (["mlp"], [])

    # Default (None) resolves cleanly to all five implemented models
    selected, skipped = cli.resolve_cli_models(None, configured)
    assert selected == configured
    assert skipped == []

    # Unsupported tuning.selection_metric in YAML config must fail explicitly
    bad_cfg = tmp_path / "bad_baselines.yaml"
    bad_cfg.write_text("tuning:\n  selection_metric: roc_auc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported tuning.selection_metric"):
        load_tabular_config(bad_cfg)


def test_cli_roc_and_ablation_plotting_smoke(tmp_path: Path) -> None:
    """Verify CLI comparison bar, overlaid ROC-AUC, and temporal ROC-AUC plots render cleanly."""
    import importlib.util

    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_tabular.py"
    spec = importlib.util.spec_from_file_location("train_tabular_cli_plots", script_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    x, y, steps, tx_ids = _make_synthetic_elliptic_tabular(seed=17)
    runs = run_controlled_ablation(
        x,
        y,
        steps,
        tx_ids,
        models=("dummy", "logistic_regression"),
        model_params={"dummy": {"strategy": "prior"}, "logistic_regression": {"max_iter": 200}},
        seed=42,
        output_root=None,
        save_figures=False,
    )
    y_val = prepare_tabular_train_val_data(
        x, y, steps, tx_ids, feature_set="local_only", scale=False
    ).y_val

    bar_path = tmp_path / "ablation_comparison.png"
    roc_path = tmp_path / "roc_comparison_local_only.png"
    temp_roc_path = tmp_path / "temporal_roc_auc_local_only.png"

    cli._plot_ablation_bar(runs, title="Synthetic Ablation", save_path=bar_path)
    cli._plot_roc_comparison(
        runs,
        y_val=y_val,
        feature_set="local_only",
        title="Synthetic ROC Comparison",
        save_path=roc_path,
    )
    cli._plot_temporal_comparison(
        runs,
        feature_set="local_only",
        metric="roc_auc",
        val_steps=[30, 31, 32, 33, 34],
        save_path=temp_roc_path,
    )

    for p in (bar_path, roc_path, temp_roc_path):
        assert p.exists() and p.stat().st_size > 0
