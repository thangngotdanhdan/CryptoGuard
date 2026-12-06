"""Validation-focused tabular training, controlled feature ablation, and modest tuning.

Single source of truth shared by ``scripts/train_tabular.py`` and
``notebooks/02_tabular_baselines.ipynb``. Reuses Milestone 1 data utilities and
the Milestone 2.1 evaluation framework while physically excluding test-split
rows from training, scaling, tuning, and threshold selection.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cryptoguard.data.features import FEATURE_SET_DIMS, FeatureSet, select_feature_set
from cryptoguard.data.preprocessing import FitScope
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.data.temporal_split import build_labeled_temporal_masks
from cryptoguard.data.validation import ILLICIT_LABEL, LICIT_LABEL, UNKNOWN_LABEL
from cryptoguard.evaluation.evaluator import (
    EvaluationResult,
    evaluate,
    export_predictions_csv,
    export_temporal_metrics_csv,
)
from cryptoguard.evaluation.thresholding import ThresholdSelectionResult, select_threshold
from cryptoguard.models.tabular import (
    DEFAULT_SEED,
    IMPLEMENTED_TABULAR_MODELS,
    TabularModelName,
    build_tabular_model,
    compute_train_scale_pos_weight,
    extract_illicit_probabilities,
    get_default_hyperparams,
    is_tabular_model_implemented,
    load_tabular_model,
    requires_scaling,
    save_tabular_model,
)

REFERENCE_THRESHOLD = 0.5
ARTIFACT_SCHEMA_VERSION = "2.2.2"
DEFAULT_PREDICTION_ATOL = 1e-5
SUPPORTED_SELECTION_METRICS: frozenset[str] = frozenset({"average_precision"})
ExperimentType = Literal["ablation", "tuned"]


@dataclass(frozen=True)
class TabularTrainValData:
    """Supervised train/validation matrices strictly isolated from held-out test rows."""

    feature_set: FeatureSet
    feature_dim: int
    scaled: bool
    fit_scope: FitScope | None
    x_train: np.ndarray
    y_train: np.ndarray
    train_tx_ids: np.ndarray
    train_time_steps: np.ndarray
    x_val: np.ndarray
    x_val_unscaled: np.ndarray
    y_val: np.ndarray
    val_tx_ids: np.ndarray
    val_time_steps: np.ndarray
    scaler: TrainOnlyStandardScaler | None
    n_train_time_nodes: int
    n_val_time_nodes: int
    train_end: int = 29
    val_end: int = 34
    test_end: int = 49
    x_train_unscaled: np.ndarray | None = None
    scaler_fit_identity: str | None = None


@dataclass(frozen=True)
class TabularExperimentRun:
    """Complete record of one validation-focused tabular baseline run."""

    model_name: TabularModelName
    feature_set: FeatureSet
    feature_dim: int
    scaled: bool
    fit_scope: FitScope | None
    seed: int
    hyperparams: dict[str, Any]
    train_duration_sec: float
    threshold_selection: ThresholdSelectionResult
    reference_validation: EvaluationResult
    optimized_validation: EvaluationResult
    val_probabilities: np.ndarray
    experiment_type: ExperimentType = "ablation"
    reload_max_abs_diff: float | None = None
    artifact_dir: str | None = None

    def summary_row(self) -> dict[str, Any]:
        opt_m = self.optimized_validation.metrics
        ref_m = self.reference_validation.metrics
        return {
            "model": self.model_name,
            "feature_set": ("shared_reference" if self.model_name == "dummy" else self.feature_set),
            "feature_dim": self.feature_dim,
            "scaled": self.scaled,
            "seed": self.seed,
            "average_precision": opt_m["average_precision"],
            "roc_auc": opt_m["roc_auc"],
            "brier_score": opt_m["brier_score"],
            "log_loss": opt_m["log_loss"],
            "ref_precision": ref_m["precision"],
            "ref_recall": ref_m["recall"],
            "ref_f1": ref_m["f1"],
            "ref_mcc": ref_m["mcc"],
            "selected_threshold": self.threshold_selection.threshold,
            "precision": opt_m["precision"],
            "recall": opt_m["recall"],
            "f1": opt_m["f1"],
            "mcc": opt_m["mcc"],
            "balanced_accuracy": opt_m["balanced_accuracy"],
            "train_duration_sec": self.train_duration_sec,
            "reload_max_abs_diff": self.reload_max_abs_diff,
        }


@dataclass(frozen=True)
class TabularTuningSummary:
    """Record of all validation tuning trials and the winning run for one (model, feature_set)."""

    model_name: TabularModelName
    feature_set: FeatureSet
    selection_metric: str
    best_trial_index: int
    best_run: TabularExperimentRun
    trials: list[dict[str, Any]]


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_text_normalized(path: Path) -> str:
    """Compute SHA-256 over a text file after normalizing CRLF/CR line endings to LF."""
    raw = path.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def _update_hasher_with_array(hasher: hashlib._Hash, name: str, arr: np.ndarray) -> None:
    """Update a SHA-256 hasher deterministically with array name, shape, dtype, and bytes."""
    np_arr = np.asarray(arr)
    canon_dtype = (
        np_arr.dtype.newbyteorder("<") if np_arr.dtype.byteorder not in ("|", "<") else np_arr.dtype
    )
    c_arr = np.ascontiguousarray(np_arr, dtype=canon_dtype)
    header = f"{name}|shape={c_arr.shape}|dtype={c_arr.dtype.str}|".encode("ascii")
    hasher.update(header)
    hasher.update(c_arr.tobytes())


def _compute_scaler_fit_identity(
    *,
    fit_scope: FitScope,
    fit_tx_ids: np.ndarray,
    fit_time_steps: np.ndarray,
    x_fit_rows: np.ndarray,
) -> str:
    """Deterministic SHA-256 fingerprint of all transactions and features used to fit the scaler."""
    hasher = hashlib.sha256()
    hasher.update(f"scaler_fit|fit_scope={fit_scope}|".encode("ascii"))
    _update_hasher_with_array(hasher, "fit_tx_ids", np.asarray(fit_tx_ids, dtype=np.int64))
    _update_hasher_with_array(hasher, "fit_time_steps", np.asarray(fit_time_steps, dtype=np.int64))
    _update_hasher_with_array(hasher, "x_fit_rows", np.asarray(x_fit_rows, dtype=np.float32))
    return hasher.hexdigest()


def _compute_dataset_identity(data: TabularTrainValData) -> str:
    """Deterministic SHA-256 fingerprint of train, scaler-fit, and validation inputs.

    Covers transaction IDs, labels, time steps, selected feature matrices (raw and
    processed), shapes, dtypes, and scaler-fit provenance without reading held-out test data.
    """
    hasher = hashlib.sha256()
    meta = (
        f"v2|feature_set={data.feature_set}|feature_dim={data.feature_dim}|"
        f"scaled={data.scaled}|fit_scope={data.fit_scope}|"
        f"bounds=({data.train_end},{data.val_end},{data.test_end})|"
        f"nodes=({data.n_train_time_nodes},{data.n_val_time_nodes})|"
        f"scaler_fit_identity={data.scaler_fit_identity}|"
    )
    hasher.update(meta.encode("ascii"))

    x_train_raw = data.x_train_unscaled if data.x_train_unscaled is not None else data.x_train
    for name, arr in (
        ("train_tx_ids", np.asarray(data.train_tx_ids, dtype=np.int64)),
        ("y_train", np.asarray(data.y_train, dtype=np.int64)),
        ("train_time_steps", np.asarray(data.train_time_steps, dtype=np.int64)),
        ("x_train_unscaled", np.asarray(x_train_raw, dtype=np.float32)),
        ("x_train", np.asarray(data.x_train, dtype=np.float32)),
        ("val_tx_ids", np.asarray(data.val_tx_ids, dtype=np.int64)),
        ("y_val", np.asarray(data.y_val, dtype=np.int64)),
        ("val_time_steps", np.asarray(data.val_time_steps, dtype=np.int64)),
        ("x_val_unscaled", np.asarray(data.x_val_unscaled, dtype=np.float32)),
        ("x_val", np.asarray(data.x_val, dtype=np.float32)),
    ):
        _update_hasher_with_array(hasher, name, arr)

    if data.scaler is not None:
        hasher.update(f"scaler_n={data.scaler.n_samples_seen_}|".encode("ascii"))
        if data.scaler.mean_ is not None:
            _update_hasher_with_array(hasher, "scaler_mean", data.scaler.mean_)
        if data.scaler.scale_ is not None:
            _update_hasher_with_array(hasher, "scaler_scale", data.scaler.scale_)
        if data.scaler.var_ is not None:
            _update_hasher_with_array(hasher, "scaler_var", data.scaler.var_)

    return hasher.hexdigest()


def _compute_code_identity(model_name: TabularModelName) -> dict[str, str]:
    """Hash line-ending-normalized model and trainer sources to detect code-vs-artifact drift."""
    trainer_path = Path(__file__).resolve()
    model_path = trainer_path.parents[1] / "models" / "tabular" / f"{model_name}.py"
    return {
        "model_module_sha256": sha256_text_normalized(model_path),
        "trainer_sha256": sha256_text_normalized(trainer_path),
    }


def _compute_artifact_hashes(out_root: Path, model_name: TabularModelName) -> dict[str, str]:
    model_fname = "model.json" if model_name == "xgboost" else "model.joblib"
    hashes: dict[str, str] = {}
    for fname in (
        model_fname,
        "scaler.joblib",
        "threshold.json",
        "validation_predictions.csv",
        "tuning_trials.json",
    ):
        fpath = out_root / fname
        if fpath.exists():
            hashes[fname] = _sha256_file(fpath)
    return hashes


def load_tabular_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate the canonical YAML configuration shared by CLI scripts and notebooks."""
    import yaml

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Tabular configuration file not found: {path}")
    cfg = dict(yaml.safe_load(path.read_text(encoding="utf-8")))

    tuning_cfg = cfg.get("tuning", {})
    selection_metric = tuning_cfg.get("selection_metric", "average_precision")
    if selection_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported tuning.selection_metric {selection_metric!r} in {path}; "
            f"expected one of {sorted(SUPPORTED_SELECTION_METRICS)}."
        )
    return cfg


def _collect_dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "joblib",
        "PyYAML",
        "matplotlib",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def collect_runtime_environment() -> dict[str, Any]:
    """Collect reproducible CPU runtime, OS, dependency, thread, and BLAS/OpenMP details."""
    thread_env = {
        var: os.environ.get(var)
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    threadpools: list[dict[str, Any]] = []
    try:
        import threadpoolctl

        for info in threadpoolctl.threadpool_info():
            threadpools.append(
                {
                    "user_api": info.get("user_api"),
                    "internal_api": info.get("internal_api"),
                    "prefix": info.get("prefix"),
                    "version": info.get("version"),
                    "num_threads": info.get("num_threads"),
                    "threading_layer": info.get("threading_layer"),
                    "architecture": info.get("architecture"),
                }
            )
    except (ImportError, OSError, RuntimeError, AttributeError):
        threadpools = []

    xgb_runtime: dict[str, Any] | None = None
    try:
        import xgboost

        binfo = xgboost.build_info()
        xgb_runtime = {
            "USE_OPENMP": binfo.get("USE_OPENMP"),
            "USE_CUDA": binfo.get("USE_CUDA"),
        }
    except (ImportError, OSError, RuntimeError, AttributeError):
        xgb_runtime = None

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "thread_env": thread_env,
        "threadpools": threadpools,
        "xgboost_runtime": xgb_runtime,
        "dependencies": _collect_dependency_versions(),
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _values_equal(a: Any, b: Any, *, tol: float = 1e-9) -> bool:
    a_safe = _json_safe(a)
    b_safe = _json_safe(b)
    if isinstance(a_safe, bool) or isinstance(b_safe, bool):
        return type(a_safe) is type(b_safe) and a_safe == b_safe
    if isinstance(a_safe, (int, float)) and isinstance(b_safe, (int, float)):
        return math.isclose(float(a_safe), float(b_safe), rel_tol=tol, abs_tol=tol)
    if isinstance(a_safe, dict) and isinstance(b_safe, dict):
        return set(a_safe) == set(b_safe) and all(
            _values_equal(a_safe[k], b_safe[k], tol=tol) for k in a_safe
        )
    if isinstance(a_safe, list) and isinstance(b_safe, list):
        return len(a_safe) == len(b_safe) and all(
            _values_equal(x, y, tol=tol) for x, y in zip(a_safe, b_safe, strict=True)
        )
    return a_safe == b_safe


def resolve_tabular_hyperparams(
    model_name: TabularModelName,
    y_train_labeled: np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge config overrides with model defaults and resolve training-only sentinels."""
    resolved = get_default_hyperparams(model_name)
    if params is not None:
        resolved.update(dict(params))

    if model_name == "xgboost" and resolved.get("scale_pos_weight") == "auto":
        resolved["scale_pos_weight"] = compute_train_scale_pos_weight(y_train_labeled)

    return resolved


def prepare_tabular_train_val_data(
    x: np.ndarray,
    y: np.ndarray,
    time_steps: np.ndarray,
    tx_ids: np.ndarray,
    *,
    feature_set: FeatureSet = "local_plus_aggregated",
    scale: bool = False,
    fit_on: FitScope = "train_time",
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
) -> TabularTrainValData:
    """Slice labeled train/validation data while physically isolating held-out test rows."""
    if fit_on not in ("train_time", "train_labeled"):
        raise ValueError("fit_on must be either 'train_time' or 'train_labeled'.")

    masks = build_labeled_temporal_masks(
        time_steps,
        y,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )
    x_selected = select_feature_set(x, feature_set)
    n_total = x_selected.shape[0]
    if len(tx_ids) != n_total or len(y) != n_total or len(time_steps) != n_total:
        raise ValueError("x, y, time_steps, and tx_ids must have identical row counts.")

    if not np.any(masks.train_labeled):
        raise ValueError("Training window contains zero labeled transactions.")
    if not np.any(masks.val_labeled):
        raise ValueError("Validation window contains zero labeled transactions.")

    x_train_raw = np.array(x_selected[masks.train_labeled], dtype=np.float32, copy=True, order="C")
    x_val_raw = np.array(x_selected[masks.val_labeled], dtype=np.float32, copy=True, order="C")
    y_train = np.array(y[masks.train_labeled], dtype=np.int64, copy=True, order="C")
    y_val = np.array(y[masks.val_labeled], dtype=np.int64, copy=True, order="C")
    train_ids = np.array(tx_ids[masks.train_labeled], dtype=np.int64, copy=True, order="C")
    val_ids = np.array(tx_ids[masks.val_labeled], dtype=np.int64, copy=True, order="C")
    train_steps = np.array(time_steps[masks.train_labeled], dtype=np.int64, copy=True, order="C")
    val_steps = np.array(time_steps[masks.val_labeled], dtype=np.int64, copy=True, order="C")

    if np.any(y_train == UNKNOWN_LABEL) or np.any(y_val == UNKNOWN_LABEL):
        raise AssertionError("Unknown labels must be excluded from supervised train/val arrays.")

    scaler: TrainOnlyStandardScaler | None = None
    applied_fit_scope: FitScope | None = None
    scaler_fit_id: str | None = None
    if scale:
        scaler = TrainOnlyStandardScaler()
        fit_mask = masks.train_time if fit_on == "train_time" else masks.train_labeled
        x_fit_rows = np.array(x_selected[fit_mask], dtype=np.float32, copy=True, order="C")
        fit_tx_ids = np.array(tx_ids[fit_mask], dtype=np.int64, copy=True, order="C")
        fit_steps = np.array(time_steps[fit_mask], dtype=np.int64, copy=True, order="C")
        scaler_fit_id = _compute_scaler_fit_identity(
            fit_scope=fit_on,
            fit_tx_ids=fit_tx_ids,
            fit_time_steps=fit_steps,
            x_fit_rows=x_fit_rows,
        )
        scaler.fit(x_fit_rows)
        x_train_out = scaler.transform(x_train_raw)
        x_val_out = scaler.transform(x_val_raw)
        applied_fit_scope = fit_on
    else:
        x_train_out = x_train_raw
        x_val_out = x_val_raw

    return TabularTrainValData(
        feature_set=feature_set,
        feature_dim=FEATURE_SET_DIMS[feature_set],
        scaled=scale,
        fit_scope=applied_fit_scope,
        x_train=x_train_out,
        y_train=y_train,
        train_tx_ids=train_ids,
        train_time_steps=train_steps,
        x_val=x_val_out,
        x_val_unscaled=x_val_raw,
        y_val=y_val,
        val_tx_ids=val_ids,
        val_time_steps=val_steps,
        scaler=scaler,
        n_train_time_nodes=int(np.sum(masks.train_time)),
        n_val_time_nodes=int(np.sum(masks.val_time)),
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
        x_train_unscaled=x_train_raw,
        scaler_fit_identity=scaler_fit_id,
    )


def verify_saved_model_reload(
    artifact_dir: str | Path,
    model_name: TabularModelName,
    x_val_unscaled: np.ndarray,
    original_probs: np.ndarray,
    *,
    atol: float = DEFAULT_PREDICTION_ATOL,
) -> float:
    """Reload saved model (and optional scaler) and verify prediction reproducibility."""
    out_root = Path(artifact_dir)
    model_file = out_root / ("model.json" if model_name == "xgboost" else "model.joblib")
    reloaded_model = load_tabular_model(model_file, model_name)

    scaler_file = out_root / "scaler.joblib"
    if scaler_file.exists():
        import joblib

        reloaded_scaler = joblib.load(scaler_file)
        x_eval = reloaded_scaler.transform(x_val_unscaled)
    else:
        x_eval = x_val_unscaled

    reloaded_probs = extract_illicit_probabilities(reloaded_model, x_eval)
    max_diff = float(np.max(np.abs(reloaded_probs - original_probs)))
    if max_diff > atol:
        raise AssertionError(
            f"Reloaded {model_name} predictions diverged from original by max |diff|={max_diff} "
            f"(tolerance={atol})."
        )
    return max_diff


def _save_validation_figures(
    *,
    fig_dir: Path,
    model_label: str,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    selected_threshold: float,
    opt_eval: EvaluationResult,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from cryptoguard.evaluation.plotting import (
        plot_confusion_matrix,
        plot_pr_curve,
        plot_roc_curve,
        plot_temporal_metric,
        plot_threshold_curves,
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_pr_curve(
        y_val,
        val_probs,
        label=model_label,
        title=f"Validation Precision-Recall Curve — {model_label}",
        save_path=fig_dir / "pr_curve.png",
        close=True,
    )
    plot_roc_curve(
        y_val,
        val_probs,
        label=model_label,
        title=f"Validation ROC Curve — {model_label}",
        save_path=fig_dir / "roc_curve.png",
        close=True,
    )
    plot_confusion_matrix(
        opt_eval.confusion_matrix,
        title=f"Validation Confusion Matrix (t={selected_threshold:.4f}) — {model_label}",
        save_path=fig_dir / "confusion_matrix.png",
        close=True,
    )
    plot_threshold_curves(
        y_val,
        val_probs,
        selected_threshold=selected_threshold,
        split_label="Validation",
        title=f"Validation Threshold Curves — {model_label}",
        save_path=fig_dir / "threshold_curves.png",
        close=True,
    )
    if opt_eval.temporal_metrics:
        for metric_name, fname in (
            ("average_precision", "temporal_ap.png"),
            ("f1", "temporal_f1.png"),
            ("recall", "temporal_recall.png"),
        ):
            plot_temporal_metric(
                opt_eval.temporal_metrics,
                metric=metric_name,
                label=model_label,
                title=f"Validation Temporal {metric_name.upper()} — {model_label}",
                save_path=fig_dir / fname,
                close=True,
            )


def _resolve_applied_threshold(
    selection: ThresholdSelectionResult,
) -> tuple[float, str, str]:
    """Return ``(applied_threshold, threshold_source, threshold_objective)`` honestly."""
    if selection.feasible and selection.threshold is not None:
        return (
            float(selection.threshold),
            "validation_selected_in_sample",
            selection.objective,
        )
    return (
        REFERENCE_THRESHOLD,
        "fixed_fallback_0.5_infeasible_validation",
        "fixed",
    )


def _evaluate_validation_predictions(
    *,
    data: TabularTrainValData,
    model_name: TabularModelName,
    val_probs: np.ndarray,
    seed: int,
    frozen_selection: ThresholdSelectionResult | None = None,
) -> tuple[EvaluationResult, ThresholdSelectionResult, EvaluationResult]:
    ref_eval = evaluate(
        y_true=data.y_val,
        y_prob=val_probs,
        threshold=REFERENCE_THRESHOLD,
        time_steps=data.val_time_steps,
        tx_ids=data.val_tx_ids,
        model=model_name,
        feature_set=data.feature_set,
        seed=seed,
        split="validation",
        threshold_source="fixed_reference_0.5",
        threshold_objective="fixed",
    )
    selection = (
        frozen_selection
        if frozen_selection is not None
        else select_threshold(data.y_val, val_probs, objective="f1")
    )
    applied_threshold, threshold_source, threshold_objective = _resolve_applied_threshold(selection)
    opt_eval = evaluate(
        y_true=data.y_val,
        y_prob=val_probs,
        threshold=applied_threshold,
        time_steps=data.val_time_steps,
        tx_ids=data.val_tx_ids,
        model=model_name,
        feature_set=data.feature_set,
        seed=seed,
        split="validation",
        threshold_source=threshold_source,
        threshold_objective=threshold_objective,
    )
    return ref_eval, selection, opt_eval


def train_and_validate_tabular(
    data: TabularTrainValData,
    model_name: TabularModelName,
    *,
    seed: int = DEFAULT_SEED,
    params: Mapping[str, Any] | None = None,
    experiment_type: ExperimentType = "ablation",
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_figures: bool = False,
    verify_reload: bool = True,
) -> TabularExperimentRun:
    """Train one tabular baseline on labeled train rows and evaluate on validation only."""
    expected_scale = requires_scaling(model_name)
    if data.scaled != expected_scale:
        raise ValueError(
            f"Preprocessing mismatch for {model_name!r}: expected scaled={expected_scale}, "
            f"got scaled={data.scaled}."
        )

    resolved_params = resolve_tabular_hyperparams(model_name, data.y_train, params)
    model = build_tabular_model(model_name, seed=seed, params=resolved_params)

    t0 = time.perf_counter()
    model.fit(data.x_train, data.y_train)
    train_duration = float(time.perf_counter() - t0)

    val_probs = extract_illicit_probabilities(model, data.x_val)
    ref_eval, selection, opt_eval = _evaluate_validation_predictions(
        data=data,
        model_name=model_name,
        val_probs=val_probs,
        seed=seed,
    )
    applied_threshold, threshold_source, threshold_objective = _resolve_applied_threshold(selection)

    reload_diff: float | None = None
    artifact_dir_str: str | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        artifact_dir_str = str(out_root)

        save_tabular_model(model, model_name, out_root)
        if data.scaler is not None:
            import joblib

            joblib.dump(data.scaler, out_root / "scaler.joblib")

        if verify_reload:
            reload_diff = verify_saved_model_reload(
                out_root,
                model_name,
                data.x_val_unscaled,
                val_probs,
            )

        threshold_payload = {
            **selection.to_dict(),
            "applied_threshold": applied_threshold,
            "threshold_source": threshold_source,
            "applied_objective": threshold_objective,
            "note": (
                selection.note
                or "Selected on validation predictions by maximizing illicit F1; "
                "optimized validation metrics are measured in-sample on the same validation set."
            ),
        }
        (out_root / "threshold.json").write_text(
            json.dumps(threshold_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        export_predictions_csv(
            data.y_val,
            val_probs,
            applied_threshold,
            out_root / "validation_predictions.csv",
            tx_ids=data.val_tx_ids,
            time_steps=data.val_time_steps,
        )
        if opt_eval.temporal_metrics is not None:
            export_temporal_metrics_csv(
                opt_eval.temporal_metrics,
                out_root / "temporal_metrics.csv",
            )

        config_sha = sha256_text_normalized(Path(config_path)) if config_path is not None else None
        config_payload = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment_type": experiment_type,
            "model": model_name,
            "hyperparams": _json_safe(resolved_params),
            "feature_set": data.feature_set,
            "feature_dim": data.feature_dim,
            "preprocessing": {
                "scaled": data.scaled,
                "fit_scope": data.fit_scope,
                "n_train_time_nodes": data.n_train_time_nodes,
                "n_val_time_nodes": data.n_val_time_nodes,
            },
            "split_boundaries": {
                "train_end": data.train_end,
                "val_end": data.val_end,
                "test_end": data.test_end,
            },
            "splits": {
                "train_labeled": len(data.y_train),
                "train_licit": int(np.sum(data.y_train == LICIT_LABEL)),
                "train_illicit": int(np.sum(data.y_train == ILLICIT_LABEL)),
                "val_labeled": len(data.y_val),
                "val_licit": int(np.sum(data.y_val == LICIT_LABEL)),
                "val_illicit": int(np.sum(data.y_val == ILLICIT_LABEL)),
            },
            "dataset_identity": _compute_dataset_identity(data),
            "code_identity": _compute_code_identity(model_name),
            "config_identity": {"config_sha256": config_sha},
            "artifact_hashes": _compute_artifact_hashes(out_root, model_name),
            "seed": seed,
            "train_duration_sec": train_duration,
            "dependencies": _collect_dependency_versions(),
            "runtime_environment": collect_runtime_environment(),
        }
        (out_root / "config.json").write_text(
            json.dumps(config_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        metrics_payload = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment_type": experiment_type,
            "model": model_name,
            "feature_set": data.feature_set,
            "seed": seed,
            "train_duration_sec": train_duration,
            "reload_max_abs_diff": reload_diff,
            "reference_threshold_0_5": ref_eval.to_dict(),
            "optimized_threshold_validation_in_sample": opt_eval.to_dict(),
        }
        (out_root / "validation_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        if save_figures:
            _save_validation_figures(
                fig_dir=out_root / "figures",
                model_label=f"{model_name} ({data.feature_set})",
                y_val=data.y_val,
                val_probs=val_probs,
                selected_threshold=applied_threshold,
                opt_eval=opt_eval,
            )

    return TabularExperimentRun(
        model_name=model_name,
        feature_set=data.feature_set,
        feature_dim=data.feature_dim,
        scaled=data.scaled,
        fit_scope=data.fit_scope,
        seed=seed,
        hyperparams=resolved_params,
        train_duration_sec=train_duration,
        threshold_selection=selection,
        reference_validation=ref_eval,
        optimized_validation=opt_eval,
        val_probabilities=val_probs,
        experiment_type=experiment_type,
        reload_max_abs_diff=reload_diff,
        artifact_dir=artifact_dir_str,
    )


def _load_and_verify_saved_predictions(
    pred_file: Path,
    *,
    data: TabularTrainValData,
    live_probs: np.ndarray,
    applied_threshold: float,
    atol: float,
) -> float:
    """Verify saved validation_predictions.csv alignment, labels, time steps, probs, and preds."""
    with pred_file.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    expected_n = len(data.y_val)
    if len(rows) != expected_n:
        raise ValueError(
            f"Saved validation_predictions.csv has {len(rows)} rows, expected {expected_n}."
        )

    saved_tx_ids = np.array([int(r["tx_id"]) for r in rows], dtype=np.int64)
    saved_steps = np.array([int(r["time_step"]) for r in rows], dtype=np.int64)
    saved_y = np.array([int(r["y_true"]) for r in rows], dtype=np.int64)
    saved_probs = np.array([float(r["y_prob"]) for r in rows], dtype=np.float64)
    saved_preds = np.array([int(r["y_pred"]) for r in rows], dtype=np.int64)

    if not np.array_equal(saved_tx_ids, data.val_tx_ids):
        raise ValueError(
            "Saved validation_predictions.csv tx_id order does not match current validation tx_ids."
        )
    if not np.array_equal(saved_steps, data.val_time_steps):
        raise ValueError(
            "Saved validation_predictions.csv time_step values do not match validation time_steps."
        )
    if not np.array_equal(saved_y, data.y_val):
        raise ValueError(
            "Saved validation_predictions.csv y_true labels do not match current validation labels."
        )
    if not np.isfinite(saved_probs).all():
        raise ValueError("Saved validation_predictions.csv contains non-finite probabilities.")

    expected_saved_preds = (saved_probs >= applied_threshold).astype(np.int64)
    if not np.array_equal(saved_preds, expected_saved_preds):
        raise ValueError(
            "Saved validation_predictions.csv y_pred column is inconsistent with frozen threshold."
        )

    live_max_diff = float(np.max(np.abs(live_probs - saved_probs)))
    if live_max_diff > atol:
        raise ValueError(
            f"Loaded model predictions diverged from saved validation_predictions.csv by "
            f"max |diff|={live_max_diff:.6g} (tolerance={atol})."
        )

    live_preds = (live_probs >= applied_threshold).astype(np.int64)
    if not np.array_equal(live_preds, saved_preds):
        n_changed = int(np.sum(live_preds != saved_preds))
        raise ValueError(
            f"Loaded model classification decisions at frozen threshold {applied_threshold:.12g} "
            f"changed for {n_changed} transaction(s) compared to saved validation_predictions.csv "
            f"(max probability diff={live_max_diff:.6g})."
        )
    return live_max_diff


def load_validated_tabular_artifact(
    artifact_dir: str | Path,
    *,
    data: TabularTrainValData,
    model_name: TabularModelName,
    experiment_type: ExperimentType,
    seed: int = DEFAULT_SEED,
    expected_params: Mapping[str, Any] | None = None,
    expected_tuning_candidates: Sequence[Mapping[str, Any]] | None = None,
    expected_tuning_base_params: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    verify_code_identity: bool = True,
    pred_atol: float = DEFAULT_PREDICTION_ATOL,
) -> tuple[TabularExperimentRun, list[dict[str, Any]] | None]:
    """Load saved artifacts with strict metadata, integrity-hash, prediction, and threshold checks.

    Never trusts historical reload metadata and never silently recomputes or
    replaces the frozen threshold stored in ``threshold.json``.
    """
    art_root = Path(artifact_dir)
    repro_hint = (
        "Set RUN_TRAINING = True in the notebook or re-run `python scripts/train_tabular.py` "
        "from `cryptoguard/` to regenerate synchronized artifacts."
    )

    model_fname = "model.json" if model_name == "xgboost" else "model.joblib"
    cfg_path = art_root / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing required artifact 'config.json' in {art_root}. {repro_hint}"
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    if cfg.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        mismatches.append(
            f"schema_version={cfg.get('schema_version')!r} != required {ARTIFACT_SCHEMA_VERSION!r}"
        )
    if cfg.get("model") != model_name:
        mismatches.append(f"model={cfg.get('model')!r} != expected {model_name!r}")
    if cfg.get("feature_set") != data.feature_set:
        mismatches.append(
            f"feature_set={cfg.get('feature_set')!r} != expected {data.feature_set!r}"
        )
    if cfg.get("feature_dim") != data.feature_dim:
        mismatches.append(
            f"feature_dim={cfg.get('feature_dim')!r} != expected {data.feature_dim!r}"
        )
    if cfg.get("seed") != seed:
        mismatches.append(f"seed={cfg.get('seed')!r} != expected {seed!r}")
    if cfg.get("experiment_type") != experiment_type:
        mismatches.append(
            f"experiment_type={cfg.get('experiment_type')!r} != expected {experiment_type!r}"
        )

    prep = cfg.get("preprocessing", {})
    if prep.get("scaled") != data.scaled or prep.get("fit_scope") != data.fit_scope:
        mismatches.append(
            f"preprocessing=({prep.get('scaled')}, {prep.get('fit_scope')}) != "
            f"expected ({data.scaled}, {data.fit_scope})"
        )

    exp_bounds = {
        "train_end": data.train_end,
        "val_end": data.val_end,
        "test_end": data.test_end,
    }
    if not _values_equal(cfg.get("split_boundaries"), exp_bounds):
        mismatches.append(
            f"split_boundaries={cfg.get('split_boundaries')} != expected {exp_bounds}"
        )

    saved_splits = cfg.get("splits", {})
    if saved_splits.get("train_labeled") != len(data.y_train) or saved_splits.get(
        "val_labeled"
    ) != len(data.y_val):
        mismatches.append(
            f"labeled counts=(train={saved_splits.get('train_labeled')}, "
            f"val={saved_splits.get('val_labeled')}) != "
            f"expected (train={len(data.y_train)}, val={len(data.y_val)})"
        )

    expected_ds_id = _compute_dataset_identity(data)
    if cfg.get("dataset_identity") != expected_ds_id:
        mismatches.append("dataset_identity hash mismatch (dataset or splits changed)")

    if verify_code_identity:
        expected_code_id = _compute_code_identity(model_name)
        if not _values_equal(cfg.get("code_identity"), expected_code_id):
            mismatches.append("code_identity hash mismatch (model or trainer source changed)")

    if config_path is not None:
        expected_cfg_sha = sha256_text_normalized(Path(config_path))
        saved_cfg_sha = cfg.get("config_identity", {}).get("config_sha256")
        if saved_cfg_sha != expected_cfg_sha:
            mismatches.append("config_sha256 mismatch (YAML config changed)")

    if expected_params is not None:
        exp_resolved = resolve_tabular_hyperparams(model_name, data.y_train, expected_params)
        if not _values_equal(cfg.get("hyperparams"), exp_resolved):
            mismatches.append(f"hyperparams={cfg.get('hyperparams')} != expected {exp_resolved}")

    if mismatches:
        raise ValueError(
            f"Stale, incomplete, or tampered {experiment_type} artifact for {model_name!r} "
            f"({data.feature_set}) in {art_root}: " + "; ".join(mismatches) + f". {repro_hint}"
        )

    # Step 2: Require all remaining artifact files and verify SHA-256 integrity hashes.
    required_files = [
        model_fname,
        "threshold.json",
        "validation_predictions.csv",
    ]
    if data.scaled:
        required_files.append("scaler.joblib")
    if experiment_type == "tuned":
        required_files.append("tuning_trials.json")

    for fname in required_files:
        req = art_root / fname
        if not req.exists():
            raise FileNotFoundError(
                f"Missing required artifact {fname!r} in {art_root}. {repro_hint}"
            )

    saved_hashes = cfg.get("artifact_hashes")
    if not isinstance(saved_hashes, dict):
        mismatches.append("missing artifact_hashes integrity manifest")
    else:
        for fname in required_files:
            expected_hash = saved_hashes.get(fname)
            if not isinstance(expected_hash, str):
                mismatches.append(f"missing integrity hash for {fname!r}")
                continue
            actual_hash = _sha256_file(art_root / fname)
            if actual_hash != expected_hash:
                mismatches.append(f"integrity hash mismatch for {fname!r}")

    trials: list[dict[str, Any]] | None = None
    if experiment_type == "tuned":
        trials_payload = json.loads((art_root / "tuning_trials.json").read_text(encoding="utf-8"))
        trials = list(trials_payload.get("trials", []))
        if expected_tuning_base_params is not None:
            saved_base = trials_payload.get("base_params")
            if not _values_equal(saved_base, dict(expected_tuning_base_params)):
                mismatches.append(
                    f"tuning_trials.json base_params={saved_base} != "
                    f"expected {dict(expected_tuning_base_params)}"
                )
        if expected_tuning_candidates is not None:
            saved_cands = [t.get("candidate_params") for t in trials]
            if not _values_equal(saved_cands, list(expected_tuning_candidates)):
                mismatches.append("tuning_trials.json candidates do not match configuration")
        if trials:
            best_idx = int(trials_payload.get("best_trial_index", -1))
            if not (0 <= best_idx < len(trials)):
                mismatches.append(f"invalid best_trial_index={best_idx}")
            elif not _values_equal(
                cfg.get("hyperparams"), trials[best_idx].get("resolved_hyperparams")
            ):
                mismatches.append("saved config hyperparams do not match best tuning trial")

    if mismatches:
        raise ValueError(
            f"Stale, incomplete, or tampered {experiment_type} artifact for {model_name!r} "
            f"({data.feature_set}) in {art_root}: " + "; ".join(mismatches) + f". {repro_hint}"
        )

    # Step 3-4: Reconstruct validation inputs and generate live predictions from loaded model.
    loaded_model = load_tabular_model(art_root / model_fname, model_name)
    if data.scaled:
        import joblib

        loaded_scaler = joblib.load(art_root / "scaler.joblib")
        x_val_eval = loaded_scaler.transform(data.x_val_unscaled)
    else:
        x_val_eval = data.x_val_unscaled

    live_probs = extract_illicit_probabilities(loaded_model, x_val_eval)

    # Step 7 (load frozen threshold before verifying saved y_pred consistency).
    th_data = json.loads((art_root / "threshold.json").read_text(encoding="utf-8"))
    frozen_selection = ThresholdSelectionResult(
        threshold=th_data.get("threshold"),
        objective=th_data["objective"],
        objective_value=th_data.get("objective_value"),
        precision=th_data.get("precision"),
        recall=th_data.get("recall"),
        f1=th_data.get("f1"),
        strategy=th_data["strategy"],
        feasible=bool(th_data["feasible"]),
        beta=th_data.get("beta"),
        min_precision=th_data.get("min_precision"),
        n_samples=int(th_data["n_samples"]),
        n_positive=int(th_data["n_positive"]),
        note=th_data.get("note"),
    )
    if frozen_selection.n_samples != len(data.y_val) or frozen_selection.n_positive != int(
        np.sum(data.y_val == ILLICIT_LABEL)
    ):
        raise ValueError(f"Frozen threshold.json population mismatch in {art_root}. {repro_hint}")

    applied_threshold, expected_th_source, expected_th_obj = _resolve_applied_threshold(
        frozen_selection
    )
    if "applied_threshold" in th_data and not _values_equal(
        th_data["applied_threshold"], applied_threshold
    ):
        raise ValueError(
            f"Frozen threshold.json applied_threshold mismatch in {art_root}. {repro_hint}"
        )
    if "threshold_source" in th_data and th_data["threshold_source"] != expected_th_source:
        raise ValueError(
            f"Frozen threshold.json threshold_source mismatch in {art_root}. {repro_hint}"
        )
    if "applied_objective" in th_data and th_data["applied_objective"] != expected_th_obj:
        raise ValueError(
            f"Frozen threshold.json applied_objective mismatch in {art_root}. {repro_hint}"
        )

    # Step 5-6: Verify saved predictions CSV alignment & live-vs-saved numerical parity.
    live_max_diff = _load_and_verify_saved_predictions(
        art_root / "validation_predictions.csv",
        data=data,
        live_probs=live_probs,
        applied_threshold=applied_threshold,
        atol=pred_atol,
    )

    ref_eval, selection, opt_eval = _evaluate_validation_predictions(
        data=data,
        model_name=model_name,
        val_probs=live_probs,
        seed=seed,
        frozen_selection=frozen_selection,
    )

    run = TabularExperimentRun(
        model_name=model_name,
        feature_set=data.feature_set,
        feature_dim=data.feature_dim,
        scaled=data.scaled,
        fit_scope=data.fit_scope,
        seed=seed,
        hyperparams=dict(cfg["hyperparams"]),
        train_duration_sec=float(cfg["train_duration_sec"]),
        threshold_selection=selection,
        reference_validation=ref_eval,
        optimized_validation=opt_eval,
        val_probabilities=live_probs,
        experiment_type=experiment_type,
        reload_max_abs_diff=live_max_diff,
        artifact_dir=str(art_root),
    )
    return run, trials


def run_controlled_ablation(
    x: np.ndarray,
    y: np.ndarray,
    time_steps: np.ndarray,
    tx_ids: np.ndarray,
    *,
    models: Sequence[TabularModelName] = IMPLEMENTED_TABULAR_MODELS,
    feature_sets: Sequence[FeatureSet] = ("local_only", "local_plus_aggregated"),
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
    seed: int = DEFAULT_SEED,
    fit_on: FitScope = "train_time",
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    config_path: str | Path | None = None,
    output_root: str | Path | None = None,
    save_figures: bool = False,
    write_comparison_csv: bool = True,
) -> list[TabularExperimentRun]:
    """Run controlled feature ablation keeping hyperparameters and seed fixed across feature sets."""
    data_cache: dict[tuple[FeatureSet, bool], TabularTrainValData] = {}
    for fs in feature_sets:
        for scale in (False, True):
            data_cache[(fs, scale)] = prepare_tabular_train_val_data(
                x,
                y,
                time_steps,
                tx_ids,
                feature_set=fs,
                scale=scale,
                fit_on=fit_on,
                train_end=train_end,
                val_end=val_end,
                test_end=test_end,
            )

    runs: list[TabularExperimentRun] = []
    for model_name in models:
        scale = requires_scaling(model_name)
        params = model_params.get(model_name) if model_params is not None else None
        target_sets: Sequence[FeatureSet] = (
            (feature_sets[0],) if model_name == "dummy" else feature_sets
        )
        for fs in target_sets:
            run_dir = (
                Path(output_root)
                / model_name
                / ("shared_reference" if model_name == "dummy" else fs)
                if output_root is not None
                else None
            )
            run = train_and_validate_tabular(
                data_cache[(fs, scale)],
                model_name,
                seed=seed,
                params=params,
                experiment_type="ablation",
                config_path=config_path,
                output_dir=run_dir,
                save_figures=save_figures,
            )
            runs.append(run)

    if output_root is not None and write_comparison_csv:
        _write_comparison_csv(runs, Path(output_root) / "ablation_comparison.csv")

    return runs


def tune_tabular_model(
    data: TabularTrainValData,
    model_name: TabularModelName,
    candidate_params: Sequence[Mapping[str, Any]],
    *,
    base_params: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    save_figures: bool = False,
) -> TabularTuningSummary:
    """Evaluate a small validation-only hyperparameter grid and select by Average Precision.

    When ``base_params`` is provided, each candidate is merged on top of ``base_params``
    so fixed non-tuned settings (such as MLP ``batch_size``) remain explicit and consistent.
    Raises ``ValueError`` if validation Average Precision is undefined for all
    candidates rather than arbitrarily selecting the first candidate.
    """
    if len(candidate_params) == 0:
        raise ValueError("candidate_params must contain at least one configuration.")

    base_dict = dict(base_params) if base_params is not None else {}
    trials: list[dict[str, Any]] = []
    best_idx: int | None = None
    best_ap = -math.inf
    best_merged: dict[str, Any] | None = None

    for idx, cand in enumerate(candidate_params):
        merged_params = {**base_dict, **dict(cand)}
        trial_run = train_and_validate_tabular(
            data,
            model_name,
            seed=seed,
            params=merged_params,
            experiment_type="tuned",
            config_path=config_path,
            output_dir=None,
            save_figures=False,
            verify_reload=False,
        )
        ap = trial_run.optimized_validation.metrics["average_precision"]
        trials.append(
            {
                "trial_index": idx,
                "candidate_params": _json_safe(dict(cand)),
                "resolved_hyperparams": _json_safe(trial_run.hyperparams),
                "average_precision": ap,
                "roc_auc": trial_run.optimized_validation.metrics["roc_auc"],
                "ref_f1": trial_run.reference_validation.metrics["f1"],
                "selected_threshold": trial_run.threshold_selection.threshold,
                "opt_precision": trial_run.optimized_validation.metrics["precision"],
                "opt_recall": trial_run.optimized_validation.metrics["recall"],
                "opt_f1": trial_run.optimized_validation.metrics["f1"],
                "opt_mcc": trial_run.optimized_validation.metrics["mcc"],
                "train_duration_sec": trial_run.train_duration_sec,
            }
        )
        if ap is not None and float(ap) > best_ap:
            best_ap = float(ap)
            best_idx = idx
            best_merged = merged_params

    if best_idx is None or best_merged is None:
        raise ValueError(
            f"Hyperparameter selection failed for {model_name!r} ({data.feature_set}): "
            "validation average_precision is undefined for all candidate configurations."
        )

    best_run = train_and_validate_tabular(
        data,
        model_name,
        seed=seed,
        params=best_merged,
        experiment_type="tuned",
        config_path=config_path,
        output_dir=output_dir,
        save_figures=save_figures,
        verify_reload=True,
    )

    if output_dir is not None:
        out_root = Path(output_dir)
        tuning_payload = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "model": model_name,
            "feature_set": data.feature_set,
            "seed": seed,
            "selection_metric": "average_precision",
            "base_params": _json_safe(base_dict),
            "best_trial_index": best_idx,
            "n_trials": len(trials),
            "trials": trials,
        }
        (out_root / "tuning_trials.json").write_text(
            json.dumps(tuning_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # Update config.json integrity manifest to include tuning_trials.json hash.
        cfg_file = out_root / "config.json"
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg_data["artifact_hashes"] = _compute_artifact_hashes(out_root, model_name)
        cfg_file.write_text(
            json.dumps(cfg_data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return TabularTuningSummary(
        model_name=model_name,
        feature_set=data.feature_set,
        selection_metric="average_precision",
        best_trial_index=best_idx,
        best_run=best_run,
        trials=trials,
    )


def _write_comparison_csv(runs: Sequence[TabularExperimentRun], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [run.summary_row() for run in runs]
    if not rows:
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return path


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "DEFAULT_PREDICTION_ATOL",
    "REFERENCE_THRESHOLD",
    "SUPPORTED_SELECTION_METRICS",
    "ExperimentType",
    "TabularExperimentRun",
    "TabularTrainValData",
    "TabularTuningSummary",
    "collect_runtime_environment",
    "is_tabular_model_implemented",
    "load_tabular_config",
    "load_validated_tabular_artifact",
    "prepare_tabular_train_val_data",
    "resolve_tabular_hyperparams",
    "run_controlled_ablation",
    "sha256_text_normalized",
    "train_and_validate_tabular",
    "tune_tabular_model",
    "verify_saved_model_reload",
]
