"""Resumable tabular baseline trainer for Elliptic++ transaction & address tasks (M4.2).

Reuses CryptoGuard's existing tabular model builders (``logistic_regression``,
``random_forest``, ``xgboost``, ``mlp``), train-only preprocessing, and evaluation
framework while enforcing:
- Separate transaction (chronological 1-29 / 30-34) and address (Protocol A
  ``first_appearance_cohort``) pipelines with independent input dimensions.
- Strict held-out protection: time steps 35-49 are never scored or tuned against.
- Model-appropriate missing-value handling (train-fitted median for LR/MLP/RF;
  native NaN handling for XGBoost) fitted strictly on training rows.
- Full SHA-256 provenance manifests, reload parity verification, and resumability.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from cryptoguard.data.elliptic_pp.feature_sets import (
    extract_address_released_static_55,
    select_transaction_feature_set,
)
from cryptoguard.data.elliptic_pp.historical_topology import (
    extract_first_appearance_topology_features,
)
from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset
from cryptoguard.data.elliptic_pp.splits import (
    MissingValueStrategy,
    build_address_split,
    build_transaction_split,
    preprocess_node_features,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.models.tabular import (
    DEFAULT_SEED,
    TabularModelName,
    build_tabular_model,
    extract_illicit_probabilities,
    get_default_hyperparams,
    load_tabular_model,
    requires_scaling,
    save_tabular_model,
)

TaskType = Literal["transaction", "address"]

# Track A controlled-ablation baseline hyperparameters (seed=42, no tuning)
DEFAULT_M42_MODELS: tuple[TabularModelName, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
)

# Model-appropriate missing-value strategies (Section 5)
MODEL_MISSING_STRATEGY: dict[TabularModelName, MissingValueStrategy] = {
    "logistic_regression": "train_median",
    "mlp": "train_median",
    "random_forest": "train_median",
    "xgboost": "native",
}

SCHEMA_VERSION = "4.2.0"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


@dataclass(frozen=True)
class RunSpec:
    """Single planned or executed tabular baseline run in Milestone 4.2."""

    run_id: str
    task: TaskType
    feature_set: str
    model_name: TabularModelName
    seed: int
    execution_status: Literal["new", "reused_track_a", "blocked_permission", "deferred"]
    output_subdir: str
    notes: str = ""


@dataclass(frozen=True)
class EllipticPPTabularResult:
    """Verified validation outcome of one completed Elliptic++ tabular run."""

    run_id: str
    task: TaskType
    feature_set: str
    model_name: TabularModelName
    feature_dim: int
    seed: int
    n_train_labeled: int
    n_val_labeled: int
    val_prevalence: float
    val_ap: float
    val_roc_auc: float
    val_f1_05: float
    val_threshold_opt: float
    val_f1_opt: float
    val_prec_opt: float
    val_rec_opt: float
    val_mcc_opt: float | None
    val_balanced_acc_opt: float
    train_duration_sec: float
    inference_duration_sec: float
    peak_cpu_rss_mb: float | None
    reload_max_abs_diff: float
    artifact_dir: str

    def to_row(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "feature_set": self.feature_set,
            "model": self.model_name,
            "feature_dim": self.feature_dim,
            "seed": self.seed,
            "n_train_labeled": self.n_train_labeled,
            "n_val_labeled": self.n_val_labeled,
            "val_prevalence": self.val_prevalence,
            "val_ap": self.val_ap,
            "val_roc_auc": self.val_roc_auc,
            "val_f1_05": self.val_f1_05,
            "val_threshold_opt": self.val_threshold_opt,
            "val_f1_opt": self.val_f1_opt,
            "val_prec_opt": self.val_prec_opt,
            "val_rec_opt": self.val_rec_opt,
            "val_mcc_opt": self.val_mcc_opt,
            "val_balanced_acc_opt": self.val_balanced_acc_opt,
            "train_duration_sec": self.train_duration_sec,
            "inference_duration_sec": self.inference_duration_sec,
            "peak_cpu_rss_mb": self.peak_cpu_rss_mb,
            "reload_max_abs_diff": self.reload_max_abs_diff,
            "artifact_dir": self.artifact_dir,
        }


def build_m42_experiment_manifest(
    *,
    permission_resolved: bool,
    seed: int = DEFAULT_SEED,
) -> list[RunSpec]:
    """Construct the canonical Milestone 4.2 manifest (8 reused Track A + <=16 new runs)."""
    specs: list[RunSpec] = []
    # 8 reused Track A runs (T1=93, T2=165)
    for fs_name, ta_fs in [
        ("tx_original_local_93", "local_only"),
        ("tx_original_full_165", "local_plus_aggregated"),
    ]:
        for model_name in DEFAULT_M42_MODELS:
            specs.append(
                RunSpec(
                    run_id=f"tx_{fs_name}_{model_name}_seed{seed}",
                    task="transaction",
                    feature_set=fs_name,
                    model_name=model_name,
                    seed=seed,
                    execution_status="reused_track_a",
                    output_subdir=f"experiments/tabular/ablation/{model_name}/{ta_fs}",
                    notes="Verified bit-identical feature/ID/scaler reuse from frozen Track A.",
                )
            )

    new_status: Literal["new", "blocked_permission"] = (
        "new" if permission_resolved else "blocked_permission"
    )
    new_note = (
        "Scheduled Milestone 4.2 run."
        if permission_resolved
        else (
            "Real-data Elliptic++ training BLOCKED pending documented affirmative dataset "
            "permission basis (pipeline verified on synthetic fixtures)."
        )
    )
    for task, fs_name in [
        ("transaction", "tx_extended_dedup_181"),
        ("transaction", "tx_provenance_restricted_18"),
        ("address", "address_released_static_55"),
        ("address", "address_historical_topology"),
    ]:
        for model_name in DEFAULT_M42_MODELS:
            specs.append(
                RunSpec(
                    run_id=f"{task}_{fs_name}_{model_name}_seed{seed}",
                    task=task,  # type: ignore[arg-type]
                    feature_set=fs_name,
                    model_name=model_name,
                    seed=seed,
                    execution_status=new_status,
                    output_subdir=f"experiments/elliptic_pp/tabular/{task}/{fs_name}/{model_name}",
                    notes=new_note,
                )
            )
    return specs


def _extract_task_arrays(
    dataset: EllipticPlusPlusDataset,
    *,
    task: TaskType,
    feature_set: str,
    train_end: int,
    val_end: int,
    test_end: int,
) -> dict[str, Any]:
    """Prepare raw feature matrix, labels, IDs, time steps, and strictly isolated train/val masks."""
    if task == "transaction":
        tx_masks = build_transaction_split(
            dataset.transactions,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )
        sel = select_transaction_feature_set(
            dataset.transactions,
            feature_set,  # type: ignore[arg-type]
        )
        return {
            "x_raw": sel.x,
            "feature_names": sel.feature_names,
            "excluded_columns": sel.excluded_columns,
            "provenance_status": sel.provenance_status,
            "notes": sel.notes,
            "y": dataset.transactions.y.astype(np.int64, copy=False),
            "entity_ids": dataset.transactions.tx_ids,
            "time_step": dataset.transactions.time_step.astype(np.int64, copy=False),
            "fit_mask": tx_masks.train_time,
            "train_labeled": tx_masks.train_labeled,
            "val_labeled": tx_masks.val_labeled,
            "split_protocol": f"chronological_tx_train1-{train_end}_val{train_end + 1}-{val_end}",
        }

    if task == "address":
        addr_split = build_address_split(
            dataset.addresses,
            dataset.address_time,
            protocol="first_appearance_cohort",
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )
        if feature_set == "address_released_static_55":
            sel = extract_address_released_static_55(
                dataset.addresses,
                dataset.address_time,
                verify_static_consistency=True,
            )
            x_raw = sel.x
            feat_names = sel.feature_names
            excl = sel.excluded_columns
            prov = sel.provenance_status
            notes = sel.notes
        elif feature_set == "address_historical_topology":
            topo = extract_first_appearance_topology_features(dataset)
            x_raw = topo.x
            feat_names = topo.feature_names
            excl = ()
            prov = f"step_close_cutoff_topology_only ({topo.cutoff_policy})"
            notes = (
                f"A2: 19 topology-derived features at first-appearance step close "
                f"(active={len(topo.active_feature_names)}, "
                f"constant_at_first_appearance={len(topo.constant_feature_names)})."
            )
        else:
            raise ValueError(f"Unsupported address feature_set: {feature_set!r}")

        return {
            "x_raw": x_raw,
            "feature_names": feat_names,
            "excluded_columns": excl,
            "provenance_status": prov,
            "notes": notes,
            "y": dataset.addresses.y.astype(np.int64, copy=False),
            "entity_ids": dataset.addresses.addresses,
            "time_step": dataset.addresses.first_seen_step.astype(np.int64, copy=False),
            "fit_mask": addr_split.masks.train_time,
            "train_labeled": addr_split.masks.train_labeled,
            "val_labeled": addr_split.masks.val_labeled,
            "split_protocol": (
                f"protocol_a_first_appearance_train1-{train_end}_val{train_end + 1}-{val_end}"
            ),
        }

    raise ValueError(f"Unsupported task: {task!r}")


def run_single_elliptic_pp_tabular_experiment(
    dataset: EllipticPlusPlusDataset,
    *,
    task: TaskType,
    feature_set: str,
    model_name: TabularModelName,
    output_dir: str | Path,
    seed: int = DEFAULT_SEED,
    hyperparams: Mapping[str, Any] | None = None,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    skip_if_complete: bool = True,
    dataset_manifest_sha256: str = "NOT RECORDED",
) -> EllipticPPTabularResult:
    """Train, validate, serialize, and reload-verify one Elliptic++ tabular baseline.

    Strictly excludes held-out partition (``> val_end``) from preprocessing, training,
    inference, and threshold selection.
    """
    out_path = Path(output_dir)
    run_id = f"{task}_{feature_set}_{model_name}_seed{seed}"

    # Resumable skip check
    metrics_file = out_path / "validation_metrics.json"
    cfg_file = out_path / "config.json"
    if skip_if_complete and metrics_file.exists() and cfg_file.exists():
        saved_m = json.loads(metrics_file.read_text(encoding="utf-8"))
        saved_c = json.loads(cfg_file.read_text(encoding="utf-8"))
        if saved_c.get("schema_version") == SCHEMA_VERSION and saved_c.get("run_id") == run_id:
            ref_m = saved_m["reference_threshold_0_5"]["metrics"]
            opt_b = saved_m["optimized_threshold_validation_in_sample"]
            opt_m = opt_b["metrics"]
            return EllipticPPTabularResult(
                run_id=run_id,
                task=task,
                feature_set=feature_set,
                model_name=model_name,
                feature_dim=int(saved_c["feature_dim"]),
                seed=seed,
                n_train_labeled=int(saved_c["cohort"]["n_train_labeled"]),
                n_val_labeled=int(saved_c["cohort"]["n_val_labeled"]),
                val_prevalence=float(saved_m["reference_threshold_0_5"]["illicit_prevalence"]),
                val_ap=float(ref_m["average_precision"]),
                val_roc_auc=float(ref_m["roc_auc"]),
                val_f1_05=float(ref_m["f1"]),
                val_threshold_opt=float(opt_b["threshold"]),
                val_f1_opt=float(opt_m["f1"]),
                val_prec_opt=float(opt_m["precision"]),
                val_rec_opt=float(opt_m["recall"]),
                val_mcc_opt=opt_m["mcc"],
                val_balanced_acc_opt=float(opt_m["balanced_accuracy"]),
                train_duration_sec=float(saved_m["train_duration_sec"]),
                inference_duration_sec=float(saved_m["inference_duration_sec"]),
                peak_cpu_rss_mb=saved_m.get("peak_cpu_rss_mb"),
                reload_max_abs_diff=float(saved_m["reload_max_abs_diff"]),
                artifact_dir=str(out_path),
            )

    out_path.mkdir(parents=True, exist_ok=True)
    bundle = _extract_task_arrays(
        dataset,
        task=task,
        feature_set=feature_set,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )

    scale = requires_scaling(model_name)
    miss_strategy = MODEL_MISSING_STRATEGY[model_name]

    # Physically slice to train_time + val_labeled ONLY — held-out test rows never enter preprocessing!
    allowed_mask = bundle["fit_mask"] | bundle["val_labeled"]
    allowed_idx = np.flatnonzero(allowed_mask)
    fit_in_allowed = bundle["fit_mask"][allowed_idx]
    train_lab_in_allowed = bundle["train_labeled"][allowed_idx]
    val_lab_in_allowed = bundle["val_labeled"][allowed_idx]

    prep = preprocess_node_features(
        bundle["x_raw"][allowed_idx],
        bundle["feature_names"],
        fit_mask=fit_in_allowed,
        node_type=task,
        scale=scale,
        missing_strategy=miss_strategy,
    )

    x_train = prep.x[train_lab_in_allowed]
    y_train = bundle["y"][allowed_idx][train_lab_in_allowed]
    x_val = prep.x[val_lab_in_allowed]
    y_val = bundle["y"][allowed_idx][val_lab_in_allowed]
    val_ids = bundle["entity_ids"][allowed_idx][val_lab_in_allowed]
    val_ts = bundle["time_step"][allowed_idx][val_lab_in_allowed]

    eff_params = get_default_hyperparams(model_name)
    if hyperparams is not None:
        eff_params.update(dict(hyperparams))
    model = build_tabular_model(model_name, seed=seed, params=eff_params)

    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_probs = extract_illicit_probabilities(model, x_val)
    infer_sec = time.perf_counter() - t1

    # Save checkpoint & verify exact reload parity
    ckpt_path = save_tabular_model(model, model_name, out_path)
    reloaded = load_tabular_model(ckpt_path, model_name)
    val_probs_reloaded = extract_illicit_probabilities(reloaded, x_val)
    reload_diff = float(np.max(np.abs(val_probs - val_probs_reloaded)))

    # Save fitted preprocessing artifact
    import joblib

    prep_path = out_path / "preprocessing.joblib"
    joblib.dump(
        {
            "scaler": prep.scaler,
            "imputed_columns": prep.imputed_columns,
            "constant_columns_in_fit": prep.constant_columns_in_fit,
            "feature_names": prep.feature_names,
            "scaled": prep.scaled,
            "missing_strategy": prep.missing_strategy,
        },
        prep_path,
    )

    # Validation metrics at fixed 0.5 and selection-conditioned validation-optimal F1 threshold
    ref_eval = compute_metrics(y_val, val_probs, threshold=0.5, include_ranking=False)
    sel_thr = select_threshold(y_val, val_probs, objective="f1")
    opt_thresh = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
    opt_eval = compute_metrics(y_val, val_probs, threshold=opt_thresh, include_ranking=False)
    y_pred_opt = (val_probs >= opt_thresh).astype(np.int64)

    # Export artifacts
    feat_names_path = out_path / "feature_names.json"
    feat_names_path.write_text(json.dumps(list(prep.feature_names), indent=2), encoding="utf-8")

    pred_path = out_path / "validation_predictions.csv"
    pd.DataFrame(
        {
            "entity_id": val_ids,
            "time_step": val_ts,
            "y_true": y_val,
            "y_prob": val_probs,
            "y_pred": y_pred_opt,
        }
    ).to_csv(pred_path, index=False)

    thresh_path = out_path / "threshold.json"
    thresh_path.write_text(
        json.dumps(
            {
                "threshold": opt_thresh,
                "objective": "f1",
                "source": "validation_in_sample_selection_conditioned",
                "feasible": bool(sel_thr.feasible),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    history: dict[str, Any] = {"available": False, "reason": "non_iterative_model"}
    if hasattr(model, "loss_curve_"):
        history = {
            "available": True,
            "n_iter": int(getattr(model, "n_iter_", len(model.loss_curve_))),
            "loss_curve": [float(v) for v in model.loss_curve_],
        }
    (out_path / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    peak_rss = _peak_rss_mb()
    val_metrics_payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "task": task,
        "feature_set": feature_set,
        "model": model_name,
        "seed": seed,
        "test_set_evaluated": False,
        "train_duration_sec": train_sec,
        "inference_duration_sec": infer_sec,
        "peak_cpu_rss_mb": peak_rss,
        "peak_gpu_mb": None,
        "reload_max_abs_diff": reload_diff,
        "reference_threshold_0_5": ref_eval,
        "optimized_threshold_validation_in_sample": {
            "selection_conditioned": True,
            "threshold": opt_thresh,
            **opt_eval,
        },
    }
    metrics_file.write_text(json.dumps(val_metrics_payload, indent=2), encoding="utf-8")

    split_sig = _sha256_bytes(
        (
            f"{bundle['split_protocol']}|train={int(np.sum(bundle['train_labeled']))}|"
            f"val={int(np.sum(bundle['val_labeled']))}"
        ).encode()
    )
    config_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "task": task,
        "feature_set": feature_set,
        "feature_dim": int(x_train.shape[1]),
        "provenance_status": bundle["provenance_status"],
        "notes": bundle["notes"],
        "model": model_name,
        "seed": seed,
        "hyperparams": eff_params,
        "preprocessing": {
            "scaled": scale,
            "missing_strategy": miss_strategy,
            "fit_sample_count": prep.fit_sample_count,
            "imputed_columns": prep.imputed_columns,
            "constant_columns_in_fit": list(prep.constant_columns_in_fit),
        },
        "cohort": {
            "split_protocol": bundle["split_protocol"],
            "n_train_labeled": len(y_train),
            "n_val_labeled": len(y_val),
            "val_illicit_count": int(np.sum(y_val == 1)),
            "val_licit_count": int(np.sum(y_val == 0)),
        },
        "test_set_evaluated": False,
        "artifact_hashes": {
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "feature_names_sha256": _sha256_file(feat_names_path),
            "split_membership_sha256": split_sig,
            "preprocessing_sha256": _sha256_file(prep_path),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "validation_predictions_sha256": _sha256_file(pred_path),
        },
    }
    cfg_file.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    return EllipticPPTabularResult(
        run_id=run_id,
        task=task,
        feature_set=feature_set,
        model_name=model_name,
        feature_dim=int(x_train.shape[1]),
        seed=seed,
        n_train_labeled=len(y_train),
        n_val_labeled=len(y_val),
        val_prevalence=float(ref_eval["illicit_prevalence"]),
        val_ap=float(ref_eval["metrics"]["average_precision"]),
        val_roc_auc=float(ref_eval["metrics"]["roc_auc"]),
        val_f1_05=float(ref_eval["metrics"]["f1"]),
        val_threshold_opt=opt_thresh,
        val_f1_opt=float(opt_eval["metrics"]["f1"]),
        val_prec_opt=float(opt_eval["metrics"]["precision"]),
        val_rec_opt=float(opt_eval["metrics"]["recall"]),
        val_mcc_opt=opt_eval["metrics"]["mcc"],
        val_balanced_acc_opt=float(opt_eval["metrics"]["balanced_accuracy"]),
        train_duration_sec=train_sec,
        inference_duration_sec=infer_sec,
        peak_cpu_rss_mb=peak_rss,
        reload_max_abs_diff=reload_diff,
        artifact_dir=str(out_path),
    )


__all__ = [
    "DEFAULT_M42_MODELS",
    "MODEL_MISSING_STRATEGY",
    "SCHEMA_VERSION",
    "EllipticPPTabularResult",
    "RunSpec",
    "TaskType",
    "build_m42_experiment_manifest",
    "run_single_elliptic_pp_tabular_experiment",
]
