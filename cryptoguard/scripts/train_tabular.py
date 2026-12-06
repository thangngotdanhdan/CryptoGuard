"""Reproducible CLI runner for Milestone 2.2 tabular baselines and feature ablation.

Shares the exact configuration loader (``configs/tabular/baselines.yaml``),
model factory (``cryptoguard.models.tabular``), training utilities
(``cryptoguard.training.tabular_trainer``), and evaluation framework
(``cryptoguard.evaluation``) used by ``notebooks/02_tabular_baselines.ipynb``.

Shared Milestone 2 reports (``milestone_2_2_summary.json``, combined comparison
CSVs, and cross-model figures) are written directly under ``output_dir`` ONLY
for the complete canonical 5-model ``--mode all`` benchmark. Any partial model
subset, single-mode run (``--mode ablation`` or ``--mode tune``), or custom
configuration writes into an isolated ``partial_runs/<run_tag>/`` directory so
existing shared reports and canonical bundles are never overwritten.
Held-out test transactions (35-49) are never evaluated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from cryptoguard.data import (
    FeatureSet,
    build_labeled_temporal_masks,
    summarize_split,
)
from cryptoguard.evaluation import plot_roc_curves
from cryptoguard.models.tabular import (
    SUPPORTED_TABULAR_MODELS,
    TabularModelName,
    get_default_hyperparams,
    is_tabular_model_implemented,
    requires_scaling,
)
from cryptoguard.training.tabular_trainer import (
    ARTIFACT_SCHEMA_VERSION,
    TabularExperimentRun,
    TabularTrainValData,
    collect_runtime_environment,
    load_tabular_config,
    prepare_tabular_train_val_data,
    run_controlled_ablation,
    sha256_text_normalized,
    tune_tabular_model,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "tabular" / "baselines.yaml"
CANONICAL_BENCHMARK_NAME = "milestone_2_2_tabular_baselines"
CANONICAL_FEATURE_SETS: tuple[FeatureSet, ...] = ("local_only", "local_plus_aggregated")
CANONICAL_SPLIT_BOUNDARIES: tuple[int, int, int] = (29, 34, 49)
CANONICAL_SUBSTANTIVE_MODELS: frozenset[str] = frozenset(
    m for m in SUPPORTED_TABULAR_MODELS if m != "dummy"
)

_DISPLAY_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Reg.",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
}


def resolve_cli_models(
    requested_models: Sequence[str] | None,
    configured_models: Sequence[str],
) -> tuple[list[TabularModelName], list[str]]:
    """Validate and resolve CLI model selections before training or writing any artifacts.

    Rejects empty selections, duplicate model names, unknown model names, and
    explicitly requested unimplemented/reserved models.
    """
    if len(configured_models) == 0:
        raise ValueError("Configuration controlled_ablation.models must not be empty.")
    if len(set(configured_models)) != len(configured_models):
        raise ValueError(
            f"Configuration controlled_ablation.models contains duplicates: {list(configured_models)}"
        )

    if requested_models is None:
        selected = [m for m in configured_models if is_tabular_model_implemented(m)]
        skipped = [m for m in configured_models if not is_tabular_model_implemented(m)]
        if not selected:
            raise ValueError("No implemented tabular models are available to run.")
        return selected, skipped  # type: ignore[return-value]

    if len(requested_models) == 0:
        raise ValueError("--models must specify at least one model name.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in requested_models:
        if name in seen:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(
            f"Duplicate model name(s) in --models selection: {sorted(set(duplicates))}."
        )

    unknown = [m for m in requested_models if m not in SUPPORTED_TABULAR_MODELS]
    if unknown:
        raise ValueError(
            f"Unknown model name(s) in --models selection: {unknown}. "
            f"Supported models: {list(SUPPORTED_TABULAR_MODELS)}."
        )

    unimplemented = [m for m in requested_models if not is_tabular_model_implemented(m)]
    if unimplemented:
        raise NotImplementedError(
            f"Requested reserved unimplemented model(s): {unimplemented}. "
            "Implement their modules under src/cryptoguard/models/tabular/ before running them."
        )

    not_configured = [m for m in requested_models if m not in configured_models]
    if not_configured:
        raise ValueError(
            f"Requested model(s) not listed in controlled_ablation.models: {not_configured}."
        )

    return list(requested_models), []  # type: ignore[return-value]


def is_full_roster_run(
    selected_models: Sequence[str],
    configured_models: Sequence[str],
) -> bool:
    """Return True iff selected & configured models match the exact 5-model canonical roster."""
    if len(selected_models) != len(set(selected_models)):
        return False
    if len(configured_models) != len(set(configured_models)):
        return False
    canonical = set(SUPPORTED_TABULAR_MODELS)
    return set(selected_models) == canonical and set(configured_models) == canonical


def _canonicalize_value(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, list):
        return [_canonicalize_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items())}
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, np.bool_):
        return bool(val)
    return val


def _scientific_values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(
            _scientific_values_equal(a[k], b[k]) for k in a
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _scientific_values_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b


def normalize_scientific_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return the complete resolved scientific config, independent of operational options.

    Operational settings such as ``experiment.data_dir`` and ``experiment.output_dir``
    are excluded so output paths and figure-generation flags do not alter scientific identity.
    """
    exp_cfg = cfg.get("experiment", {}) or {}
    split_cfg = cfg.get("split", {}) or {}
    ablation_cfg = cfg.get("controlled_ablation", {}) or {}
    tuning_cfg = cfg.get("tuning", {}) or {}

    models = [str(m) for m in ablation_cfg.get("models", [])]
    ablation_hp_cfg = ablation_cfg.get("hyperparams", {}) or {}
    resolved_fixed: dict[str, Any] = {}
    for model_name in models:
        defaults = (
            get_default_hyperparams(model_name)  # type: ignore[arg-type]
            if model_name in SUPPORTED_TABULAR_MODELS
            else {}
        )
        merged = {**defaults, **dict(ablation_hp_cfg.get(model_name, {}) or {})}
        resolved_fixed[model_name] = _canonicalize_value(merged)

    base_params_cfg = tuning_cfg.get("base_params", {}) or {}
    candidates_cfg = tuning_cfg.get("candidates", {}) or {}
    resolved_base: dict[str, Any] = {}
    resolved_candidates: dict[str, list[dict[str, Any]]] = {}
    for model_name in sorted(candidates_cfg.keys()):
        defaults = (
            get_default_hyperparams(model_name)  # type: ignore[arg-type]
            if model_name in SUPPORTED_TABULAR_MODELS
            else {}
        )
        model_base = dict(base_params_cfg.get(model_name, {}) or {})
        resolved_base[model_name] = _canonicalize_value({**defaults, **model_base})
        resolved_candidates[model_name] = [
            _canonicalize_value({**defaults, **model_base, **dict(cand)})
            for cand in (candidates_cfg.get(model_name, []) or [])
        ]

    return {
        "experiment": {
            "name": str(exp_cfg.get("name", "")),
            "seed": int(exp_cfg["seed"]) if "seed" in exp_cfg else None,
            "fit_scope": exp_cfg.get("fit_scope"),
            "feature_sets": [str(fs) for fs in exp_cfg.get("feature_sets", [])],
        },
        "split": {
            "train_end": int(split_cfg["train_end"]) if "train_end" in split_cfg else None,
            "val_end": int(split_cfg["val_end"]) if "val_end" in split_cfg else None,
            "test_end": int(split_cfg["test_end"]) if "test_end" in split_cfg else None,
        },
        "preprocessing": {
            "fit_scope": exp_cfg.get("fit_scope"),
            "scaling_policy": {
                m: requires_scaling(m)  # type: ignore[arg-type]
                for m in models
                if m in SUPPORTED_TABULAR_MODELS
            },
        },
        "controlled_ablation": {
            "models": models,
            "hyperparams": resolved_fixed,
        },
        "tuning": {
            "selection_metric": tuning_cfg.get("selection_metric", "average_precision"),
            "threshold_objective": tuning_cfg.get("threshold_objective", "f1"),
            "base_params": resolved_base,
            "candidates": resolved_candidates,
        },
    }


def is_canonical_full_benchmark_run(
    *,
    cfg: Mapping[str, Any],
    mode: str,
    selected_models: Sequence[str],
    canonical_config_path: Path = DEFAULT_CONFIG,
) -> bool:
    """Return True iff the resolved scientific config, roster, and mode match the canonical benchmark.

    Always compares against the designated trusted canonical YAML (``canonical_config_path``),
    never treating a user-supplied configuration as its own reference. Operational options
    (output paths, data paths, figure flags) are ignored by scientific normalization.
    """
    if mode != "all":
        return False

    configured_models = list((cfg.get("controlled_ablation") or {}).get("models", []))
    if not is_full_roster_run(selected_models, configured_models):
        return False

    exp_cfg = cfg.get("experiment", {}) or {}
    split_cfg = cfg.get("split", {}) or {}
    if tuple(exp_cfg.get("feature_sets", [])) != CANONICAL_FEATURE_SETS:
        return False
    if (
        split_cfg.get("train_end"),
        split_cfg.get("val_end"),
        split_cfg.get("test_end"),
    ) != CANONICAL_SPLIT_BOUNDARIES:
        return False
    if str(exp_cfg.get("name", "")) != CANONICAL_BENCHMARK_NAME:
        return False

    tuning_candidates = (cfg.get("tuning") or {}).get("candidates") or {}
    if set(tuning_candidates.keys()) != CANONICAL_SUBSTANTIVE_MODELS:
        return False

    canonical_cfg = load_tabular_config(canonical_config_path)
    return _scientific_values_equal(
        normalize_scientific_config(cfg),
        normalize_scientific_config(canonical_cfg),
    )


def resolve_run_output_root(
    base_output_root: Path,
    *,
    is_canonical: bool,
    config_path: Path,
    mode: str,
    selected_models: Sequence[str],
) -> Path:
    """Return base_output_root for canonical full runs, or an isolated partial_runs/ path."""
    if is_canonical:
        return base_output_root
    cfg_hash = sha256_text_normalized(config_path)[:8]
    models_slug = "-".join(sorted(selected_models))
    safe_stem = "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in config_path.stem
    )
    run_tag = f"{safe_stem}_{mode}_{models_slug}_{cfg_hash}"
    return base_output_root / "partial_runs" / run_tag


def _sha256_binary_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _collect_dataset_checksums(data_dir: Path) -> dict[str, dict[str, Any]]:
    checksums: dict[str, dict[str, Any]] = {}
    for fname in (
        "elliptic_txs_classes.csv",
        "elliptic_txs_edgelist.csv",
        "elliptic_txs_features.csv",
    ):
        fpath = data_dir / fname
        if fpath.exists():
            checksums[fname] = {
                "size_bytes": fpath.stat().st_size,
                "sha256": _sha256_binary_file(fpath),
            }
    return checksums


def _collect_git_metadata(repo_dir: Path) -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else None
        except OSError:
            return None

    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status_out = _git("status", "--porcelain")
    dirty = bool(status_out) if status_out is not None else None
    return {"commit": head, "branch": branch, "dirty": dirty}


def _fmt(val: float | None, digits: int = 4) -> str:
    return "None" if val is None else f"{val:.{digits}f}"


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def _plot_ablation_bar(
    runs: Sequence[TabularExperimentRun],
    *,
    title: str,
    save_path: Path,
) -> None:
    substantive = [r for r in runs if r.model_name != "dummy"]
    if not substantive:
        return
    dummy_runs = [r for r in runs if r.model_name == "dummy"]
    dummy_ap = (
        dummy_runs[0].optimized_validation.metrics["average_precision"] if dummy_runs else None
    )

    by_key = {(r.model_name, r.feature_set): r for r in substantive}
    model_order = [
        m
        for m in ("logistic_regression", "random_forest", "xgboost", "mlp")
        if (m, "local_only") in by_key and (m, "local_plus_aggregated") in by_key
    ]
    if not model_order:
        return
    labels = [_DISPLAY_LABELS.get(m, m) for m in model_order]

    def _metric_or_nan(run: TabularExperimentRun, metric: str) -> float:
        val = run.optimized_validation.metrics.get(metric)
        return float("nan") if val is None else float(val)

    ap_93 = [_metric_or_nan(by_key[(m, "local_only")], "average_precision") for m in model_order]
    ap_165 = [
        _metric_or_nan(by_key[(m, "local_plus_aggregated")], "average_precision")
        for m in model_order
    ]
    roc_93 = [_metric_or_nan(by_key[(m, "local_only")], "roc_auc") for m in model_order]
    roc_165 = [_metric_or_nan(by_key[(m, "local_plus_aggregated")], "roc_auc") for m in model_order]
    f1_93 = [_metric_or_nan(by_key[(m, "local_only")], "f1") for m in model_order]
    f1_165 = [_metric_or_nan(by_key[(m, "local_plus_aggregated")], "f1") for m in model_order]

    x = np.arange(len(labels))
    width = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for ax, vals_93, vals_165, ylabel, subtitle in (
        (
            axes[0],
            ap_93,
            ap_165,
            "Validation Average Precision (AP)",
            "Average Precision (Primary)",
        ),
        (
            axes[1],
            roc_93,
            roc_165,
            "Validation ROC-AUC",
            "ROC-AUC",
        ),
        (axes[2], f1_93, f1_165, "Validation Illicit F1 (Opt. Threshold)", "Illicit F1-Score"),
    ):
        b1 = ax.bar(x - width / 2, vals_93, width, label="local_only (93)", color="#2563eb")
        b2 = ax.bar(
            x + width / 2,
            vals_165,
            width,
            label="local_plus_aggregated (165)",
            color="#0f766e",
        )
        if dummy_ap is not None and "Average Precision" in ylabel:
            ax.axhline(
                dummy_ap,
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                label=f"Dummy prior ({dummy_ap:.3f})",
            )
        elif "ROC-AUC" in ylabel:
            ax.axhline(
                0.5,
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                label="Random (0.500)",
            )
        ax.set_xticks(x, labels)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if math.isnan(h):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _plot_roc_comparison(
    runs: Sequence[TabularExperimentRun],
    *,
    y_val: np.ndarray,
    feature_set: FeatureSet,
    title: str,
    save_path: Path,
) -> None:
    curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    for run in runs:
        if run.model_name == "dummy" or run.feature_set == feature_set:
            lbl = _DISPLAY_LABELS.get(run.model_name, run.model_name)
            curves.append((lbl, y_val, run.val_probabilities))
    if not curves:
        return
    plot_roc_curves(
        curves,
        title=title,
        save_path=save_path,
        close=True,
    )


def _plot_temporal_comparison(
    runs: Sequence[TabularExperimentRun],
    *,
    feature_set: FeatureSet,
    metric: str,
    val_steps: Sequence[int],
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for run in runs:
        if run.model_name == "dummy" or run.feature_set != feature_set:
            continue
        rows = run.optimized_validation.temporal_metrics or []
        steps = [int(r["time_step"]) for r in rows]
        vals = [float("nan") if r[metric] is None else float(r[metric]) for r in rows]
        ax.plot(steps, vals, marker="o", linewidth=1.8, label=run.model_name)

    step_label = f"{min(val_steps)}–{max(val_steps)}" if val_steps else "Validation"
    ax.set_xlabel(f"Validation Time Step (Snapshots {step_label})")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(
        f"Validation Temporal {metric.upper()} Comparison ({feature_set})",
        fontsize=11,
        fontweight="bold",
    )
    if val_steps:
        ax.set_xticks(list(val_steps))
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Milestone 2.2 tabular baselines, controlled feature ablation, and tuning."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("ablation", "tune", "all"), default="all")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of implemented model names (defaults to all implemented models).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional base output directory override (defaults to config experiment.output_dir).",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Optional path to write a compact Git-trackable canonical benchmark manifest JSON.",
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    config_path = args.config if args.config.is_absolute() else (ROOT / args.config)
    if not config_path.exists() and args.config.exists():
        config_path = args.config.resolve()
    cfg = load_tabular_config(config_path)
    exp_cfg = cfg["experiment"]
    split_cfg = cfg["split"]
    seed = int(exp_cfg["seed"])
    fit_scope = exp_cfg["fit_scope"]
    train_end = int(split_cfg["train_end"])
    val_end = int(split_cfg["val_end"])
    test_end = int(split_cfg["test_end"])
    val_steps = list(range(train_end + 1, val_end + 1))

    raw_data_dir = Path(exp_cfg["data_dir"])
    data_dir = raw_data_dir if raw_data_dir.is_absolute() else (ROOT / raw_data_dir)
    if args.output_dir is not None:
        base_output_root = (
            args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
        )
    else:
        cfg_out = Path(exp_cfg["output_dir"])
        base_output_root = cfg_out if cfg_out.is_absolute() else (ROOT / cfg_out)
    save_figures = not args.no_figures

    configured_models: list[str] = list(cfg["controlled_ablation"]["models"])
    selected_models, skipped = resolve_cli_models(args.models, configured_models)
    if skipped:
        print(f"Skipping reserved unimplemented models (teammate-owned): {skipped}")

    feature_sets: list[FeatureSet] = list(exp_cfg["feature_sets"])
    publish_canonical = is_canonical_full_benchmark_run(
        cfg=cfg,
        mode=args.mode,
        selected_models=selected_models,
    )
    if args.write_manifest is not None and not publish_canonical:
        raise ValueError(
            "--write-manifest is only permitted when the full resolved scientific "
            "configuration, 5-model roster, and --mode all match the canonical benchmark."
        )

    output_root = resolve_run_output_root(
        base_output_root,
        is_canonical=publish_canonical,
        config_path=config_path,
        mode=args.mode,
        selected_models=selected_models,
    )
    if not publish_canonical:
        print(f"Partial/non-canonical run isolated under: {output_root}")

    from cryptoguard.data import load_elliptic

    dataset = load_elliptic(data_dir)
    masks = build_labeled_temporal_masks(
        dataset.time_step,
        dataset.y,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )
    split_summary = summarize_split(dataset.y, masks)
    print("=== DATASET INTEGRITY CHECK (VALIDATION-ONLY WORKFLOW) ===")
    print(json.dumps(split_summary, indent=2))

    if publish_canonical and (train_end, val_end, test_end) == (29, 34, 49):
        assert split_summary["train"]["labeled"] == 26_381
        assert split_summary["val"]["labeled"] == 3_513
        assert split_summary["test"]["labeled"] == 16_670

    runtime_env = collect_runtime_environment()
    dataset_checksums = _collect_dataset_checksums(data_dir)
    git_meta = _collect_git_metadata(ROOT.parent)
    summary_payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment_name": str(exp_cfg.get("name", "")),
        "mode": args.mode,
        "config_path": str(config_path),
        "config_sha256": sha256_text_normalized(config_path),
        "seed": seed,
        "fit_scope": fit_scope,
        "split_boundaries": {"train_end": train_end, "val_end": val_end, "test_end": test_end},
        "models_executed": selected_models,
        "publish_canonical_reports": publish_canonical,
        "git": git_meta,
        "dataset_checksums": dataset_checksums,
        "runtime_environment": runtime_env,
        "split_summary": split_summary,
        "test_set_evaluated": False,
    }

    ablation_runs: list[TabularExperimentRun] = []
    if args.mode in ("ablation", "all"):
        ablation_cfg = cfg["controlled_ablation"]
        ablation_dir = output_root / "ablation"
        print(f"\n=== RUNNING CONTROLLED FEATURE ABLATION ({selected_models}) ===")
        ablation_runs = run_controlled_ablation(
            dataset.x,
            dataset.y,
            dataset.time_step,
            dataset.tx_ids,
            models=selected_models,
            feature_sets=feature_sets,
            model_params=ablation_cfg["hyperparams"],
            seed=seed,
            fit_on=fit_scope,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            config_path=config_path,
            output_root=ablation_dir,
            save_figures=save_figures,
            write_comparison_csv=True,
        )
        ablation_rows = [r.summary_row() for r in ablation_runs]
        summary_payload["controlled_ablation"] = ablation_rows
        for row in ablation_rows:
            print(
                f"  [ablation] {row['model']:20s} | {row['feature_set']:22s} | "
                f"AP={_fmt(row['average_precision'], 6)} | AUC={_fmt(row['roc_auc'], 6)} | "
                f"F1@0.5={_fmt(row['ref_f1'])} | F1@opt={_fmt(row['f1'])} "
                f"(t={_fmt(row['selected_threshold'])}) | {row['train_duration_sec']:.2f}s"
            )

        if save_figures and publish_canonical:
            fig_root = ablation_dir / "figures"
            _plot_ablation_bar(
                ablation_runs,
                title=f"Controlled Feature Ablation (Fixed Hyperparameters, Seed={seed})",
                save_path=fig_root / "ablation_comparison.png",
            )
            for fs in feature_sets:
                _plot_roc_comparison(
                    ablation_runs,
                    y_val=dataset.y[masks.val_labeled],
                    feature_set=fs,
                    title=f"Validation ROC Curves — Controlled Ablation ({fs})",
                    save_path=fig_root / f"roc_comparison_{fs}.png",
                )
                _plot_temporal_comparison(
                    ablation_runs,
                    feature_set=fs,
                    metric="average_precision",
                    val_steps=val_steps,
                    save_path=fig_root / f"temporal_ap_{fs}.png",
                )
                _plot_temporal_comparison(
                    ablation_runs,
                    feature_set=fs,
                    metric="roc_auc",
                    val_steps=val_steps,
                    save_path=fig_root / f"temporal_roc_auc_{fs}.png",
                )

    tuned_runs: list[TabularExperimentRun] = []
    if args.mode in ("tune", "all"):
        tuning_cfg = cfg["tuning"]
        tuning_base_cfg = tuning_cfg.get("base_params", {})
        tuned_dir = output_root / "tuned"
        print(f"\n=== RUNNING LIMITED VALIDATION-ONLY TUNING ({selected_models}) ===")
        data_cache: dict[tuple[FeatureSet, bool], TabularTrainValData] = {}
        for fs in feature_sets:
            for scale in (False, True):
                data_cache[(fs, scale)] = prepare_tabular_train_val_data(
                    dataset.x,
                    dataset.y,
                    dataset.time_step,
                    dataset.tx_ids,
                    feature_set=fs,
                    scale=scale,
                    fit_on=fit_scope,
                    train_end=train_end,
                    val_end=val_end,
                    test_end=test_end,
                )

        all_trials: dict[str, dict[str, Any]] = {}
        for model_name_str, candidates in tuning_cfg["candidates"].items():
            model_name: TabularModelName = model_name_str  # type: ignore[assignment]
            if model_name not in selected_models:
                continue
            scale = requires_scaling(model_name)
            base_params = tuning_base_cfg.get(model_name)
            all_trials[model_name] = {}
            for fs in feature_sets:
                summary = tune_tabular_model(
                    data_cache[(fs, scale)],
                    model_name,
                    candidates,
                    base_params=base_params,
                    seed=seed,
                    config_path=config_path,
                    output_dir=tuned_dir / model_name / fs,
                    save_figures=save_figures,
                )
                tuned_runs.append(summary.best_run)
                all_trials[model_name][fs] = {
                    "base_params": base_params or {},
                    "best_trial_index": summary.best_trial_index,
                    "best_hyperparams": summary.best_run.hyperparams,
                    "trials": summary.trials,
                }
                row = summary.best_run.summary_row()
                print(
                    f"  [tuned]    {row['model']:20s} | {row['feature_set']:22s} | "
                    f"best_trial={summary.best_trial_index} | "
                    f"AP={_fmt(row['average_precision'], 6)} | AUC={_fmt(row['roc_auc'], 6)} | "
                    f"F1@opt={_fmt(row['f1'])} (t={_fmt(row['selected_threshold'])}) | "
                    f"{row['train_duration_sec']:.2f}s"
                )

        tuned_rows = [r.summary_row() for r in tuned_runs]
        summary_payload["tuned_models"] = tuned_rows
        summary_payload["tuning_trials"] = all_trials
        _write_csv(tuned_rows, tuned_dir / "tuned_comparison.csv")
        (tuned_dir / "all_tuning_trials.json").write_text(
            json.dumps(all_trials, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if publish_canonical and save_figures:
            fig_root = tuned_dir / "figures"
            _plot_ablation_bar(
                tuned_runs,
                title=(
                    f"Independently Tuned Validation Models "
                    f"(Selected by Validation AP, Seed={seed})"
                ),
                save_path=fig_root / "tuned_comparison.png",
            )
            for fs in feature_sets:
                _plot_roc_comparison(
                    tuned_runs,
                    y_val=data_cache[(fs, False)].y_val,
                    feature_set=fs,
                    title=f"Validation ROC Curves — Tuned Models ({fs})",
                    save_path=fig_root / f"roc_comparison_{fs}.png",
                )
                _plot_temporal_comparison(
                    tuned_runs,
                    feature_set=fs,
                    metric="average_precision",
                    val_steps=val_steps,
                    save_path=fig_root / f"temporal_ap_{fs}.png",
                )
                _plot_temporal_comparison(
                    tuned_runs,
                    feature_set=fs,
                    metric="roc_auc",
                    val_steps=val_steps,
                    save_path=fig_root / f"temporal_roc_auc_{fs}.png",
                )

    output_root.mkdir(parents=True, exist_ok=True)
    summary_name = "milestone_2_2_summary.json" if publish_canonical else "partial_run_summary.json"
    summary_path = output_root / summary_name
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved summary to {summary_path}")

    if args.write_manifest is not None:
        manifest_path = (
            args.write_manifest
            if args.write_manifest.is_absolute()
            else (ROOT / args.write_manifest)
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "benchmark_id": CANONICAL_BENCHMARK_NAME,
            "config_file": str(config_path.relative_to(ROOT)).replace("\\", "/")
            if config_path.is_relative_to(ROOT)
            else str(config_path),
            "config_sha256": summary_payload["config_sha256"],
            "git": git_meta,
            "seed": seed,
            "fit_scope": fit_scope,
            "split_boundaries": summary_payload["split_boundaries"],
            "split_summary": split_summary,
            "dataset_checksums": dataset_checksums,
            "runtime_environment": runtime_env,
            "test_set_evaluated": False,
            "counts": {
                "controlled_ablation_configs": len(ablation_runs),
                "tuned_winning_configs": len(tuned_runs),
                "tuning_trials_total": sum(
                    len(fs_entry["trials"])
                    for model_entry in summary_payload.get("tuning_trials", {}).values()
                    for fs_entry in model_entry.values()
                ),
                "final_model_bundles": len(ablation_runs) + len(tuned_runs),
            },
            "controlled_ablation": [
                {
                    **run.summary_row(),
                    "resolved_hyperparams": run.hyperparams,
                    "threshold_source": run.optimized_validation.threshold_source,
                    "threshold_objective": run.optimized_validation.threshold_objective,
                }
                for run in ablation_runs
            ],
            "tuned_models": [
                {
                    **run.summary_row(),
                    "resolved_hyperparams": run.hyperparams,
                    "threshold_source": run.optimized_validation.threshold_source,
                    "threshold_objective": run.optimized_validation.threshold_objective,
                }
                for run in tuned_runs
            ],
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved canonical benchmark manifest to {manifest_path}")


if __name__ == "__main__":
    main()
