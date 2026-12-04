"""Reproducible CLI runner for Milestone 2.2 tabular baselines and feature ablation.

Shares the exact configuration loader (``configs/tabular/baselines.yaml``),
model factory (``cryptoguard.models.tabular``), training utilities
(``cryptoguard.training.tabular_trainer``), and evaluation framework
(``cryptoguard.evaluation``) used by ``notebooks/02_tabular_baselines.ipynb``.

Runs only currently implemented tabular models by default (``dummy``,
``logistic_regression``, ``xgboost``) without overwriting reserved teammate
model artifacts (``random_forest``, ``mlp``) or combined 5-model summary tables.
Held-out test transactions (35-49) are never evaluated.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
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
    is_tabular_model_implemented,
    requires_scaling,
)
from cryptoguard.training.tabular_trainer import (
    TabularExperimentRun,
    TabularTrainValData,
    load_tabular_config,
    prepare_tabular_train_val_data,
    run_controlled_ablation,
    tune_tabular_model,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "tabular" / "baselines.yaml"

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
    """Return True iff selected_models matches the exact configured roster without duplicates."""
    if len(selected_models) != len(set(selected_models)):
        return False
    if len(configured_models) != len(set(configured_models)):
        return False
    return set(selected_models) == set(configured_models)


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

    ap_93 = [
        by_key[(m, "local_only")].optimized_validation.metrics["average_precision"] or 0.0
        for m in model_order
    ]
    ap_165 = [
        by_key[(m, "local_plus_aggregated")].optimized_validation.metrics["average_precision"]
        or 0.0
        for m in model_order
    ]
    roc_93 = [
        by_key[(m, "local_only")].optimized_validation.metrics["roc_auc"] or 0.0
        for m in model_order
    ]
    roc_165 = [
        by_key[(m, "local_plus_aggregated")].optimized_validation.metrics["roc_auc"] or 0.0
        for m in model_order
    ]
    f1_93 = [
        by_key[(m, "local_only")].optimized_validation.metrics["f1"] or 0.0 for m in model_order
    ]
    f1_165 = [
        by_key[(m, "local_plus_aggregated")].optimized_validation.metrics["f1"] or 0.0
        for m in model_order
    ]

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
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_tabular_config(args.config)
    exp_cfg = cfg["experiment"]
    split_cfg = cfg["split"]
    seed = int(exp_cfg["seed"])
    fit_scope = exp_cfg["fit_scope"]
    train_end = int(split_cfg["train_end"])
    val_end = int(split_cfg["val_end"])
    test_end = int(split_cfg["test_end"])
    val_steps = list(range(train_end + 1, val_end + 1))

    data_dir = ROOT / exp_cfg["data_dir"]
    output_root = ROOT / exp_cfg["output_dir"]
    save_figures = not args.no_figures

    configured_models: list[str] = list(cfg["controlled_ablation"]["models"])
    selected_models, skipped = resolve_cli_models(args.models, configured_models)
    if skipped:
        print(f"Skipping reserved unimplemented models (teammate-owned): {skipped}")

    publish_combined = is_full_roster_run(selected_models, configured_models)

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

    if (train_end, val_end, test_end) == (29, 34, 49):
        assert split_summary["train"]["labeled"] == 26_381
        assert split_summary["val"]["labeled"] == 3_513
        assert split_summary["test"]["labeled"] == 16_670

    feature_sets: list[FeatureSet] = list(exp_cfg["feature_sets"])
    summary_payload: dict[str, Any] = {
        "seed": seed,
        "fit_scope": fit_scope,
        "split_boundaries": {"train_end": train_end, "val_end": val_end, "test_end": test_end},
        "models_executed": selected_models,
        "publish_combined_roster": publish_combined,
        "split_summary": split_summary,
        "test_set_evaluated": False,
    }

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
            config_path=args.config,
            output_root=ablation_dir,
            save_figures=save_figures,
            write_comparison_csv=publish_combined,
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

        if save_figures and publish_combined:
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

    if args.mode in ("tune", "all"):
        tuning_cfg = cfg["tuning"]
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

        tuned_runs: list[TabularExperimentRun] = []
        all_trials: dict[str, dict[str, Any]] = {}
        for model_name_str, candidates in tuning_cfg["candidates"].items():
            model_name: TabularModelName = model_name_str  # type: ignore[assignment]
            if model_name not in selected_models:
                continue
            scale = requires_scaling(model_name)
            all_trials[model_name] = {}
            for fs in feature_sets:
                summary = tune_tabular_model(
                    data_cache[(fs, scale)],
                    model_name,
                    candidates,
                    seed=seed,
                    config_path=args.config,
                    output_dir=tuned_dir / model_name / fs,
                    save_figures=save_figures,
                )
                tuned_runs.append(summary.best_run)
                all_trials[model_name][fs] = {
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
        if publish_combined:
            _write_csv(tuned_rows, tuned_dir / "tuned_comparison.csv")
            (tuned_dir / "all_tuning_trials.json").write_text(
                json.dumps(all_trials, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if save_figures:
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
    summary_name = (
        "milestone_2_2_summary.json" if publish_combined else "implemented_models_summary.json"
    )
    summary_path = output_root / summary_name
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
