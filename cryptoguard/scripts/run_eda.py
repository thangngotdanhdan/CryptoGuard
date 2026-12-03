"""Reproducible Milestone 1 dataset audit and EDA figure generator.

Computes verified dataset, graph topology, chronological split, and descriptive
temporal drift statistics using the canonical ``cryptoguard.data`` pipeline, and
saves curated publication-quality figures plus a JSON summary to
``reports/figures/``.

Descriptive full-dataset and held-out statistics are strictly separated from
training-only decisions; held-out statistics are never used for model selection,
feature engineering decisions, threshold selection, or hyperparameter tuning.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

from cryptoguard.data import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
    build_labeled_temporal_masks,
    load_elliptic,
    partition_graph_by_time,
    preprocess_graph_partitions,
    summarize_split,
)
from cryptoguard.graph.build_graph import build_graph

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "elliptic"
OUTPUT_DIR = ROOT / "reports" / "figures"


def _degree_summary(deg: np.ndarray) -> dict[str, float | int]:
    return {
        "min": int(np.min(deg)),
        "median": float(np.median(deg)),
        "mean": float(np.mean(deg)),
        "p90": float(np.percentile(deg, 90)),
        "p99": float(np.percentile(deg, 99)),
        "max": int(np.max(deg)),
        "zero_count": int(np.sum(deg == 0)),
    }


def _plot_temporal_nodes_edges(
    steps: np.ndarray,
    nodes_per_step: np.ndarray,
    edges_per_step: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, values, title, ylabel, color in (
        (
            axes[0],
            nodes_per_step,
            "Elliptic Transactions per Time Step (Snapshots 1–49)",
            "Transaction Nodes",
            "#2563eb",
        ),
        (
            axes[1],
            edges_per_step,
            "Directed Payment Edges per Time Step (Snapshots 1–49)",
            "Directed Edges",
            "#0f766e",
        ),
    ):
        ax.bar(steps, values, color=color, alpha=0.85, width=0.8)
        ax.axvline(29.5, color="#dc2626", linestyle="--", linewidth=1.4, label="Train/Val (29|30)")
        ax.axvline(34.5, color="#7c3aed", linestyle="--", linewidth=1.4, label="Val/Test (34|35)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=9)

    axes[1].set_xlabel("Time Step (Discrete Snapshot Index)")
    axes[1].set_xticks(range(1, 50, 2))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_class_distribution_over_time(
    steps: np.ndarray,
    unknown_per_step: np.ndarray,
    licit_per_step: np.ndarray,
    illicit_per_step: np.ndarray,
    illicit_rate_per_step: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.0), sharex=True)

    axes[0].bar(steps, unknown_per_step, label="Unknown (-1)", color="#94a3b8", width=0.8)
    axes[0].bar(
        steps,
        licit_per_step,
        bottom=unknown_per_step,
        label="Licit (0)",
        color="#2563eb",
        width=0.8,
    )
    axes[0].bar(
        steps,
        illicit_per_step,
        bottom=unknown_per_step + licit_per_step,
        label="Illicit (1)",
        color="#dc2626",
        width=0.8,
    )
    axes[0].axvline(29.5, color="#111827", linestyle="--", linewidth=1.2)
    axes[0].axvline(34.5, color="#111827", linestyle=":", linewidth=1.2)
    axes[0].set_title(
        "Class Composition per Time Step (Full Dataset)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_ylabel("Transactions")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(steps, illicit_rate_per_step * 100.0, marker="o", markersize=4, color="#dc2626")
    axes[1].axvline(29.5, color="#111827", linestyle="--", linewidth=1.2, label="Train/Val (29|30)")
    axes[1].axvline(34.5, color="#111827", linestyle=":", linewidth=1.2, label="Val/Test (34|35)")
    axes[1].set_title(
        "Illicit Share Among Labeled Transactions per Time Step (%)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_ylabel("Illicit Rate (%)")
    axes[1].set_xlabel("Time Step (Discrete Snapshot Index)")
    axes[1].set_xticks(range(1, 50, 2))
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_degree_distributions(
    in_deg: np.ndarray,
    out_deg: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, deg, title, color in (
        (axes[0], in_deg, "Directed In-Degree Distribution", "#2563eb"),
        (axes[1], out_deg, "Directed Out-Degree Distribution", "#0f766e"),
    ):
        vals, counts = np.unique(deg, return_counts=True)
        ax.scatter(vals + 1, counts, s=16, alpha=0.8, color=color)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Degree + 1 (log scale)")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Node Count (log scale)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_temporal_feature_drift(
    val_abs_mean: np.ndarray,
    test_abs_mean: np.ndarray,
    val_ks: np.ndarray,
    test_ks: np.ndarray,
    out_path: Path,
) -> None:
    feat_idx = np.arange(1, NUM_TOTAL_FEATURES + 1)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)

    axes[0].plot(feat_idx, val_abs_mean, label="Validation (30–34)", color="#2563eb", alpha=0.85)
    axes[0].plot(feat_idx, test_abs_mean, label="Test (35–49)", color="#dc2626", alpha=0.85)
    axes[0].axvline(
        NUM_LOCAL_FEATURES + 0.5,
        color="#111827",
        linestyle="--",
        linewidth=1.2,
        label="Local (1–93) | Aggregated (94–165)",
    )
    axes[0].set_title(
        "Descriptive Post-Scaling Mean Shift Relative to Training Window (|Mean|)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_ylabel("|Standardized Mean|")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.25)

    axes[1].plot(feat_idx, val_ks, label="Train vs. Val KS", color="#2563eb", alpha=0.85)
    axes[1].plot(feat_idx, test_ks, label="Train vs. Test KS", color="#dc2626", alpha=0.85)
    axes[1].axvline(NUM_LOCAL_FEATURES + 0.5, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_title(
        "Descriptive Two-Sample KS Drift Statistic vs. Training Window (1–29)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_ylabel("KS Statistic")
    axes[1].set_xlabel("Feature Index (1–93 Local, 94–165 Precomputed 1-Hop Aggregates)")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_elliptic(DATA_DIR)
    graph = build_graph(dataset)
    masks = build_labeled_temporal_masks(dataset.time_step, dataset.y)
    partitions = partition_graph_by_time(graph, masks)
    scaled_full = preprocess_graph_partitions(
        partitions,
        feature_set="local_plus_aggregated",
        fit_on="train_time",
    )

    num_nodes = int(dataset.x.shape[0])
    num_edges = len(dataset.src)
    edge_pairs = np.stack([dataset.src, dataset.dst], axis=1)
    unique_edges = len(np.unique(edge_pairs, axis=0))
    duplicate_edges = num_edges - unique_edges
    self_loops = int(np.sum(dataset.src == dataset.dst))

    directed_set = set(zip(dataset.src.tolist(), dataset.dst.tolist(), strict=True))
    mutual_reverse_edges = sum(1 for u, v in directed_set if (v, u) in directed_set) // 2

    in_deg = np.bincount(dataset.dst, minlength=num_nodes)
    out_deg = np.bincount(dataset.src, minlength=num_nodes)
    total_deg = in_deg + out_deg
    isolated_full = int(np.sum(total_deg == 0))

    steps = np.arange(1, 50, dtype=np.int64)
    edge_steps = dataset.time_step[dataset.src]
    nodes_per_step = np.array([int(np.sum(dataset.time_step == t)) for t in steps])
    edges_per_step = np.array([int(np.sum(edge_steps == t)) for t in steps])
    unknown_per_step = np.array(
        [int(np.sum((dataset.time_step == t) & (dataset.y == UNKNOWN_LABEL))) for t in steps]
    )
    licit_per_step = np.array(
        [int(np.sum((dataset.time_step == t) & (dataset.y == LICIT_LABEL))) for t in steps]
    )
    illicit_per_step = np.array(
        [int(np.sum((dataset.time_step == t) & (dataset.y == ILLICIT_LABEL))) for t in steps]
    )
    labeled_per_step = licit_per_step + illicit_per_step
    illicit_rate_per_step = np.divide(
        illicit_per_step,
        labeled_per_step,
        out=np.zeros_like(illicit_per_step, dtype=np.float64),
        where=labeled_per_step > 0,
    )

    # Descriptive post-scaling drift (train-only scaler; never used to select features/models)
    x_tr = scaled_full.train.x.numpy()
    x_va = scaled_full.val.x.numpy()
    x_te = scaled_full.test.x.numpy()

    tr_means = np.mean(x_tr, axis=0, dtype=np.float64)
    tr_stds = np.std(x_tr, axis=0, dtype=np.float64)
    va_means = np.mean(x_va, axis=0, dtype=np.float64)
    va_stds = np.std(x_va, axis=0, dtype=np.float64)
    te_means = np.mean(x_te, axis=0, dtype=np.float64)
    te_stds = np.std(x_te, axis=0, dtype=np.float64)

    val_ks = np.array([float(ks_2samp(x_tr[:, j], x_va[:, j]).statistic) for j in range(165)])
    test_ks = np.array([float(ks_2samp(x_tr[:, j], x_te[:, j]).statistic) for j in range(165)])

    raw_x = dataset.x
    train_raw_x = raw_x[masks.train_time]
    train_const_features = int(np.sum(np.std(train_raw_x, axis=0, dtype=np.float64) == 0.0))
    full_const_features = int(np.sum(np.std(raw_x, axis=0, dtype=np.float64) == 0.0))

    summary = {
        "dataset": {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "num_features_total": int(raw_x.shape[1]),
            "num_features_local": NUM_LOCAL_FEATURES,
            "num_features_aggregated": NUM_TOTAL_FEATURES - NUM_LOCAL_FEATURES,
            "num_time_steps": len(np.unique(dataset.time_step)),
            "min_time_step": int(np.min(dataset.time_step)),
            "max_time_step": int(np.max(dataset.time_step)),
            "unique_tx_ids": len(np.unique(dataset.tx_ids)),
            "missing_or_nonfinite_features": int(np.sum(~np.isfinite(raw_x))),
            "constant_features_full": full_const_features,
            "constant_features_train": train_const_features,
            "cross_timestep_edges": int(
                np.sum(dataset.time_step[dataset.src] != dataset.time_step[dataset.dst])
            ),
            "duplicate_directed_edges": int(duplicate_edges),
            "self_loops": self_loops,
            "mutual_reverse_edge_pairs": int(mutual_reverse_edges),
            "isolated_nodes_full": isolated_full,
        },
        "labels_full": {
            "illicit": int(np.sum(dataset.y == ILLICIT_LABEL)),
            "licit": int(np.sum(dataset.y == LICIT_LABEL)),
            "unknown": int(np.sum(dataset.y == UNKNOWN_LABEL)),
            "labeled": int(np.sum(dataset.y != UNKNOWN_LABEL)),
            "licit_to_illicit_ratio": float(
                np.sum(dataset.y == LICIT_LABEL) / np.sum(dataset.y == ILLICIT_LABEL)
            ),
        },
        "splits": summarize_split(dataset.y, masks),
        "partition_edges": {
            "train": int(partitions.train.num_edges),
            "val": int(partitions.val.num_edges),
            "test": int(partitions.test.num_edges),
        },
        "partition_isolated_nodes": {
            name: int(
                np.sum(
                    (
                        np.bincount(part.edge_index[0].numpy(), minlength=int(part.num_nodes))
                        + np.bincount(part.edge_index[1].numpy(), minlength=int(part.num_nodes))
                    )
                    == 0
                )
            )
            for name, part in (
                ("train", partitions.train),
                ("val", partitions.val),
                ("test", partitions.test),
            )
        },
        "degree_summary": {
            "in_degree": _degree_summary(in_deg),
            "out_degree": _degree_summary(out_deg),
        },
        "per_step_extrema": {
            "min_nodes_step": {
                "time_step": int(steps[int(np.argmin(nodes_per_step))]),
                "count": int(np.min(nodes_per_step)),
            },
            "max_nodes_step": {
                "time_step": int(steps[int(np.argmax(nodes_per_step))]),
                "count": int(np.max(nodes_per_step)),
            },
            "min_edges_step": {
                "time_step": int(steps[int(np.argmin(edges_per_step))]),
                "count": int(np.min(edges_per_step)),
            },
            "max_edges_step": {
                "time_step": int(steps[int(np.argmax(edges_per_step))]),
                "count": int(np.max(edges_per_step)),
            },
            "min_illicit_rate_step": {
                "time_step": int(steps[int(np.argmin(illicit_rate_per_step))]),
                "rate": float(np.min(illicit_rate_per_step)),
            },
            "max_illicit_rate_step": {
                "time_step": int(steps[int(np.argmax(illicit_rate_per_step))]),
                "rate": float(np.max(illicit_rate_per_step)),
            },
        },
        "descriptive_feature_drift_train_only_scaled": {
            "train_max_abs_mean": float(np.max(np.abs(tr_means))),
            "train_std_range": [float(np.min(tr_stds)), float(np.max(tr_stds))],
            "val_max_abs_mean": float(np.max(np.abs(va_means))),
            "val_median_abs_mean": float(np.median(np.abs(va_means))),
            "val_max_std": float(np.max(va_stds)),
            "test_max_abs_mean": float(np.max(np.abs(te_means))),
            "test_median_abs_mean": float(np.median(np.abs(te_means))),
            "test_max_std": float(np.max(te_stds)),
            "val_ks_median_local": float(np.median(val_ks[:NUM_LOCAL_FEATURES])),
            "val_ks_median_aggregated": float(np.median(val_ks[NUM_LOCAL_FEATURES:])),
            "val_ks_max": float(np.max(val_ks)),
            "test_ks_median_local": float(np.median(test_ks[:NUM_LOCAL_FEATURES])),
            "test_ks_median_aggregated": float(np.median(test_ks[NUM_LOCAL_FEATURES:])),
            "test_ks_max": float(np.max(test_ks)),
        },
    }

    _plot_temporal_nodes_edges(
        steps,
        nodes_per_step,
        edges_per_step,
        OUTPUT_DIR / "01_temporal_nodes_edges.png",
    )
    _plot_class_distribution_over_time(
        steps,
        unknown_per_step,
        licit_per_step,
        illicit_per_step,
        illicit_rate_per_step,
        OUTPUT_DIR / "02_class_distribution_over_time.png",
    )
    _plot_degree_distributions(in_deg, out_deg, OUTPUT_DIR / "03_degree_distributions.png")
    _plot_temporal_feature_drift(
        np.abs(va_means),
        np.abs(te_means),
        val_ks,
        test_ks,
        OUTPUT_DIR / "04_temporal_feature_drift.png",
    )

    summary_path = OUTPUT_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved 4 EDA figures and summary to {OUTPUT_DIR}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
