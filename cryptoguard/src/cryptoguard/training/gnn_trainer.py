"""Model-agnostic full-batch GNN training and validation infrastructure.

Designed for Milestone 3 Euclidean GNN baselines (GCN in Milestone 3.1; extensible
to GraphSAGE and GAT in Milestone 3.2+). Reuses Milestone 1 isolated graph partitions
and train-only scaling alongside the Milestone 2.1 shared evaluation framework,
strictly excluding held-out test transactions (time steps 35-49).
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import random
import time
import tracemalloc
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cryptoguard.data.validation import ILLICIT_LABEL, LICIT_LABEL, UNKNOWN_LABEL
from cryptoguard.evaluation.evaluator import (
    EvaluationResult,
    evaluate,
    export_predictions_csv,
    export_temporal_metrics_csv,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import ThresholdSelectionResult, select_threshold
from cryptoguard.graph.transforms import EdgeDirectionPolicy, GNNTrainValData
from cryptoguard.models.gnn import (
    GNNModelName,
    build_gnn_model,
    build_gnn_optimizer_param_groups,
    count_model_parameters,
    resolve_gnn_model_params,
)
from cryptoguard.training.tabular_trainer import (
    DEFAULT_PREDICTION_ATOL,
    REFERENCE_THRESHOLD,
    _resolve_applied_threshold,
    collect_runtime_environment,
    sha256_text_normalized,
)

GNN_ARTIFACT_SCHEMA_VERSION = "3.1.0"
DEFAULT_GNN_SEED = 42


@dataclass(frozen=True)
class GNNTrainingConfig:
    """Training, optimization, and early-stopping hyperparameters for full-batch GNN runs."""

    lr: float = 0.001
    weight_decay: float = 0.0005
    max_epochs: int = 200
    patience: int = 20
    pos_weight: str | float = "none"
    seed: int = DEFAULT_GNN_SEED
    device: str = "auto"

    def validate(self) -> None:
        if self.lr <= 0.0:
            raise ValueError(f"lr must be positive, got {self.lr}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {self.weight_decay}.")
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}.")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}.")
        if isinstance(self.pos_weight, str):
            if self.pos_weight not in ("none", "auto"):
                raise ValueError(
                    f"pos_weight string must be 'none' or 'auto', got {self.pos_weight!r}."
                )
        elif isinstance(self.pos_weight, (int, float)) and not isinstance(self.pos_weight, bool):
            if float(self.pos_weight) <= 0.0 or not math.isfinite(float(self.pos_weight)):
                raise ValueError(
                    f"Numeric pos_weight must be finite and > 0, got {self.pos_weight}."
                )
        else:
            raise TypeError(f"Unsupported pos_weight type {type(self.pos_weight).__name__}.")


@dataclass(frozen=True)
class GNNExperimentRun:
    """Complete record of one validation-focused GNN training run."""

    model_name: GNNModelName
    feature_set: str
    feature_dim: int
    edge_direction: EdgeDirectionPolicy
    fit_scope: str
    seed: int
    device: str
    model_params: dict[str, Any]
    training_params: dict[str, Any]
    parameter_counts: dict[str, int]
    resolved_pos_weight: float | None
    best_epoch: int
    epochs_completed: int
    early_stopped: bool
    best_val_ap: float
    train_duration_sec: float
    memory_stats: dict[str, Any]
    history: list[dict[str, Any]]
    threshold_selection: ThresholdSelectionResult
    reference_validation: EvaluationResult
    optimized_validation: EvaluationResult
    val_probabilities: np.ndarray
    val_tx_ids: np.ndarray
    val_time_steps: np.ndarray
    best_state_dict: dict[str, Any]
    reload_max_abs_diff: float | None = None
    artifact_dir: str | None = None

    def summary_row(self) -> dict[str, Any]:
        ref_m = self.reference_validation.metrics
        opt_m = self.optimized_validation.metrics
        return {
            "model": self.model_name,
            "aggregation": self.model_params.get("aggregation"),
            "feature_set": self.feature_set,
            "feature_dim": self.feature_dim,
            "edge_direction": self.edge_direction,
            "activation": self.model_params.get("activation"),
            "seed": self.seed,
            "device": self.device,
            "total_params": self.parameter_counts["total"],
            "best_epoch": self.best_epoch,
            "epochs_completed": self.epochs_completed,
            "early_stopped": self.early_stopped,
            "average_precision": opt_m["average_precision"],
            "roc_auc": opt_m["roc_auc"],
            "ref_f1": ref_m["f1"],
            "selected_threshold": self.threshold_selection.threshold,
            "precision": opt_m["precision"],
            "recall": opt_m["recall"],
            "f1": opt_m["f1"],
            "mcc": opt_m["mcc"],
            "train_duration_sec": self.train_duration_sec,
            "reload_max_abs_diff": self.reload_max_abs_diff,
        }


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> Any:
    """Resolve ``'auto'``, ``'cpu'``, or an explicit CUDA device safely."""
    import torch

    dev_str = str(device).strip().lower()
    if dev_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev_str == "cpu":
        return torch.device("cpu")
    if dev_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {device!r}, but CUDA is not available in this PyTorch build."
            )
        return torch.device(dev_str)
    raise ValueError(f"Unsupported device specification {device!r}; use 'auto', 'cpu', or 'cuda'.")


def load_gnn_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML GNN experiment configuration file."""
    import yaml

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"GNN configuration file not found: {path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _collect_gnn_runtime_environment(device: Any) -> dict[str, Any]:
    import torch

    base = collect_runtime_environment()
    torch_pkgs: dict[str, str | None] = {}
    for pkg in ("torch", "torch-geometric"):
        try:
            torch_pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            torch_pkgs[pkg] = None
    base["dependencies"] = {**base.get("dependencies", {}), **torch_pkgs}
    base["torch_runtime"] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_used": str(device),
        "num_threads": int(torch.get_num_threads()),
    }
    return base


def _resolve_pos_weight(
    y_train_labeled: np.ndarray,
    pos_weight: str | float,
) -> float | None:
    if isinstance(pos_weight, str):
        if pos_weight == "none":
            return None
        n_pos = int(np.sum(y_train_labeled == ILLICIT_LABEL))
        n_neg = int(np.sum(y_train_labeled == LICIT_LABEL))
        if n_pos == 0:
            raise ValueError("Cannot compute 'auto' pos_weight with zero illicit training nodes.")
        return float(n_neg / n_pos)
    return float(pos_weight)


def _current_process_rss_mb() -> float | None:
    try:
        import os

        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0))
    except (ImportError, OSError):
        return None


def _forward_gnn(
    model: Any,
    x: Any,
    edge_index: Any,
    *,
    edge_index_out: Any | None = None,
    node_ids: Any | None = None,
) -> Any:
    """Invoke a GNN model with optional precomputed directional edges or LSTM node IDs."""
    if bool(getattr(model, "requires_directional_edges", False)):
        return model(x, edge_index, edge_index_out=edge_index_out)
    if bool(getattr(model, "requires_node_ids", False)):
        return model(x, edge_index, node_ids=node_ids)
    return model(x, edge_index)


def _direction_metadata_summary(
    direction_mode: str,
    *,
    train_graph: Any,
    val_graph: Any,
    trainable_params: int,
) -> dict[str, Any]:
    """Summarize effective direction policy, normalization, weight sharing, and edge counts."""
    train_in = int(
        getattr(train_graph, "edge_index_in", train_graph.directed_edge_index).shape[1]
    )
    train_out = int(
        getattr(train_graph, "edge_index_out", train_graph.directed_edge_index).shape[1]
    )
    val_in = int(getattr(val_graph, "edge_index_in", val_graph.directed_edge_index).shape[1])
    val_out = int(getattr(val_graph, "edge_index_out", val_graph.directed_edge_index).shape[1])

    if direction_mode == "balanced_shared":
        norm_policy = "separate_in_out_mean_divided_by_nonempty_k"
        weights_policy = "shared_directional_weight"
    elif direction_mode == "separate":
        norm_policy = "separate_in_out_mean_divided_by_nonempty_k"
        weights_policy = "independent_in_out_weights"
    elif direction_mode == "incoming":
        norm_policy = "incoming_mean_only"
        weights_policy = "single_incoming_weight"
    elif direction_mode == "outgoing":
        norm_policy = "outgoing_mean_only"
        weights_policy = "single_outgoing_weight"
    else:
        norm_policy = "pooled_undirected_mean"
        weights_policy = "single_undirected_weight"

    return {
        "effective_direction_policy": direction_mode,
        "train_incoming_edges": train_in,
        "train_outgoing_edges": train_out,
        "val_incoming_edges": val_in,
        "val_outgoing_edges": val_out,
        "directional_normalization": norm_policy,
        "directional_weights_policy": weights_policy,
        "root_transformation_policy": "separate_bias_free_root_linear_with_single_layer_bias",
        "trainable_parameters": int(trainable_params),
    }


def verify_saved_gnn_reload(
    artifact_dir: str | Path,
    *,
    model_name: GNNModelName,
    in_channels: int,
    model_params: Mapping[str, Any],
    val_graph: Any,
    original_probs: np.ndarray,
    device: str = "cpu",
    atol: float = DEFAULT_PREDICTION_ATOL,
) -> float:
    """Reload saved ``model_state.pt`` and verify exact validation probability parity."""
    import torch

    out_root = Path(artifact_dir)
    state_path = out_root / "model_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing saved GNN state dict: {state_path}")

    torch_device = resolve_device(device)
    model = build_gnn_model(model_name, in_channels=in_channels, params=model_params)
    state_dict = torch.load(state_path, map_location=torch_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()

    val_x = val_graph.x.to(torch_device)
    val_edge_index = val_graph.edge_index.to(torch_device)
    val_sup_mask = val_graph.supervised_mask.to(torch_device)
    use_node_ids = bool(getattr(model, "requires_node_ids", False))
    use_dir_edges = bool(getattr(model, "requires_directional_edges", False))
    val_node_ids = val_graph.tx_id.to(torch_device) if use_node_ids else None
    val_edge_index_out = val_graph.edge_index_out.to(torch_device) if use_dir_edges else None

    with torch.inference_mode():
        logits = _forward_gnn(
            model,
            val_x,
            val_edge_index,
            edge_index_out=val_edge_index_out,
            node_ids=val_node_ids,
        )
        reloaded_probs = (
            torch.sigmoid(logits[val_sup_mask]).detach().cpu().numpy().astype(np.float64)
        )

    max_diff = float(np.max(np.abs(reloaded_probs - np.asarray(original_probs, dtype=np.float64))))
    if max_diff > atol:
        raise AssertionError(
            f"Reloaded {model_name} probabilities diverged by max |diff|={max_diff:.6g} "
            f"(tolerance={atol})."
        )
    return max_diff


def train_and_validate_gnn(
    data: GNNTrainValData,
    *,
    model_name: GNNModelName = "gcn",
    model_params: Mapping[str, Any] | None = None,
    training_config: GNNTrainingConfig | None = None,
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    verify_reload: bool = True,
) -> GNNExperimentRun:
    """Train a full-batch GNN on ``data.train_graph`` and validate strictly on ``data.val_graph``.

    - Computes ``BCEWithLogitsLoss`` exclusively on labeled training nodes
      (``train_graph.supervised_mask``), while unknown-label nodes remain in the
      graph for message passing.
    - Selects the best checkpoint strictly by validation Average Precision (AP)
      via ``cryptoguard.evaluation.compute_metrics()`` and restores that exact
      checkpoint before final validation inference and F1 threshold selection.
    - Never touches held-out test nodes or labels.
    """
    import torch
    from torch import nn

    tcfg = training_config if training_config is not None else GNNTrainingConfig()
    tcfg.validate()
    torch_device = resolve_device(tcfg.device)
    seed_everything(tcfg.seed)

    resolved_model_params = resolve_gnn_model_params(model_name, model_params)

    model = build_gnn_model(
        model_name,
        in_channels=data.feature_dim,
        params=resolved_model_params,
    )
    model.to(torch_device)
    param_counts = count_model_parameters(model)

    train_graph = data.train_graph
    val_graph = data.val_graph

    train_sup_mask_cpu = train_graph.supervised_mask.detach().cpu()
    val_sup_mask_cpu = val_graph.supervised_mask.detach().cpu()
    y_train_sup_np = train_graph.y.detach().cpu().numpy()[train_sup_mask_cpu.numpy()]
    y_val_sup_np = val_graph.y.detach().cpu().numpy()[val_sup_mask_cpu.numpy()]
    val_tx_ids_sup = val_graph.tx_id.detach().cpu().numpy()[val_sup_mask_cpu.numpy()]
    val_steps_sup = val_graph.time_step.detach().cpu().numpy()[val_sup_mask_cpu.numpy()]

    if np.any(y_train_sup_np == UNKNOWN_LABEL) or np.any(y_val_sup_np == UNKNOWN_LABEL):
        raise AssertionError("Unknown labels must never enter supervised loss or evaluation.")

    resolved_pw = _resolve_pos_weight(y_train_sup_np, tcfg.pos_weight)
    pos_weight_tensor = (
        torch.tensor([resolved_pw], dtype=torch.float32, device=torch_device)
        if resolved_pw is not None
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    param_groups = build_gnn_optimizer_param_groups(model, weight_decay=tcfg.weight_decay)
    optimizer = torch.optim.Adam(param_groups, lr=tcfg.lr)

    use_node_ids = bool(getattr(model, "requires_node_ids", False))
    use_dir_edges = bool(getattr(model, "requires_directional_edges", False))
    train_x = train_graph.x.to(torch_device)
    train_edge_index = train_graph.edge_index.to(torch_device)
    train_edge_index_out = train_graph.edge_index_out.to(torch_device) if use_dir_edges else None
    train_node_ids = train_graph.tx_id.to(torch_device) if use_node_ids else None
    train_sup_mask = train_sup_mask_cpu.to(torch_device)
    train_y_sup = torch.from_numpy(y_train_sup_np.astype(np.float32)).to(torch_device)

    val_x = val_graph.x.to(torch_device)
    val_edge_index = val_graph.edge_index.to(torch_device)
    val_edge_index_out = val_graph.edge_index_out.to(torch_device) if use_dir_edges else None
    val_node_ids = val_graph.tx_id.to(torch_device) if use_node_ids else None
    val_sup_mask = val_sup_mask_cpu.to(torch_device)
    val_y_sup = torch.from_numpy(y_val_sup_np.astype(np.float32)).to(torch_device)

    rss_before = _current_process_rss_mb()
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)
    tracemalloc_started = not tracemalloc.is_tracing()
    if tracemalloc_started:
        tracemalloc.start()

    history: list[dict[str, Any]] = []
    best_val_ap = -math.inf
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    early_stopped = False

    t_start = time.perf_counter()
    for epoch in range(1, tcfg.max_epochs + 1):
        ep_t0 = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_logits = _forward_gnn(
            model,
            train_x,
            train_edge_index,
            edge_index_out=train_edge_index_out,
            node_ids=train_node_ids,
        )
        if not torch.isfinite(train_logits).all():
            raise FloatingPointError(f"Non-finite training logits encountered at epoch {epoch}.")
        train_loss = criterion(train_logits[train_sup_mask], train_y_sup)
        if not torch.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite training loss encountered at epoch {epoch}.")
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_logits = _forward_gnn(
                model,
                val_x,
                val_edge_index,
                edge_index_out=val_edge_index_out,
                node_ids=val_node_ids,
            )
            if not torch.isfinite(val_logits).all():
                raise FloatingPointError(
                    f"Non-finite validation logits encountered at epoch {epoch}."
                )
            val_loss = criterion(val_logits[val_sup_mask], val_y_sup)
            val_probs_ep = (
                torch.sigmoid(val_logits[val_sup_mask]).detach().cpu().numpy().astype(np.float64)
            )

        val_metrics_payload = compute_metrics(
            y_val_sup_np,
            val_probs_ep,
            threshold=REFERENCE_THRESHOLD,
            include_ranking=False,
        )
        val_ap = val_metrics_payload["metrics"]["average_precision"]
        ep_sec = float(time.perf_counter() - ep_t0)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss.detach().cpu().item()),
                "val_loss": float(val_loss.detach().cpu().item()),
                "val_ap": None if val_ap is None else float(val_ap),
                "epoch_sec": ep_sec,
            }
        )

        if val_ap is not None and float(val_ap) > best_val_ap:
            best_val_ap = float(val_ap)
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= tcfg.patience:
                early_stopped = True
                break

    train_duration = float(time.perf_counter() - t_start)

    peak_py_heap_mb: float | None = None
    if tracemalloc_started:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_py_heap_mb = float(peak_bytes / (1024.0 * 1024.0))
    rss_after = _current_process_rss_mb()
    cuda_peak_mb = (
        float(torch.cuda.max_memory_allocated(torch_device) / (1024.0 * 1024.0))
        if torch_device.type == "cuda"
        else None
    )
    memory_stats: dict[str, Any] = {
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "python_heap_peak_mb": peak_py_heap_mb,
        "cuda_peak_allocated_mb": cuda_peak_mb,
    }

    if best_state_dict is None or best_epoch < 1:
        raise ValueError(
            f"Checkpoint selection failed for {model_name!r} ({data.feature_set}): "
            "validation average_precision was undefined across all training epochs."
        )

    # Restore exact best checkpoint before generating final validation predictions.
    model.load_state_dict({k: v.to(torch_device) for k, v in best_state_dict.items()})
    model.eval()
    with torch.inference_mode():
        best_val_logits = _forward_gnn(
            model,
            val_x,
            val_edge_index,
            edge_index_out=val_edge_index_out,
            node_ids=val_node_ids,
        )
        final_val_probs = (
            torch.sigmoid(best_val_logits[val_sup_mask]).detach().cpu().numpy().astype(np.float64)
        )

    ref_eval = evaluate(
        y_true=y_val_sup_np,
        y_prob=final_val_probs,
        threshold=REFERENCE_THRESHOLD,
        time_steps=val_steps_sup,
        tx_ids=val_tx_ids_sup,
        model=model_name,
        feature_set=data.feature_set,
        seed=tcfg.seed,
        split="validation",
        threshold_source="fixed_reference_0.5",
        threshold_objective="fixed",
    )
    selection = select_threshold(y_val_sup_np, final_val_probs, objective="f1")
    applied_threshold, threshold_source, threshold_objective = _resolve_applied_threshold(selection)
    opt_eval = evaluate(
        y_true=y_val_sup_np,
        y_prob=final_val_probs,
        threshold=applied_threshold,
        time_steps=val_steps_sup,
        tx_ids=val_tx_ids_sup,
        model=model_name,
        feature_set=data.feature_set,
        seed=tcfg.seed,
        split="validation",
        threshold_source=threshold_source,
        threshold_objective=threshold_objective,
    )

    training_params_dict: dict[str, Any] = {
        "optimizer": "Adam",
        "lr": tcfg.lr,
        "weight_decay": tcfg.weight_decay,
        "prelu_weight_decay": 0.0,
        "max_epochs": tcfg.max_epochs,
        "patience": tcfg.patience,
        "pos_weight_mode": tcfg.pos_weight,
        "resolved_pos_weight": resolved_pw,
        "full_batch": True,
    }

    reload_diff: float | None = None
    artifact_dir_str: str | None = None
    if output_dir is not None:
        import joblib

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        artifact_dir_str = str(out_root)

        torch.save(best_state_dict, out_root / "model_state.pt")
        joblib.dump(data.scaler, out_root / "scaler.joblib")

        if verify_reload:
            reload_diff = verify_saved_gnn_reload(
                out_root,
                model_name=model_name,
                in_channels=data.feature_dim,
                model_params=resolved_model_params,
                val_graph=val_graph,
                original_probs=final_val_probs,
                device=str(torch_device),
            )

        threshold_payload = {
            **selection.to_dict(),
            "applied_threshold": applied_threshold,
            "threshold_source": threshold_source,
            "applied_objective": threshold_objective,
            "note": (
                selection.note
                or "Selected on validation predictions from restored best-AP checkpoint by "
                "maximizing illicit F1; optimized validation metrics are in-sample on validation."
            ),
        }
        (out_root / "threshold.json").write_text(
            json.dumps(threshold_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        with (out_root / "training_history.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["epoch", "train_loss", "val_loss", "val_ap", "epoch_sec"]
            )
            writer.writeheader()
            for row in history:
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        (out_root / "training_history.json").write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        export_predictions_csv(
            y_val_sup_np,
            final_val_probs,
            applied_threshold,
            out_root / "validation_predictions.csv",
            tx_ids=val_tx_ids_sup,
            time_steps=val_steps_sup,
        )
        if opt_eval.temporal_metrics is not None:
            export_temporal_metrics_csv(
                opt_eval.temporal_metrics,
                out_root / "temporal_metrics.csv",
            )

        config_sha = sha256_text_normalized(Path(config_path)) if config_path is not None else None
        config_payload = {
            "schema_version": GNN_ARTIFACT_SCHEMA_VERSION,
            "model": model_name,
            "model_params": dict(resolved_model_params),
            "parameter_counts": param_counts,
            "training": training_params_dict,
            "graph": {
                "edge_direction_policy": data.edge_direction,
                "direction_mode": data.direction_mode,
                "graph_structure_policy": data.graph_structure,
                "graph_seed": data.graph_seed,
                "train_nodes": int(train_graph.num_nodes),
                "train_directed_edges": int(train_graph.directed_edge_index.shape[1]),
                "train_message_passing_edges": int(train_graph.edge_index.shape[1]),
                "val_nodes": int(val_graph.num_nodes),
                "val_directed_edges": int(val_graph.directed_edge_index.shape[1]),
                "val_message_passing_edges": int(val_graph.edge_index.shape[1]),
                "train_structure": data.train_structure_metadata,
                "val_structure": data.val_structure_metadata,
            },
            "direction_details": _direction_metadata_summary(
                data.direction_mode,
                train_graph=train_graph,
                val_graph=val_graph,
                trainable_params=param_counts["trainable"],
            ),
            "feature_set": data.feature_set,
            "feature_dim": data.feature_dim,
            "preprocessing": {
                "scaled": True,
                "fit_scope": data.fit_scope,
                "scaler_n_samples_seen": int(data.scaler.n_samples_seen_),
            },
            "split_boundaries": {
                "train_end": data.train_end,
                "val_end": data.val_end,
                "test_end": data.test_end,
            },
            "splits": {
                "train_labeled": len(y_train_sup_np),
                "train_licit": int(np.sum(y_train_sup_np == LICIT_LABEL)),
                "train_illicit": int(np.sum(y_train_sup_np == ILLICIT_LABEL)),
                "train_unknown": int(train_graph.unlabeled_mask.sum().item()),
                "val_labeled": len(y_val_sup_np),
                "val_licit": int(np.sum(y_val_sup_np == LICIT_LABEL)),
                "val_illicit": int(np.sum(y_val_sup_np == ILLICIT_LABEL)),
                "val_unknown": int(val_graph.unlabeled_mask.sum().item()),
            },
            "convergence": {
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "early_stopped": early_stopped,
                "best_val_ap": best_val_ap,
                "train_duration_sec": train_duration,
            },
            "memory": memory_stats,
            "seed": tcfg.seed,
            "device": str(torch_device),
            "config_sha256": config_sha,
            "test_set_evaluated": False,
            "runtime_environment": _collect_gnn_runtime_environment(torch_device),
        }
        if resolved_model_params.get("aggregation") == "lstm":
            config_payload["lstm_details"] = {
                "lstm_num_layers": 1,
                "lstm_bidirectional": False,
                "execution_mode": "packed_sequence_exact",
                "neighbor_ordering_policy": getattr(model, "neighbor_ordering_policy", None),
                "neighbor_ordering_note": (
                    "Edges are sorted by destination node and ascending stable Bitcoin tx_id "
                    "within each neighborhood. Neither tx_id nor dataset row index represents "
                    "verified chronological order within a snapshot; this ordering is strictly "
                    "a reproducible experimental convention."
                ),
            }
        if model_name == "gat":
            is_linear_head = resolved_model_params["classifier_head"] == "linear"
            has_root = resolved_model_params["root_connection"] == "separate"
            config_payload["gat_details"] = {
                "message_passing_layers": resolved_model_params["num_layers"],
                "classifier_head": resolved_model_params["classifier_head"],
                "root_connection": resolved_model_params["root_connection"],
                "total_hidden_dim": resolved_model_params["hidden_dim"],
                "head_dim": getattr(model, "head_dim", None),
                "hidden_heads": resolved_model_params["heads"],
                "out_heads": None if is_linear_head else resolved_model_params["out_heads"],
                "final_mp_output_dim": resolved_model_params["hidden_dim"] if is_linear_head else 1,
                "concat_hidden": True,
                "concat_final_mp": is_linear_head,
                "add_self_loops": resolved_model_params["add_self_loops"],
                "attention_dropout": resolved_model_params["attention_dropout"],
                "negative_slope": resolved_model_params["negative_slope"],
                "attention_normalization": "softmax_over_incoming_neighbors_per_head",
                "root_self_loop_note": (
                    "Separate bias-free root projection enabled with attention self-loops disabled; "
                    "root pathway and self-loop policy change jointly."
                    if has_root
                    else "Standard GAT self-loops enabled without separate root projection."
                ),
            }
        (out_root / "config.json").write_text(
            json.dumps(config_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        metrics_payload = {
            "schema_version": GNN_ARTIFACT_SCHEMA_VERSION,
            "model": model_name,
            "feature_set": data.feature_set,
            "edge_direction_policy": data.edge_direction,
            "direction_mode": data.direction_mode,
            "graph_structure_policy": data.graph_structure,
            "graph_seed": data.graph_seed,
            "seed": tcfg.seed,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "early_stopped": early_stopped,
            "train_duration_sec": train_duration,
            "reload_max_abs_diff": reload_diff,
            "test_set_evaluated": False,
            "reference_threshold_0_5": ref_eval.to_dict(),
            "optimized_threshold_validation_in_sample": opt_eval.to_dict(),
        }
        (out_root / "validation_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return GNNExperimentRun(
        model_name=model_name,
        feature_set=data.feature_set,
        feature_dim=data.feature_dim,
        edge_direction=data.edge_direction,
        fit_scope=data.fit_scope,
        seed=tcfg.seed,
        device=str(torch_device),
        model_params=resolved_model_params,
        training_params=training_params_dict,
        parameter_counts=param_counts,
        resolved_pos_weight=resolved_pw,
        best_epoch=best_epoch,
        epochs_completed=len(history),
        early_stopped=early_stopped,
        best_val_ap=best_val_ap,
        train_duration_sec=train_duration,
        memory_stats=memory_stats,
        history=history,
        threshold_selection=selection,
        reference_validation=ref_eval,
        optimized_validation=opt_eval,
        val_probabilities=final_val_probs,
        val_tx_ids=val_tx_ids_sup,
        val_time_steps=val_steps_sup,
        best_state_dict=best_state_dict,
        reload_max_abs_diff=reload_diff,
        artifact_dir=artifact_dir_str,
    )


__all__ = [
    "DEFAULT_GNN_SEED",
    "GNN_ARTIFACT_SCHEMA_VERSION",
    "GNNExperimentRun",
    "GNNTrainingConfig",
    "load_gnn_config",
    "resolve_device",
    "seed_everything",
    "train_and_validate_gnn",
    "verify_saved_gnn_reload",
]
