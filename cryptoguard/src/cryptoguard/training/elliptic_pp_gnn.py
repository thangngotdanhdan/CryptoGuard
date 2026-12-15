"""Resumable Milestone 4.3 Homogeneous GNN trainer for Elliptic++ (T4, A1, A2).

Reuses existing ``cryptoguard.models.gnn`` architectures (GCN, GraphSAGE-Mean,
Direction-Aware GraphSAGE, Standard GAT, GAT-Root-Linear, and Self-Only GraphSAGE)
without duplicating model definitions.

Execution policies:
- ``T4`` (``tx_provenance_restricted_18`` + ``transaction_step_close``): exact full-batch
  training on Train (1..29) and exact full-graph validation on Val (30..34).
- ``A1`` (``address_released_static_55`` + ``released_addr_addr_archival``): deterministic
  mini-batch 2-hop CSR neighbor sampling on the Train (1..29) induced subgraph + exact
  full-graph validation on the Val (30..34) induced subgraph.
- ``A2`` (``address_historical_topology`` + ``timestamped_addr_projection``): strictly
  cutoff-grouped deterministic mini-batch 2-hop CSR temporal neighbor sampling during
  training (every target at ``first_seen_step = c`` aggregates ONLY edges/nodes ``<= c``)
  + exact per-cutoff full-graph validation across ``c = 30..34`` (using Train ``1..29``
  addresses strictly as unlabeled historical context, ZERO held-out ``35..49`` access).
"""

from __future__ import annotations

import gc
import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from cryptoguard.data.elliptic_pp.feature_sets import (
    extract_address_released_static_55,
    select_transaction_feature_set,
)
from cryptoguard.data.elliptic_pp.historical_topology import (
    extract_first_appearance_topology_features,
)
from cryptoguard.data.elliptic_pp.homogeneous_graphs import (
    PartitionedHomogeneousGraph,
    ProjectedAddressGraph,
    build_addr_archival_graphs,
    build_tx_homogeneous_graphs,
    project_timestamped_addr_edges,
    sample_k_hop_temporal_subgraph,
)
from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset
from cryptoguard.data.elliptic_pp.splits import (
    build_address_split,
    build_transaction_split,
    preprocess_node_features,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.models.gnn import build_gnn_model, build_gnn_optimizer_param_groups

SCHEMA_VERSION = "4.3.0"
DEFAULT_SEED = 42

GNNArchitectureKey = Literal[
    "gcn",
    "graphsage_mean",
    "graphsage_dir",
    "gat_standard",
    "gat_root_linear",
    "graphsage_self_only",
]

ALL_M43_ARCHITECTURES: tuple[GNNArchitectureKey, ...] = (
    "gcn",
    "graphsage_mean",
    "graphsage_dir",
    "gat_standard",
    "gat_root_linear",
    "graphsage_self_only",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _build_m43_model(
    arch_key: GNNArchitectureKey,
    in_channels: int,
    *,
    hidden_dim: int = 64,
    num_layers: int = 2,
    heads: int = 4,
    dropout: float = 0.3,
    activation: str = "relu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate one of the 6 canonical M43 GNN architectures via existing model factories."""
    if arch_key == "gcn":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
        }
        return build_gnn_model("gcn", in_channels, params=params), {
            "model_family": "gcn",
            "direction_mode": "incoming",
            "self_loop_policy": "gcn_internal_add_self_loops_true",
            "model_params": params,
        }
    if arch_key == "graphsage_mean":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": "incoming",
        }
        return build_gnn_model("graphsage", in_channels, params=params), {
            "model_family": "graphsage",
            "direction_mode": "incoming",
            "self_loop_policy": "separate_root_weight_no_self_loops",
            "model_params": params,
        }
    if arch_key == "graphsage_dir":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": "separate",
        }
        return build_gnn_model("graphsage", in_channels, params=params), {
            "model_family": "graphsage",
            "direction_mode": "separate",
            "self_loop_policy": "separate_root_weight_separate_in_out_no_self_loops",
            "model_params": params,
        }
    if arch_key == "gat_standard":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "heads": heads,
            "out_heads": 1,
            "dropout": dropout,
            "attention_dropout": 0.0,
            "negative_slope": 0.2,
            "activation": activation,
            "classifier_head": "attention",
            "root_connection": "none",
        }
        return build_gnn_model("gat", in_channels, params=params), {
            "model_family": "gat",
            "direction_mode": "incoming",
            "self_loop_policy": "gat_internal_add_self_loops_true",
            "model_params": params,
        }
    if arch_key == "gat_root_linear":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "heads": heads,
            "dropout": dropout,
            "attention_dropout": 0.0,
            "negative_slope": 0.2,
            "activation": activation,
            "classifier_head": "linear",
            "root_connection": "separate",
        }
        return build_gnn_model("gat", in_channels, params=params), {
            "model_family": "gat",
            "direction_mode": "incoming",
            "self_loop_policy": "separate_root_linear_no_attention_self_loops",
            "model_params": params,
        }
    if arch_key == "graphsage_self_only":
        params = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": "incoming",
        }
        return build_gnn_model("graphsage", in_channels, params=params), {
            "model_family": "graphsage",
            "direction_mode": "self_only",
            "self_loop_policy": "empty_edge_index_root_only_control",
            "model_params": params,
        }
    raise ValueError(f"Unsupported M43 architecture key: {arch_key!r}")


def _forward_model(
    model: nn.Module,
    arch_key: GNNArchitectureKey,
    x: torch.Tensor,
    edge_index_in: torch.Tensor,
    edge_index_out: torch.Tensor | None = None,
) -> torch.Tensor:
    if arch_key == "graphsage_self_only":
        empty = torch.empty((2, 0), dtype=torch.long, device=x.device)
        return model(x, empty)
    if arch_key == "graphsage_dir":
        assert edge_index_out is not None
        return model(x, edge_index_in, edge_index_out=edge_index_out)
    return model(x, edge_index_in)


@dataclass(frozen=True)
class M43RunSpec:
    """Single canonical Milestone 4.3 homogeneous GNN screening configuration."""

    run_id: str
    task: Literal["transaction", "address"]
    feature_set: str
    graph_policy: str
    arch_key: GNNArchitectureKey
    direction_mode: str
    seed: int
    execution_mode: Literal["full_batch", "mini_batch_csr"]
    output_subdir: str


def build_m43_experiment_manifest(*, seed: int = DEFAULT_SEED) -> list[M43RunSpec]:
    """Return the frozen 18-run Milestone 4.3 screening matrix (6 models x {T4, A1, A2})."""
    specs: list[M43RunSpec] = []
    configs: list[
        tuple[Literal["transaction", "address"], str, str, Literal["full_batch", "mini_batch_csr"]]
    ] = [
        ("transaction", "tx_provenance_restricted_18", "transaction_step_close", "full_batch"),
        ("address", "address_released_static_55", "released_addr_addr_archival", "mini_batch_csr"),
        ("address", "address_historical_topology", "timestamped_addr_projection", "mini_batch_csr"),
    ]
    for task, fs, gp, emode in configs:
        for arch in ALL_M43_ARCHITECTURES:
            dmode = (
                "separate"
                if arch == "graphsage_dir"
                else ("self_only" if arch == "graphsage_self_only" else "incoming")
            )
            specs.append(
                M43RunSpec(
                    run_id=f"{task}_{fs}_{gp}_{arch}_seed{seed}",
                    task=task,
                    feature_set=fs,
                    graph_policy=gp,
                    arch_key=arch,
                    direction_mode=dmode,
                    seed=seed,
                    execution_mode=emode,
                    output_subdir=f"experiments/elliptic_pp/gnn/{task}/{fs}/{gp}/{arch}",
                )
            )
    return specs


@dataclass(frozen=True)
class M43GNNResult:
    """Verified validation outcome of one completed Milestone 4.3 GNN run."""

    run_id: str
    task: str
    feature_set: str
    graph_policy: str
    arch_key: str
    direction_mode: str
    feature_dim: int
    parameter_count: int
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
    best_epoch: int
    total_epochs: int
    optimizer_steps: int
    train_duration_sec: float
    inference_duration_sec: float
    graph_build_duration_sec: float
    peak_cpu_rss_mb: float | None
    peak_cuda_mb: float | None
    reload_max_abs_diff: float
    val_inference_mode: str
    artifact_dir: str

    def to_row(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _eval_exact_a2_cutoffs(
    model: nn.Module,
    arch_key: GNNArchitectureKey,
    x_scaled_all: np.ndarray,
    node_first_step: np.ndarray,
    val_labeled_mask: np.ndarray,
    proj: ProjectedAddressGraph,
    device: torch.device,
    *,
    train_end: int = 29,
    val_end: int = 34,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cutoff-by-cutoff 2-layer validation inference across steps ``train_end+1 .. val_end``.

    For each cutoff ``c``, constructs the EXACT active node set ``first_seen_step <= c``
    (training addresses serve strictly as unlabeled historical context) and EXACT edge sets
    ``edge_first_step <= c`` (zero future nodes, zero future edges, zero sampling variance),
    and extracts logits ONLY for labeled validation targets whose ``first_seen_step == c``.
    """
    model.eval()
    val_global_idx = np.flatnonzero(val_labeled_mask)
    val_probs = np.empty(len(val_global_idx), dtype=np.float64)
    # Map global validation index -> position in val_global_idx
    g2pos = np.full(len(x_scaled_all), -1, dtype=np.int32)
    g2pos[val_global_idx] = np.arange(len(val_global_idx), dtype=np.int32)

    with torch.inference_mode():
        for cutoff in range(train_end + 1, val_end + 1):
            step_val_global = np.flatnonzero(val_labeled_mask & (node_first_step == cutoff))
            if len(step_val_global) == 0:
                continue

            active_nodes = np.flatnonzero(node_first_step <= cutoff).astype(np.int32)
            g2l = np.full(len(x_scaled_all), -1, dtype=np.int32)
            g2l[active_nodes] = np.arange(len(active_nodes), dtype=np.int32)

            x_t = torch.from_numpy(x_scaled_all[active_nodes]).to(device, non_blocking=False)

            if arch_key == "graphsage_self_only":
                ei_in_t = torch.empty((2, 0), dtype=torch.long, device=device)
                ei_out_t = None
            else:
                e_mask = (
                    (proj.edge_first_step <= cutoff)
                    & (node_first_step[proj.edge_src] <= cutoff)
                    & (node_first_step[proj.edge_dst] <= cutoff)
                )
                ls = g2l[proj.edge_src[e_mask]].astype(np.int64)
                ld = g2l[proj.edge_dst[e_mask]].astype(np.int64)
                ei_in_t = torch.from_numpy(np.vstack([ls, ld])).to(device)
                ei_out_t = (
                    torch.from_numpy(np.vstack([ld, ls])).to(device)
                    if arch_key == "graphsage_dir"
                    else None
                )

            logits = _forward_model(model, arch_key, x_t, ei_in_t, ei_out_t)
            local_targets = torch.from_numpy(g2l[step_val_global].astype(np.int64)).to(device)
            probs = torch.sigmoid(logits[local_targets]).detach().cpu().numpy().astype(np.float64)
            val_probs[g2pos[step_val_global]] = probs

            del x_t, ei_in_t, ei_out_t, logits

    return val_global_idx, val_probs


def run_single_elliptic_pp_gnn_experiment(
    dataset: EllipticPlusPlusDataset,
    *,
    task: Literal["transaction", "address"],
    feature_set: str,
    graph_policy: str,
    arch_key: GNNArchitectureKey,
    output_dir: str | Path,
    hidden_dim: int = 64,
    num_layers: int = 2,
    heads: int = 4,
    dropout: float = 0.3,
    activation: str = "relu",
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    max_edges_per_tx: int | None = None,
    seed: int = DEFAULT_SEED,
    device_str: str = "cuda",
    train_end: int = 29,
    val_end: int = 34,
    skip_if_complete: bool = True,
    precomputed_graph: PartitionedHomogeneousGraph | ProjectedAddressGraph | None = None,
    precomputed_x_raw: tuple[np.ndarray, tuple[str, ...], str] | None = None,
    graph_build_sec_override: float | None = None,
    dataset_manifest_sha256: str = "NOT RECORDED",
    permission_basis_doc: str = "NOT RECORDED",
) -> M43GNNResult:
    """Train, validate, serialize, and reload-verify one Milestone 4.3 homogeneous GNN."""
    out_path = Path(output_dir)
    run_id = f"{task}_{feature_set}_{graph_policy}_{arch_key}_seed{seed}"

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
            return M43GNNResult(
                run_id=run_id,
                task=task,
                feature_set=feature_set,
                graph_policy=graph_policy,
                arch_key=arch_key,
                direction_mode=str(saved_c["direction_mode"]),
                feature_dim=int(saved_c["feature_dim"]),
                parameter_count=int(saved_c["parameter_count"]),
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
                val_mcc_opt=None if opt_m["mcc"] is None else float(opt_m["mcc"]),
                val_balanced_acc_opt=float(opt_m["balanced_accuracy"]),
                best_epoch=int(saved_m["best_epoch"]),
                total_epochs=int(saved_m["total_epochs"]),
                optimizer_steps=int(saved_m["optimizer_steps"]),
                train_duration_sec=float(saved_m["train_duration_sec"]),
                inference_duration_sec=float(saved_m["inference_duration_sec"]),
                graph_build_duration_sec=float(saved_m["graph_build_duration_sec"]),
                peak_cpu_rss_mb=saved_m.get("peak_cpu_rss_mb"),
                peak_cuda_mb=saved_m.get("peak_cuda_mb"),
                reload_max_abs_diff=float(saved_m["reload_max_abs_diff"]),
                val_inference_mode=str(saved_m["val_inference_mode"]),
                artifact_dir=str(out_path),
            )

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    device = torch.device(device_str)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_everything(seed)

    # 1. Extract raw features & split masks (held-out strictly excluded from fitting & evaluation)
    t_graph0 = time.perf_counter()
    if task == "transaction":
        if graph_policy != "transaction_step_close":
            raise ValueError(f"Unsupported transaction graph_policy: {graph_policy!r}")
        tx_split = build_transaction_split(
            dataset.transactions, train_end=train_end, val_end=val_end
        )
        if precomputed_x_raw is not None:
            x_raw, feature_names, prov_status = precomputed_x_raw
        else:
            sel = select_transaction_feature_set(dataset.transactions, feature_set)  # type: ignore[arg-type]
            x_raw, feature_names, prov_status = sel.x, sel.feature_names, sel.provenance_status
        y_all = dataset.transactions.y.astype(np.int64, copy=False)
        entity_ids = dataset.transactions.tx_ids
        entity_steps = dataset.transactions.time_step.astype(np.int64, copy=False)
        fit_mask = tx_split.train_time
        train_labeled_global = tx_split.train_labeled
        val_labeled_global = tx_split.val_labeled
        split_protocol = f"chronological_tx_train1-{train_end}_val{train_end + 1}-{val_end}"
        graph_obj: PartitionedHomogeneousGraph | ProjectedAddressGraph = (
            precomputed_graph
            if precomputed_graph is not None
            else build_tx_homogeneous_graphs(dataset, train_end=train_end, val_end=val_end)
        )
    elif task == "address":
        addr_split = build_address_split(
            dataset.addresses,
            dataset.address_time,
            protocol="first_appearance_cohort",
            train_end=train_end,
            val_end=val_end,
        )
        if precomputed_x_raw is not None:
            x_raw, feature_names, prov_status = precomputed_x_raw
        elif feature_set == "address_released_static_55":
            sel = extract_address_released_static_55(dataset.addresses, dataset.address_time)
            x_raw, feature_names, prov_status = sel.x, sel.feature_names, sel.provenance_status
        elif feature_set == "address_historical_topology":
            topo = extract_first_appearance_topology_features(dataset)
            x_raw, feature_names, prov_status = (
                topo.x,
                topo.feature_names,
                f"step_close_cutoff_topology_only ({topo.cutoff_policy})",
            )
        else:
            raise ValueError(f"Unsupported address feature_set: {feature_set!r}")
        y_all = dataset.addresses.y.astype(np.int64, copy=False)
        entity_ids = dataset.addresses.addresses
        entity_steps = dataset.addresses.first_seen_step.astype(np.int64, copy=False)
        fit_mask = addr_split.masks.train_time
        train_labeled_global = addr_split.masks.train_labeled
        val_labeled_global = addr_split.masks.val_labeled
        split_protocol = (
            f"protocol_a_first_appearance_train1-{train_end}_val{train_end + 1}-{val_end}"
        )
        if graph_policy == "released_addr_addr_archival":
            graph_obj = (
                precomputed_graph
                if precomputed_graph is not None
                else build_addr_archival_graphs(dataset, train_end=train_end, val_end=val_end)
            )
        elif graph_policy == "timestamped_addr_projection":
            graph_obj = (
                precomputed_graph
                if precomputed_graph is not None
                else project_timestamped_addr_edges(
                    dataset,
                    max_time_step=val_end,
                    max_edges_per_tx=max_edges_per_tx,
                    seed=seed,
                )
            )
        else:
            raise ValueError(f"Unsupported address graph_policy: {graph_policy!r}")
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    graph_build_sec = (
        float(graph_build_sec_override)
        if graph_build_sec_override is not None
        else float(time.perf_counter() - t_graph0)
    )

    # 2. Strictly train-only preprocessing (fit on fit_mask = time_step <= train_end ONLY;
    #    held-out rows > val_end are never passed to preprocessing)
    permitted_mask = entity_steps <= val_end
    permitted_idx = np.flatnonzero(permitted_mask)
    fit_in_permitted = fit_mask[permitted_idx]
    prep = preprocess_node_features(
        x_raw[permitted_idx],
        feature_names=feature_names,
        fit_mask=fit_in_permitted,
        node_type=task,
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled_all = np.zeros_like(x_raw, dtype=np.float32)
    x_scaled_all[permitted_idx] = prep.x
    prep_metadata = {
        "scaled": prep.scaled,
        "missing_strategy": prep.missing_strategy,
        "fit_sample_count": prep.fit_sample_count,
        "imputed_columns": prep.imputed_columns,
        "constant_columns_in_fit": list(prep.constant_columns_in_fit),
    }

    # 3. Build model & optimizer (reusing existing build_gnn_model & PReLU-aware param groups)
    in_channels = x_raw.shape[1]
    model, arch_meta = _build_m43_model(
        arch_key,
        in_channels,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        dropout=dropout,
        activation=activation,
    )
    model = model.to(device)
    param_count = _count_trainable_params(model)
    param_groups = build_gnn_optimizer_param_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.Adam(param_groups, lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # 4. Train + Validate (Validation AP early stopping, checkpointing best state_dict on CPU)
    history: list[dict[str, Any]] = []
    best_val_ap = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    optimizer_steps = 0
    sampled_nodes_acc: list[int] = []
    sampled_edges_acc: list[int] = []

    t_train0 = time.perf_counter()

    if task == "transaction":
        assert isinstance(graph_obj, PartitionedHomogeneousGraph)
        val_inference_mode = "exact_full_graph_partition_isolated"
        tr_idx = graph_obj.train_node_indices
        va_idx = graph_obj.val_node_indices

        x_tr_t = torch.from_numpy(x_scaled_all[tr_idx]).to(device)
        y_tr_t = torch.from_numpy(y_all[tr_idx].astype(np.float32)).to(device)
        m_tr_t = torch.from_numpy(train_labeled_global[tr_idx]).to(device)
        ei_tr_in = torch.from_numpy(graph_obj.train_edge_index_in).to(device)
        ei_tr_out = (
            torch.from_numpy(graph_obj.train_edge_index_out).to(device)
            if arch_key == "graphsage_dir"
            else None
        )

        x_va_t = torch.from_numpy(x_scaled_all[va_idx]).to(device)
        m_va_np = val_labeled_global[va_idx]
        y_va_np = y_all[va_idx][m_va_np]
        ei_va_in = torch.from_numpy(graph_obj.val_edge_index_in).to(device)
        ei_va_out = (
            torch.from_numpy(graph_obj.val_edge_index_out).to(device)
            if arch_key == "graphsage_dir"
            else None
        )

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits_tr = _forward_model(model, arch_key, x_tr_t, ei_tr_in, ei_tr_out)
            loss = criterion(logits_tr[m_tr_t], y_tr_t[m_tr_t])
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            train_loss = float(loss.item())

            model.eval()
            with torch.inference_mode():
                logits_va = _forward_model(model, arch_key, x_va_t, ei_va_in, ei_va_out)
                va_probs = (
                    torch.sigmoid(logits_va[torch.from_numpy(m_va_np).to(device)])
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            ev = compute_metrics(y_va_np, va_probs, threshold=0.5, include_ranking=False)
            val_ap = float(ev["metrics"]["average_precision"])
            val_auc = float(ev["metrics"]["roc_auc"])
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_ap": val_ap,
                    "val_roc_auc": val_auc,
                    "optimizer_steps": optimizer_steps,
                }
            )
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        t_inf0 = time.perf_counter()
        model.eval()
        with torch.inference_mode():
            best_logits_va = _forward_model(model, arch_key, x_va_t, ei_va_in, ei_va_out)
            best_val_probs = (
                torch.sigmoid(best_logits_va[torch.from_numpy(m_va_np).to(device)])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        inference_duration_sec = float(time.perf_counter() - t_inf0)
        val_global_idx = va_idx[m_va_np]

    elif graph_policy == "released_addr_addr_archival":
        assert isinstance(graph_obj, PartitionedHomogeneousGraph)
        assert graph_obj.train_csr_in is not None
        val_inference_mode = "exact_full_graph_partition_isolated"

        tr_idx = graph_obj.train_node_indices
        va_idx = graph_obj.val_node_indices
        x_tr_np = x_scaled_all[tr_idx]
        y_tr_np = y_all[tr_idx].astype(np.float32)
        tr_labeled_local = np.flatnonzero(train_labeled_global[tr_idx]).astype(np.int32)

        x_va_t = torch.from_numpy(x_scaled_all[va_idx]).to(device)
        m_va_np = val_labeled_global[va_idx]
        y_va_np = y_all[va_idx][m_va_np]
        ei_va_in = torch.from_numpy(graph_obj.val_edge_index_in).to(device)
        ei_va_out = (
            torch.from_numpy(graph_obj.val_edge_index_out).to(device)
            if arch_key == "graphsage_dir"
            else None
        )

        csr_in = graph_obj.train_csr_in
        csr_out = graph_obj.train_csr_out if arch_key == "graphsage_dir" else None

        for epoch in range(1, max_epochs + 1):
            model.train()
            rng_ep = np.random.default_rng(seed * 10007 + epoch)
            perm = tr_labeled_local[rng_ep.permutation(len(tr_labeled_local))]
            ep_loss_sum = 0.0
            ep_count = 0

            for start in range(0, len(perm), batch_size):
                batch_seeds = perm[start : start + batch_size]
                if arch_key == "graphsage_self_only":
                    x_b = torch.from_numpy(x_tr_np[batch_seeds]).to(device)
                    y_b = torch.from_numpy(y_tr_np[batch_seeds]).to(device)
                    ei_in_b = torch.empty((2, 0), dtype=torch.long, device=device)
                    ei_out_b = None
                    n_s = len(batch_seeds)
                    if epoch == 1:
                        sampled_nodes_acc.append(n_s)
                        sampled_edges_acc.append(0)
                else:
                    sub = sample_k_hop_temporal_subgraph(
                        seed_targets=batch_seeds,
                        cutoff=1,  # archival dummy timestamp = 1
                        csr_in=csr_in,
                        csr_out=csr_out,
                        fanouts=fanouts,
                        seed=seed,
                        epoch=epoch,
                    )
                    x_b = torch.from_numpy(x_tr_np[sub.global_node_ids]).to(device)
                    y_b = torch.from_numpy(y_tr_np[batch_seeds]).to(device)
                    ei_in_b = torch.from_numpy(sub.edge_index_in).to(device)
                    ei_out_b = (
                        torch.from_numpy(sub.edge_index_out).to(device)
                        if sub.edge_index_out is not None
                        else None
                    )
                    n_s = sub.num_seed_targets
                    if epoch == 1:
                        sampled_nodes_acc.append(len(sub.global_node_ids))
                        e_cnt = int(sub.edge_index_in.shape[1]) + (
                            int(sub.edge_index_out.shape[1])
                            if sub.edge_index_out is not None
                            else 0
                        )
                        sampled_edges_acc.append(e_cnt)

                optimizer.zero_grad(set_to_none=True)
                logits_b = _forward_model(model, arch_key, x_b, ei_in_b, ei_out_b)
                loss = criterion(logits_b[:n_s], y_b)
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
                ep_loss_sum += float(loss.item()) * n_s
                ep_count += n_s

            train_loss = ep_loss_sum / max(ep_count, 1)

            model.eval()
            with torch.inference_mode():
                logits_va = _forward_model(model, arch_key, x_va_t, ei_va_in, ei_va_out)
                va_probs = (
                    torch.sigmoid(logits_va[torch.from_numpy(m_va_np).to(device)])
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            ev = compute_metrics(y_va_np, va_probs, threshold=0.5, include_ranking=False)
            val_ap = float(ev["metrics"]["average_precision"])
            val_auc = float(ev["metrics"]["roc_auc"])
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_ap": val_ap,
                    "val_roc_auc": val_auc,
                    "optimizer_steps": optimizer_steps,
                }
            )
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        t_inf0 = time.perf_counter()
        model.eval()
        with torch.inference_mode():
            best_logits_va = _forward_model(model, arch_key, x_va_t, ei_va_in, ei_va_out)
            best_val_probs = (
                torch.sigmoid(best_logits_va[torch.from_numpy(m_va_np).to(device)])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        inference_duration_sec = float(time.perf_counter() - t_inf0)
        val_global_idx = va_idx[m_va_np]

    else:
        # Policy B: timestamped_addr_projection (strict per-cutoff training & exact per-cutoff val!)
        assert isinstance(graph_obj, ProjectedAddressGraph)
        val_inference_mode = "exact_per_cutoff_full_graph_steps_30_34"
        node_first_step = dataset.addresses.first_seen_step
        y_float_all = y_all.astype(np.float32)

        # Group labeled training targets by their EXACT discrete cutoff t_target in 1..train_end
        cutoff_groups: list[tuple[int, np.ndarray]] = []
        for c in range(1, train_end + 1):
            c_nodes = np.flatnonzero(train_labeled_global & (node_first_step == c)).astype(np.int32)
            if len(c_nodes) > 0:
                cutoff_groups.append((c, c_nodes))

        val_global_ref = np.flatnonzero(val_labeled_global)
        y_va_np = y_all[val_global_ref]
        csr_in = graph_obj.csr_in
        csr_out = graph_obj.csr_out if arch_key == "graphsage_dir" else None

        for epoch in range(1, max_epochs + 1):
            model.train()
            rng_ep = np.random.default_rng(seed * 10007 + epoch)
            # Build cutoff-pure mini-batches, then shuffle batch order deterministically!
            epoch_batches: list[tuple[int, np.ndarray]] = []
            for c, c_nodes in cutoff_groups:
                perm_c = c_nodes[rng_ep.permutation(len(c_nodes))]
                for start in range(0, len(perm_c), batch_size):
                    epoch_batches.append((c, perm_c[start : start + batch_size]))
            batch_order = rng_ep.permutation(len(epoch_batches))

            ep_loss_sum = 0.0
            ep_count = 0
            for b_i in batch_order.tolist():
                c, batch_seeds = epoch_batches[b_i]
                if arch_key == "graphsage_self_only":
                    x_b = torch.from_numpy(x_scaled_all[batch_seeds]).to(device)
                    y_b = torch.from_numpy(y_float_all[batch_seeds]).to(device)
                    ei_in_b = torch.empty((2, 0), dtype=torch.long, device=device)
                    ei_out_b = None
                    n_s = len(batch_seeds)
                    if epoch == 1:
                        sampled_nodes_acc.append(n_s)
                        sampled_edges_acc.append(0)
                else:
                    sub = sample_k_hop_temporal_subgraph(
                        seed_targets=batch_seeds,
                        cutoff=c,
                        csr_in=csr_in,
                        csr_out=csr_out,
                        fanouts=fanouts,
                        seed=seed,
                        epoch=epoch,
                    )
                    x_b = torch.from_numpy(x_scaled_all[sub.global_node_ids]).to(device)
                    y_b = torch.from_numpy(y_float_all[batch_seeds]).to(device)
                    ei_in_b = torch.from_numpy(sub.edge_index_in).to(device)
                    ei_out_b = (
                        torch.from_numpy(sub.edge_index_out).to(device)
                        if sub.edge_index_out is not None
                        else None
                    )
                    n_s = sub.num_seed_targets
                    if epoch == 1:
                        sampled_nodes_acc.append(len(sub.global_node_ids))
                        e_cnt = int(sub.edge_index_in.shape[1]) + (
                            int(sub.edge_index_out.shape[1])
                            if sub.edge_index_out is not None
                            else 0
                        )
                        sampled_edges_acc.append(e_cnt)

                optimizer.zero_grad(set_to_none=True)
                logits_b = _forward_model(model, arch_key, x_b, ei_in_b, ei_out_b)
                loss = criterion(logits_b[:n_s], y_b)
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
                ep_loss_sum += float(loss.item()) * n_s
                ep_count += n_s

            train_loss = ep_loss_sum / max(ep_count, 1)

            _, va_probs = _eval_exact_a2_cutoffs(
                model,
                arch_key,
                x_scaled_all,
                node_first_step,
                val_labeled_global,
                graph_obj,
                device,
                train_end=train_end,
                val_end=val_end,
            )
            ev = compute_metrics(y_va_np, va_probs, threshold=0.5, include_ranking=False)
            val_ap = float(ev["metrics"]["average_precision"])
            val_auc = float(ev["metrics"]["roc_auc"])
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_ap": val_ap,
                    "val_roc_auc": val_auc,
                    "optimizer_steps": optimizer_steps,
                }
            )
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        t_inf0 = time.perf_counter()
        val_global_idx, best_val_probs = _eval_exact_a2_cutoffs(
            model,
            arch_key,
            x_scaled_all,
            node_first_step,
            val_labeled_global,
            graph_obj,
            device,
            train_end=train_end,
            val_end=val_end,
        )
        inference_duration_sec = float(time.perf_counter() - t_inf0)

    train_duration_sec = float(time.perf_counter() - t_train0)
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else None
    )
    peak_rss_mb = _peak_rss_mb()

    # 5. Save artifacts & verify exact checkpoint reload parity
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "model.pt"
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "arch_key": arch_key,
            "in_channels": in_channels,
            "arch_meta": arch_meta,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    prep_path = out_path / "preprocessing.joblib"
    joblib.dump(
        {
            "scaler": prep.scaler,
            "feature_names": list(prep.feature_names),
            "imputed_columns": prep.imputed_columns,
            "constant_columns_in_fit": list(prep.constant_columns_in_fit),
            "fit_sample_count": prep.fit_sample_count,
        },
        prep_path,
    )

    # Fresh reload verification
    reloaded_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    fresh_model, _ = _build_m43_model(
        arch_key,
        in_channels,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        dropout=dropout,
        activation=activation,
    )
    fresh_model.load_state_dict(reloaded_ckpt["state_dict"])
    fresh_model = fresh_model.to(device)
    fresh_model.eval()
    reloaded_prep = joblib.load(prep_path)
    x_perm_raw = np.array(x_raw[permitted_idx], dtype=np.float32, copy=True)
    for col_name, fill_val in reloaded_prep["imputed_columns"].items():
        j = reloaded_prep["feature_names"].index(col_name)
        nans = np.isnan(x_perm_raw[:, j])
        if np.any(nans):
            x_perm_raw[nans, j] = np.float32(fill_val)
    x_reloaded_all = np.zeros_like(x_raw, dtype=np.float32)
    x_reloaded_all[permitted_idx] = reloaded_prep["scaler"].transform(x_perm_raw)

    if task == "transaction" or graph_policy == "released_addr_addr_archival":
        assert isinstance(graph_obj, PartitionedHomogeneousGraph)
        va_idx_r = graph_obj.val_node_indices
        x_va_r = torch.from_numpy(x_reloaded_all[va_idx_r]).to(device)
        m_va_r = val_labeled_global[va_idx_r]
        ei_va_in_r = torch.from_numpy(graph_obj.val_edge_index_in).to(device)
        ei_va_out_r = (
            torch.from_numpy(graph_obj.val_edge_index_out).to(device)
            if arch_key == "graphsage_dir"
            else None
        )
        with torch.inference_mode():
            r_logits = _forward_model(fresh_model, arch_key, x_va_r, ei_va_in_r, ei_va_out_r)
            reloaded_probs = (
                torch.sigmoid(r_logits[torch.from_numpy(m_va_r).to(device)])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
    else:
        assert isinstance(graph_obj, ProjectedAddressGraph)
        _, reloaded_probs = _eval_exact_a2_cutoffs(
            fresh_model,
            arch_key,
            x_reloaded_all,
            dataset.addresses.first_seen_step,
            val_labeled_global,
            graph_obj,
            device,
            train_end=train_end,
            val_end=val_end,
        )

    reload_max_abs_diff = float(np.max(np.abs(best_val_probs - reloaded_probs)))

    # 6. Compute validation metrics & threshold selection (validation ONLY)
    y_val_true = y_all[val_global_idx]
    ref_eval = compute_metrics(y_val_true, best_val_probs, threshold=0.5, include_ranking=False)
    sel_thr = select_threshold(y_val_true, best_val_probs, objective="f1")
    opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
    opt_eval = compute_metrics(y_val_true, best_val_probs, threshold=opt_thr, include_ranking=False)
    y_val_pred_opt = (best_val_probs >= opt_thr).astype(np.int64)

    # Save predictions, history, threshold, metrics, config, graph manifest, artifact manifest
    pred_df = pd.DataFrame(
        {
            "entity_id": entity_ids[val_global_idx],
            "time_step": entity_steps[val_global_idx],
            "y_true": y_val_true,
            "y_prob": best_val_probs,
            "y_pred_opt": y_val_pred_opt,
        }
    )
    pred_path = out_path / "validation_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    hist_path = out_path / "training_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)

    thr_path = out_path / "threshold.json"
    thr_path.write_text(
        json.dumps(
            {
                "threshold": opt_thr,
                "objective": "f1",
                "source": "validation_in_sample_selection_conditioned",
                "feasible": bool(sel_thr.feasible),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    graph_manifest_path = out_path / "graph_manifest.json"
    graph_manifest_path.write_text(json.dumps(graph_obj.manifest, indent=2), encoding="utf-8")

    mean_sampled_nodes = float(np.mean(sampled_nodes_acc)) if sampled_nodes_acc else None
    mean_sampled_edges = float(np.mean(sampled_edges_acc)) if sampled_edges_acc else None

    val_metrics_payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "task": task,
        "feature_set": feature_set,
        "graph_policy": graph_policy,
        "arch_key": arch_key,
        "direction_mode": arch_meta["direction_mode"],
        "seed": seed,
        "test_set_evaluated": False,
        "val_inference_mode": val_inference_mode,
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "optimizer_steps": optimizer_steps,
        "train_duration_sec": train_duration_sec,
        "inference_duration_sec": inference_duration_sec,
        "graph_build_duration_sec": graph_build_sec,
        "peak_cpu_rss_mb": peak_rss_mb,
        "peak_cuda_mb": peak_cuda_mb,
        "mean_sampled_nodes_per_batch_epoch1": mean_sampled_nodes,
        "mean_sampled_edges_per_batch_epoch1": mean_sampled_edges,
        "reload_max_abs_diff": reload_max_abs_diff,
        "reference_threshold_0_5": ref_eval,
        "optimized_threshold_validation_in_sample": {
            "selection_conditioned": True,
            **opt_eval,
        },
    }
    metrics_file.write_text(json.dumps(val_metrics_payload, indent=2), encoding="utf-8")

    cfg_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "task": task,
        "feature_set": feature_set,
        "feature_dim": in_channels,
        "feature_names_sha256": _sha256_text("|".join(feature_names)),
        "provenance_status": prov_status,
        "graph_policy": graph_policy,
        "arch_key": arch_key,
        "direction_mode": arch_meta["direction_mode"],
        "self_loop_policy": arch_meta["self_loop_policy"],
        "model_family": arch_meta["model_family"],
        "model_params": arch_meta["model_params"],
        "parameter_count": param_count,
        "training": {
            "optimizer": "Adam",
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": "BCEWithLogitsLoss",
            "positive_class_weight": None,
            "max_epochs": max_epochs,
            "patience": patience,
            "checkpoint_selection": "validation_ap",
            "threshold_selection": "validation_f1_in_sample",
            "seed": seed,
            "device": str(device),
            "batch_size": None if task == "transaction" else batch_size,
            "fanouts": None if task == "transaction" else list(fanouts),
            "val_inference_mode": val_inference_mode,
        },
        "preprocessing": prep_metadata,
        "cohort": {
            "split_protocol": split_protocol,
            "n_train_labeled": int(np.sum(train_labeled_global)),
            "n_val_labeled": len(val_global_idx),
            "val_illicit_count": int(np.sum(y_val_true == 1)),
            "val_licit_count": int(np.sum(y_val_true == 0)),
        },
        "provenance": {
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "permission_basis_doc": permission_basis_doc,
        },
    }
    cfg_file.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    # SHA-256 manifest of saved artifacts
    art_manifest = {
        fname: _sha256_file(out_path / fname)
        for fname in [
            "config.json",
            "graph_manifest.json",
            "model.pt",
            "preprocessing.joblib",
            "training_history.csv",
            "validation_predictions.csv",
            "validation_metrics.json",
            "threshold.json",
        ]
    }
    (out_path / "artifact_manifest.json").write_text(
        json.dumps(art_manifest, indent=2), encoding="utf-8"
    )

    # Free GPU memory cleanly between sequential runs
    del model, fresh_model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ref_m = ref_eval["metrics"]
    opt_m = opt_eval["metrics"]
    return M43GNNResult(
        run_id=run_id,
        task=task,
        feature_set=feature_set,
        graph_policy=graph_policy,
        arch_key=arch_key,
        direction_mode=str(arch_meta["direction_mode"]),
        feature_dim=in_channels,
        parameter_count=param_count,
        seed=seed,
        n_train_labeled=int(np.sum(train_labeled_global)),
        n_val_labeled=len(val_global_idx),
        val_prevalence=float(ref_eval["illicit_prevalence"]),
        val_ap=float(ref_m["average_precision"]),
        val_roc_auc=float(ref_m["roc_auc"]),
        val_f1_05=float(ref_m["f1"]),
        val_threshold_opt=opt_thr,
        val_f1_opt=float(opt_m["f1"]),
        val_prec_opt=float(opt_m["precision"]),
        val_rec_opt=float(opt_m["recall"]),
        val_mcc_opt=None if opt_m["mcc"] is None else float(opt_m["mcc"]),
        val_balanced_acc_opt=float(opt_m["balanced_accuracy"]),
        best_epoch=best_epoch,
        total_epochs=len(history),
        optimizer_steps=optimizer_steps,
        train_duration_sec=train_duration_sec,
        inference_duration_sec=inference_duration_sec,
        graph_build_duration_sec=graph_build_sec,
        peak_cpu_rss_mb=peak_rss_mb,
        peak_cuda_mb=peak_cuda_mb,
        reload_max_abs_diff=reload_max_abs_diff,
        val_inference_mode=val_inference_mode,
        artifact_dir=str(out_path),
    )


__all__ = [
    "ALL_M43_ARCHITECTURES",
    "DEFAULT_SEED",
    "SCHEMA_VERSION",
    "GNNArchitectureKey",
    "M43GNNResult",
    "M43RunSpec",
    "build_m43_experiment_manifest",
    "run_single_elliptic_pp_gnn_experiment",
]
