"""Milestone 4.3.2 — Controlled 30-Run T4 DSE Confirmation Runner.

Executes the prespecified 6-configuration x 5-seed (`42, 123, 2024, 3407, 7777`) controlled
confirmation study in two blocks:
- Block 1 (20 runs): C0_dir_baseline, C1_dir_dse, C2_dir_param_matched, C3_dir_noise_control
- Block 2 (10 runs): C4_self_only_baseline, C5_self_only_dse

Saves runs strictly under:
    ``experiments/elliptic_pp/gnn/structural_positional_confirmation/transaction_t4/<variant>/seed_<seed>/``

Reuses ``cryptoguard.graph.encodings``, ``cryptoguard.models.gnn.build_gnn_model``, and
``cryptoguard.data.elliptic_pp`` without altering any pilot or frozen historical artifacts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.data.elliptic_pp import (
    REL_TX_SPENDS_TO_TX,
    EllipticPlusPlusDataset,
    EllipticPlusPlusLoader,
    build_transaction_split,
    build_tx_homogeneous_graphs,
    preprocess_node_features,
    select_transaction_feature_set,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.graph.encodings import (
    DirectedSEConfig,
    SnapshotEncodingResult,
    compute_snapshot_graph_encodings,
)
from cryptoguard.models.gnn import build_gnn_model, build_gnn_optimizer_param_groups

SCHEMA_VERSION = "4.3.2-dse-confirmation-1.0"
NOISE_RNG_SALT = 90432
NOISE_DIM = 6
CONFIRMATION_SEEDS: tuple[int, ...] = (42, 123, 2024, 3407, 7777)

DEFAULT_OUTPUT_ROOT = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_confirmation"
)
DEFAULT_REPORT_DIR = ROOT / "reports" / "milestone_4_3_2_confirmation"

PROTECTED_ROOTS: tuple[Path, ...] = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_encoding",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_ablation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_confirmation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "transaction",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "address",
    ROOT / "experiments" / "elliptic_pp" / "tabular",
    ROOT / "experiments" / "gnn",
    ROOT / "experiments" / "tabular",
)

ExtraFeatureMode = Literal["none", "directed_se", "noise_6d"]
BackboneMode = Literal["directional_separate", "self_only"]


@dataclass(frozen=True)
class ConfirmationVariantSpec:
    """Prespecified Milestone 4.3.2 controlled DSE confirmation variant."""

    variant_id: str
    block: int
    label: str
    backbone_mode: BackboneMode
    extra_feature_mode: ExtraFeatureMode
    expected_input_dim: int
    hidden_dim: int
    expected_params: int
    active_params_note: str


CONFIRMATION_VARIANTS: tuple[ConfirmationVariantSpec, ...] = (
    ConfirmationVariantSpec(
        variant_id="C0_dir_baseline",
        block=1,
        label="Dir-GraphSAGE MEAN (h=64, baseline)",
        backbone_mode="directional_separate",
        extra_feature_mode="none",
        expected_input_dim=18,
        hidden_dim=64,
        expected_params=15_937,
        active_params_note="All 15,937 parameters active.",
    ),
    ConfirmationVariantSpec(
        variant_id="C1_dir_dse",
        block=1,
        label="Dir-GraphSAGE MEAN + Directed SE (h=64)",
        backbone_mode="directional_separate",
        extra_feature_mode="directed_se",
        expected_input_dim=24,
        hidden_dim=64,
        expected_params=17_089,
        active_params_note="All 17,089 parameters active (+1,152 vs C0).",
    ),
    ConfirmationVariantSpec(
        variant_id="C2_dir_param_matched",
        block=1,
        label="Dir-GraphSAGE MEAN (h=67, param-matched)",
        backbone_mode="directional_separate",
        extra_feature_mode="none",
        expected_input_dim=18,
        hidden_dim=67,
        expected_params=17_287,
        active_params_note="All 17,287 parameters active (+198 / +1.16% vs C1).",
    ),
    ConfirmationVariantSpec(
        variant_id="C3_dir_noise_control",
        block=1,
        label="Dir-GraphSAGE MEAN + 6d Noise Control (h=64)",
        backbone_mode="directional_separate",
        extra_feature_mode="noise_6d",
        expected_input_dim=24,
        hidden_dim=64,
        expected_params=17_089,
        active_params_note="All 17,089 parameters active (exact input-shape & param match to C1).",
    ),
    ConfirmationVariantSpec(
        variant_id="C4_self_only_baseline",
        block=2,
        label="Self-Only GraphSAGE (h=64, baseline)",
        backbone_mode="self_only",
        extra_feature_mode="none",
        expected_input_dim=18,
        hidden_dim=64,
        expected_params=10_689,
        active_params_note=(
            "Nominal 10,689 params via empty-edge SAGEConv includes 5,312 inactive "
            "neighborhood weights (lin_l.weight); 5,377 active root+bias+head params."
        ),
    ),
    ConfirmationVariantSpec(
        variant_id="C5_self_only_dse",
        block=2,
        label="Self-Only GraphSAGE + Directed SE (h=64)",
        backbone_mode="self_only",
        extra_feature_mode="directed_se",
        expected_input_dim=24,
        hidden_dim=64,
        expected_params=11_457,
        active_params_note=(
            "Nominal 11,457 params via empty-edge SAGEConv includes 5,696 inactive "
            "neighborhood weights (lin_l.weight); 5,761 active root+bias+head params."
        ),
    ),
)

VARIANT_BY_ID: dict[str, ConfirmationVariantSpec] = {v.variant_id: v for v in CONFIRMATION_VARIANTS}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode())
    h.update(str(c.dtype).encode())
    h.update(c.tobytes())
    return h.hexdigest()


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


def assert_not_protected(path: Path) -> None:
    """Reject any target path equal to or descending from a protected experiment namespace."""
    norm_target = os.path.normcase(str(path.resolve()))
    for prot in PROTECTED_ROOTS:
        norm_prot = os.path.normcase(str(prot.resolve()))
        if norm_target == norm_prot or norm_target.startswith(norm_prot + os.sep):
            raise ValueError(
                f"Refusing to write inside protected experiment namespace: {path} (matches {prot})."
            )


def generate_entity_aligned_noise_features(
    tx_ids: np.ndarray,
    eligible_mask: np.ndarray,
    *,
    seed: int,
    noise_dim: int = NOISE_DIM,
) -> tuple[np.ndarray, tuple[str, ...], str]:
    """Generate deterministic, entity-aligned standard-normal noise for eligible nodes ONLY.

    Guarantees:
    - Uses an isolated ``PCG64([int(seed), NOISE_RNG_SALT])`` RNG stream that never touches
      global ``random``, ``np.random``, or ``torch`` RNG states.
    - Assigns noise strictly in canonical ascending ``tx_ids`` order over ``eligible_mask``
      nodes only (``time_step <= val_end``), so permuting eligible rows preserves each
      transaction's exact noise vector and held-out nodes (``> val_end``) never participate
      in noise generation (remaining ``0.0``).
    - Fixed across all epochs (never resampled).
    """
    ids = np.asarray(tx_ids)
    elig = np.asarray(eligible_mask, dtype=bool)
    if ids.ndim != 1 or elig.ndim != 1 or len(ids) != len(elig):
        raise ValueError("tx_ids and eligible_mask must be matching 1D arrays.")
    if noise_dim < 1:
        raise ValueError(f"noise_dim must be >= 1, got {noise_dim}.")

    elig_idx = np.flatnonzero(elig)
    elig_ids = ids[elig_idx]
    if len(elig_ids) > 1 and len(np.unique(elig_ids)) != len(elig_ids):
        raise ValueError("Eligible tx_ids must be unique for entity-aligned noise generation.")

    # Sort eligible nodes by canonical ascending tx_id
    canon_ord = np.argsort(elig_ids, kind="mergesort")
    canon_global_idx = elig_idx[canon_ord]

    rng = np.random.Generator(np.random.PCG64([int(seed), NOISE_RNG_SALT]))
    noise_canon = rng.standard_normal(size=(len(canon_global_idx), noise_dim)).astype(np.float32)

    out = np.zeros((len(ids), noise_dim), dtype=np.float32)
    out[canon_global_idx] = noise_canon
    names = tuple(f"noise_ctrl_{j:02d}" for j in range(noise_dim))
    noise_sha = _array_sha256(out[elig_idx])
    return out, names, noise_sha


def build_confirmation_model(
    spec: ConfirmationVariantSpec,
    in_channels: int,
    *,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: str = "relu",
) -> nn.Module:
    """Instantiate C0–C3 (Directional GraphSAGE MEAN) or C4–C5 (empty-edge GraphSAGE MEAN)."""
    direction_mode = "separate" if spec.backbone_mode == "directional_separate" else "incoming"
    model = build_gnn_model(
        "graphsage",
        in_channels,
        params={
            "hidden_dim": spec.hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": direction_mode,
        },
    )
    actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if actual_params != spec.expected_params:
        raise ValueError(
            f"Parameter count mismatch for {spec.variant_id}: expected {spec.expected_params}, "
            f"got {actual_params} (in_channels={in_channels}, hidden_dim={spec.hidden_dim})."
        )
    return model


def forward_confirmation_model(
    model: nn.Module,
    spec: ConfirmationVariantSpec,
    x: torch.Tensor,
    edge_index_in: torch.Tensor,
    edge_index_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute forward pass enforcing empty edge index for C4/C5 self-only controls."""
    if spec.backbone_mode == "self_only":
        empty = torch.empty((2, 0), dtype=torch.long, device=x.device)
        return model(x, empty)
    assert edge_index_out is not None
    return model(x, edge_index_in, edge_index_out=edge_index_out)


def collect_confirmation_source_fingerprint() -> dict[str, Any]:
    """Deterministic SHA-256 fingerprint of the relevant encoding, model, data, and runner code."""
    rel_files = sorted(
        [
            "scripts/run_t4_dse_confirmation.py",
            "src/cryptoguard/graph/encodings/__init__.py",
            "src/cryptoguard/graph/encodings/directed_se.py",
            "src/cryptoguard/graph/encodings/pipeline.py",
            "src/cryptoguard/models/gnn/graphsage.py",
            "src/cryptoguard/models/gnn/__init__.py",
            "src/cryptoguard/data/elliptic_pp/feature_sets.py",
            "src/cryptoguard/data/elliptic_pp/homogeneous_graphs.py",
            "src/cryptoguard/data/elliptic_pp/loader.py",
            "src/cryptoguard/data/elliptic_pp/splits.py",
            "src/cryptoguard/evaluation/metrics.py",
            "src/cryptoguard/evaluation/thresholding.py",
        ]
    )
    file_hashes: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in rel_files:
        fp = ROOT / rel
        if fp.is_file():
            fh = _sha256_file(fp)
            file_hashes[rel] = fh
            h.update(f"{rel}:{fh}\n".encode())
    return {
        "file_count": len(file_hashes),
        "combined_sha256": h.hexdigest(),
        "files": file_hashes,
    }


def _prepare_variant_inputs(
    dataset: EllipticPlusPlusDataset,
    x_t4_raw: np.ndarray,
    t4_names: tuple[str, ...],
    dse_res: SnapshotEncodingResult,
    spec: ConfirmationVariantSpec,
    *,
    seed: int,
    train_end: int = 29,
    val_end: int = 34,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    """Build train-only standardized input matrix ``(N_total, in_dim)`` for ``(spec, seed)``."""
    tx = dataset.transactions
    tx_split = build_transaction_split(tx, train_end=train_end, val_end=val_end)
    elig_mask = tx.time_step <= val_end
    elig_idx = np.flatnonzero(elig_mask)

    extra_meta: dict[str, Any] = {"extra_feature_mode": spec.extra_feature_mode}
    if spec.extra_feature_mode == "none":
        x_raw = np.array(x_t4_raw, dtype=np.float32, copy=True)
        feat_names = t4_names
        extra_meta["extra_feature_sha256"] = None
    elif spec.extra_feature_mode == "directed_se":
        x_raw = np.concatenate([x_t4_raw, dse_res.features], axis=1).astype(np.float32, copy=False)
        feat_names = t4_names + dse_res.feature_names
        extra_meta["extra_feature_sha256"] = dse_res.feature_sha256
        extra_meta["encoding_config"] = dse_res.config_dict
    elif spec.extra_feature_mode == "noise_6d":
        noise_x, noise_names, noise_sha = generate_entity_aligned_noise_features(
            tx.tx_ids, elig_mask, seed=seed, noise_dim=NOISE_DIM
        )
        x_raw = np.concatenate([x_t4_raw, noise_x], axis=1).astype(np.float32, copy=False)
        feat_names = t4_names + noise_names
        extra_meta["extra_feature_sha256"] = noise_sha
        extra_meta["noise_rng_policy"] = {
            "generator": "PCG64",
            "seed_tuple": [int(seed), NOISE_RNG_SALT],
            "canonical_order": "ascending_eligible_tx_ids",
            "held_out_excluded": True,
            "resampled_per_epoch": False,
        }
    else:
        raise ValueError(f"Unsupported extra_feature_mode: {spec.extra_feature_mode!r}")

    if x_raw.shape[1] != spec.expected_input_dim:
        raise ValueError(
            f"Input dim mismatch for {spec.variant_id}: expected {spec.expected_input_dim}, "
            f"got {x_raw.shape[1]}."
        )

    prep = preprocess_node_features(
        x_raw[elig_idx],
        feature_names=feat_names,
        fit_mask=tx_split.train_time[elig_idx],
        node_type="transaction",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled_all = np.zeros_like(x_raw, dtype=np.float32)
    x_scaled_all[elig_idx] = prep.x
    extra_meta["preprocessing"] = {
        "scaled": prep.scaled,
        "missing_strategy": prep.missing_strategy,
        "fit_sample_count": prep.fit_sample_count,
        "constant_columns_in_fit": list(prep.constant_columns_in_fit),
        "preprocessed_eligible_sha256": _array_sha256(prep.x),
    }
    return x_scaled_all, feat_names, extra_meta


def _train_single_confirmation_run(
    dataset: EllipticPlusPlusDataset,
    graph_obj: Any,
    x_t4_raw: np.ndarray,
    t4_names: tuple[str, ...],
    dse_res: SnapshotEncodingResult,
    spec: ConfirmationVariantSpec,
    *,
    seed: int,
    output_root: Path,
    source_fp: dict[str, Any],
    dataset_hashes: dict[str, str],
    max_epochs: int = 200,
    patience: int = 20,
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    dropout: float = 0.3,
    train_end: int = 29,
    val_end: int = 34,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Execute, save, and reload-verify one (variant, seed) confirmation run."""
    run_dir = output_root / "transaction_t4" / spec.variant_id / f"seed_{seed}"
    assert_not_protected(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Prepare features BEFORE seeding global RNG streams (strict RNG isolation for C3 noise!)
    t_prep0 = time.perf_counter()
    x_scaled_all, feat_names, extra_meta = _prepare_variant_inputs(
        dataset,
        x_t4_raw,
        t4_names,
        dse_res,
        spec,
        seed=seed,
        train_end=train_end,
        val_end=val_end,
    )
    extra_build_sec = (
        float(dse_res.build_duration_sec)
        if spec.extra_feature_mode == "directed_se"
        else (
            float(time.perf_counter() - t_prep0) if spec.extra_feature_mode == "noise_6d" else 0.0
        )
    )

    # Now seed PyTorch / NumPy / Python RNG cleanly for model init and dropout
    _seed_everything(seed)

    model = build_confirmation_model(
        spec,
        x_scaled_all.shape[1],
        num_layers=2,
        dropout=dropout,
        activation="relu",
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(
        build_gnn_optimizer_param_groups(model, weight_decay=weight_decay), lr=lr
    )
    criterion = nn.BCEWithLogitsLoss()

    tx = dataset.transactions
    tx_split = build_transaction_split(tx, train_end=train_end, val_end=val_end)
    tr_idx = graph_obj.train_node_indices
    va_idx = graph_obj.val_node_indices
    y_all = tx.y.astype(np.int64, copy=False)

    x_tr_t = torch.from_numpy(x_scaled_all[tr_idx]).to(device)
    y_tr_t = torch.from_numpy(y_all[tr_idx].astype(np.float32)).to(device)
    m_tr_t = torch.from_numpy(tx_split.train_labeled[tr_idx]).to(device)
    ei_tr_in = torch.from_numpy(graph_obj.train_edge_index_in).to(device)
    ei_tr_out = (
        torch.from_numpy(graph_obj.train_edge_index_out).to(device)
        if spec.backbone_mode == "directional_separate"
        else None
    )

    x_va_t = torch.from_numpy(x_scaled_all[va_idx]).to(device)
    m_va_np = tx_split.val_labeled[va_idx]
    m_va_t = torch.from_numpy(m_va_np).to(device)
    y_va_np = y_all[va_idx][m_va_np]
    ei_va_in = torch.from_numpy(graph_obj.val_edge_index_in).to(device)
    ei_va_out = (
        torch.from_numpy(graph_obj.val_edge_index_out).to(device)
        if spec.backbone_mode == "directional_separate"
        else None
    )

    history: list[dict[str, Any]] = []
    best_val_ap = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    t_train0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits_tr = forward_confirmation_model(model, spec, x_tr_t, ei_tr_in, ei_tr_out)
        loss = criterion(logits_tr[m_tr_t], y_tr_t[m_tr_t])
        loss.backward()
        optimizer.step()
        train_loss = float(loss.item())

        model.eval()
        with torch.inference_mode():
            logits_va = forward_confirmation_model(model, spec, x_va_t, ei_va_in, ei_va_out)
            va_probs = torch.sigmoid(logits_va[m_va_t]).detach().cpu().numpy().astype(np.float64)
        ev = compute_metrics(y_va_np, va_probs, threshold=0.5, include_ranking=False)
        val_ap = float(ev["metrics"]["average_precision"])
        val_auc = float(ev["metrics"]["roc_auc"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_ap": val_ap,
                "val_roc_auc": val_auc,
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

    train_duration_sec = float(time.perf_counter() - t_train0)
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    peak_cpu_mb = _peak_rss_mb()

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        best_logits_va = forward_confirmation_model(model, spec, x_va_t, ei_va_in, ei_va_out)
        best_val_probs = (
            torch.sigmoid(best_logits_va[m_va_t]).detach().cpu().numpy().astype(np.float64)
        )

    # Save checkpoint & verify immediate reload parity
    ckpt_path = run_dir / "model.pt"
    torch.save(best_state, ckpt_path)
    reloaded = build_confirmation_model(
        spec, x_scaled_all.shape[1], num_layers=2, dropout=dropout, activation="relu"
    ).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.inference_mode():
        rl_probs = (
            torch.sigmoid(
                forward_confirmation_model(reloaded, spec, x_va_t, ei_va_in, ei_va_out)[m_va_t]
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    reload_max_abs_diff = float(np.max(np.abs(best_val_probs - rl_probs)))
    assert reload_max_abs_diff <= 1e-5, f"Reload parity failed: {reload_max_abs_diff}"

    # Validation metrics (0.5 + validation-only F1 threshold)
    m_ref = compute_metrics(y_va_np, best_val_probs, threshold=0.5, include_ranking=False)[
        "metrics"
    ]
    sel_thr = select_threshold(y_va_np, best_val_probs, objective="f1")
    opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
    m_opt = compute_metrics(y_va_np, best_val_probs, threshold=opt_thr, include_ranking=False)[
        "metrics"
    ]

    val_in_deg = np.bincount(graph_obj.val_edge_index_in[1], minlength=len(va_idx))
    val_out_deg = np.bincount(graph_obj.val_edge_index_in[0], minlength=len(va_idx))
    val_global_idx = va_idx[m_va_np]
    pred_df = pd.DataFrame(
        {
            "entity_id": tx.tx_ids[val_global_idx],
            "time_step": tx.time_step[val_global_idx],
            "y_true": y_va_np,
            "y_prob": best_val_probs,
            "in_degree": val_in_deg[m_va_np],
            "out_degree": val_out_deg[m_va_np],
        }
    )
    pred_path = run_dir / "validation_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    hist_path = run_dir / "training_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)

    cfg_obj = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "milestone": "Milestone 4.3.2 — Controlled Multi-Seed DSE Confirmation",
        "variant_id": spec.variant_id,
        "block": spec.block,
        "label": spec.label,
        "task": "transaction",
        "feature_set": "tx_provenance_restricted_18",
        "graph_policy": (
            "transaction_step_close"
            if spec.backbone_mode == "directional_separate"
            else "self_only_empty_edges"
        ),
        "backbone_mode": spec.backbone_mode,
        "extra_feature_meta": extra_meta,
        "input_dim": int(x_scaled_all.shape[1]),
        "hidden_dim": spec.hidden_dim,
        "feature_names": list(feat_names),
        "parameter_count": int(trainable_params),
        "active_params_note": spec.active_params_note,
        "model_config": {
            "model_family": "graphsage",
            "aggregation": "mean",
            "direction_mode": (
                "separate" if spec.backbone_mode == "directional_separate" else "self_only"
            ),
            "hidden_dim": spec.hidden_dim,
            "num_layers": 2,
            "activation": "relu",
            "dropout": dropout,
        },
        "training_config": {
            "optimizer": "Adam",
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": "BCEWithLogitsLoss",
            "pos_weight": None,
            "max_epochs": max_epochs,
            "patience": patience,
            "checkpoint_selection": "val_ap",
            "threshold_selection": "val_f1",
            "execution_mode": "full_batch_exact",
            "seed": seed,
            "device": str(device),
        },
        "split_config": {
            "train_steps": [1, train_end],
            "val_steps": [train_end + 1, val_end],
            "held_out_steps": [val_end + 1, 49],
            "n_train_labeled": int(np.sum(tx_split.train_labeled)),
            "n_val_labeled": len(y_va_np),
            "test_set_evaluated": False,
        },
        "source_code_fingerprint": source_fp,
        "dataset_source_hashes": dataset_hashes,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "test_set_evaluated": False,
    }
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    summary_obj = {
        "schema_version": SCHEMA_VERSION,
        "variant_id": spec.variant_id,
        "block": spec.block,
        "label": spec.label,
        "backbone_mode": spec.backbone_mode,
        "extra_feature_mode": spec.extra_feature_mode,
        "seed": seed,
        "input_dim": int(x_scaled_all.shape[1]),
        "hidden_dim": spec.hidden_dim,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "val_ap": float(m_ref["average_precision"]),
        "val_roc_auc": float(m_ref["roc_auc"]),
        "val_f1_05": float(m_ref["f1"]),
        "val_threshold_opt": opt_thr,
        "val_f1_opt": float(m_opt["f1"]),
        "val_precision_opt": float(m_opt["precision"]),
        "val_recall_opt": float(m_opt["recall"]),
        "val_mcc_opt": float(m_opt["mcc"]) if m_opt["mcc"] is not None else float("nan"),
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "encoding_build_duration_sec": extra_build_sec,
        "train_duration_sec": train_duration_sec,
        "end_to_end_duration_sec": float(extra_build_sec + train_duration_sec),
        "peak_cpu_rss_mb": peak_cpu_mb,
        "peak_cuda_mb": peak_cuda_mb,
        "reload_max_abs_diff": reload_max_abs_diff,
        "execution_status": "completed",
        "test_set_evaluated": False,
    }
    summ_path = run_dir / "summary.json"
    summ_path.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    manifest_files = {}
    for fp in (cfg_path, summ_path, ckpt_path, hist_path, pred_path):
        rel_key = fp.relative_to(ROOT).as_posix() if fp.is_relative_to(ROOT) else fp.name
        manifest_files[rel_key] = {
            "sha256": _sha256_file(fp),
            "size_bytes": int(fp.stat().st_size),
        }
    manifest_obj = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "variant_id": spec.variant_id,
        "seed": seed,
        "execution_status": "completed",
        "test_set_evaluated": False,
        "config_canonical_sha256": _canonical_json_sha256(cfg_obj),
        "source_code_fingerprint": source_fp["combined_sha256"],
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "predictions_sha256": _sha256_file(pred_path),
        "files": manifest_files,
    }
    (run_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest_obj, indent=2), encoding="utf-8"
    )

    del model, reloaded, x_tr_t, y_tr_t, m_tr_t, ei_tr_in, ei_tr_out, x_va_t, ei_va_in, ei_va_out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary_obj


def run_confirmation(
    *,
    mode: Literal["preflight", "run"] = "preflight",
    block: Literal["all", "1", "2"] = "all",
    seeds: tuple[int, ...] = CONFIRMATION_SEEDS,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    max_epochs: int = 200,
    patience: int = 20,
    device_str: str = "cuda",
    data_dir: Path | None = None,
    dataset_override: EllipticPlusPlusDataset | None = None,
    train_end: int = 29,
    val_end: int = 34,
) -> dict[str, Any]:
    """Run execution-path preflight or execute Blocks 1 and/or 2 of the 30-run study."""
    assert_not_protected(output_root)
    if dataset_override is not None:
        ds = dataset_override
    else:
        ds = EllipticPlusPlusLoader(data_dir=data_dir).load(load_addr_addr=False)

    tx = ds.transactions
    rel = ds.relations[REL_TX_SPENDS_TO_TX]
    sel_t4 = select_transaction_feature_set(tx, "tx_provenance_restricted_18")
    graph_obj = build_tx_homogeneous_graphs(ds, train_end=train_end, val_end=val_end)
    source_fp = collect_confirmation_source_fingerprint()
    dataset_hashes = {
        k: _sha256_file(Path(p)) for k, p in sorted(ds.source_files.items()) if Path(p).is_file()
    }

    # Compute DSE once strictly across eligible snapshots 1..val_end
    dse_res = compute_snapshot_graph_encodings(
        tx.num_nodes,
        tx.time_step,
        tx.tx_ids,
        rel.src,
        rel.dst,
        encoding_kind="directed_se",
        max_time_step=val_end,
        train_end=train_end,
        dse_config=DirectedSEConfig(max_hops=3, apply_log1p=True),
        require_no_cross_step_edges=True,
    )
    assert dse_res.aggregate_diagnostics["all_snapshots_dag"] is True
    assert dse_res.aggregate_diagnostics["nonfinite_entries"] == 0

    selected_variants = [
        v for v in CONFIRMATION_VARIANTS if block == "all" or str(v.block) == block
    ]

    if mode == "preflight":
        # Full execution-path preflight across ALL 30 (variant, seed) combinations (zero training!)
        checked: list[dict[str, Any]] = []
        for spec in selected_variants:
            for seed in seeds:
                run_dir = output_root / "transaction_t4" / spec.variant_id / f"seed_{seed}"
                assert_not_protected(run_dir)
                x_sc, _, meta = _prepare_variant_inputs(
                    ds,
                    sel_t4.x,
                    sel_t4.feature_names,
                    dse_res,
                    spec,
                    seed=seed,
                    train_end=train_end,
                    val_end=val_end,
                )
                m = build_confirmation_model(spec, x_sc.shape[1])
                p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)
                assert p_cnt == spec.expected_params
                checked.append(
                    {
                        "variant_id": spec.variant_id,
                        "block": spec.block,
                        "seed": seed,
                        "input_dim": int(x_sc.shape[1]),
                        "hidden_dim": spec.hidden_dim,
                        "parameters": p_cnt,
                        "fit_samples": meta["preprocessing"]["fit_sample_count"],
                        "extra_sha12": (
                            str(meta["extra_feature_sha256"])[:12]
                            if meta["extra_feature_sha256"]
                            else "none"
                        ),
                    }
                )
                del m
        # Verify 1-step forward on CUDA for widest directional (C3) and self-only (C5)
        cuda_ok = False
        peak_smoke_mb = 0.0
        if device_str == "cuda" and torch.cuda.is_available():
            dev = torch.device("cuda")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            tr_idx = graph_obj.train_node_indices
            ei_in = torch.from_numpy(graph_obj.train_edge_index_in).to(dev)
            ei_out = torch.from_numpy(graph_obj.train_edge_index_out).to(dev)
            for vid_s in ("C2_dir_param_matched", "C3_dir_noise_control", "C5_self_only_dse"):
                sp_v = VARIANT_BY_ID[vid_s]
                x_sc, _, _ = _prepare_variant_inputs(
                    ds,
                    sel_t4.x,
                    sel_t4.feature_names,
                    dse_res,
                    sp_v,
                    seed=42,
                    train_end=train_end,
                    val_end=val_end,
                )
                m_s = build_confirmation_model(sp_v, x_sc.shape[1]).to(dev)
                x_t = torch.from_numpy(x_sc[tr_idx]).to(dev)
                out = forward_confirmation_model(m_s, sp_v, x_t, ei_in, ei_out)
                assert out.shape == (len(tr_idx),) and bool(torch.isfinite(out).all())
                del m_s, x_t, out
            peak_smoke_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024))
            del ei_in, ei_out
            torch.cuda.empty_cache()
            cuda_ok = True

        print(
            f"CONFIRMATION_PREFLIGHT_OK: checked={len(checked)} configs | "
            f"src_sha={source_fp['combined_sha256'][:12]} | dse_sha={dse_res.feature_sha256[:12]} | "
            f"cuda_smoke={cuda_ok} ({peak_smoke_mb:.1f} MiB)"
        )
        return {
            "mode": "preflight",
            "checked_count": len(checked),
            "checked": checked,
            "cuda_smoke": cuda_ok,
            "peak_smoke_mb": peak_smoke_mb,
            "source_fp": source_fp["combined_sha256"],
        }

    completed: list[dict[str, Any]] = []
    for spec in selected_variants:
        for seed in seeds:
            s = _train_single_confirmation_run(
                ds,
                graph_obj,
                sel_t4.x,
                sel_t4.feature_names,
                dse_res,
                spec,
                seed=seed,
                output_root=output_root,
                source_fp=source_fp,
                dataset_hashes=dataset_hashes,
                max_epochs=max_epochs,
                patience=patience,
                train_end=train_end,
                val_end=val_end,
                device_str=device_str,
            )
            completed.append(s)
            print(
                f"[B{spec.block}] {spec.variant_id:22s} seed={seed:4d} | "
                f"dim={s['input_dim']:2d} h={s['hidden_dim']:2d} params={s['trainable_parameters']:,} | "
                f"AP={s['val_ap']:.6f} AUC={s['val_roc_auc']:.4f} F1opt={s['val_f1_opt']:.4f} | "
                f"ep={s['best_epoch']:3d}/{s['total_epochs']:3d} | "
                f"t={s['train_duration_sec']:.2f}s VRAM={s['peak_cuda_mb']:.1f}MB "
                f"rl={s['reload_max_abs_diff']:.1e}"
            )
    return {"mode": "run", "block": block, "completed_count": len(completed), "runs": completed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Milestone 4.3.2 Controlled DSE Confirmation Runner"
    )
    parser.add_argument("--mode", choices=["preflight", "run"], default="preflight")
    parser.add_argument("--block", choices=["all", "1", "2"], default="all")
    parser.add_argument("--seeds", type=str, default="42,123,2024,3407,7777")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    seed_tuple = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    out = run_confirmation(
        mode=args.mode,
        block=args.block,
        seeds=seed_tuple,
        output_root=args.output_root,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device_str=args.device,
        data_dir=args.data_dir,
    )
    print(f"DSE_CONFIRMATION_MODE={out['mode']} STATUS=OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
