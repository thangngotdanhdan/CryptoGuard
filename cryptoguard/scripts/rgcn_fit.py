import json
import math
import time
from pathlib import Path

import numpy as np
import rgcn_temporal as t
import run_heterogeneous_graphsage as h
import torch
import verify_m441 as v
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cryptoguard.models.gnn.rgcn import RGCN, StudyConfig


def _ensure_finite_json(obj):
    if isinstance(obj, dict):
        return {str(k): _ensure_finite_json(val) for k, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_ensure_finite_json(val) for val in obj]
    if isinstance(obj, np.ndarray):
        return [_ensure_finite_json(val) for val in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float in JSON output: {f}")
        return f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json(path: Path, data) -> None:
    clean = _ensure_finite_json(data)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")


def _select_best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(y_score, dtype=np.float64)
    if y_arr.ndim != 1 or s_arr.ndim != 1 or len(y_arr) != len(s_arr) or len(y_arr) == 0:
        raise ValueError("y_true and y_score must be non-empty 1D arrays of equal length")
    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s_arr[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    distinct_idx = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp_d = tp[distinct_idx]
    fp_d = fp[distinct_idx]
    thr_d = s_sorted[distinct_idx]
    total_pos = int(y_arr.sum())
    denom = tp_d + fp_d + total_pos
    f1_d = np.where(denom > 0, 2.0 * tp_d / denom, 0.0)
    best_f1 = float(np.max(f1_d))
    tied = np.nonzero(f1_d >= best_f1 - 1e-12)[0]
    return float(np.max(thr_d[tied]))


class EarlyStopper:
    def __init__(self, patience: int = 20):
        self.patience = int(patience)
        self.best_ap = -math.inf
        self.best_epoch = 0
        self.best_state_dict = None
        self.epochs_no_improve = 0

    def step(self, epoch: int, val_ap: float, model: torch.nn.Module) -> bool:
        if not math.isfinite(val_ap):
            raise ValueError(f"Non-finite val_ap at epoch {epoch}: {val_ap}")
        if val_ap > self.best_ap:
            self.best_ap = float(val_ap)
            self.best_epoch = int(epoch)
            self.best_state_dict = {
                k: val.detach().cpu().clone() for k, val in model.state_dict().items()
            }
            self.epochs_no_improve = 0
            return False
        self.epochs_no_improve += 1
        return self.epochs_no_improve >= self.patience


def _check_memory_guards(device: torch.device) -> tuple[float, float, float]:
    peak_cpu_mib = float(h._peak_rss_mb())
    if not math.isfinite(peak_cpu_mib) or peak_cpu_mib > 8192.0:
        raise MemoryError(f"CPU peak RSS exceeded guard: {peak_cpu_mib:.2f} MiB > 8192 MiB")
    if device.type == "cuda" and torch.cuda.is_available():
        peak_cuda_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        reserved_mib = float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
    else:
        peak_cuda_mib = 0.0
        reserved_mib = 0.0
    if not math.isfinite(reserved_mib) or reserved_mib > 7000.0:
        raise MemoryError(f"CUDA reserved memory exceeded guard: {reserved_mib:.2f} MiB > 7000 MiB")
    return peak_cpu_mib, peak_cuda_mib, reserved_mib


def _validate_eval_outputs(
    ordered_idx,
    probs,
    val_indices: np.ndarray,
    ids: np.ndarray,
    steps: np.ndarray,
    train_end: int,
    val_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    idx_arr = np.asarray(ordered_idx, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    if not np.array_equal(idx_arr, val_indices):
        raise ValueError("Evaluation ordered_idx does not match np.flatnonzero(val)")
    if len(p_arr) != len(idx_arr):
        raise ValueError("Evaluation probs length mismatch")
    if not np.isfinite(p_arr).all() or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("Evaluation probs must be finite and in [0, 1]")
    val_ids = ids[idx_arr]
    if len(np.unique(val_ids)) != len(val_ids):
        raise ValueError("Validation IDs are not unique")
    val_steps = steps[idx_arr]
    expected_steps = set(range(train_end + 1, val_end + 1))
    actual_steps = set(np.unique(val_steps).tolist())
    if not actual_steps.issubset(expected_steps) or actual_steps != expected_steps:
        raise ValueError(
            f"Validation step coverage mismatch: {sorted(actual_steps)} vs {sorted(expected_steps)}"
        )
    return idx_arr, p_arr


def fit(plan: dict, run: dict, ctx, spec, stage: Path) -> dict:
    stage_path = Path(stage)
    if not stage_path.exists() or not stage_path.is_dir() or any(stage_path.iterdir()):
        raise ValueError("stage must be an existing empty directory")
    if spec.task not in ("transaction", "address"):
        raise ValueError(f"Unsupported spec.task: {spec.task}")

    cfg = run["config"]
    StudyConfig.from_dict(cfg)
    seed = int(cfg["seed"])
    train_end = int(cfg.get("train_end", 29))
    val_end = int(cfg.get("val_end", 34))

    device = torch.device("cuda")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    h._seed_everything(seed)
    model = RGCN(
        ctx.in_channels_by_type(),
        spec.relations,
        spec.task,
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        dropout=float(cfg.get("dropout", 0.3)),
        mode=cfg["mode"],
        num_bases=int(cfg.get("num_bases", 1)),
    ).to(device)

    ids, steps, y, train, val = v.fields(ctx, spec.task)
    train_mask = np.asarray(train, dtype=bool)
    val_mask = np.asarray(val, dtype=bool)
    train_indices = np.flatnonzero(train_mask)
    val_indices = np.flatnonzero(val_mask)

    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Train and validation masks must be non-empty")
    if not np.all(steps[train_indices] <= train_end):
        raise ValueError("Training indices exceed train_end cutoff")
    if len(np.unique(ids[val_indices])) != len(val_indices):
        raise ValueError("Validation IDs must be unique")

    subs = h.prebuild_exact_hetero_val_subgraphs(
        store=ctx.store,
        target_node_type=spec.task,
        val_labeled_mask=val_mask,
        edge_types=spec.relations,
        train_end=train_end,
        val_end=val_end,
        temporal_mode="cumulative_prefix",
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005)
    stopper = EarlyStopper(patience=20)
    history = []
    total_updates = 0
    start_time = time.perf_counter()

    for epoch in range(1, 201):
        model.train()
        seen_batches = []
        epoch_loss_sum = 0.0
        epoch_count = 0
        epoch_updates = 0

        for c, idx in t.train_batches(ctx, spec, seed, epoch):
            idx_arr = np.asarray(idx, dtype=np.int64)
            seen_batches.append(idx_arr)
            sub = t.sample(ctx, spec, c, idx, seed, epoch)
            logits, loss = t.loss_for(model, ctx, spec, sub, idx, device)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise ValueError(f"Non-finite logits or loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if grads:
                grad_norms = torch.stack([g.detach().norm() for g in grads])
                if not torch.isfinite(grad_norms).all():
                    raise ValueError(f"Non-finite gradients at epoch {epoch}")
            optimizer.step()

            batch_n = len(idx_arr)
            epoch_loss_sum += float(loss.detach().item()) * batch_n
            epoch_count += batch_n
            epoch_updates += 1
            total_updates += 1

        if epoch_count != len(train_indices) or not np.array_equal(
            np.sort(np.concatenate(seen_batches)), train_indices
        ):
            raise ValueError(f"Epoch {epoch} did not cover every training label exactly once")

        avg_loss = epoch_loss_sum / epoch_count
        if not math.isfinite(avg_loss):
            raise ValueError(f"Non-finite average loss at epoch {epoch}")

        model.eval()
        ordered_idx, probs, _stats = h.eval_exact_hetero_cutoffs(
            model=model,
            ctx=ctx,
            spec=spec,
            device=device,
            precomputed_val_subgraphs=subs,
        )
        idx_arr, p_arr = _validate_eval_outputs(
            ordered_idx, probs, val_indices, ids, steps, train_end, val_end
        )
        val_ap = float(average_precision_score(y[idx_arr], p_arr))
        if not math.isfinite(val_ap):
            raise ValueError(f"Non-finite val_ap at epoch {epoch}")

        history.append(
            {
                "epoch": int(epoch),
                "val_ap": val_ap,
                "loss": float(avg_loss),
                "updates": int(epoch_updates),
            }
        )
        print(
            f"epoch={epoch} loss={avg_loss:.6f} val_ap={val_ap:.6f} updates={epoch_updates}",
            flush=True,
        )

        _check_memory_guards(device)
        if stopper.step(epoch, val_ap, model):
            break

    if stopper.best_state_dict is None:
        raise RuntimeError("No valid checkpoint saved during training")

    model.load_state_dict(stopper.best_state_dict)
    model.eval()
    ordered_idx, probs, _stats = h.eval_exact_hetero_cutoffs(
        model=model,
        ctx=ctx,
        spec=spec,
        device=device,
        precomputed_val_subgraphs=subs,
    )
    idx_arr, p_arr = _validate_eval_outputs(
        ordered_idx, probs, val_indices, ids, steps, train_end, val_end
    )
    y_val = np.asarray(y[idx_arr], dtype=np.int64)

    threshold_opt = _select_best_threshold(y_val, p_arr)
    decision05 = (p_arr >= 0.5).astype(np.int64)
    decision_opt = (p_arr >= threshold_opt).astype(np.int64)

    ap = float(average_precision_score(y_val, p_arr))
    roc_auc = float(roc_auc_score(y_val, p_arr))
    f1_05 = float(f1_score(y_val, decision05, zero_division=0))
    f1_opt = float(f1_score(y_val, decision_opt, zero_division=0))
    precision_opt = float(precision_score(y_val, decision_opt, zero_division=0))
    recall_opt = float(recall_score(y_val, decision_opt, zero_division=0))
    mcc_opt = float(matthews_corrcoef(y_val, decision_opt))

    peak_cpu_mib, peak_cuda_mib, reserved_mib = _check_memory_guards(device)
    seconds = float(time.perf_counter() - start_time)

    torch.save(stopper.best_state_dict, stage_path / "weights.pt")
    np.savez(
        stage_path / "scores.npz",
        indices=idx_arr,
        ids=ids[idx_arr].astype(str),
        steps=steps[idx_arr],
        y=y_val,
        p=p_arr,
        decision05=decision05,
        decision_opt=decision_opt,
    )
    _write_json(stage_path / "history.json", history)
    _write_json(stage_path / "run.json", run)
    _write_json(
        stage_path / "preprocessing.json",
        {
            "tx_prep_meta": ctx.tx_prep_meta,
            "addr_prep_meta": ctx.addr_prep_meta,
            "tx_scaler": {
                "mean_": np.asarray(ctx.tx_scaler.mean_).tolist(),
                "scale_": np.asarray(ctx.tx_scaler.scale_).tolist(),
            },
            "addr_scaler": {
                "mean_": np.asarray(ctx.addr_scaler.mean_).tolist(),
                "scale_": np.asarray(ctx.addr_scaler.scale_).tolist(),
            },
        },
    )

    summary = {
        "run_id": run["run_id"],
        "seed": seed,
        "code": cfg["code"],
        "mode": cfg["mode"],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(stopper.best_epoch),
        "epochs": len(history),
        "updates": int(total_updates),
        "seconds": seconds,
        "peak_cpu_mib": peak_cpu_mib,
        "peak_cuda_mib": peak_cuda_mib,
        "reserved_mib": reserved_mib,
        "held_out_evaluated": False,
        "deterministic_flags": {
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        },
        "ap": ap,
        "roc_auc": roc_auc,
        "f1_05": f1_05,
        "f1_opt": f1_opt,
        "precision_opt": precision_opt,
        "recall_opt": recall_opt,
        "mcc_opt": mcc_opt,
        "threshold_opt": threshold_opt,
    }
    _write_json(stage_path / "summary.json", summary)
    return summary
