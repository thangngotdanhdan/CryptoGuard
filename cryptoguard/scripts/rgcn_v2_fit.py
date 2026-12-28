"""Deterministic M4.4.2 R-GCN training and canonical exact evaluation."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import rgcn_fit as rf
import rgcn_temporal as t
import run_heterogeneous_graphsage as h
import torch
import verify_m441 as v
from rgcn_v2_core import DeterministicRGCN, capture_rng, restore_rng, setup, threshold
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cryptoguard.models.gnn.rgcn import StudyConfig


def _as_1d_int64(arr: object, name: str, *, allow_empty: bool = False) -> np.ndarray:
    raw = np.asarray(arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {raw.shape}")
    if raw.size == 0:
        if not allow_empty:
            raise ValueError(f"{name} must be non-empty")
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(raw.dtype, np.integer) or raw.dtype == np.bool_ or np.any(raw < 0):
        raise ValueError(f"{name} must be non-negative integers, got {raw.dtype}")
    return raw.astype(np.int64, copy=False)


def _clone_state(obj, *, pack_numpy: bool = False):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if pack_numpy and isinstance(obj, np.ndarray):
        arr = (
            np.array(obj, dtype=np.int64, copy=True)
            if obj.dtype in (np.uint32, np.uint16)
            else np.ascontiguousarray(obj).view(np.int64).copy()
            if obj.dtype == np.uint64
            else np.ascontiguousarray(obj).copy()
        )
        return {"__ndarray_dtype__": obj.dtype.name, "data": torch.from_numpy(arr)}
    if pack_numpy and isinstance(obj, (np.bool_, np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _clone_state(val, pack_numpy=pack_numpy) for k, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return (tuple if isinstance(obj, tuple) else list)(
            _clone_state(val, pack_numpy=pack_numpy) for val in obj
        )
    return obj


def _unpack_rng(obj):
    if isinstance(obj, dict):
        if (
            len(obj) == 2
            and isinstance(obj.get("__ndarray_dtype__"), str)
            and isinstance(obj.get("data"), torch.Tensor)
        ):
            dtype, arr = np.dtype(obj["__ndarray_dtype__"]), obj["data"].detach().cpu().numpy()
            return (
                arr.view(np.uint64).copy()
                if dtype == np.uint64
                else np.array(arr, dtype=dtype, copy=True)
            )
        return {k: _unpack_rng(val) for k, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return (tuple if isinstance(obj, tuple) else list)(_unpack_rng(val) for val in obj)
    return obj.detach().cpu().clone() if isinstance(obj, torch.Tensor) else obj


def _bitwise_equal_f64(a: np.ndarray, b: np.ndarray) -> bool:
    aa, bb = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    return aa.shape == bb.shape and bool(np.array_equal(aa.view(np.uint64), bb.view(np.uint64)))


def _build_model(ctx, spec, study_cfg: StudyConfig, device: torch.device) -> torch.nn.Module:
    return DeterministicRGCN(
        ctx.in_channels_by_type(),
        spec.relations,
        spec.task,
        hidden_dim=study_cfg.hidden_dim,
        dropout=study_cfg.dropout,
        mode=study_cfg.mode,
        num_bases=study_cfg.num_bases,
    ).to(device)


def _eval_and_validate(
    model, ctx, spec, device, subs, val_indices, ids, steps, train_end: int, val_end: int
):
    ordered_idx, val_logits, val_probs = exact_eval(model, ctx, spec, device, subs)
    idx_arr, p_arr = rf._validate_eval_outputs(
        ordered_idx, val_probs, val_indices, ids, steps, train_end, val_end
    )
    logits_arr = np.asarray(val_logits, dtype=np.float64)
    if logits_arr.shape != idx_arr.shape or not np.isfinite(logits_arr).all():
        raise ValueError("Non-finite or invalid validation logits")
    return idx_arr, logits_arr, p_arr


def canonical_forward(
    model,
    x: Mapping[str, torch.Tensor],
    ei: Mapping[tuple[str, str, str], torch.Tensor | None],
    node_ids: Mapping[str, np.ndarray],
    task: str,
    targets: np.ndarray,
) -> torch.Tensor:
    """Run model on local rows sorted by ascending global ID and restore target order."""
    if not all(isinstance(m, Mapping) for m in (x, ei, node_ids)):
        raise TypeError("x, ei, and node_ids must be mappings")
    if task not in x or task not in node_ids:
        raise ValueError(f"Missing target node type {task!r} in x or node_ids")
    targets_arr = _as_1d_int64(targets, "targets", allow_empty=True)
    x_canon, sorted_gids_by_type, inv_by_type = {}, {}, {}
    for nt in sorted(x):
        feat = x[nt]
        if not isinstance(feat, torch.Tensor) or feat.ndim != 2:
            raise ValueError(f"Features for node type {nt!r} must be a 2D Tensor")
        if nt in node_ids:
            gids = _as_1d_int64(node_ids[nt], f"node_ids[{nt!r}]", allow_empty=True)
        elif feat.shape[0] == 0:
            gids = np.empty(0, dtype=np.int64)
        else:
            raise ValueError(f"Missing node_ids for node type {nt!r}")
        if gids.size != feat.shape[0]:
            raise ValueError(f"Row count mismatch for {nt!r}: {feat.shape[0]} vs {gids.size}")
        if gids.size <= 1 or np.all(gids[:-1] < gids[1:]):
            sorted_gids, x_canon[nt], inv_np = gids, feat, np.arange(gids.size, dtype=np.int64)
        else:
            order = np.argsort(gids, kind="mergesort")
            sorted_gids = gids[order]
            if np.any(sorted_gids[:-1] == sorted_gids[1:]):
                raise ValueError(f"Duplicate global node IDs for node type {nt!r}")
            x_canon[nt] = feat.index_select(
                0, torch.as_tensor(order, dtype=torch.long, device=feat.device)
            )
            inv_np = np.empty(gids.size, dtype=np.int64)
            inv_np[order] = np.arange(gids.size, dtype=np.int64)
        sorted_gids_by_type[nt] = sorted_gids
        inv_by_type[nt] = torch.as_tensor(inv_np, dtype=torch.long, device=feat.device)
    ei_canon: dict[tuple[str, str, str], torch.Tensor | None] = {}
    for et in sorted(ei):
        if not isinstance(et, tuple) or len(et) != 3:
            raise ValueError(f"Edge type must be a 3-tuple, got {et!r}")
        edge_index = ei[et]
        if edge_index is None:
            ei_canon[et] = None
            continue
        if not isinstance(edge_index, torch.Tensor):
            raise TypeError(f"edge_index for {et!r} must be a Tensor")
        if (
            edge_index.ndim != 2
            or edge_index.shape[0] != 2
            or edge_index.is_floating_point()
            or edge_index.is_complex()
            or edge_index.dtype == torch.bool
        ):
            raise ValueError(
                f"Invalid edge_index for {et!r}: shape={tuple(edge_index.shape)}, dtype={edge_index.dtype}"
            )
        if edge_index.shape[1] == 0:
            ei_canon[et] = edge_index
            continue
        src_type, _, dst_type = et
        if src_type not in inv_by_type or dst_type not in inv_by_type:
            raise ValueError(f"Missing endpoint node type for non-empty edges {et!r}")
        inv_src, inv_dst = (
            inv_by_type[src_type].to(edge_index.device),
            inv_by_type[dst_type].to(edge_index.device),
        )
        src_idx, dst_idx = edge_index[0].to(torch.long), edge_index[1].to(torch.long)
        if (
            inv_src.shape[0] == 0
            or inv_dst.shape[0] == 0
            or int(src_idx.min().item()) < 0
            or int(src_idx.max().item()) >= inv_src.shape[0]
            or int(dst_idx.min().item()) < 0
            or int(dst_idx.max().item()) >= inv_dst.shape[0]
        ):
            raise ValueError(f"Edge indices out of bounds for {et!r}")
        src_new, dst_new = inv_src.index_select(0, src_idx), inv_dst.index_select(0, dst_idx)
        src_order = torch.sort(src_new, stable=True).indices
        final_order = src_order.index_select(
            0, torch.sort(dst_new.index_select(0, src_order), stable=True).indices
        )
        ei_canon[et] = torch.stack(
            (src_new.index_select(0, final_order), dst_new.index_select(0, final_order)), dim=0
        )
    task_gids = sorted_gids_by_type[task]
    target_pos = np.searchsorted(task_gids, targets_arr)
    if targets_arr.size > 0 and (
        np.any(target_pos >= task_gids.size)
        or not np.array_equal(task_gids[target_pos], targets_arr)
    ):
        raise ValueError(f"All targets must exist in node_ids[{task!r}]")
    logits_all = model(x_canon, ei_canon)
    if (
        not isinstance(logits_all, torch.Tensor)
        or logits_all.ndim != 1
        or logits_all.shape[0] != task_gids.size
    ):
        raise ValueError(f"Model must return 1D logits of length {task_gids.size}")
    return logits_all.index_select(
        0, torch.as_tensor(target_pos, dtype=torch.long, device=logits_all.device)
    )


def exact_eval(
    model, ctx, spec, device: torch.device, subs: Mapping[int, tuple[np.ndarray, object]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact validation subgraphs canonically and return (idx, logits, probs)."""
    if spec.task not in ("transaction", "address"):
        raise ValueError(f"Unsupported spec.task: {spec.task!r}")
    if not isinstance(subs, Mapping) or not subs:
        raise ValueError("subs must be a non-empty mapping of cutoff -> (step_targets, sub)")
    if any(
        isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not (30 <= int(c) <= 34)
        for c in subs
    ):
        raise ValueError("Validation cutoffs must be integers in 30..34")
    cutoffs = sorted((int(c), c) for c in subs)
    step_attr, mask_attr = (
        ("tx_steps", "tx_val_labeled")
        if spec.task == "transaction"
        else ("addr_first_step", "addr_val_labeled")
    )
    ctx_steps = expected_val_ids = None
    if hasattr(ctx, step_attr) and hasattr(ctx, mask_attr):
        ctx_steps = np.asarray(getattr(ctx, step_attr))
        expected_val_ids = np.flatnonzero(np.asarray(getattr(ctx, mask_attr), dtype=bool)).astype(
            np.int64, copy=False
        )
        if expected_val_ids.size == 0 or not np.all(
            (ctx_steps[expected_val_ids] >= 30) & (ctx_steps[expected_val_ids] <= 34)
        ):
            raise ValueError("Validation targets must be non-empty and in cutoffs 30..34")
    x_dict, idx_parts, logit_parts, prob_parts = ctx.x_dict_for_variant(spec), [], [], []
    has_mode = hasattr(model, "training") and hasattr(model, "eval") and hasattr(model, "train")
    was_training = bool(model.training) if has_mode else False
    if has_mode:
        model.eval()
    try:
        with torch.no_grad():
            for cutoff, raw_c in cutoffs:
                step_targets, sub = subs[raw_c]
                targets_arr = _as_1d_int64(step_targets, f"step_targets[{cutoff}]")
                num_seeds = int(sub.num_seed_targets)
                task_gids = _as_1d_int64(
                    sub.global_node_ids_by_type[spec.task], f"global_node_ids[{spec.task!r}]"
                )
                if (
                    (hasattr(sub, "cutoff") and int(sub.cutoff) != cutoff)
                    or num_seeds != targets_arr.size
                    or task_gids.size < num_seeds
                    or not np.array_equal(task_gids[:num_seeds], targets_arr)
                ):
                    raise ValueError(f"Subgraph target metadata mismatch at cutoff {cutoff}")
                if ctx_steps is not None and not np.all(ctx_steps[targets_arr] == cutoff):
                    raise ValueError(f"step_targets do not all belong to cutoff {cutoff}")
                x, ei = h._subgraph_to_device_tensors(sub, x_dict, device)
                logits_fp32 = canonical_forward(
                    model, x, ei, sub.global_node_ids_by_type, spec.task, targets_arr
                ).to(dtype=torch.float32)
                probs_fp32 = torch.sigmoid(logits_fp32)
                if (
                    logits_fp32.shape != (targets_arr.size,)
                    or not torch.isfinite(logits_fp32).all()
                    or not torch.isfinite(probs_fp32).all()
                ):
                    raise ValueError(
                        f"Invalid validation logits or probabilities at cutoff {cutoff}"
                    )
                idx_parts.append(targets_arr)
                logit_parts.append(
                    logits_fp32.detach().cpu().numpy().astype(np.float64, copy=False)
                )
                prob_parts.append(probs_fp32.detach().cpu().numpy().astype(np.float64, copy=False))
    finally:
        if has_mode:
            model.train(was_training)
    all_idx = np.concatenate(idx_parts).astype(np.int64, copy=False)
    order = np.argsort(all_idx, kind="mergesort")
    ordered_idx = all_idx[order]
    ordered_logits = np.concatenate(logit_parts).astype(np.float64, copy=False)[order]
    ordered_probs = np.concatenate(prob_parts).astype(np.float64, copy=False)[order]
    if (
        (ordered_idx.size > 1 and np.any(ordered_idx[:-1] == ordered_idx[1:]))
        or (expected_val_ids is not None and not np.array_equal(ordered_idx, expected_val_ids))
        or np.any((ordered_probs < 0.0) | (ordered_probs > 1.0))
    ):
        raise ValueError("exact_eval validation indices or probabilities failed checks")
    return ordered_idx, ordered_logits, ordered_probs


def fit(plan: dict, run: dict, ctx, spec, stage: Path) -> dict:
    """Train DeterministicRGCN under M4.4.2 protocol and verify bitwise checkpoint reload."""
    if not isinstance(plan, Mapping) or plan.get("training_authorized") is not True:
        raise PermissionError(
            "Training is not authorized: plan['training_authorized'] must be True"
        )
    stage_path = Path(stage)
    if not stage_path.exists() or not stage_path.is_dir() or any(stage_path.iterdir()):
        raise ValueError("stage must be an existing empty directory")
    if (
        spec.task not in ("transaction", "address")
        or not isinstance(run, Mapping)
        or "config" not in run
        or "run_id" not in run
    ):
        raise ValueError("Invalid spec.task or run mapping")
    study_cfg = StudyConfig.from_dict(run["config"])
    seed, train_end, val_end = study_cfg.seed, study_cfg.train_end, study_cfg.val_end
    setup(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = _build_model(ctx, spec, study_cfg, device)
    ids, steps, y, train, val = v.fields(ctx, spec.task)
    ids_arr, steps_arr, y_arr = np.asarray(ids), np.asarray(steps), np.asarray(y)
    train_mask, val_mask = np.asarray(train, dtype=bool), np.asarray(val, dtype=bool)
    train_indices, val_indices = np.flatnonzero(train_mask), np.flatnonzero(val_mask)
    if train_indices.size == 0 or val_indices.size == 0 or np.any(train_mask & val_mask):
        raise ValueError("Train and validation masks must be non-empty and disjoint")
    if not np.all(
        (steps_arr[train_indices] >= 1) & (steps_arr[train_indices] <= train_end)
    ) or not np.all((steps_arr[val_indices] > train_end) & (steps_arr[val_indices] <= val_end)):
        raise ValueError("Train/validation indices violate cutoff bounds")
    if len(np.unique(ids_arr[val_indices])) != val_indices.size or not np.all(
        np.isfinite(y_arr[val_indices]) & ((y_arr[val_indices] == 0) | (y_arr[val_indices] == 1))
    ):
        raise ValueError("Validation IDs must be unique and labels must be finite 0/1")
    subs = h.prebuild_exact_hetero_val_subgraphs(
        store=ctx.store,
        target_node_type=spec.task,
        val_labeled_mask=val_mask,
        edge_types=spec.relations,
        train_end=train_end,
        val_end=val_end,
        temporal_mode="cumulative_prefix",
    )
    optimizer, stopper = (
        torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005),
        rf.EarlyStopper(patience=20),
    )
    best_opt_state = best_rng_state = selected_idx = selected_logits = selected_probs = None
    history, total_updates, start_time = [], 0, time.perf_counter()
    for epoch in range(1, 201):
        model.train()
        seen_batches, epoch_loss_sum, epoch_count, epoch_updates = [], 0.0, 0, 0
        for c, idx in t.train_batches(ctx, spec, seed, epoch):
            if int(c) < 1 or int(c) > train_end:
                raise ValueError(f"Training cutoff out of bounds: {int(c)}")
            idx_arr = np.asarray(idx, dtype=np.int64)
            seen_batches.append(idx_arr)
            logits, loss = t.loss_for(
                model, ctx, spec, t.sample(ctx, spec, c, idx, seed, epoch), idx, device
            )
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise ValueError(f"Non-finite logits or loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if grads and not torch.isfinite(torch.stack([g.detach().norm() for g in grads])).all():
                raise ValueError(f"Non-finite gradients at epoch {epoch}")
            optimizer.step()
            epoch_loss_sum += float(loss.detach().item()) * len(idx_arr)
            epoch_count += len(idx_arr)
            epoch_updates += 1
            total_updates += 1
        if (
            not seen_batches
            or epoch_count != len(train_indices)
            or not np.array_equal(np.sort(np.concatenate(seen_batches)), train_indices)
        ):
            raise ValueError(f"Epoch {epoch} did not cover every training label exactly once")
        if any(
            not torch.isfinite(p.detach()).all() for p in model.parameters()
        ) or not math.isfinite(avg_loss := epoch_loss_sum / epoch_count):
            raise ValueError(f"Non-finite parameters or average loss at epoch {epoch}")
        model.eval()
        idx_arr, logits_arr, p_arr = _eval_and_validate(
            model, ctx, spec, device, subs, val_indices, ids_arr, steps_arr, train_end, val_end
        )
        val_ap = float(average_precision_score(y_arr[idx_arr], p_arr))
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
        rf._check_memory_guards(device)
        prev_best = stopper.best_epoch
        should_stop = stopper.step(epoch, val_ap, model)
        if stopper.best_epoch != prev_best:
            best_opt_state, best_rng_state = (
                _clone_state(optimizer.state_dict()),
                _clone_state(capture_rng(), pack_numpy=True),
            )
            selected_idx, selected_logits, selected_probs = (
                idx_arr.copy(),
                logits_arr.copy(),
                p_arr.copy(),
            )
        if should_stop:
            break
    if any(
        x is None
        for x in (
            stopper.best_state_dict,
            best_opt_state,
            best_rng_state,
            selected_idx,
            selected_logits,
            selected_probs,
        )
    ):
        raise RuntimeError("No valid checkpoint saved during training")
    del model, optimizer
    weights_path, optimizer_path, rng_path = (
        stage_path / "weights.pt",
        stage_path / "optimizer.pt",
        stage_path / "rng_state.pt",
    )
    for path, state in (
        (weights_path, stopper.best_state_dict),
        (optimizer_path, best_opt_state),
        (rng_path, best_rng_state),
    ):
        torch.save(state, path)
    reloaded_model = _build_model(ctx, spec, study_cfg, device)
    reloaded_model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    reloaded_model.eval()
    reloaded_opt = torch.optim.Adam(reloaded_model.parameters(), lr=0.001, weight_decay=0.0005)
    reloaded_opt.load_state_dict(torch.load(optimizer_path, map_location="cpu", weights_only=True))
    del reloaded_opt
    restore_rng(_unpack_rng(torch.load(rng_path, map_location="cpu", weights_only=True)))
    idx_arr, logits_arr, p_arr = _eval_and_validate(
        reloaded_model, ctx, spec, device, subs, val_indices, ids_arr, steps_arr, train_end, val_end
    )
    if (
        not np.array_equal(idx_arr, selected_idx)
        or not _bitwise_equal_f64(logits_arr, selected_logits)
        or not _bitwise_equal_f64(p_arr, selected_probs)
    ):
        raise RuntimeError("Reloaded checkpoint failed bitwise exact validation match")
    y_val = np.asarray(y_arr[idx_arr], dtype=np.int64)
    threshold_opt = float(threshold(y_val, p_arr))
    if not math.isfinite(threshold_opt):
        raise ValueError(f"Non-finite threshold_opt: {threshold_opt}")
    decision05, decision_opt = (
        (p_arr >= 0.5).astype(np.int64),
        (p_arr >= threshold_opt).astype(np.int64),
    )
    peak_cpu_mib, peak_cuda_mib, reserved_mib = rf._check_memory_guards(device)
    seconds = float(time.perf_counter() - start_time)
    np.savez(
        stage_path / "scores.npz",
        indices=idx_arr,
        ids=ids_arr[idx_arr].astype(str),
        steps=steps_arr[idx_arr],
        y=y_val,
        logits=logits_arr,
        p=p_arr,
        decision05=decision05,
        decision_opt=decision_opt,
    )
    summary = {
        "run_id": run["run_id"],
        "seed": study_cfg.seed,
        "code": study_cfg.code,
        "mode": study_cfg.mode,
        "parameters": int(sum(p.numel() for p in reloaded_model.parameters())),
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
        "ap": float(average_precision_score(y_val, p_arr)),
        "roc_auc": float(roc_auc_score(y_val, p_arr)),
        "f1_05": float(f1_score(y_val, decision05, zero_division=0)),
        "f1_opt": float(f1_score(y_val, decision_opt, zero_division=0)),
        "precision_opt": float(precision_score(y_val, decision_opt, zero_division=0)),
        "recall_opt": float(recall_score(y_val, decision_opt, zero_division=0)),
        "mcc_opt": float(matthews_corrcoef(y_val, decision_opt)),
        "threshold_opt": threshold_opt,
    }
    prep = {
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
    }
    for name, payload in (
        ("history.json", history),
        ("run.json", run),
        ("preprocessing.json", prep),
        ("summary.json", summary),
    ):
        rf._write_json(stage_path / name, payload)
    return summary


__all__ = ["canonical_forward", "exact_eval", "fit"]
