from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import rgcn_temporal as t
import torch
import verify_m441 as v

from cryptoguard.models.gnn.rgcn import RGCN

SCORE_KEYS = (
    "ap",
    "roc_auc",
    "f1_05",
    "f1_opt",
    "precision_opt",
    "recall_opt",
    "mcc_opt",
    "threshold_opt",
)
CUTOFFS = (30, 31, 32, 33, 34)


def _to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_native(val) for k, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _check_finite(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for {name}")
    return fval


def _validate_history(
    history: list[dict[str, Any]],
    summary: dict[str, Any],
    row: dict[str, Any],
) -> None:
    if not isinstance(history, list) or not history:
        raise ValueError("history.json must be a non-empty list")
    if len(history) > 200:
        raise ValueError("history.json exceeds max 200 epochs")

    batches_per_epoch = int(row["batches_per_epoch"])
    best_ap = -math.inf
    best_epoch = 0
    total_updates = 0

    for idx_e, entry in enumerate(history, start=1):
        epoch = int(entry["epoch"])
        if epoch != idx_e:
            raise ValueError("history.json epochs must be sequential starting at 1")
        updates = int(entry["updates"])
        if updates != batches_per_epoch:
            raise ValueError("history.json updates per epoch mismatch")
        total_updates += updates
        _check_finite(entry["loss"], "history.loss")
        val_ap = _check_finite(entry["val_ap"], "history.val_ap")
        if best_epoch > 0 and (epoch - best_epoch) > 20:
            raise ValueError("Epoch recorded after patience 20 was already exhausted")
        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch

    if int(summary["best_epoch"]) != best_epoch:
        raise ValueError("summary.best_epoch does not match first strict maximum")
    if int(summary["epochs"]) != len(history):
        raise ValueError("summary.epochs does not match history length")
    if int(summary["updates"]) != total_updates:
        raise ValueError("summary.updates does not match history total updates")

    if len(history) < 200 and (len(history) - best_epoch) != 20:
        raise ValueError("Early stopping patience 20 violated")
    if len(history) == 200 and (len(history) - best_epoch) > 20:
        raise ValueError("Patience 20 exceeded at max epoch")


def _validate_preprocessing(prep: dict[str, Any], ctx: Any) -> None:
    if prep["tx_prep_meta"] != ctx.tx_prep_meta:
        raise ValueError("tx_prep_meta mismatch")
    if prep["addr_prep_meta"] != ctx.addr_prep_meta:
        raise ValueError("addr_prep_meta mismatch")

    for name in ("tx_scaler", "addr_scaler"):
        saved_scaler = prep[name]
        ctx_scaler = getattr(ctx, name)
        if saved_scaler is None or ctx_scaler is None:
            if saved_scaler is not ctx_scaler:
                raise ValueError(f"{name} presence mismatch")
            continue
        if not np.array_equal(
            np.asarray(saved_scaler["mean_"], dtype=np.float64),
            np.asarray(ctx_scaler.mean_, dtype=np.float64),
        ):
            raise ValueError(f"{name}.mean_ mismatch")
        if not np.array_equal(
            np.asarray(saved_scaler["scale_"], dtype=np.float64),
            np.asarray(ctx_scaler.scale_, dtype=np.float64),
        ):
            raise ValueError(f"{name}.scale_ mismatch")


def _compute_deltas(
    y_true: np.ndarray,
    probs: np.ndarray,
    saved_summary: dict[str, Any],
    saved_dec05: np.ndarray,
    saved_dec_opt: np.ndarray,
) -> dict[str, Any]:
    metrics = v.score(y_true, probs)
    deltas: dict[str, Any] = {k: float(metrics[k]) - float(saved_summary[k]) for k in SCORE_KEYS}
    thresh_opt = float(saved_summary["threshold_opt"])
    dec05 = (probs >= 0.5).astype(np.int64)
    dec_opt = (probs >= thresh_opt).astype(np.int64)
    deltas["decision05_diffs"] = int(np.sum(dec05 != saved_dec05))
    deltas["decision_opt_diffs"] = int(np.sum(dec_opt != saved_dec_opt))
    return deltas


def replay(
    ctx: Any,
    edges: Any,
    spec: Any,
    run: dict[str, Any],
    path: str | Path,
    row: dict[str, Any],
) -> dict[str, Any]:
    run_dir = Path(path)
    cfg = run["config"]

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    prep = json.loads((run_dir / "preprocessing.json").read_text(encoding="utf-8"))

    if summary.get("held_out_evaluated") is not False:
        raise ValueError("held_out_evaluated must be false")
    if summary.get("run_id") != run["run_id"]:
        raise ValueError("run_id mismatch")
    if int(summary.get("seed")) != int(cfg["seed"]):
        raise ValueError("seed mismatch")
    if summary.get("code") != cfg["code"]:
        raise ValueError("code mismatch")
    if summary.get("mode") != cfg["mode"]:
        raise ValueError("mode mismatch")

    _validate_history(history, summary, row)
    _validate_preprocessing(prep, ctx)

    ids, steps, y, _tr, va = v.fields(ctx, spec.task)
    idx = np.flatnonzero(va)
    if len(np.unique(idx)) != len(idx):
        raise ValueError("Validation indices are not unique")

    with np.load(run_dir / "scores.npz", allow_pickle=False) as npz:
        s_indices = npz["indices"]
        s_ids = npz["ids"]
        s_steps = npz["steps"]
        s_y = npz["y"]
        s_p = npz["p"]
        s_dec05 = npz["decision05"]
        s_dec_opt = npz["decision_opt"]

    if not np.array_equal(s_indices, idx):
        raise ValueError("scores.npz indices do not match validation indices")
    s_ids_str = s_ids.astype(str)
    if len(np.unique(s_ids_str)) != len(s_ids_str):
        raise ValueError("scores.npz ids are not unique")
    if not np.array_equal(s_ids_str, np.asarray(ids)[idx].astype(str)):
        raise ValueError("scores.npz ids mismatch")
    if not np.array_equal(s_steps, steps[idx]):
        raise ValueError("scores.npz steps mismatch")
    if not np.array_equal(s_y, y[idx]):
        raise ValueError("scores.npz y mismatch")
    if not np.all((s_steps >= 30) & (s_steps <= 34)):
        raise ValueError("scores.npz steps outside cutoff range 30-34")
    if not np.all(np.isin(s_y, (0, 1))):
        raise ValueError("scores.npz y must be binary")
    if not (np.all(np.isfinite(s_p)) and np.all((s_p >= 0.0) & (s_p <= 1.0))):
        raise ValueError("scores.npz p must be finite and in [0, 1]")

    saved_metrics = v.score(s_y, s_p)
    metric_error = max(
        abs(float(saved_metrics[k]) - _check_finite(summary[k], f"summary.{k}")) for k in SCORE_KEYS
    )
    if metric_error > 1e-10:
        raise ValueError("Saved metrics differ from recomputed summary metrics")

    if not np.array_equal(s_dec05, s_p >= 0.5):
        raise ValueError("decision05 mismatch")
    if not np.array_equal(s_dec_opt, s_p >= float(saved_metrics["threshold_opt"])):
        raise ValueError("decision_opt mismatch")

    state_dict = torch.load(run_dir / "weights.pt", map_location=v.DEVICE, weights_only=True)
    model = RGCN(
        ctx.in_channels_by_type(),
        spec.relations,
        spec.task,
        hidden_dim=64,
        dropout=0.3,
        mode=cfg["mode"],
        num_bases=1,
    ).to(v.DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    param_count = 0
    for param in model.parameters():
        if not torch.isfinite(param).all():
            raise ValueError("Model contains non-finite parameters")
        param_count += int(param.numel())

    if param_count != int(summary["parameters"]) or param_count != int(row["parameters"]):
        raise ValueError("Model parameter count mismatch")

    with torch.inference_mode():
        idx2, pr, _stats = t.exact(model, ctx, spec, v.DEVICE)
        if not np.array_equal(idx2, idx):
            raise ValueError("Temporal replay indices mismatch")
        pr_np = np.asarray(pr, dtype=np.float64)
        if not np.all(np.isfinite(pr_np)):
            raise ValueError("Replay probabilities contain non-finite values")

        is_t1 = cfg["code"] == "T1" and spec.task != "address"
        p_ind = np.empty_like(pr_np)
        controls: list[dict[str, Any]] = []
        cutoffs: list[dict[str, Any]] = []

        for c in CUTOFFS:
            mask = s_steps == c
            c_idx = idx[mask]
            c_probs = np.asarray(v.full(ctx, edges, spec, model, c, c_idx), dtype=np.float64)
            if len(c_probs) != int(np.sum(mask)):
                raise ValueError("Independent scan length mismatch")
            if not np.all(np.isfinite(c_probs)):
                raise ValueError("Independent scan probabilities contain non-finite values")
            p_ind[mask] = c_probs

            if is_t1 and c < 34:
                ctrl = v.perturb(ctx, spec, model, c, c_idx, pr_np[mask])
                controls.append(_to_native(ctrl))

            c_y = s_y[mask]
            n_c = len(c_y)
            pos_c = int(np.sum(c_y == 1))
            if pos_c == 0 or pos_c == n_c:
                cutoffs.append(
                    {
                        "cutoff": int(c),
                        "n": n_c,
                        "positive": pos_c,
                        "ap": None,
                        "reason": "single_class",
                    }
                )
            else:
                c_score = v.score(c_y, s_p[mask])
                cutoffs.append(
                    {
                        "cutoff": int(c),
                        "n": n_c,
                        "positive": pos_c,
                        "ap": float(c_score["ap"]),
                        "reason": None,
                    }
                )

    if is_t1 and sum(int(c["changed_if_future_allowed"]) for c in controls) <= 0:
        raise ValueError("T1 control aggregate must be positive")

    replay_error = float(np.max(np.abs(pr_np - s_p)))
    prefix_error = float(np.max(np.abs(p_ind - s_p)))
    if replay_error > 1e-5:
        raise ValueError("Replay probability drift exceeds tolerance")
    if prefix_error > 1e-5:
        raise ValueError("Independent prefix scan drift exceeds tolerance")

    return {
        "replay_error": replay_error,
        "prefix_error": prefix_error,
        "metric_error": float(metric_error),
        "controls": controls,
        "cutoffs": cutoffs,
        "replay_deltas": _compute_deltas(s_y, pr_np, summary, s_dec05, s_dec_opt),
        "prefix_deltas": _compute_deltas(s_y, p_ind, summary, s_dec05, s_dec_opt),
    }
