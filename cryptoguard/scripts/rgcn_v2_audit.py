from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rgcn_replay as r
import rgcn_temporal as t
import run_heterogeneous_graphsage as h
import torch
import verify_m441 as v
from rgcn_v2_core import DeterministicRGCN, setup, threshold
from rgcn_v2_fit import canonical_forward, exact_eval

SCORE_NPZ_KEYS = frozenset(
    ("indices", "ids", "steps", "y", "p", "logits", "decision05", "decision_opt")
)
CERTIFICATION_STATE = "INCONCLUSIVE"


def _thr(y: np.ndarray, p: np.ndarray) -> float:
    return r._check_finite(threshold(y, p), "threshold")


def _same_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    aa, bb = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return bool(aa.dtype == bb.dtype and aa.shape == bb.shape and aa.tobytes() == bb.tobytes())


def _f1_bin(y: np.ndarray, d: np.ndarray) -> float:
    tp, den = int(np.sum((y == 1) & (d == 1))), int(np.sum(y == 1)) + int(np.sum(d == 1))
    return float(2.0 * tp / den) if den > 0 else 0.0


def _adj(y: np.ndarray, p: np.ndarray, thr: float, dec: np.ndarray, dt: Any) -> dict[str, Any]:
    lo, hi = float(np.nextafter(dt(thr), dt(-np.inf))), float(np.nextafter(dt(thr), dt(np.inf)))
    dl, dh = (p >= lo).astype(np.int64), (p >= hi).astype(np.int64)
    return {
        "down_threshold": lo,
        "up_threshold": hi,
        "down_diffs": int(np.sum(dl != dec)),
        "up_diffs": int(np.sum(dh != dec)),
        "down_f1": _f1_bin(y, dl),
        "up_f1": _f1_bin(y, dh),
    }


def _score_diag(
    y: np.ndarray, p: np.ndarray, thr: float, d05: np.ndarray, dopt: np.ndarray
) -> dict[str, Any]:
    vals, cnt = np.unique(p, return_counts=True)
    s05, sopt = (p > 0.5).astype(np.int64), (p > thr).astype(np.int64)
    b05, a05, bo, ao = vals[vals < 0.5], vals[vals > 0.5], vals[vals < thr], vals[vals > thr]
    return {
        "tie": {
            "n_scores": int(p.size),
            "n_unique": int(vals.size),
            "tied_groups": int(np.sum(cnt > 1)),
            "tied_rows": int(np.sum(cnt[cnt > 1])),
            "max_multiplicity": int(np.max(cnt)),
            "at_05": int(np.sum(p == 0.5)),
            "at_threshold_opt": int(np.sum(p == thr)),
        },
        "strict": {
            "decision05_diffs": int(np.sum(s05 != d05)),
            "decision_opt_diffs": int(np.sum(sopt != dopt)),
            "f1_05_strict": _f1_bin(y, s05),
            "f1_opt_strict": _f1_bin(y, sopt),
        },
        "adjacent_float": {
            "float64": {
                "05": _adj(y, p, 0.5, d05, np.float64),
                "threshold_opt": _adj(y, p, thr, dopt, np.float64),
            },
            "float32": {
                "05": _adj(y, p, 0.5, d05, np.float32),
                "threshold_opt": _adj(y, p, thr, dopt, np.float32),
            },
            "gap_below_05": float(0.5 - b05[-1]) if b05.size else None,
            "gap_above_05": float(a05[0] - 0.5) if a05.size else None,
            "gap_below_opt": float(thr - bo[-1]) if bo.size else None,
            "gap_above_opt": float(ao[0] - thr) if ao.size else None,
        },
    }


def _signed(d: np.ndarray) -> dict[str, Any]:
    return {
        "max_abs": float(np.max(np.abs(d))),
        "min": float(np.min(d)),
        "max": float(np.max(d)),
        "mean": float(np.mean(d)),
        "pos": int(np.sum(d > 0.0)),
        "neg": int(np.sum(d < 0.0)),
        "zero": int(np.sum(d == 0.0)),
    }


def _check_preds(
    y: np.ndarray,
    p: np.ndarray,
    summary: dict[str, Any],
    ref_p: np.ndarray,
    d05: np.ndarray,
    dopt: np.ndarray,
    tag: str,
) -> dict[str, Any]:
    if p.shape != ref_p.shape or not (np.all(np.isfinite(p)) and np.all((p >= 0.0) & (p <= 1.0))):
        raise ValueError(f"{tag} probabilities must be finite and in [0, 1]")
    p_err = float(np.max(np.abs(p - ref_p)))
    if p_err > 1e-5:
        raise ValueError(f"{tag} probability drift {p_err} > 1e-5")
    m, thr, s_thr = (
        v.score(y, p),
        _thr(y, p),
        r._check_finite(summary["threshold_opt"], "summary.threshold_opt"),
    )
    deltas = {
        k: float(r._check_finite(m[k], f"{tag}.{k}") - r._check_finite(summary[k], f"summary.{k}"))
        for k in r.SCORE_KEYS
    }
    m_err, t_err = (
        max(abs(x) for x in deltas.values()),
        max(abs(thr - s_thr), abs(thr - float(m["threshold_opt"]))),
    )
    independent_brier = float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))
    import math

    reference_brier = math.fsum(
        (float(a) - float(b)) ** 2 for a, b in zip(ref_p, y, strict=True)
    ) / len(y)
    m_err = max(m_err, abs(independent_brier - reference_brier))
    if any(np.count_nonzero(p == cut) != np.count_nonzero(ref_p == cut) for cut in (0.5, s_thr)):
        raise ValueError("Tie count mismatch")
    if m_err > 1e-10 or t_err > 1e-10:
        raise ValueError(f"{tag} metric/threshold drift > 1e-10")
    c05, cs, cr = (
        int(np.sum((p >= 0.5).astype(np.int64) != d05)),
        int(np.sum((p >= s_thr).astype(np.int64) != dopt)),
        int(np.sum((p >= thr).astype(np.int64) != dopt)),
    )
    if c05 or cs or cr:
        raise ValueError(f"{tag} decision mismatch: d05={c05}, dopt={cs}/{cr}")
    return {
        "prob_error": p_err,
        "metric_error": float(m_err),
        "threshold_error": float(t_err),
        "threshold_opt": float(thr),
        "deltas": {
            **deltas,
            "decision05_diffs": c05,
            "decision_opt_diffs": cs,
            "decision_opt_recomputed_diffs": cr,
        },
    }


def independent(
    model: Any, ctx: Any, spec: Any, edges: dict[Any, tuple[Any, Any, Any]], device: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev, params = torch.device(device), list(model.parameters())
    dtype = params[0].dtype if params else torch.float32
    if params and params[0].device.type != dev.type:
        raise ValueError(f"Model device {params[0].device} != requested {dev}")
    _ids, steps, _y, _tr, va = v.fields(ctx, spec.task)
    val_idx = np.flatnonzero(np.asarray(va, dtype=bool)).astype(np.int64)
    val_steps = np.asarray(steps)[val_idx]
    if val_idx.size == 0 or not np.all(np.isin(val_steps, r.CUTOFFS)):
        raise ValueError("Invalid validation mask or cutoff steps")
    x_all = ctx.x_dict_for_variant(spec)
    nts = tuple(x_all.keys())
    n_nodes = {nt: int(x_all[nt].shape[0]) for nt in nts}
    if spec.task not in n_nodes or len(steps) != n_nodes[spec.task]:
        raise ValueError("Target node type or row count mismatch")
    parsed: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for et in spec.relations:
        u, vv, tm = edges[et]
        ua, va_e, ta = np.asarray(u, dtype=np.int64), np.asarray(vv, dtype=np.int64), np.asarray(tm)
        if (
            et[0] not in n_nodes
            or et[2] not in n_nodes
            or ua.ndim != 1
            or ua.shape != va_e.shape
            or ua.shape != ta.shape
            or (ta.size and not np.all(np.isfinite(ta)))
        ):
            raise ValueError(f"Malformed edges for {et}")
        if ua.size and (
            ua.min() < 0
            or ua.max() >= n_nodes[et[0]]
            or va_e.min() < 0
            or va_e.max() >= n_nodes[et[2]]
        ):
            raise ValueError(f"Out-of-bounds edges for {et}")
        parsed[et] = (ua, va_e, ta)
    logits, probs = (
        np.empty(val_idx.size, dtype=np.float64),
        np.empty(val_idx.size, dtype=np.float64),
    )
    was_train = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.inference_mode():
            for c in r.CUTOFFS:
                mask = val_steps == c
                targets = val_idx[mask]
                if targets.size == 0:
                    continue
                sel = {nt: np.zeros(n_nodes[nt], dtype=bool) for nt in nts}
                sel[spec.task][targets] = True
                cut = {et: (u[tm <= c], vv[tm <= c]) for et, (u, vv, tm) in parsed.items()}
                kept: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
                for _hop in range(2):
                    snap, kept = {nt: m.copy() for nt, m in sel.items()}, {}
                    for et in spec.relations:
                        uc, vc = cut[et]
                        em = snap[et[2]][vc]
                        ku, kv = uc[em], vc[em]
                        sel[et[0]][ku] = True
                        kept[et] = (ku, kv)
                nids = {nt: np.flatnonzero(sel[nt]).astype(np.int64) for nt in nts}
                x = {
                    nt: (
                        x_all[nt][
                            torch.as_tensor(nids[nt], dtype=torch.long, device=x_all[nt].device)
                        ].to(device=dev, dtype=dtype)
                        if isinstance(x_all[nt], torch.Tensor)
                        else torch.as_tensor(
                            np.asarray(x_all[nt])[nids[nt]], dtype=dtype, device=dev
                        )
                    )
                    for nt in nts
                }
                ei = {
                    et: (
                        torch.empty((2, 0), dtype=torch.long, device=dev)
                        if kept[et][0].size == 0
                        else torch.as_tensor(
                            np.stack(
                                (
                                    np.searchsorted(nids[et[0]], kept[et][0]),
                                    np.searchsorted(nids[et[2]], kept[et][1]),
                                ),
                                axis=0,
                            ),
                            dtype=torch.long,
                            device=dev,
                        )
                    )
                    for et in spec.relations
                }
                lg = canonical_forward(model, x, ei, nids, spec.task, targets)
                lg = (
                    lg
                    if isinstance(lg, torch.Tensor)
                    else torch.as_tensor(lg, dtype=dtype, device=dev)
                ).reshape(-1)
                if lg.numel() != targets.size:
                    raise ValueError("canonical_forward logit length mismatch")
                pr = torch.sigmoid(lg)
                logits[mask], probs[mask] = (
                    lg.detach().cpu().numpy().astype(np.float64, copy=False),
                    pr.detach().cpu().numpy().astype(np.float64, copy=False),
                )
    finally:
        if was_train and hasattr(model, "train"):
            model.train(True)
    if not (np.all(np.isfinite(logits)) and np.all(np.isfinite(probs))):
        raise ValueError("Independent evaluation produced non-finite values")
    return val_idx, logits, probs


def verify(
    ctx: Any,
    spec: Any,
    run: dict[str, Any],
    stage: str | Path,
    edges: dict[Any, tuple[Any, Any, Any]],
) -> dict[str, Any]:
    stage_dir, cfg = Path(stage), run["config"]
    seed, train_end, val_end = (
        int(cfg["seed"]),
        int(cfg.get("train_end", 29)),
        int(cfg.get("val_end", 34)),
    )
    hidden_dim = 64 if cfg.get("hidden_dim") is None else int(cfg["hidden_dim"])
    dropout = 0.3 if cfg.get("dropout") is None else float(cfg["dropout"])
    num_bases = 1 if cfg.get("num_bases") is None else int(cfg["num_bases"])
    setup(seed)

    summary = json.loads((stage_dir / "summary.json").read_text(encoding="utf-8"))
    history = json.loads((stage_dir / "history.json").read_text(encoding="utf-8"))
    prep = json.loads((stage_dir / "preprocessing.json").read_text(encoding="utf-8"))
    saved_run = json.loads((stage_dir / "run.json").read_text(encoding="utf-8"))
    if saved_run != run:
        raise ValueError("run.json identity mismatch")
    if (
        summary.get("held_out_evaluated") is not False
        or summary.get("run_id") != run["run_id"]
        or int(summary.get("seed")) != seed
        or summary.get("code") != cfg["code"]
        or summary.get("mode") != cfg["mode"]
    ):
        raise ValueError("summary.json identity mismatch")
    batches_per_epoch = sum(1 for _ in t.train_batches(ctx, spec, seed, 1))
    if batches_per_epoch <= 0:
        raise ValueError("Empty training batches")
    r._validate_history(history, summary, {"batches_per_epoch": batches_per_epoch})
    r._validate_preprocessing(prep, ctx)

    ids, steps, y, _tr, va = v.fields(ctx, spec.task)
    val_mask = np.asarray(va, dtype=bool)
    idx = np.flatnonzero(val_mask).astype(np.int64)
    if idx.size == 0 or len(np.unique(idx)) != len(idx):
        raise ValueError("Validation indices invalid")
    with np.load(stage_dir / "scores.npz", allow_pickle=False) as npz:
        if set(npz.files) != SCORE_NPZ_KEYS:
            raise ValueError(f"scores.npz keys mismatch: {sorted(npz.files)}")
        s_idx, s_ids, s_steps, s_y = npz["indices"], npz["ids"], npz["steps"], npz["y"]
        s_p, s_logits, s_dec05, s_dec_opt = (
            npz["p"],
            npz["logits"],
            npz["decision05"],
            npz["decision_opt"],
        )
    s_ids_str = s_ids.astype(str)
    if (
        not np.array_equal(s_idx, idx)
        or len(np.unique(s_ids_str)) != len(s_ids_str)
        or not np.array_equal(s_ids_str, np.asarray(ids)[idx].astype(str))
        or not np.array_equal(s_steps, np.asarray(steps)[idx])
        or not np.array_equal(s_y, np.asarray(y)[idx])
        or not np.all(np.isin(s_steps, r.CUTOFFS))
        or not np.all(np.isin(s_y, (0, 1)))
        or s_logits.shape != idx.shape
        or not np.all(np.isfinite(s_logits))
        or s_dec05.shape != idx.shape
        or s_dec_opt.shape != idx.shape
    ):
        raise ValueError("scores.npz content validation failed")
    s_p64, s_logits64 = np.asarray(s_p, dtype=np.float64), np.asarray(s_logits, dtype=np.float64)
    saved_chk = _check_preds(s_y, s_p64, summary, s_p64, s_dec05, s_dec_opt, "saved")

    subs = (
        h.prebuild_exact_hetero_val_subgraphs(
            store=ctx.store,
            target_node_type=spec.task,
            val_labeled_mask=val_mask,
            edge_types=spec.relations,
            train_end=train_end,
            val_end=val_end,
            temporal_mode="cumulative_prefix",
        )
        if getattr(ctx, "store", None) is not None
        else None
    )
    cuda_dev, model, reload_chk = torch.device("cuda"), None, {}
    for reload_i in range(3):
        model = None
        model = DeterministicRGCN(
            ctx.in_channels_by_type(),
            spec.relations,
            spec.task,
            hidden_dim=hidden_dim,
            dropout=dropout,
            mode=cfg["mode"],
            num_bases=num_bases,
        ).to(cuda_dev)
        model.load_state_dict(
            torch.load(stage_dir / "weights.pt", map_location=cuda_dev, weights_only=True),
            strict=True,
        )
        model.eval()
        if any(not torch.isfinite(p).all() for p in model.parameters()) or sum(
            int(p.numel()) for p in model.parameters()
        ) != int(summary["parameters"]):
            raise ValueError("Model parameter validation failed")
        with torch.inference_mode():
            e_idx, e_logits, e_probs = exact_eval(model, ctx, spec, cuda_dev, subs)
        if not np.array_equal(np.asarray(e_idx, dtype=np.int64), idx):
            raise ValueError(f"CUDA reload {reload_i} indices mismatch")
        if not (_same_bytes(e_logits, s_logits) and _same_bytes(e_probs, s_p)):
            raise ValueError(f"CUDA reload {reload_i} bytes mismatch saved scores.npz")
        reload_chk = _check_preds(
            s_y,
            np.asarray(e_probs, dtype=np.float64),
            summary,
            s_p64,
            s_dec05,
            s_dec_opt,
            f"reload_{reload_i}",
        )

    i_idx, i_logits, i_probs = independent(model, ctx, spec, edges, cuda_dev)
    if not np.array_equal(i_idx, idx):
        raise ValueError("Independent CUDA indices mismatch")
    if not np.isfinite(i_logits).all():
        raise ValueError("Nonfinite independent logits")
    ind_chk = _check_preds(s_y, i_probs, summary, s_p64, s_dec05, s_dec_opt, "independent_cuda")

    cpu_dev = torch.device("cpu")
    cpu_model = model.to(cpu_dev).double()
    cpu_model.eval()
    cpu_params = list(cpu_model.parameters())
    if cpu_params and cpu_params[0].dtype != torch.float64:
        raise ValueError("CPU diagnostic must use float64")
    c_idx, c_logits, c_probs = independent(cpu_model, ctx, spec, edges, cpu_dev)
    if not np.array_equal(c_idx, idx):
        raise ValueError("CPU FP64 independent indices mismatch")
    c_metrics, c_thr, sum_thr = (
        v.score(s_y, c_probs),
        _thr(s_y, c_probs),
        float(summary["threshold_opt"]),
    )
    from rgcn_v2_sensitivity import assess

    cpu_fp64 = {
        "boundary": assess(s_p64.tolist(), c_probs.tolist(), float(sum_thr)),
        "device": "cpu",
        "dtype": "float64",
        "input_dtype": "float64",
        "logit_diff": _signed(c_logits - s_logits64),
        "prob_diff": _signed(c_probs - s_p64),
        "vs_cuda_independent_max_abs_logit_diff": float(np.max(np.abs(c_logits - i_logits))),
        "vs_cuda_independent_max_abs_prob_diff": float(np.max(np.abs(c_probs - i_probs))),
        "signs": {
            "logit_sign_flips": int(np.sum(np.sign(c_logits) != np.sign(s_logits64))),
            "logit_ge0_diffs": int(np.sum((c_logits >= 0.0) != (s_logits64 >= 0.0))),
            "margin05_sign_flips": int(np.sum(np.sign(c_probs - 0.5) != np.sign(s_p64 - 0.5))),
            "margin_opt_sign_flips": int(
                np.sum(np.sign(c_probs - sum_thr) != np.sign(s_p64 - sum_thr))
            ),
            "saved_logit_pos": int(np.sum(s_logits64 > 0.0)),
            "saved_logit_neg": int(np.sum(s_logits64 < 0.0)),
            "saved_logit_zero": int(np.sum(s_logits64 == 0.0)),
            "cpu_logit_pos": int(np.sum(c_logits > 0.0)),
            "cpu_logit_neg": int(np.sum(c_logits < 0.0)),
            "cpu_logit_zero": int(np.sum(c_logits == 0.0)),
        },
        "threshold_opt": float(c_thr),
        "threshold_delta": float(c_thr - sum_thr),
        "metrics": {k: float(c_metrics[k]) for k in r.SCORE_KEYS},
        "metric_deltas": {k: float(c_metrics[k]) - float(summary[k]) for k in r.SCORE_KEYS},
        "decision05_diffs": int(np.sum((c_probs >= 0.5).astype(np.int64) != s_dec05)),
        "decision_opt_diffs": int(np.sum((c_probs >= sum_thr).astype(np.int64) != s_dec_opt)),
        "decision_opt_recomputed_diffs": int(
            np.sum((c_probs >= c_thr).astype(np.int64) != s_dec_opt)
        ),
    }
    return {
        "run_id": str(run["run_id"]),
        "state_of_certification": CERTIFICATION_STATE,
        "certification": CERTIFICATION_STATE,
        "reloads": 3,
        "reload_same_bytes": True,
        "independent_same_bytes": _same_bytes(i_logits, s_logits) and _same_bytes(i_probs, s_p),
        "replay_error": reload_chk["prob_error"],
        "prefix_error": ind_chk["prob_error"],
        "prefix_logit_error": float(np.max(np.abs(i_logits - s_logits64))),
        "metric_error": float(
            max(saved_chk["metric_error"], reload_chk["metric_error"], ind_chk["metric_error"])
        ),
        "threshold_error": float(
            max(
                saved_chk["threshold_error"],
                reload_chk["threshold_error"],
                ind_chk["threshold_error"],
            )
        ),
        "batches_per_epoch": int(batches_per_epoch),
        "saved_deltas": saved_chk["deltas"],
        "replay_deltas": reload_chk["deltas"],
        "prefix_deltas": ind_chk["deltas"],
        "score_diagnostics": _score_diag(
            s_y, s_p64, saved_chk["threshold_opt"], s_dec05, s_dec_opt
        ),
        "cpu_fp64": cpu_fp64,
    }
