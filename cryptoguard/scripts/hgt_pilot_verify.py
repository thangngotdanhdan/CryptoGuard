import json
import math
from pathlib import Path

import hgt_study
import hgt_temporal as t
import numpy as np
import torch
from hgt_pilot_scan import scan

from cryptoguard.models.gnn.hgt import HGT


def _finite_float(v, name, allow_1d=False):
    if isinstance(v, (bool, np.bool_)):
        raise TypeError(f"best.pt invalid {name}: {v!r}")
    if isinstance(v, torch.Tensor):
        if (
            v.ndim > (1 if allow_1d else 0)
            or v.numel() != 1
            or v.dtype == torch.bool
            or v.is_complex()
        ):
            raise ValueError(f"best.pt invalid {name} tensor")
        val = float(v.item())
    elif isinstance(v, (int, float, np.integer, np.floating)):
        val = float(v)
    else:
        raise TypeError(f"best.pt invalid {name}: {v!r}")
    if not math.isfinite(val):
        raise ValueError(f"best.pt non-finite {name}: {val!r}")
    return val


def _validate_optimizer_state(opt, model_params):
    if not isinstance(opt, dict):
        raise TypeError("best.pt optimizer state must be a dict")
    opt_state = opt.get("state")
    param_groups = opt.get("param_groups")
    if not isinstance(opt_state, dict) or not opt_state:
        raise ValueError("best.pt optimizer state must be a nonempty dict")
    if not isinstance(param_groups, list) or not param_groups:
        raise ValueError("best.pt optimizer param_groups must be a nonempty list")

    seen_pids = set()
    group_pids = []
    for i, g in enumerate(param_groups):
        if not isinstance(g, dict):
            raise TypeError(f"best.pt optimizer param_groups[{i}] must be a dict")
        if "lr" not in g or "weight_decay" not in g:
            raise ValueError(f"best.pt optimizer param_groups[{i}] missing lr or weight_decay")
        lr = _finite_float(g["lr"], f"optimizer.param_groups[{i}].lr")
        wd = _finite_float(g["weight_decay"], f"optimizer.param_groups[{i}].weight_decay")
        if not math.isclose(lr, 0.001, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"best.pt optimizer lr mismatch: {lr!r} != 0.001")
        if not math.isclose(wd, 0.0005, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"best.pt optimizer weight_decay mismatch: {wd!r} != 0.0005")
        if "betas" in g:
            betas = g["betas"]
            if not isinstance(betas, (tuple, list)) or len(betas) != 2:
                raise ValueError(f"best.pt optimizer param_groups[{i}] invalid betas")
            b1 = _finite_float(betas[0], f"optimizer.param_groups[{i}].betas[0]")
            b2 = _finite_float(betas[1], f"optimizer.param_groups[{i}].betas[1]")
            if not (
                math.isclose(b1, 0.9, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(b2, 0.999, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise ValueError(f"best.pt optimizer betas mismatch: {(b1, b2)!r}")
        if "eps" in g:
            eps = _finite_float(g["eps"], f"optimizer.param_groups[{i}].eps")
            if not math.isclose(eps, 1e-8, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"best.pt optimizer eps mismatch: {eps!r}")
        for flag in ("amsgrad", "maximize", "decoupled_weight_decay"):
            if flag in g and g[flag] is not False:
                raise ValueError(f"best.pt optimizer {flag} mismatch: {g[flag]!r}")
        g_params = g.get("params")
        if not isinstance(g_params, list) or not g_params:
            raise ValueError(f"best.pt optimizer param_groups[{i}].params must be a nonempty list")
        for pid in g_params:
            if isinstance(pid, (bool, np.bool_)) or not isinstance(pid, (int, np.integer)):
                raise TypeError(f"best.pt optimizer invalid param id: {pid!r}")
            ipid = int(pid)
            if ipid in seen_pids:
                raise ValueError(f"best.pt optimizer duplicate param id: {ipid}")
            seen_pids.add(ipid)
            group_pids.append(ipid)

    if group_pids != list(range(len(model_params))):
        raise ValueError("best.pt optimizer param_groups param IDs mismatch model parameters")

    for pid, entry in opt_state.items():
        if isinstance(pid, (bool, np.bool_)) or not isinstance(pid, (int, np.integer)):
            raise TypeError(f"best.pt optimizer invalid state param id: {pid!r}")
        ipid = int(pid)
        if ipid not in seen_pids:
            raise ValueError(f"best.pt optimizer state param id {ipid} not in param_groups")
        if not isinstance(entry, dict):
            raise TypeError(f"best.pt optimizer state[{ipid}] must be a dict")
        if "step" not in entry or "exp_avg" not in entry or "exp_avg_sq" not in entry:
            raise ValueError(f"best.pt optimizer state[{ipid}] missing required Adam keys")
        step = _finite_float(entry["step"], f"optimizer.state[{ipid}].step", allow_1d=True)
        if step <= 0.0:
            raise ValueError(f"best.pt optimizer state[{ipid}].step must be positive, got {step!r}")
        p_shape = model_params[ipid].shape
        for k in ("exp_avg", "exp_avg_sq"):
            t_val = entry[k]
            if not isinstance(t_val, torch.Tensor) or not t_val.is_floating_point():
                raise ValueError(f"best.pt optimizer state[{ipid}].{k} must be a floating tensor")
            if t_val.shape != p_shape:
                raise ValueError(
                    f"best.pt optimizer state[{ipid}].{k} shape {tuple(t_val.shape)} != {tuple(p_shape)}"
                )
            if not bool(torch.isfinite(t_val).all()):
                raise ValueError(f"best.pt optimizer state[{ipid}].{k} has non-finite values")


def _to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _bitwise_eq(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _as_dec(arr, n):
    a = np.asarray(arr)
    if a.ndim != 1 or a.size != n:
        raise ValueError("Decision array shape mismatch")
    if a.dtype == np.bool_:
        return a
    if a.dtype.kind in "iu" and np.all((a == 0) | (a == 1)):
        return a.astype(bool)
    raise ValueError("Decision array must be bool or 0/1 integer")


def _cm(y, pred):
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & (~pred)))
    tn = int(np.sum((y == 0) & (~pred)))
    f1_d, p_d, r_d = 2 * tp + fp + fn, tp + fp, tp + fn
    m_d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": float(2 * tp / f1_d) if f1_d > 0 else None,
        "precision": float(tp / p_d) if p_d > 0 else None,
        "recall": float(tp / r_d) if r_d > 0 else None,
        "mcc": float((tp * tn - fp * fn) / math.sqrt(m_d)) if m_d > 0 else None,
    }


def _diff_opt(a, b):
    return None if (a is None or b is None) else float(a - b)


def _cm_diffs(a, b):
    return {
        k: (int(a[k] - b[k]) if k in ("tp", "fp", "fn", "tn") else _diff_opt(a[k], b[k]))
        for k in ("tp", "fp", "fn", "tn", "f1", "precision", "recall", "mcc")
    }


def _check_close(saved, exp, tol=1e-12, path="metrics"):
    if isinstance(exp, dict):
        if not isinstance(saved, dict):
            raise TypeError(f"{path} expected dict")
        for k, v in exp.items():
            if k not in saved:
                raise ValueError(f"{path}.{k} missing")
            _check_close(saved[k], v, tol, f"{path}.{k}")
    elif exp is None:
        if saved is not None:
            raise ValueError(f"{path} expected None, got {saved!r}")
    elif isinstance(exp, bool):
        if not isinstance(saved, bool) or saved != exp:
            raise ValueError(f"{path} mismatch: {saved!r} != {exp!r}")
    elif isinstance(exp, int):
        if isinstance(saved, bool) or not isinstance(saved, int) or saved != exp:
            raise ValueError(f"{path} mismatch: {saved!r} != {exp!r}")
    elif isinstance(exp, float):
        if (
            isinstance(saved, bool)
            or not isinstance(saved, (int, float))
            or not math.isfinite(saved)
            or abs(float(saved) - exp) > tol
        ):
            raise ValueError(f"{path} float mismatch: {saved!r} vs {exp!r}")
    elif saved != exp:
        raise ValueError(f"{path} mismatch: {saved!r} != {exp!r}")


def _align(exp_ids, ids, logits, probs, dtype):
    ids, logits, probs = _to_np(ids), _to_np(logits), _to_np(probs)
    if ids.ndim != 1 or logits.ndim != 1 or probs.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("scan outputs must be 1D with integer ids")
    if not (ids.size == logits.size == probs.size == exp_ids.size):
        raise ValueError("scan output length mismatch")
    if logits.dtype != np.dtype(dtype) or probs.dtype != np.dtype(dtype):
        raise ValueError(f"scan dtype mismatch: ({logits.dtype}, {probs.dtype}) != {dtype}")
    if np.array_equal(ids, exp_ids):
        return ids.astype(np.int64, copy=False), logits, probs
    order = np.argsort(ids)
    if not np.array_equal(ids[order], exp_ids):
        raise ValueError("scan ids do not match validation cohort")
    return ids[order].astype(np.int64, copy=False), logits[order], probs[order]


def _ind_diffs(ind_m, nat_m):
    def req(a, b, name):
        if (a is None) != (b is None):
            raise ValueError(f"Independent CUDA {name} None mismatch: {a!r} vs {b!r}")
        return 0.0 if a is None else float(a - b)

    diffs = {
        "ap": req(ind_m["ap"], nat_m["ap"], "ap"),
        "roc_auc": req(ind_m["roc_auc"], nat_m["roc_auc"], "roc_auc"),
    }
    m_vals = [abs(diffs["ap"]), abs(diffs["roc_auc"])]
    t_vals = []
    for blk in ("at_0_5", "at_opt"):
        td = float(ind_m[blk]["threshold"] - nat_m[blk]["threshold"])
        t_vals.append(abs(td))
        b_diffs = {"threshold": td}
        ia, na = ind_m[blk]["at_ge"], nat_m[blk]["at_ge"]
        for c in ("tp", "fp", "fn", "tn"):
            if ia[c] != na[c]:
                raise ValueError(f"Independent CUDA {blk}.{c} mismatch: {ia[c]} != {na[c]}")
        for k in ("f1", "precision", "recall", "mcc"):
            d = req(ia[k], na[k], f"{blk}.{k}")
            b_diffs[k] = d
            m_vals.append(abs(d))
        diffs[blk] = b_diffs
    return diffs, max(m_vals), max(t_vals)


def _tie_audit(probs, nat_m):
    _, counts = np.unique(probs, return_counts=True)
    out = {
        "n_unique_probs": int(counts.size),
        "n_tied_values": int(np.sum(counts > 1)),
        "n_tied_items": int(np.sum(counts[counts > 1])),
        "max_tie_group": int(np.max(counts)),
    }
    for k in ("at_0_5", "at_opt"):
        b = nat_m[k]
        out[k] = {
            "threshold": b["threshold"],
            "ties": b["ties"],
            "tie_total": int(b["ties"]["pos"] + b["ties"]["neg"]),
            "nearest_margin_below": b["nearest_margin_below"],
            "nearest_margin_above": b["nearest_margin_above"],
            "ge_vs_gt_diffs": _cm_diffs(b["at_ge"], b["strict_gt"]),
        }
    return out


def _is_u8_tensor(x):
    return isinstance(x, torch.Tensor) and x.dtype == torch.uint8 and x.numel() > 0


def _validate_rng_states(ckpt, device):
    rng = ckpt.get("rng_states")
    if not isinstance(rng, dict):
        raise TypeError("best.pt missing rng_states dict")
    py_st = rng.get("python")
    if (
        not isinstance(py_st, tuple)
        or len(py_st) != 3
        or isinstance(py_st[0], bool)
        or not isinstance(py_st[0], int)
        or not isinstance(py_st[1], tuple)
        or len(py_st[1]) == 0
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in py_st[1])
        or (
            py_st[2] is not None
            and (
                isinstance(py_st[2], bool)
                or not isinstance(py_st[2], (int, float))
                or not math.isfinite(py_st[2])
            )
        )
    ):
        raise ValueError("best.pt invalid rng_states['python']")
    np_st = rng.get("numpy")
    if (
        not isinstance(np_st, tuple)
        or len(np_st) != 5
        or not isinstance(np_st[0], str)
        or not np_st[0]
        or not isinstance(np_st[1], np.ndarray)
        or np_st[1].size == 0
        or isinstance(np_st[2], (bool, np.bool_))
        or not isinstance(np_st[2], (int, np.integer))
        or isinstance(np_st[3], (bool, np.bool_))
        or not isinstance(np_st[3], (int, np.integer))
        or isinstance(np_st[4], (bool, np.bool_))
        or not isinstance(np_st[4], (int, float, np.integer, np.floating))
        or not math.isfinite(float(np_st[4]))
    ):
        raise ValueError("best.pt invalid rng_states['numpy']")
    if not _is_u8_tensor(rng.get("torch_cpu")):
        raise ValueError("best.pt invalid rng_states['torch_cpu']")
    t_cuda = rng.get("torch_cuda")
    if not isinstance(t_cuda, list) or not all(_is_u8_tensor(x) for x in t_cuda):
        raise ValueError("best.pt invalid rng_states['torch_cuda']")
    if torch.device(device).type == "cuda" and len(t_cuda) == 0:
        raise ValueError("best.pt rng_states['torch_cuda'] must be nonempty for cuda")
    return sorted(str(k) for k in rng)


def _load_model(ctx, spec, uniform, ckpt_path, device, dtype):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HGT(ctx.in_channels_by_type(), spec.relations, spec.task, uniform=uniform)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def verify(ctx, row, out, device):
    out = Path(out)
    code, uniform = row["code"], row["uniform"]
    spec = t.specs()[code[2:]]
    if spec.task == "transaction":
        all_steps, all_y, val_mask = ctx.tx_steps, ctx.y_tx, ctx.tx_val_labeled
    elif spec.task == "address":
        all_steps, all_y, val_mask = ctx.addr_first_step, ctx.y_addr, ctx.addr_val_labeled
    else:
        raise ValueError(f"Unsupported task: {spec.task}")
    exp_ids = np.flatnonzero(val_mask).astype(np.int64, copy=False)
    exp_y = np.asarray(all_y)[exp_ids].astype(np.int64, copy=False)
    exp_steps = np.asarray(all_steps)[exp_ids].astype(np.int64, copy=False)
    if (
        exp_ids.size == 0
        or not np.all((exp_y == 0) | (exp_y == 1))
        or not np.all((exp_steps >= 30) & (exp_steps <= 34))
    ):
        raise ValueError("Invalid validation cohort in ctx")

    ckpt_path = out / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError("best.pt must be a dict")
    seed, epoch = ckpt.get("seed"), ckpt.get("epoch")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) != 42:
        raise ValueError(f"best.pt seed must be 42, got {seed!r}")
    if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)) or int(epoch) < 0:
        raise ValueError(f"best.pt invalid epoch: {epoch!r}")
    state = ckpt.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("best.pt missing model state dict")
    for k, v in state.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"Non-finite weight in best.pt: {k}")
    model_ref = HGT(ctx.in_channels_by_type(), spec.relations, spec.task, uniform=uniform)
    model_ref.load_state_dict(state, strict=True)
    opt_key = next(
        (k for k in ("optimizer", "optimizer_state", "optimizer_state_dict") if k in ckpt), None
    )
    if opt_key is None:
        raise ValueError("best.pt missing optimizer state")
    _validate_optimizer_state(ckpt[opt_key], list(model_ref.parameters()))
    del model_ref
    rng_keys = _validate_rng_states(ckpt, device)

    with np.load(out / "vectors.npz", allow_pickle=False) as vec:
        req = {"ids", "y", "steps", "logits", "probs", "d05", "dopt", "thresholds"}
        if not req.issubset(vec.files):
            raise ValueError(f"vectors.npz missing keys: {sorted(req - set(vec.files))}")
        ids, y, steps = np.asarray(vec["ids"]), np.asarray(vec["y"]), np.asarray(vec["steps"])
        logits, probs, thr = (
            np.asarray(vec["logits"]),
            np.asarray(vec["probs"]),
            np.asarray(vec["thresholds"]),
        )
        d05, dopt = _as_dec(vec["d05"], exp_ids.size), _as_dec(vec["dopt"], exp_ids.size)
    if ids.dtype.kind not in "iu" or y.dtype.kind not in "iu" or steps.dtype.kind not in "iu":
        raise ValueError("vectors.npz ids/y/steps must be integers")
    if not (
        np.array_equal(ids, exp_ids)
        and np.array_equal(y, exp_y)
        and np.array_equal(steps, exp_steps)
    ):
        raise ValueError("vectors.npz cohort ids/y/steps mismatch")
    if (
        logits.shape != (exp_ids.size,)
        or probs.shape != (exp_ids.size,)
        or logits.dtype.kind != "f"
        or probs.dtype.kind != "f"
    ):
        raise ValueError("vectors.npz invalid logits/probs shape or dtype")
    if not (
        np.all(np.isfinite(logits))
        and np.all(np.isfinite(probs))
        and np.all((probs >= 0.0) & (probs <= 1.0))
    ):
        raise ValueError("vectors.npz non-finite or out-of-range logits/probs")
    if (
        thr.shape != (2,)
        or not np.all(np.isfinite(thr))
        or abs(float(thr[0]) - 0.5) > 1e-12
        or not (0.0 <= float(thr[1]) <= 1.0)
    ):
        raise ValueError("vectors.npz invalid thresholds")
    t05_nat, topt_nat = probs.dtype.type(thr[0]), probs.dtype.type(thr[1])
    if not (np.array_equal(d05, probs >= t05_nat) and np.array_equal(dopt, probs >= topt_nat)):
        raise ValueError("vectors.npz d05/dopt mismatch with probs >= thresholds")

    nat_m = hgt_study.metrics(exp_y, probs)
    if abs(float(thr[1]) - nat_m["at_opt"]["threshold"]) > 1e-12:
        raise ValueError("vectors.npz opt threshold disagrees with hgt_study.metrics")
    _check_close(json.loads((out / "metrics.json").read_text(encoding="utf-8")), nat_m)

    for i in range(3):
        m = _load_model(ctx, spec, uniform, ckpt_path, device, torch.float32)
        r_ids, r_logits, r_probs = (_to_np(x) for x in t.exact(m, ctx, spec, device))
        if not (np.all(np.isfinite(r_logits)) and np.all(np.isfinite(r_probs))):
            raise ValueError(f"Non-finite t.exact output on reload {i}")
        if not (
            np.array_equal(r_ids, exp_ids)
            and _bitwise_eq(r_logits, logits)
            and _bitwise_eq(r_probs, probs)
        ):
            raise ValueError(f"Bitwise mismatch vs vectors.npz on reload {i}")

    m_ind = _load_model(ctx, spec, uniform, ckpt_path, device, torch.float32)
    _, ind_logits, ind_probs = _align(exp_ids, *scan(m_ind, ctx, spec, device), probs.dtype)
    if not (
        np.all(np.isfinite(ind_logits))
        and np.all(np.isfinite(ind_probs))
        and np.all((ind_probs >= 0.0) & (ind_probs <= 1.0))
    ):
        raise ValueError("Independent CUDA scan produced non-finite or out-of-range outputs")
    ind_flips_05 = int(np.sum((ind_probs >= t05_nat) != d05))
    ind_flips_opt = int(np.sum((ind_probs >= topt_nat) != dopt))
    ind_max_logit = float(np.max(np.abs(ind_logits.astype(np.float64) - logits.astype(np.float64))))
    ind_max_prob = float(np.max(np.abs(ind_probs.astype(np.float64) - probs.astype(np.float64))))
    ind_m = hgt_study.metrics(exp_y, ind_probs)
    ind_diffs, max_m_diff, max_t_diff = _ind_diffs(ind_m, nat_m)
    if ind_flips_05 != 0 or ind_flips_opt != 0:
        raise ValueError(
            f"Independent CUDA decision flips: at_0_5={ind_flips_05}, at_opt={ind_flips_opt}"
        )
    if ind_max_prob > 1e-5:
        raise ValueError(f"Independent CUDA max prob diff {ind_max_prob} > 1e-5")
    if max(max_m_diff, max_t_diff) > 1e-10:
        raise ValueError(
            f"Independent CUDA metric/threshold diff {max(max_m_diff, max_t_diff)} > 1e-10"
        )

    cpu_dev = torch.device("cpu")
    m_fp64 = _load_model(ctx, spec, uniform, ckpt_path, cpu_dev, torch.float64)
    _, fp64_logits, fp64_probs = _align(exp_ids, *scan(m_fp64, ctx, spec, cpu_dev), np.float64)
    if not (
        np.all(np.isfinite(fp64_logits))
        and np.all(np.isfinite(fp64_probs))
        and np.all((fp64_probs >= 0.0) & (fp64_probs <= 1.0))
    ):
        raise ValueError("CPU FP64 scan produced non-finite or out-of-range outputs")

    ind_path = out / "independent.npz"
    np.savez(
        ind_path,
        ids=exp_ids,
        cuda_logits=ind_logits,
        cuda_probs=ind_probs,
        cpu_fp64_logits=fp64_logits,
        cpu_fp64_probs=fp64_probs,
    )

    fp64_m = hgt_study.metrics(exp_y, fp64_probs)
    fp64_d05, fp64_dopt_f, fp64_dopt_r = (
        fp64_probs >= float(thr[0]),
        fp64_probs >= float(thr[1]),
        fp64_probs >= fp64_m["at_opt"]["threshold"],
    )
    fp64_f_cm = _cm(exp_y, fp64_dopt_f)
    l_diff, p_diff = (
        np.abs(fp64_logits - logits.astype(np.float64)),
        np.abs(fp64_probs - probs.astype(np.float64)),
    )

    res = {
        "code": code,
        "task": spec.task,
        "uniform": bool(uniform),
        "checkpoint": {
            "seed": int(seed),
            "epoch": int(epoch),
            "optimizer_key": opt_key,
            "rng_keys": rng_keys,
        },
        "cohort": {
            "n": int(exp_ids.size),
            "n_pos": int(np.sum(exp_y == 1)),
            "n_neg": int(np.sum(exp_y == 0)),
            "cutoff_min": int(np.min(exp_steps)),
            "cutoff_max": int(np.max(exp_steps)),
        },
        "reloads": {
            "count": 3,
            "ids_exact": True,
            "logits_bitwise_exact": True,
            "probs_bitwise_exact": True,
        },
        "native": {
            "thresholds": [float(thr[0]), float(thr[1])],
            "metrics": nat_m,
            "saturated": {
                "prob_eq_0": int(np.sum(probs == 0.0)),
                "prob_eq_1": int(np.sum(probs == 1.0)),
                "total_prob_saturated": int(np.sum((probs == 0.0) | (probs == 1.0))),
                "logit_abs_gt_16": int(np.sum(np.abs(logits) > 16.0)),
            },
            "tie_audit": _tie_audit(probs, nat_m),
        },
        "independent_cuda": {
            "dtype": str(ind_probs.dtype),
            "max_abs_logit_diff": ind_max_logit,
            "max_abs_prob_diff": ind_max_prob,
            "flips_at_0_5": ind_flips_05,
            "flips_at_opt": ind_flips_opt,
            "max_abs_metric_diff": max_m_diff,
            "max_abs_threshold_diff": max_t_diff,
            "metric_diffs": ind_diffs,
            "metrics": ind_m,
        },
        "cpu_fp64": {
            "dtype": str(fp64_probs.dtype),
            "logit_drift": {"max_abs": float(np.max(l_diff)), "mean_abs": float(np.mean(l_diff))},
            "prob_drift": {"max_abs": float(np.max(p_diff)), "mean_abs": float(np.mean(p_diff))},
            "ap": fp64_m["ap"],
            "roc_auc": fp64_m["roc_auc"],
            "ap_diff_vs_native": _diff_opt(fp64_m["ap"], nat_m["ap"]),
            "roc_auc_diff_vs_native": _diff_opt(fp64_m["roc_auc"], nat_m["roc_auc"]),
            "flips": {
                "at_0_5": int(np.sum(fp64_d05 != d05)),
                "at_frozen_opt": int(np.sum(fp64_dopt_f != dopt)),
                "at_reopt_opt": int(np.sum(fp64_dopt_r != dopt)),
            },
            "vs_native": {
                "at_0_5": {
                    "threshold": float(thr[0]),
                    "metrics": fp64_m["at_0_5"]["at_ge"],
                    "diffs": _cm_diffs(fp64_m["at_0_5"]["at_ge"], nat_m["at_0_5"]["at_ge"]),
                },
                "at_frozen_opt": {
                    "threshold": float(thr[1]),
                    "metrics": fp64_f_cm,
                    "diffs": _cm_diffs(fp64_f_cm, nat_m["at_opt"]["at_ge"]),
                },
            },
            "reoptimized": {
                "threshold": fp64_m["at_opt"]["threshold"],
                "threshold_diff_vs_native": float(
                    fp64_m["at_opt"]["threshold"] - nat_m["at_opt"]["threshold"]
                ),
                "metrics": fp64_m,
                "diffs_vs_native_opt": _cm_diffs(
                    fp64_m["at_opt"]["at_ge"], nat_m["at_opt"]["at_ge"]
                ),
            },
        },
        "independent_archive": {
            "path": ind_path.name,
            "keys": ["ids", "cuda_logits", "cuda_probs", "cpu_fp64_logits", "cpu_fp64_probs"],
        },
    }
    json.dumps(res, allow_nan=False)
    return res
