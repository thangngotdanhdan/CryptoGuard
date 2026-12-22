"""Independent audit for private HGT pilot run directories."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TOL = 1e-10
F1_TIE_TOL = 1e-12
PATIENCE = 20
MAX_EPOCHS = 200
HIST_KEYS = ("epoch", "ap", "loss", "updates", "seconds", "inference_s")
VEC_KEYS = ("ids", "y", "steps", "logits", "probs", "d05", "dopt", "thresholds")
CM_KEYS = ("tp", "fp", "fn", "tn", "f1", "precision", "recall", "mcc")
THR_KEYS = (
    "threshold",
    "ties",
    "nearest_margin_below",
    "nearest_margin_above",
    "at_ge",
    "strict_gt",
    "prev_representable",
    "next_representable",
)


def _no_const(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {val}")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"Non-finite {name}: {v!r}")
    return float(v)


def _close(actual: Any, expected: float, name: str, tol: float = TOL) -> None:
    val = _finite(actual, name)
    if abs(val - expected) > tol:
        raise ValueError(f"{name} mismatch: {val} != {expected}")


def _opt_close(actual: Any, expected: float | None, name: str) -> None:
    if expected is None:
        if actual is not None:
            raise ValueError(f"{name} expected None, got {actual!r}")
    else:
        _close(actual, expected, name)


def _audit_history(path: Path) -> tuple[int, float, int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not (1 <= len(lines) <= MAX_EPOCHS):
        raise ValueError(f"Invalid history length: {len(lines)}")
    best_ap, best_ep, stale = -math.inf, 0, 0
    for idx, line in enumerate(lines, 1):
        if best_ep and stale >= PATIENCE:
            raise ValueError(f"Patience exhausted before epoch {idx}")
        row = json.loads(line, parse_constant=_no_const)
        if not isinstance(row, dict) or not all(k in row for k in HIST_KEYS):
            raise ValueError(f"Invalid history row at epoch {idx}")
        if not _is_int(row["epoch"]) or row["epoch"] != idx:
            raise ValueError(f"Bad epoch at line {idx}: {row['epoch']!r}")
        if not _is_int(row["updates"]) or row["updates"] <= 0:
            raise ValueError(f"Non-positive updates at epoch {idx}")
        ap = _finite(row["ap"], f"epoch {idx} ap")
        _finite(row["loss"], f"epoch {idx} loss")
        sec = _finite(row["seconds"], f"epoch {idx} seconds")
        inf_s = _finite(row["inference_s"], f"epoch {idx} inference_s")
        if not (0.0 <= ap <= 1.0) or sec < 0.0 or inf_s < 0.0:
            raise ValueError(f"Out-of-range history metric at epoch {idx}")
        if ap > best_ap:
            best_ap, best_ep, stale = ap, idx, 0
        else:
            stale += 1
    if len(lines) < MAX_EPOCHS and stale < PATIENCE:
        raise ValueError(f"Stopped early at epoch {len(lines)} (best={best_ep})")
    return best_ep, best_ap, len(lines)


def _is_uint8_tensor(val: Any, torch_mod: Any) -> bool:
    return isinstance(val, torch_mod.Tensor) and val.dtype == torch_mod.uint8 and val.numel() > 0


def _check_rng_states(rng: Any, torch_mod: Any) -> None:
    if not isinstance(rng, dict):
        raise TypeError("Missing rng_states dict in best.pt")
    py = rng.get("python")
    if (
        not isinstance(py, tuple)
        or len(py) != 3
        or not _is_int(py[0])
        or py[0] != 3
        or not isinstance(py[1], tuple)
        or len(py[1]) != 625
        or not all(_is_int(x) and 0 <= x < (1 << 32) for x in py[1][:-1])
        or not (_is_int(py[1][-1]) and 0 <= py[1][-1] <= 624)
        or not (py[2] is None or (isinstance(py[2], float) and math.isfinite(py[2])))
    ):
        raise ValueError("Invalid python RNG state in best.pt")
    np_st = rng.get("numpy")
    if (
        not isinstance(np_st, tuple)
        or len(np_st) != 5
        or not isinstance(np_st[0], str)
        or not np_st[0]
        or not isinstance(np_st[1], np.ndarray)
        or np_st[1].ndim != 1
        or np_st[1].size == 0
        or not np.issubdtype(np_st[1].dtype, np.integer)
        or not _is_int(np_st[2])
        or np_st[2] < 0
        or not _is_int(np_st[3])
        or np_st[3] not in (0, 1)
        or isinstance(np_st[4], bool)
        or not isinstance(np_st[4], (int, float))
        or not math.isfinite(np_st[4])
    ):
        raise ValueError("Invalid numpy RNG state in best.pt")
    if not _is_uint8_tensor(rng.get("torch_cpu"), torch_mod):
        raise ValueError("Invalid torch_cpu RNG state in best.pt")
    cuda_rng = rng.get("torch_cuda")
    if not isinstance(cuda_rng, list) or not all(_is_uint8_tensor(t, torch_mod) for t in cuda_rng):
        raise ValueError("Invalid torch_cuda RNG state in best.pt")


def _check_finite_state(obj: Any, torch_mod: Any, name: str) -> None:
    if isinstance(obj, torch_mod.Tensor):
        if obj.is_floating_point() and not bool(torch_mod.isfinite(obj).all()):
            raise ValueError(f"Non-finite tensor in {name}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float in {name}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_finite_state(v, torch_mod, name)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_finite_state(v, torch_mod, name)


def _audit_checkpoint(path: Path, best_ep: int) -> int:
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError("best.pt must be a dict")
    ep, seed = ckpt.get("epoch"), ckpt.get("seed")
    if not _is_int(ep) or ep != best_ep:
        raise ValueError(f"Checkpoint epoch {ep!r} != {best_ep}")
    if not _is_int(seed):
        raise ValueError(f"Invalid checkpoint seed: {seed!r}")
    model = ckpt["model"] if "model" in ckpt else ckpt.get("model_state_dict")
    opt = ckpt["optimizer"] if "optimizer" in ckpt else ckpt.get("optimizer_state_dict")
    if not isinstance(model, dict) or not model or not isinstance(opt, dict) or not opt:
        raise ValueError("Missing model or optimizer state in best.pt")
    _check_finite_state(model, torch, "best.pt model")
    _check_finite_state(opt, torch, "best.pt optimizer")
    _check_rng_states(ckpt.get("rng_states"), torch)
    return seed


def _grouped_curve(y: np.ndarray, p: np.ndarray) -> tuple[float, float, np.floating]:
    n, n_pos = y.size, int(np.sum(y == 1))
    n_neg = n - n_pos
    order = np.argsort(-p, kind="mergesort")
    p_s, y_s = p[order], y[order]
    is_end = np.empty(n, dtype=bool)
    is_end[:-1] = p_s[:-1] != p_s[1:]
    is_end[-1] = True
    scores = p_s[is_end]
    tps = np.cumsum(y_s, dtype=np.int64)[is_end]
    preds = np.arange(1, n + 1, dtype=np.int64)[is_end]
    fps = preds - tps
    ap = float(np.sum((np.diff(tps, prepend=0) / n_pos) * (tps / preds)))
    d_fp = np.diff(fps, prepend=0).astype(np.float64)
    tp_prev = np.concatenate(([0], tps[:-1])).astype(np.float64)
    roc_auc = float(np.sum(d_fp * (tp_prev + tps)) / (2.0 * n_pos * n_neg))
    f1s = (2.0 * tps) / (preds + n_pos)
    t_opt = p.dtype.type(scores[f1s >= float(np.max(f1s)) - F1_TIE_TOL][0])
    return ap, roc_auc, t_opt


def _check_cm(blk: Any, y: np.ndarray, pred: np.ndarray, name: str) -> None:
    if not isinstance(blk, dict) or not all(k in blk for k in CM_KEYS):
        raise ValueError(f"Invalid confusion block {name}")
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & (~pred)))
    tn = int(np.sum((y == 0) & (~pred)))
    for k, exp in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
        if not _is_int(blk[k]) or blk[k] != exp:
            raise ValueError(f"{name}.{k} mismatch: {blk[k]!r} != {exp}")
    f1_d, p_d, r_d = 2 * tp + fp + fn, tp + fp, tp + fn
    m_d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    _opt_close(blk["f1"], (2.0 * tp / f1_d) if f1_d > 0 else None, f"{name}.f1")
    _opt_close(blk["precision"], (tp / p_d) if p_d > 0 else None, f"{name}.precision")
    _opt_close(blk["recall"], (tp / r_d) if r_d > 0 else None, f"{name}.recall")
    _opt_close(
        blk["mcc"], ((tp * tn - fp * fn) / math.sqrt(m_d)) if m_d > 0 else None, f"{name}.mcc"
    )


def _check_thr_block(blk: Any, y: np.ndarray, p: np.ndarray, thr: np.floating, name: str) -> None:
    if not isinstance(blk, dict) or not all(k in blk for k in THR_KEYS):
        raise ValueError(f"Invalid threshold block {name}")
    t = p.dtype.type(thr)
    _close(blk["threshold"], float(t), f"{name}.threshold")
    ties = blk["ties"]
    if not isinstance(ties, dict) or not {"pos", "neg"} <= ties.keys():
        raise ValueError(f"Invalid {name}.ties")
    for k, exp in (
        ("pos", int(np.sum((p == t) & (y == 1)))),
        ("neg", int(np.sum((p == t) & (y == 0)))),
    ):
        if not _is_int(ties[k]) or ties[k] != exp:
            raise ValueError(f"{name}.ties.{k} mismatch")
    below, above = p[p < t], p[p > t]
    _opt_close(
        blk["nearest_margin_below"],
        float(t - np.max(below)) if below.size else None,
        f"{name}.below",
    )
    _opt_close(
        blk["nearest_margin_above"],
        float(np.min(above) - t) if above.size else None,
        f"{name}.above",
    )
    _check_cm(blk["at_ge"], y, p >= t, f"{name}.at_ge")
    _check_cm(blk["strict_gt"], y, p > t, f"{name}.strict_gt")
    for sub, target in (("prev_representable", -np.inf), ("next_representable", np.inf)):
        sub_blk = blk[sub]
        if not isinstance(sub_blk, dict) or "threshold" not in sub_blk:
            raise ValueError(f"Invalid {name}.{sub}")
        t_adj = np.nextafter(t, p.dtype.type(target))
        _close(sub_blk["threshold"], float(t_adj), f"{name}.{sub}.threshold")
        _check_cm(sub_blk, y, p >= t_adj, f"{name}.{sub}")


def _check_bin(arr: np.ndarray, exp: np.ndarray, name: str) -> None:
    ok_t = arr.dtype == np.bool_ or (
        np.issubdtype(arr.dtype, np.integer) and bool(np.all((arr == 0) | (arr == 1)))
    )
    if (
        arr.ndim != 1
        or arr.size != exp.size
        or not ok_t
        or not np.array_equal(arr.astype(bool), exp)
    ):
        raise ValueError(f"Invalid decision vector {name}")


def audit(stage: str | Path) -> dict[str, Any]:
    """Audit a private HGT pilot run directory and raise on any inconsistency."""
    root = Path(stage)
    if not root.is_dir():
        raise FileNotFoundError(f"Stage directory not found: {root}")
    for fn in ("history.jsonl", "best.pt", "vectors.npz", "metrics.json"):
        if not (root / fn).is_file():
            raise FileNotFoundError(f"Missing {fn} in {root}")

    best_ep, best_ap, n_epochs = _audit_history(root / "history.jsonl")
    seed = _audit_checkpoint(root / "best.pt", best_ep)

    with np.load(root / "vectors.npz", allow_pickle=False) as vec:
        if not all(k in vec.files for k in VEC_KEYS):
            raise ValueError("Missing keys in vectors.npz")
        ids, y, steps = vec["ids"], vec["y"], vec["steps"]
        logits, probs = vec["logits"], vec["probs"]
        d05, dopt, thresholds = vec["d05"], vec["dopt"], vec["thresholds"]

    if (
        y.ndim != 1
        or y.size == 0
        or not (
            y.dtype == np.bool_
            or np.issubdtype(y.dtype, np.integer)
            or np.issubdtype(y.dtype, np.floating)
        )
        or not bool(np.all((y == 0) | (y == 1)))
    ):
        raise ValueError("Invalid binary y in vectors.npz")
    y_bin = y.astype(np.int64, copy=False)
    n, n_pos = y_bin.size, int(np.sum(y_bin == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("y must contain both classes")
    if ids.ndim != 1 or ids.size != n:
        raise ValueError("Invalid ids shape")
    if np.issubdtype(ids.dtype, np.floating) and not bool(np.all(np.isfinite(ids))):
        raise ValueError("Non-finite ids")
    if (
        steps.ndim != 1
        or steps.size != n
        or not (np.issubdtype(steps.dtype, np.integer) or np.issubdtype(steps.dtype, np.floating))
        or not bool(np.all(np.isfinite(steps)))
    ):
        raise ValueError("Invalid steps in vectors.npz")
    for name, arr in (("logits", logits), ("probs", probs)):
        if (
            arr.ndim != 1
            or arr.size != n
            or not np.issubdtype(arr.dtype, np.floating)
            or not bool(np.all(np.isfinite(arr)))
        ):
            raise ValueError(f"Invalid {name} in vectors.npz")
    if not bool(np.all((probs >= 0.0) & (probs <= 1.0))):
        raise ValueError("probs out of [0, 1]")

    import torch

    torch_probs = torch.sigmoid(torch.from_numpy(logits)).numpy()
    if probs.dtype != torch_probs.dtype or not np.array_equal(
        np.ascontiguousarray(probs).view(np.uint8),
        np.ascontiguousarray(torch_probs).view(np.uint8),
    ):
        raise ValueError("probs must be bitwise equal to torch.sigmoid(logits)")

    # Extra cross-precision sanity diagnostic (FP64 NumPy sigmoid vs saved probs),
    # retained separately from the bitwise acceptance check above.
    x = logits.astype(np.float64)
    pos = x >= 0.0
    sig = np.empty_like(x)
    sig[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    sig[~pos] = ex / (1.0 + ex)
    cross_prec_tol = TOL if (logits.dtype == np.float64 and probs.dtype == np.float64) else 1e-6
    if float(np.max(np.abs(probs.astype(np.float64) - sig))) > cross_prec_tol:
        raise ValueError("Cross-precision FP64 sigmoid sanity check failed")

    ap, roc_auc, t_opt = _grouped_curve(y_bin, probs)
    if (
        thresholds.ndim != 1
        or thresholds.size != 2
        or not np.issubdtype(thresholds.dtype, np.floating)
        or not bool(np.all(np.isfinite(thresholds)))
    ):
        raise ValueError("Invalid thresholds in vectors.npz")
    _close(float(thresholds[0]), 0.5, "thresholds[0]")
    _close(float(thresholds[1]), float(t_opt), "thresholds[1]")
    _check_bin(d05, probs >= probs.dtype.type(0.5), "d05")
    _check_bin(dopt, probs >= t_opt, "dopt")

    m = json.loads((root / "metrics.json").read_text(encoding="utf-8"), parse_constant=_no_const)
    m_keys = ("n", "n_pos", "n_neg", "dtype", "ap", "roc_auc", "at_0_5", "at_opt")
    if not isinstance(m, dict) or not all(k in m for k in m_keys):
        raise ValueError("Invalid metrics.json structure")
    for k, exp in (("n", n), ("n_pos", n_pos), ("n_neg", n_neg)):
        if not _is_int(m[k]) or m[k] != exp:
            raise ValueError(f"metrics.{k} mismatch: {m[k]!r} != {exp}")
    if m["dtype"] != str(probs.dtype):
        raise ValueError(f"metrics.dtype mismatch: {m['dtype']!r} != {str(probs.dtype)!r}")
    _close(m["ap"], ap, "metrics.ap")
    _close(best_ap, ap, "history best ap")
    _close(best_ap, float(m["ap"]), "history vs metrics ap")
    _close(m["roc_auc"], roc_auc, "metrics.roc_auc")
    _check_thr_block(m["at_0_5"], y_bin, probs, probs.dtype.type(0.5), "at_0_5")
    _check_thr_block(m["at_opt"], y_bin, probs, t_opt, "at_opt")
    return {
        "epochs": n_epochs,
        "best_epoch": best_ep,
        "seed": seed,
        "n": n,
        "ap": ap,
        "roc_auc": roc_auc,
        "t_opt": float(t_opt),
    }
