"""Deterministic M444 training adapter for internal supervisor use only."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
        _compute_cumulative_csr_bounds as _csr_bounds,
    )
except ImportError:
    _csr_bounds = None

MAX_EPOCHS = 200
PATIENCE = 20
CUDA_RESERVED_LIMIT_MIB = 6144.0
_ARCHS = frozenset({"GS", "HGT"})
_TASKS = frozenset({"T1", "A1"})
_CONDS = frozenset({"C0_BASE", "C1_DSE", "C2_NOISE"})


def _load_mod(name: str, *, required: bool = True) -> Any:
    targets = (
        (f"scripts.{name}",)
        if __package__ == "scripts"
        else (
            name,
            f"scripts.{name}",
        )
    )
    for target in targets:
        try:
            return importlib.import_module(target)
        except ImportError:
            continue
    if required:
        raise ImportError(f"Could not import {name}")
    return None


hgt_study = _load_mod("hgt_study", required=False)
hgt_temporal = _load_mod("hgt_temporal", required=False)
m444_model = _load_mod("m444_model", required=False)


def _api(mod: Any, name: str) -> Any:
    return mod if mod is not None else _load_mod(name)


def _numpy_rng_state():
    name, keys, pos, gauss, cached = np.random.get_state()
    return name, keys.tolist(), pos, gauss, cached


def _cpu_clone(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, dict):
        return {k: _cpu_clone(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu_clone(v) for v in x)
    return x


def _cuda_mib(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = float(torch.cuda.max_memory_allocated(device)) / 1048576.0
    res = float(torch.cuda.max_memory_reserved(device)) / 1048576.0
    if not (math.isfinite(alloc) and math.isfinite(res)) or alloc < 0.0 or res < 0.0:
        raise ValueError(f"Invalid CUDA memory stats: alloc={alloc!r}, res={res!r}")
    if res > CUDA_RESERVED_LIMIT_MIB:
        raise MemoryError(
            f"CUDA peak reserved {res:.2f} MiB exceeds {CUDA_RESERVED_LIMIT_MIB:.0f} MiB"
        )
    return alloc, res


def _seed_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("Failed to disable TF32")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    warn_only = (
        hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        and torch.is_deterministic_algorithms_warn_only_enabled()
    )
    if not torch.are_deterministic_algorithms_enabled() or warn_only:
        raise RuntimeError("Failed to enable strict torch determinism")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _backend_flags(device: torch.device) -> dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    return {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" and cuda_ok else None
        ),
        "cudnn_available": bool(torch.backends.cudnn.is_available()),
        "cudnn_version": (
            torch.backends.cudnn.version() if hasattr(torch.backends.cudnn, "version") else None
        ),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": (
            torch.get_float32_matmul_precision()
            if hasattr(torch, "get_float32_matmul_precision")
            else None
        ),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_algorithms_warn_only": bool(
            hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
            and torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _check_int_array(raw: Any, ndim: int, name: str) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim != ndim:
        raise ValueError(f"Invalid {name} shape: {arr.shape}")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Invalid {name} dtype: {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _extract_splits(
    ctx: Any, task: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if task == "transaction":
        steps_raw, y_raw = ctx.tx_steps, ctx.y_tx
        tr_raw, va_raw = ctx.tx_train_labeled, ctx.tx_val_labeled
        te_raw = getattr(ctx, "tx_test_labeled", None)
    elif task == "address":
        steps_raw, y_raw = ctx.addr_first_step, ctx.y_addr
        tr_raw, va_raw = ctx.addr_train_labeled, ctx.addr_val_labeled
        te_raw = getattr(ctx, "addr_test_labeled", None)
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    steps = _check_int_array(steps_raw, 1, "steps")
    y_all = np.asarray(y_raw)
    tr_mask = np.asarray(tr_raw)
    va_mask = np.asarray(va_raw)
    if (
        y_all.ndim != 1
        or tr_mask.ndim != 1
        or va_mask.ndim != 1
        or not (steps.size == y_all.size == tr_mask.size == va_mask.size > 0)
    ):
        raise ValueError("Invalid task split array shapes")
    if tr_mask.dtype != np.bool_ or va_mask.dtype != np.bool_:
        raise TypeError("Train and validation masks must have bool dtype")
    if np.any(tr_mask & va_mask):
        raise ValueError("Train and validation masks overlap")
    if te_raw is not None:
        te_mask = np.asarray(te_raw)
        if te_mask.shape != tr_mask.shape or te_mask.dtype != np.bool_:
            raise ValueError("Invalid heldout test mask on ctx")
        if np.any((tr_mask | va_mask) & te_mask):
            raise ValueError("Heldout test nodes overlap train or validation")

    exp_train = np.flatnonzero(tr_mask)
    exp_val = np.flatnonzero(va_mask)
    if exp_train.size == 0 or exp_val.size == 0:
        raise ValueError("Empty train or validation split")
    if np.any((steps[exp_train] < 1) | (steps[exp_train] > 29)):
        raise ValueError("Train nodes outside cutoffs 1..29")
    if np.any((steps[exp_val] < 30) | (steps[exp_val] > 34)):
        raise ValueError("Validation nodes outside cutoffs 30..34")
    if not np.all((y_all[exp_train] == 0) | (y_all[exp_train] == 1)):
        raise ValueError("Non-binary train labels")
    if not np.all((y_all[exp_val] == 0) | (y_all[exp_val] == 1)):
        raise ValueError("Non-binary validation labels")
    return steps, y_all, tr_mask, va_mask, exp_train, exp_val


def _audit_subgraph(
    ctx: Any,
    task: str,
    rel_set: frozenset[tuple[str, str, str]],
    steps: np.ndarray,
    sub: Any,
    ci: int,
    ids_arr: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[tuple[str, str, str], np.ndarray]]:
    if getattr(sub, "cutoff", None) != ci:
        raise ValueError(f"Subgraph cutoff {getattr(sub, 'cutoff', None)!r} != {ci}")
    if hasattr(sub, "num_seed_targets") and sub.num_seed_targets != ids_arr.size:
        raise ValueError(f"Subgraph seed target count {sub.num_seed_targets} != {ids_arr.size}")
    raw_gids = getattr(sub, "global_node_ids_by_type", None)
    raw_ed = getattr(sub, "edge_index_dict", None)
    if not isinstance(raw_gids, dict) or not isinstance(raw_ed, dict):
        raise TypeError("Subgraph missing global_node_ids_by_type or edge_index_dict")
    if task not in raw_gids:
        raise ValueError(f"Subgraph missing target node type {task!r}")

    step_by_type: dict[str, np.ndarray] = {task: steps}
    if hasattr(ctx, "tx_steps"):
        step_by_type["transaction"] = np.asarray(ctx.tx_steps)
    if hasattr(ctx, "addr_first_step"):
        step_by_type["address"] = np.asarray(ctx.addr_first_step)

    gids_map: dict[str, np.ndarray] = {}
    for nt, vals in raw_gids.items():
        arr = _check_int_array(vals, 1, f"global_node_ids[{nt}]")
        if np.any(arr < 0):
            raise ValueError(f"Negative global_node_ids for {nt}")
        if arr.size and nt in step_by_type:
            st = step_by_type[nt]
            if np.any(arr >= st.size) or np.any(st[arr] > ci):
                raise ValueError(f"Future or out-of-bounds {nt} nodes at cutoff {ci}")
        gids_map[nt] = arr

    task_gids = gids_map[task]
    if task_gids.size < ids_arr.size or not np.array_equal(task_gids[: ids_arr.size], ids_arr):
        raise ValueError("Subgraph seed prefix mismatch")

    ed_map: dict[tuple[str, str, str], np.ndarray] = {}
    for et, ei in raw_ed.items():
        if et not in rel_set:
            raise ValueError(f"Unexpected relation in subgraph: {et!r}")
        arr = _check_int_array(ei, 2, f"edge_index[{et}]")
        if arr.shape[0] != 2:
            raise ValueError(f"Invalid edge_index shape for {et}: {arr.shape}")
        if arr.shape[1] > 0:
            if et[0] not in gids_map or et[2] not in gids_map:
                raise ValueError(f"Edge relation {et!r} references missing node type")
            if (
                np.any(arr[0] < 0)
                or np.any(arr[0] >= gids_map[et[0]].size)
                or np.any(arr[1] < 0)
                or np.any(arr[1] >= gids_map[et[2]].size)
            ):
                raise ValueError(f"Edge index out of bounds for {et!r}")
        ed_map[et] = arr
    return gids_map, ed_map


def _truncation(
    ctx: Any,
    task: str,
    relations: tuple[tuple[str, str, str], ...],
    gids_map: dict[str, np.ndarray],
    ed_map: dict[tuple[str, str, str], np.ndarray],
    ci: int,
    ids_arr: np.ndarray,
) -> tuple[int | None, int | None, int, int]:
    n_seeds = ids_arr.size
    src_parts: dict[str, list[np.ndarray]] = {}
    samp1 = samp_tot = 0
    for et in relations:
        arr = ed_map.get(et)
        if arr is None:
            continue
        samp_tot += int(arr.shape[1])
        if arr.shape[1] == 0 or et[2] != task:
            continue
        m = arr[1] < n_seeds
        if not np.any(m):
            continue
        samp1 += int(m.sum())
        sloc = arr[0][m]
        if et[0] == task:
            sloc = sloc[sloc >= n_seeds]
        if sloc.size:
            src_parts.setdefault(et[0], []).append(gids_map[et[0]][sloc])

    store = getattr(ctx, "store", None)
    if _csr_bounds is None or store is None:
        return None, None, samp1, samp_tot - samp1

    f1 = {task: ids_arr}
    avail1 = sum(
        int(np.asarray(_csr_bounds(store.relations[et], f1[et[2]], ci)[2]).sum())
        for et in relations
        if et[2] in f1 and f1[et[2]].size
    )
    f2 = {nt: np.unique(np.concatenate(parts)) for nt, parts in src_parts.items()}
    avail2 = sum(
        int(np.asarray(_csr_bounds(store.relations[et], f2[et[2]], ci)[2]).sum())
        for et in relations
        if et[2] in f2 and f2[et[2]].size
    )
    return avail1, avail2, samp1, samp_tot - samp1


def _validate_inputs(
    ctx: Any, code: Any, seed: Any, stage: Any, device: Any, model_api: Any
) -> tuple[
    Path,
    torch.device,
    str,
    str,
    int,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    if isinstance(stage, str):
        if not stage.strip():
            raise ValueError("stage must be a non-empty path")
        stage_dir = Path(stage)
    elif isinstance(stage, os.PathLike):
        stage_dir = Path(stage)
    else:
        raise TypeError("stage must be a path-like object")
    if not stage_dir.is_dir() or any(stage_dir.iterdir()):
        raise ValueError("stage must be an existing empty directory")

    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        raise TypeError("device must be a torch.device or str")

    codes = tuple(model_api.codes())
    if not isinstance(code, str) or code not in codes:
        raise ValueError(f"Unsupported code: {code!r}")
    parts = code.split("_", 2)
    if (
        len(parts) != 3
        or parts[0] not in _ARCHS
        or parts[1] not in _TASKS
        or parts[2] not in _CONDS
    ):
        raise ValueError(f"Malformed code: {code!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0 or seed >= 2**32:
        raise ValueError(f"seed out of uint32 range [0, 2**32): {seed}")

    exp_params = model_api.analytical(code)
    if (
        isinstance(exp_params, bool)
        or not isinstance(exp_params, (int, np.integer))
        or int(exp_params) <= 0
    ):
        raise ValueError(f"Invalid analytical parameter count: {exp_params!r}")

    exp_task = "transaction" if parts[1] == "T1" else "address"
    splits = _extract_splits(ctx, exp_task)
    return stage_dir, dev, parts[1], exp_task, int(exp_params), splits


def _validate_model_spec(
    model: Any,
    spec: Any,
    ctx: Any,
    task_code: str,
    exp_task: str,
    exp_params: int,
) -> tuple[
    list[tuple[str, torch.nn.Parameter]],
    tuple[tuple[str, str, str], ...],
    tuple[str, ...],
]:
    if not isinstance(model, torch.nn.Module):
        raise TypeError("m444_model.make must return a torch.nn.Module")
    if getattr(spec, "task", None) != exp_task:
        raise ValueError(f"Spec task mismatch: {getattr(spec, 'task', None)!r} != {exp_task!r}")
    if hasattr(spec, "short_code") and str(spec.short_code).upper() != task_code:
        raise ValueError(f"Spec short_code mismatch: {spec.short_code!r} != {task_code!r}")
    raw_rels = getattr(spec, "relations", None)
    if (
        not isinstance(raw_rels, (list, tuple))
        or not raw_rels
        or any(
            not isinstance(et, tuple) or len(et) != 3 or not all(isinstance(s, str) for s in et)
            for et in raw_rels
        )
    ):
        raise ValueError("Invalid spec.relations")
    relations = tuple(raw_rels)

    n_params = 0
    trainable: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not torch.isfinite(p.detach()).all():
            raise FloatingPointError(f"Non-finite initial parameter: {name}")
        n_params += int(p.numel())
        if p.requires_grad:
            trainable.append((name, p))
    if n_params != exp_params:
        raise ValueError(f"Parameter count mismatch: {n_params} != {exp_params}")
    if not trainable:
        raise ValueError("Model has no trainable parameters")

    if hasattr(ctx, "in_channels_by_type"):
        in_ch = ctx.in_channels_by_type()
        if (
            not isinstance(in_ch, dict)
            or exp_task not in in_ch
            or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) <= 0
                for v in in_ch.values()
            )
        ):
            raise ValueError("Invalid ctx.in_channels_by_type()")
        if any(et[0] not in in_ch or et[2] not in in_ch for et in relations):
            raise ValueError("spec.relations incompatible with ctx node types")
        node_types = tuple(in_ch.keys())
    else:
        node_types = tuple(
            sorted({exp_task, *(et[0] for et in relations), *(et[2] for et in relations)})
        )

    store = getattr(ctx, "store", None)
    if store is not None:
        store_rels = getattr(store, "relations", None)
        if not isinstance(store_rels, dict) or any(et not in store_rels for et in relations):
            raise ValueError("spec.relations incompatible with ctx.store.relations")
    return trainable, relations, node_types


def fit(
    ctx: Any,
    bank: Any,
    code: str,
    seed: int,
    stage: Path | str,
    device: torch.device | str,
) -> dict[str, Any]:
    """Train one M444 model deterministically and archive validation artifacts."""
    run_t0 = time.perf_counter()
    study_api = _api(hgt_study, "hgt_study")
    temporal_api = _api(hgt_temporal, "hgt_temporal")
    model_api = _api(m444_model, "m444_model")

    stage_dir, dev, task_code, exp_task, exp_params, splits = _validate_inputs(
        ctx, code, seed, stage, device, model_api
    )
    steps, y_all, tr_mask, va_mask, exp_train, exp_val = splits

    _seed_deterministic(seed)
    model, spec = model_api.make(code, dev)
    trainable, relations, node_types = _validate_model_spec(
        model, spec, ctx, task_code, exp_task, exp_params
    )
    rel_set = frozenset(relations)

    opt = study_api.optimizer(model)
    if not all(callable(getattr(opt, fn, None)) for fn in ("zero_grad", "step", "state_dict")):
        raise TypeError("hgt_study.optimizer must return an optimizer")
    max_alloc, max_res = _cuda_mib(dev)

    best_ap = -math.inf
    best: dict[str, Any] | None = None
    no_improve = epochs_run = total_updates = 0

    with (stage_dir / "history.jsonl").open("w", encoding="utf-8") as hist:
        for epoch in range(1, MAX_EPOCHS + 1):
            epochs_run = epoch
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            model.train()

            hasher = hashlib.sha256()
            seen_ids: list[np.ndarray] = []
            exp_tot = {nt: 0 for nt in node_types}
            exp_mask = {nt: np.zeros(0, dtype=bool) for nt in node_types}
            a1_s: int | None = 0
            a2_s: int | None = 0
            s1_s = s2_s = updates = grad_none = 0
            loss_wsum = loss_bsum = gn_max = 0.0
            active_g: set[str] = set()
            nonzero_g: set[str] = set()

            for c, ids in temporal_api.train_batches(ctx, spec, seed, epoch):
                if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                    raise TypeError(f"Invalid cutoff type: {type(c).__name__}")
                ci = int(c)
                if ci < 1 or ci > 29:
                    raise ValueError(f"Train cutoff {ci} out of range [1, 29]")
                ids_arr = _check_int_array(ids, 1, "batch ids")
                if ids_arr.size == 0 or np.any(ids_arr < 0) or np.any(ids_arr >= steps.size):
                    raise ValueError("Batch ids empty or out of bounds")
                if np.unique(ids_arr).size != ids_arr.size:
                    raise ValueError("Duplicate ids within batch")
                if not np.all(tr_mask[ids_arr]) or np.any(va_mask[ids_arr]):
                    raise ValueError("Batch contains non-train or validation ids")
                if not np.all(steps[ids_arr] == ci):
                    raise ValueError("Batch ids do not match cutoff step")
                if not np.all((y_all[ids_arr] == 0) | (y_all[ids_arr] == 1)):
                    raise ValueError("Batch ids contain non-binary labels")

                sub = temporal_api.sample(ctx, spec, ci, ids_arr, seed, epoch)
                gids_map, ed_map = _audit_subgraph(ctx, exp_task, rel_set, steps, sub, ci, ids_arr)

                hasher.update(f"c:{ci}:s:{ids_arr.shape}:".encode())
                hasher.update(ids_arr.tobytes())
                for nt in sorted(gids_map):
                    arr = gids_map[nt]
                    hasher.update(f"n:{nt}:{arr.shape}:".encode())
                    hasher.update(arr.tobytes())
                    exp_tot[nt] = exp_tot.get(nt, 0) + int(arr.size)
                    if arr.size:
                        mk = exp_mask.get(nt, np.zeros(0, dtype=bool))
                        mx = int(arr.max())
                        if mx >= mk.size:
                            nm = np.zeros(mx + 1, dtype=bool)
                            nm[: mk.size] = mk
                            mk = nm
                        mk[arr] = True
                        exp_mask[nt] = mk
                for et in sorted(ed_map):
                    arr = ed_map[et]
                    hasher.update(f"e:{et}:{arr.shape}:".encode())
                    hasher.update(arr.tobytes())

                a1, a2, s1, s2 = _truncation(
                    ctx, exp_task, relations, gids_map, ed_map, ci, ids_arr
                )
                if a1 is None or a2 is None:
                    a1_s = a2_s = None
                elif a1_s is not None and a2_s is not None:
                    a1_s += a1
                    a2_s += a2
                s1_s += s1
                s2_s += s2

                opt.zero_grad(set_to_none=True)
                logits, loss = model_api.loss_for(model, ctx, bank, sub, ids_arr, code, seed, dev)
                if not isinstance(logits, torch.Tensor) or not isinstance(loss, torch.Tensor):
                    raise TypeError("m444_model.loss_for must return torch Tensors")
                if logits.ndim != 1 or logits.shape[0] != ids_arr.size:
                    raise ValueError(
                        f"Logits shape mismatch: {tuple(logits.shape)} != ({ids_arr.size},)"
                    )
                if loss.ndim != 0:
                    raise ValueError(f"Loss must be scalar, got {tuple(loss.shape)}")
                if not torch.isfinite(logits).all() or not torch.isfinite(loss).all():
                    raise FloatingPointError("Non-finite logits or loss")
                if not loss.requires_grad:
                    raise RuntimeError("Loss does not require grad")

                loss.backward()
                gn2 = 0.0
                for name, p in trainable:
                    if p.grad is None:
                        grad_none += 1
                        continue
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f"Non-finite grad in {name}")
                    active_g.add(name)
                    if bool(torch.any(p.grad != 0)):
                        nonzero_g.add(name)
                    gn2 += float(p.grad.detach().double().pow(2).sum().item())
                if not math.isfinite(gn2):
                    raise FloatingPointError("Non-finite gradient norm")
                gn_max = max(gn_max, math.sqrt(gn2))

                opt.step()
                for name, p in model.named_parameters():
                    if not torch.isfinite(p.detach()).all():
                        raise FloatingPointError(f"Non-finite parameter: {name}")
                _cuda_mib(dev)

                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    raise FloatingPointError("Non-finite scalar loss")
                loss_bsum += lv
                loss_wsum += lv * int(ids_arr.size)
                updates += 1
                seen_ids.append(ids_arr)

            if updates == 0 or not np.array_equal(np.sort(np.concatenate(seen_ids)), exp_train):
                raise ValueError("Incomplete or duplicate train coverage")
            total_updates += updates
            train_s = time.perf_counter() - t0
            loss_mean = float(loss_wsum / exp_train.size)
            loss_batch_mean = float(loss_bsum / updates)
            if not (math.isfinite(loss_mean) and math.isfinite(loss_batch_mean)):
                raise FloatingPointError("Non-finite epoch loss aggregate")

            ti0 = time.perf_counter()
            model.eval()
            with torch.no_grad():
                val_ids, val_logits, val_probs = model_api.exact(model, ctx, bank, code, seed, dev)
            if not (
                isinstance(val_ids, np.ndarray)
                and isinstance(val_logits, np.ndarray)
                and isinstance(val_probs, np.ndarray)
            ):
                raise TypeError("m444_model.exact must return numpy arrays")
            if (
                val_ids.ndim != 1
                or np.issubdtype(val_ids.dtype, np.bool_)
                or not np.issubdtype(val_ids.dtype, np.integer)
                or not np.array_equal(val_ids, exp_val)
            ):
                raise ValueError("Validation ids mismatch or not global ascending")
            if val_logits.shape != val_ids.shape or val_probs.shape != val_ids.shape:
                raise ValueError("Validation logits/probs shape mismatch")
            if not (
                np.issubdtype(val_logits.dtype, np.floating)
                and np.issubdtype(val_probs.dtype, np.floating)
            ):
                raise TypeError("Validation logits/probs must have floating dtype")
            if not np.all(np.isfinite(val_logits)) or not np.all(np.isfinite(val_probs)):
                raise FloatingPointError("Non-finite validation logits or probs")
            if not np.all((val_probs >= 0.0) & (val_probs <= 1.0)):
                raise ValueError("Validation probs out of [0, 1]")

            val_y = np.asarray(y_all[val_ids], dtype=np.int64)
            val_steps = np.asarray(steps[val_ids], dtype=np.int64)
            if np.any((val_steps < 30) | (val_steps > 34)):
                raise ValueError("Validation steps outside cutoffs 30..34")

            vm = dict(study_api.metrics(val_y, val_probs))
            ap_raw = vm.get("ap")
            if ap_raw is None or not math.isfinite(ap_raw):
                raise FloatingPointError("Non-finite validation AP")
            roc_auc = vm.get("roc_auc")
            if roc_auc is not None and not math.isfinite(roc_auc):
                raise FloatingPointError("Non-finite validation ROC-AUC")
            brier = float(np.mean((val_probs.astype(np.float64) - val_y.astype(np.float64)) ** 2))
            if not math.isfinite(brier) or brier < 0.0 or brier > 1.0:
                raise FloatingPointError(f"Invalid brier score: {brier!r}")
            vm["brier"] = brier
            inference_s = time.perf_counter() - ti0

            p_alloc, p_res = _cuda_mib(dev)
            max_alloc = max(max_alloc, p_alloc)
            max_res = max(max_res, p_res)

            ap = float(ap_raw)
            is_best = ap > best_ap
            if is_best:
                best_ap = ap
                no_improve = 0
                best = {
                    "ckpt": {
                        "model": _cpu_clone(model.state_dict()),
                        "optimizer": _cpu_clone(opt.state_dict()),
                        "epoch": epoch,
                        "seed": seed,
                        "code": code,
                        "param_count": exp_params,
                        "rng_states": {
                            "python": random.getstate(),
                            "numpy": _numpy_rng_state(),
                            "torch_cpu": torch.get_rng_state().detach().cpu().clone(),
                            "torch_cuda": (
                                [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]
                                if dev.type == "cuda" and torch.cuda.is_available()
                                else []
                            ),
                        },
                    },
                    "ids": np.asarray(val_ids, dtype=np.int64).copy(),
                    "y": val_y.copy(),
                    "steps": val_steps.copy(),
                    "logits": np.array(val_logits, copy=True),
                    "probs": np.array(val_probs, copy=True),
                    "metrics": vm,
                }
            else:
                no_improve += 1

            samp_tot = s1_s + s2_s
            avail_tot = None if (a1_s is None or a2_s is None) else a1_s + a2_s
            trunc_tot = None if avail_tot is None else avail_tot - samp_tot
            avail_hop = None if (a1_s is None or a2_s is None) else [a1_s, a2_s]
            trunc_hop = None if (a1_s is None or a2_s is None) else [a1_s - s1_s, a2_s - s2_s]
            rec = {
                "epoch": epoch,
                "ap": ap,
                "brier": brier,
                "loss": loss_mean,
                "updates": updates,
                "seconds": time.perf_counter() - t0,
                "inference_s": inference_s,
                "train_s": train_s,
                "loss_batch_mean": loss_batch_mean,
                "roc_auc": roc_auc,
                "sample_hash": hasher.hexdigest(),
                "train_nodes": int(exp_train.size),
                "exposure_total": exp_tot,
                "exposure_unique": {nt: int(mk.sum()) for nt, mk in exp_mask.items()},
                "available_edges": avail_tot,
                "sampled_edges": samp_tot,
                "truncated_edges": trunc_tot,
                "available_edges_by_hop": avail_hop,
                "sampled_edges_by_hop": [s1_s, s2_s],
                "truncated_edges_by_hop": trunc_hop,
                "grad_params_total": len(trainable),
                "grad_params_active": len(active_g),
                "grad_params_nonzero": len(nonzero_g),
                "grad_none_events": grad_none,
                "grad_norm_max": gn_max,
                "peak_allocated_mib": p_alloc,
                "peak_reserved_mib": p_res,
                "is_best": is_best,
                "no_improve": no_improve,
            }
            hist.write(json.dumps(rec, allow_nan=False) + "\n")
            hist.flush()
            if no_improve >= PATIENCE:
                break

    if best is None:
        raise RuntimeError("No best epoch recorded")

    bp, bm = best["probs"], best["metrics"]
    t05 = bp.dtype.type(bm["at_0_5"]["threshold"])
    topt = bp.dtype.type(bm["at_opt"]["threshold"])
    d05 = bp >= t05
    dopt = bp >= topt
    thresholds = np.array([float(t05), float(topt)], dtype=np.float64)
    if not np.all(np.isfinite(thresholds)):
        raise FloatingPointError("Non-finite thresholds")
    if (
        int(np.sum((best["y"] == 1) & d05)) != bm["at_0_5"]["at_ge"]["tp"]
        or int(np.sum((best["y"] == 0) & d05)) != bm["at_0_5"]["at_ge"]["fp"]
        or int(np.sum((best["y"] == 1) & dopt)) != bm["at_opt"]["at_ge"]["tp"]
        or int(np.sum((best["y"] == 0) & dopt)) != bm["at_opt"]["at_ge"]["fp"]
    ):
        raise ValueError("Vector decisions inconsistent with metrics")

    torch.save(best["ckpt"], stage_dir / "best.pt")
    np.savez(
        stage_dir / "vectors.npz",
        ids=best["ids"],
        y=best["y"],
        steps=best["steps"],
        logits=best["logits"],
        probs=bp,
        d05=d05,
        dopt=dopt,
        thresholds=thresholds,
    )
    (stage_dir / "metrics.json").write_text(
        json.dumps(bm, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    resources = {
        "code": code,
        "seed": seed,
        "best_epoch": best["ckpt"]["epoch"],
        "best_ap": float(best_ap),
        "best_brier": float(bm["brier"]),
        "epochs_run": epochs_run,
        "total_updates": total_updates,
        "param_count": exp_params,
        "analytical_params": exp_params,
        "peak_allocated_mib": max_alloc,
        "peak_reserved_mib": max_res,
        "seconds": time.perf_counter() - run_t0,
        "torch_backends": _backend_flags(dev),
    }
    (stage_dir / "resources.json").write_text(
        json.dumps(resources, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return resources
