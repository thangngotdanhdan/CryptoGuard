"""Milestone 4.4.4 model factory, causal DSE/noise features, and evaluation."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import hgt_temporal as t
import numpy as np
import run_heterogeneous_graphsage as h
import torch
import torch.nn.functional as F

from cryptoguard.models.gnn.hetero_graphsage import build_hetero_graphsage_model
from cryptoguard.models.gnn.hgt import HGT

_FAMILIES: tuple[str, str] = ("GS", "HGT")
_VARIANTS: tuple[str, str] = ("T1", "A1")
_CONDITIONS: tuple[str, str, str] = ("C0_BASE", "C1_DSE", "C2_NOISE")
_CODES: tuple[str, ...] = tuple(
    f"{fam}_{var}_{cond}" for fam in _FAMILIES for var in _VARIANTS for cond in _CONDITIONS
)
_CODE_SET: frozenset[str] = frozenset(_CODES)

_NODE_TYPES: tuple[str, str] = ("transaction", "address")
_BASE_DIMS: dict[str, int] = {"transaction": 18, "address": 19}
_EXTRA_DIM = 6
_HIDDEN_DIM = 64
_NUM_HEADS = 4
_NUM_LAYERS = 2
_DROPOUT = 0.3
_HGT_CFG: dict[str, Any] = {
    "width": _HIDDEN_DIM,
    "heads": _NUM_HEADS,
    "layers": _NUM_LAYERS,
    "dropout": _DROPOUT,
}


def codes() -> tuple[str, ...]:
    """Return the 12 canonical Milestone 4.4.4 model/task/condition codes."""
    return _CODES


def _parse_code(code: str) -> tuple[str, str, str]:
    if not isinstance(code, str) or code not in _CODE_SET:
        raise ValueError(f"Unknown code: {code!r}")
    family, variant, cond = code.split("_", 2)
    return family, variant, cond


def _as_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    raise TypeError(f"Invalid device type: {type(device).__name__}")


def _get_spec(variant: str) -> Any:
    all_specs = t.specs()
    if variant not in all_specs:
        raise ValueError(f"Missing spec for {variant!r}")
    spec = all_specs[variant]
    exp_task = "transaction" if variant == "T1" else "address"
    if spec.task != exp_task:
        raise ValueError(f"Spec task mismatch: {spec.task!r} != {exp_task!r}")
    rels = tuple(spec.relations)
    if not rels:
        raise ValueError(f"Spec {variant!r} has no relations")
    for rel in rels:
        if len(rel) != 3 or rel[0] not in _BASE_DIMS or rel[2] not in _BASE_DIMS:
            raise ValueError(f"Invalid relation {rel!r} in spec {variant!r}")
    return spec


def _in_channels(cond: str) -> dict[str, int]:
    extra = 0 if cond == "C0_BASE" else _EXTRA_DIM
    return {nt: _BASE_DIMS[nt] + extra for nt in _NODE_TYPES}


def _build_hgt(
    in_ch: dict[str, int],
    relations: Any,
    task: str,
    cfg: Mapping[str, Any],
    uniform: bool,
    device: torch.device,
) -> HGT:
    kw: dict[str, Any] = {"uniform": uniform}
    try:
        items = list(inspect.signature(HGT).parameters.items())[3:]
        names = {k for k, p in items if p.kind != inspect.Parameter.POSITIONAL_ONLY}
    except (TypeError, ValueError):
        names = set()
    for keys, val in (
        (
            ("width", "hidden_channels", "hidden_dim", "hidden_size", "hidden"),
            cfg["width"],
        ),
        (("heads", "num_heads", "n_heads"), cfg["heads"]),
        (("layers", "num_layers", "n_layers"), cfg["layers"]),
        (("dropout", "dropout_p", "drop_rate"), cfg["dropout"]),
    ):
        for k in keys:
            if k in names:
                kw[k] = val
                break
    return HGT(in_ch, relations, task, **kw).to(device)


def make(code: str, device: torch.device | str) -> tuple[torch.nn.Module, Any]:
    """Build frozen GS or HGT model for code on device, consuming torch RNG."""
    family, variant, cond = _parse_code(code)
    spec = _get_spec(variant)
    dev = _as_device(device)
    in_ch = _in_channels(cond)
    if family == "GS":
        model: torch.nn.Module = build_hetero_graphsage_model(
            in_channels_by_type=in_ch,
            edge_types=spec.relations,
            target_node_type=spec.task,
            hidden_dim=_HIDDEN_DIM,
            num_layers=_NUM_LAYERS,
            dropout=_DROPOUT,
            activation="relu",
            relation_aggregation="nonempty_mean",
        ).to(dev)
    else:
        model = _build_hgt(
            in_ch,
            spec.relations,
            spec.task,
            _HGT_CFG,
            False,
            dev,
        )
    return model, spec


def _hgt_layer_params(
    relations: list[tuple[str, str, str]],
    hidden_dim: int,
    num_heads: int,
) -> int:
    head_dim = hidden_dim // num_heads
    n_src = len({r[0] for r in relations})
    n_dst = len({r[2] for r in relations})
    n_rel = len(relations)
    proj = 2 * (n_src + n_dst) * (hidden_dim * hidden_dim + hidden_dim)
    rel = n_rel * (2 * num_heads * head_dim * head_dim + num_heads)
    return proj + rel + n_dst


def analytical(code: str) -> int:
    """Closed-form exact trainable parameter count for code."""
    family, variant, cond = _parse_code(code)
    spec = _get_spec(variant)
    in_ch = _in_channels(cond)
    rels = sorted(set(spec.relations))
    h_dim = _HIDDEN_DIM

    if family == "GS":
        dst_1 = {spec.task}
        rels_1 = [r for r in rels if r[2] in dst_1]
        dst_0 = dst_1 | {r[0] for r in rels_1}
        rels_0 = [r for r in rels if r[2] in dst_0]
        inputs = dst_0 | {r[0] for r in rels_0}

        in_params = sum((in_ch[nt] + 1) * h_dim for nt in inputs)
        d0, r0 = len(dst_0), len(rels_0)
        d1, r1 = len(dst_1), len(rels_1)
        conv_params = (d0 + r0 + d1 + r1) * h_dim * h_dim + (d0 + d1) * h_dim
        return int(in_params + conv_params + h_dim + 1)

    in_params = sum((dim + 1) * h_dim for dim in in_ch.values())
    target_rels = [r for r in rels if r[2] == spec.task]
    l0_params = _hgt_layer_params(rels, h_dim, _NUM_HEADS)
    l1_params = _hgt_layer_params(target_rels, h_dim, _NUM_HEADS)
    return int(in_params + l0_params + l1_params + h_dim + 1)


def _validate_cutoff(c: Any, lo: int, hi: int) -> int:
    if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
        raise TypeError(f"Invalid cutoff type: {type(c).__name__}")
    ci = int(c)
    if ci < lo or ci > hi:
        raise ValueError(f"Cutoff {ci} out of range [{lo}, {hi}]")
    return ci


def _validate_seed(seed: Any, *, required: bool) -> int | None:
    if seed is None and not required:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"Invalid seed type: {type(seed).__name__}")
    return int(seed)


def _as_int64_1d(arr: Any, name: str, *, allow_empty: bool) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if not allow_empty and a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(a.dtype, np.bool_) or not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"{name} must have integer dtype")
    return a.astype(np.int64, copy=False)


def _validate_steps_array(steps: Any, name: str) -> np.ndarray:
    arr = np.asarray(steps)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must have integer dtype")
    return arr


def _validate_cohort_masks(
    steps: Any,
    y: Any,
    train_mask: Any,
    val_mask: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = _validate_steps_array(steps, "steps")
    y_arr = np.asarray(y)
    tr = np.asarray(train_mask)
    va = np.asarray(val_mask)

    if y_arr.ndim != 1 or tr.ndim != 1 or va.ndim != 1:
        raise ValueError("steps, y, train_mask, and val_mask must be 1D arrays")
    if not (s.shape == y_arr.shape == tr.shape == va.shape):
        raise ValueError("steps, y, train_mask, and val_mask length mismatch")
    if np.issubdtype(y_arr.dtype, np.bool_):
        raise TypeError("y must not have boolean dtype")
    if tr.dtype != np.bool_ or va.dtype != np.bool_:
        raise TypeError("train_mask and val_mask must have boolean dtype")

    known = (y_arr == 0) | (y_arr == 1)
    exp_train = (s >= 1) & (s <= 29) & known
    exp_val = (s >= 30) & (s <= 34) & known
    if not np.array_equal(tr, exp_train):
        raise ValueError("train_mask must match complete labeled cohort for steps 1..29")
    if not np.array_equal(va, exp_val):
        raise ValueError("val_mask must match complete labeled cohort for steps 30..34")
    return s, y_arr, tr, va


def _task_arrays(ctx: Any, spec: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if spec.task == "transaction":
        return _validate_cohort_masks(
            ctx.tx_steps,
            ctx.y_tx,
            ctx.tx_train_labeled,
            ctx.tx_val_labeled,
        )
    if spec.task == "address":
        return _validate_cohort_masks(
            ctx.addr_first_step,
            ctx.y_addr,
            ctx.addr_train_labeled,
            ctx.addr_val_labeled,
        )
    raise ValueError(f"Unsupported task: {spec.task}")


def _validate_supervision(
    steps: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    ids: np.ndarray,
    ci: int,
) -> None:
    if not np.all(mask[ids]):
        raise ValueError("ids must all be labeled in mask")
    if not np.all(steps[ids] == ci):
        raise ValueError("ids must all match cutoff step")
    if not np.all(np.isin(y[ids], (0, 1))):
        raise ValueError("ids must have binary labels (0 or 1)")


def _validate_seed_prefix(sub: Any, task: str, arr: np.ndarray) -> None:
    raw_gids = sub.global_node_ids_by_type
    if not isinstance(raw_gids, Mapping) or task not in raw_gids:
        raise ValueError(f"Subgraph missing node ids for task {task!r}")
    gids = _as_int64_1d(raw_gids[task], f"gids[{task!r}]", allow_empty=True)
    if gids.size < arr.size or not np.array_equal(gids[: arr.size], arr):
        raise ValueError("Subgraph seed prefix/count mismatch")


def tensors(
    ctx: Any,
    bank: Any,
    sub: Any,
    code: str,
    seed: int | None,
    device: torch.device | str,
) -> tuple[dict[str, torch.Tensor], dict[Any, torch.Tensor]]:
    """Build device feature and edge tensors with strict causal checks and extras."""
    _family, variant, cond = _parse_code(code)
    spec = _get_spec(variant)
    dev = _as_device(device)
    ci = _validate_cutoff(sub.cutoff, 1, 34)
    need_extra = cond != "C0_BASE"
    seed_int = _validate_seed(seed, required=need_extra)

    steps_by_type = {
        "transaction": _validate_steps_array(ctx.tx_steps, "ctx.tx_steps"),
        "address": _validate_steps_array(ctx.addr_first_step, "ctx.addr_first_step"),
    }

    raw_gids = sub.global_node_ids_by_type
    if not isinstance(raw_gids, Mapping):
        raise TypeError("sub.global_node_ids_by_type must be a mapping")
    extra_keys = set(raw_gids.keys()) - set(_NODE_TYPES)
    if extra_keys:
        raise ValueError(f"Unsupported node types in subgraph: {sorted(extra_keys)}")

    gids_by_type: dict[str, np.ndarray] = {}
    for kind in _NODE_TYPES:
        if kind in raw_gids:
            gids = _as_int64_1d(
                raw_gids[kind],
                f"sub.global_node_ids_by_type[{kind!r}]",
                allow_empty=True,
            )
        else:
            gids = np.empty(0, dtype=np.int64)
        steps_arr = steps_by_type[kind]
        if gids.size > 0:
            if np.any(gids < 0) or np.any(gids >= steps_arr.shape[0]):
                raise ValueError(f"Sampled {kind} node ids out of bounds")
            node_steps = steps_arr[gids]
            if np.any(node_steps < 1) or np.any(node_steps > ci):
                raise ValueError(f"Future or invalid {kind} node step for cutoff {ci}")
        gids_by_type[kind] = gids

    x_base = ctx.x_dict_for_variant(spec)
    if not isinstance(x_base, Mapping) or set(x_base.keys()) != set(_NODE_TYPES):
        raise ValueError("ctx.x_dict_for_variant must return transaction and address")
    for kind in _NODE_TYPES:
        mat = x_base[kind]
        exp_shape = (steps_by_type[kind].shape[0], _BASE_DIMS[kind])
        if mat.ndim != 2 or tuple(mat.shape) != exp_shape:
            raise ValueError(f"Base {kind} feature shape {tuple(mat.shape)} != {exp_shape}")

    x, edges = h._subgraph_to_device_tensors(sub, x_base, dev)
    if not isinstance(x, Mapping) or set(x.keys()) != set(_NODE_TYPES):
        raise ValueError("Subgraph tensors must include transaction and address")
    for kind in _NODE_TYPES:
        exp_s = (gids_by_type[kind].size, _BASE_DIMS[kind])
        if x[kind].ndim != 2 or tuple(x[kind].shape) != exp_s:
            raise ValueError(f"Sampled {kind} tensor shape {tuple(x[kind].shape)} != {exp_s}")

    if not need_extra:
        return dict(x), edges

    if bank is None or not callable(getattr(bank, "extra", None)):
        raise TypeError("bank with callable extra() required for C1/C2")
    mode = "C1" if cond == "C1_DSE" else "C2"
    x_out: dict[str, torch.Tensor] = {}
    for kind in _NODE_TYPES:
        gids = gids_by_type[kind]
        extra = bank.extra(kind, ci, gids.copy(), mode, seed_int)
        if not isinstance(extra, np.ndarray):
            raise TypeError(f"bank.extra for {kind!r} must return numpy ndarray")
        if extra.dtype != np.float32:
            raise TypeError(f"bank.extra for {kind!r} must have float32 dtype, got {extra.dtype}")
        if extra.ndim != 2 or extra.shape != (gids.size, _EXTRA_DIM):
            raise ValueError(
                f"bank.extra for {kind!r} shape {extra.shape} != {(gids.size, _EXTRA_DIM)}"
            )
        if not np.all(np.isfinite(extra)):
            raise ValueError(f"Non-finite bank.extra values for {kind!r}")
        extra_t = torch.as_tensor(
            np.ascontiguousarray(extra),
            dtype=x[kind].dtype,
            device=x[kind].device,
        )
        x_out[kind] = torch.cat((x[kind], extra_t), dim=1)
    return x_out, edges


def loss_for(
    model: torch.nn.Module,
    ctx: Any,
    bank: Any,
    sub: Any,
    ids: Any,
    code: str,
    seed: int | None,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute training logits and BCEWithLogits loss on a cutoff-aligned subgraph."""
    _family, variant, _cond = _parse_code(code)
    spec = _get_spec(variant)
    dev = _as_device(device)
    ci = _validate_cutoff(sub.cutoff, 1, 29)
    steps, y, train_mask, _val_mask = _task_arrays(ctx, spec)

    arr = _as_int64_1d(ids, "ids", allow_empty=False)
    if np.any(arr < 0) or np.any(arr >= steps.shape[0]):
        raise ValueError("ids out of bounds")
    _validate_supervision(steps, y, train_mask, arr, ci)

    n_seeds = sub.num_seed_targets
    if isinstance(n_seeds, bool) or n_seeds != arr.size:
        raise ValueError(f"Subgraph seed target count {n_seeds} != {arr.size}")
    _validate_seed_prefix(sub, spec.task, arr)

    x, edges = tensors(ctx, bank, sub, code, seed, dev)
    logits = model(x, edges)[: arr.size]
    target = torch.as_tensor(y[arr], dtype=torch.float32, device=dev)
    loss = F.binary_cross_entropy_with_logits(logits, target)
    return logits, loss


def exact(
    model: torch.nn.Module,
    ctx: Any,
    bank: Any,
    code: str,
    seed: int | None,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact cumulative-prefix validation over steps 30..34 in ID order."""
    _family, variant, cond = _parse_code(code)
    spec = _get_spec(variant)
    dev = _as_device(device)
    need_extra = cond != "C0_BASE"
    _validate_seed(seed, required=need_extra)
    if need_extra and (bank is None or not callable(getattr(bank, "extra", None))):
        raise TypeError("bank with callable extra() required for C1/C2")
    steps, _y, _train_mask, val_mask = _task_arrays(ctx, spec)

    val_ids = np.flatnonzero(val_mask).astype(np.int64, copy=False)
    if val_ids.size == 0:
        raise ValueError("Empty validation cohort")

    logits_out = np.empty(val_ids.size, dtype=np.float32)
    covered = np.zeros(val_ids.size, dtype=bool)
    model.eval()
    with torch.inference_mode():
        for c in range(30, 35):
            sel = steps[val_ids] == c
            if not np.any(sel):
                continue
            c_ids = val_ids[sel]
            sub = h.sample_k_hop_hetero_subgraph(
                store=ctx.store,
                target_node_type=spec.task,
                seed_targets=c_ids,
                edge_types=spec.relations,
                cutoff=c,
                fanouts=(10**9, 10**9),
                fanout_policy="per_relation",
                temporal_mode="cumulative_prefix",
                seed=0,
                epoch=0,
            )
            if isinstance(sub.cutoff, bool) or sub.cutoff != c:
                raise ValueError(f"Subgraph cutoff {sub.cutoff} != {c}")
            if hasattr(sub, "num_seed_targets") and (
                isinstance(sub.num_seed_targets, bool) or sub.num_seed_targets != c_ids.size
            ):
                raise ValueError(
                    f"Subgraph seed target count {sub.num_seed_targets} != {c_ids.size}"
                )
            _validate_seed_prefix(sub, spec.task, c_ids)
            x, edges = tensors(ctx, bank, sub, code, seed, dev)
            c_logits = (
                model(x, edges)[: c_ids.size].detach().cpu().numpy().astype(np.float32, copy=False)
            )
            logits_out[sel] = c_logits
            covered[sel] = True

    if not np.all(covered):
        raise ValueError("Not all validation ids covered in cutoffs 30..34")
    probs = torch.sigmoid(torch.from_numpy(logits_out)).numpy().astype(np.float32, copy=False)
    return val_ids, logits_out, probs
