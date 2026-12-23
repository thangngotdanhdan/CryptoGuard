import gc
import hashlib
import importlib
import math
import random
import statistics
import time

import numpy as np
import psutil
import torch

_SEED = 42
_EPOCH = 1
_RELOAD_SEED = 100033
_MAX_TIMED_BATCHES = 4
_MIB = float(1024**2)
_EXPECTED_VAL = {
    "transaction": (3513, 591),
    "address": (20290, 1753),
}
_DROPOUT_TYPES = (
    torch.nn.Dropout,
    torch.nn.Dropout1d,
    torch.nn.Dropout2d,
    torch.nn.Dropout3d,
)


def _import_mod(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return importlib.import_module(f"scripts.{name}")


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_numpy(val):
    if isinstance(val, torch.Tensor):
        if val.dtype == torch.bfloat16:
            return val.detach().cpu().view(torch.uint16).numpy()
        return val.detach().cpu().numpy()
    if isinstance(val, np.ndarray):
        return val
    return np.asarray(val)


def _bitwise_equal(a, b, label="value"):
    arr_a = _to_numpy(a)
    arr_b = _to_numpy(b)
    if arr_a.dtype != arr_b.dtype:
        raise RuntimeError(f"{label} dtype mismatch: {arr_a.dtype} != {arr_b.dtype}")
    if arr_a.shape != arr_b.shape:
        raise RuntimeError(f"{label} shape mismatch: {arr_a.shape} != {arr_b.shape}")
    if np.ascontiguousarray(arr_a).tobytes() != np.ascontiguousarray(arr_b).tobytes():
        raise RuntimeError(f"{label} bitwise mismatch")


def _compare_nested_arrays(dict_a, dict_b, prefix):
    keys_a = sorted(dict_a.keys())
    keys_b = sorted(dict_b.keys())
    if keys_a != keys_b:
        raise RuntimeError(f"{prefix} keys mismatch: {keys_a} != {keys_b}")
    for key in keys_a:
        _bitwise_equal(dict_a[key], dict_b[key], label=f"{prefix}[{key!r}]")


def _sha256_i64(arr):
    data = np.ascontiguousarray(arr, dtype=np.int64)
    return hashlib.sha256(data.tobytes()).hexdigest()


def _check_cuda_env(device):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(f"CUDA device required, got {dev}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Deterministic algorithms must be enabled")
    return dev


def _check_model_device(model, device):
    for name, param in model.named_parameters():
        if param.device.type != "cuda":
            raise RuntimeError(f"Parameter {name} not on CUDA: {param.device}")
        if device.index is not None and param.device.index != device.index:
            raise RuntimeError(f"Parameter {name} on {param.device}, expected {device}")


def _set_train(model):
    model.train()
    if not model.training:
        raise RuntimeError("Model failed to enter train mode")
    for mod in model.modules():
        if isinstance(mod, _DROPOUT_TYPES) and not mod.training:
            raise RuntimeError("Dropout module not in train mode")


def _set_eval(model):
    model.eval()
    if model.training:
        raise RuntimeError("Model failed to enter eval mode")
    for mod in model.modules():
        if isinstance(mod, _DROPOUT_TYPES) and mod.training:
            raise RuntimeError("Dropout module still in train mode")


def _timed_cuda(device, fn):
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - t0


def _snapshot_params(model):
    return {name: _to_numpy(param).copy() for name, param in model.named_parameters()}


def _verify_params_unchanged(model, baseline, stage):
    current = dict(model.named_parameters())
    if sorted(current.keys()) != sorted(baseline.keys()):
        raise RuntimeError(f"Parameter names changed at {stage}")
    for name, param in current.items():
        _bitwise_equal(param, baseline[name], label=f"param[{name}]@{stage}")


def _extract_grads(model):
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_np = _to_numpy(param.grad).copy()
            if not np.isfinite(grad_np).all():
                raise RuntimeError(f"Non-finite gradient in {name}")
            grads[name] = grad_np
    return grads


def _select_batches(batches, max_batches=_MAX_TIMED_BATCHES):
    indexed = [(i, c, ids) for i, (c, ids) in enumerate(batches) if len(ids) > 0]
    if not indexed:
        raise RuntimeError("No nonempty training batches available")
    ordered = sorted(indexed, key=lambda item: (item[1], len(item[2]), item[0]))
    n = len(ordered)
    if n <= max_batches:
        return [(c, ids) for _, c, ids in ordered]

    chosen = []

    def _add(item):
        if item[0] not in chosen and len(chosen) < max_batches:
            chosen.append(item[0])

    last_dense = ordered[-1]
    overall_dense = max(ordered, key=lambda item: (len(item[2]), item[1], item[0]))
    _add(last_dense)
    _add(overall_dense)

    if len(chosen) < 2:
        prev_steps = [item for item in ordered if item[1] < last_dense[1]]
        if prev_steps:
            _add(prev_steps[-1])

    for frac in (0.50, 0.20, 0.75, 0.35, 0.0):
        if len(chosen) >= max_batches:
            break
        _add(ordered[min(n - 1, int(frac * (n - 1)))])

    for item in ordered:
        if len(chosen) >= max_batches:
            break
        _add(item)

    chosen_set = set(chosen)
    return [(c, ids) for i, c, ids in ordered if i in chosen_set]


def _task_val_arrays(ctx, task):
    if task == "transaction":
        return ctx.tx_steps, ctx.y_tx, ctx.tx_val_labeled
    if task == "address":
        return ctx.addr_first_step, ctx.y_addr, ctx.addr_val_labeled
    raise ValueError(f"Unsupported task: {task}")


def _validate_exact_outputs(ids, logits, probs, ctx, spec):
    if not (
        isinstance(ids, np.ndarray)
        and isinstance(logits, np.ndarray)
        and isinstance(probs, np.ndarray)
    ):
        raise TypeError("exact() must return numpy arrays")
    if not (ids.ndim == 1 and logits.ndim == 1 and probs.ndim == 1):
        raise RuntimeError("exact() outputs must be 1D arrays")
    if not (len(ids) == len(logits) == len(probs)) or ids.size == 0:
        raise RuntimeError("exact() outputs empty or misaligned")
    if np.issubdtype(ids.dtype, np.bool_) or not np.issubdtype(ids.dtype, np.integer):
        raise TypeError("exact() IDs must have integer dtype")
    if not (np.issubdtype(logits.dtype, np.floating) and np.issubdtype(probs.dtype, np.floating)):
        raise TypeError("exact() logits and probs must have float dtype")
    if not (np.isfinite(logits).all() and np.isfinite(probs).all()):
        raise RuntimeError("exact() logits or probs contain non-finite values")
    if not np.all((probs >= 0.0) & (probs <= 1.0)):
        raise RuntimeError("exact() probabilities outside [0, 1]")
    expected_probs = torch.sigmoid(
        torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float64))
    ).numpy()
    if not np.allclose(probs, expected_probs, atol=1e-5, rtol=1e-5):
        raise RuntimeError("exact() probabilities inconsistent with logits")
    if ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        raise RuntimeError("exact() IDs must be strictly ascending")

    if spec.task not in _EXPECTED_VAL:
        raise ValueError(f"Unsupported task: {spec.task}")
    expected_count, expected_pos = _EXPECTED_VAL[spec.task]
    steps, y, val_mask = _task_val_arrays(ctx, spec.task)
    expected_ids = np.flatnonzero(val_mask)
    if len(expected_ids) != expected_count:
        raise RuntimeError(
            f"Validation count mismatch for {spec.task}: {len(expected_ids)} != {expected_count}"
        )
    if not np.array_equal(ids, expected_ids):
        raise RuntimeError("exact() IDs do not match expected validation order")
    val_steps = steps[ids]
    if not np.all((val_steps >= 30) & (val_steps <= 34)):
        raise RuntimeError("Validation IDs outside cutoffs 30..34")
    y_val = y[ids]
    if not np.all(np.isin(y_val, (0, 1))):
        raise RuntimeError("Validation labels must be binary (0 or 1)")
    pos_count = int(np.count_nonzero(y_val == 1))
    if pos_count != expected_pos:
        raise RuntimeError(
            f"Validation positive count mismatch for {spec.task}: {pos_count} != {expected_pos}"
        )

    ids_hash = _sha256_i64(ids)
    if ids_hash != _sha256_i64(expected_ids):
        raise RuntimeError("Validation ID order hash mismatch")
    labels_hash = _sha256_i64(y_val)
    if labels_hash != _sha256_i64(y[expected_ids]):
        raise RuntimeError("Validation label hash mismatch")
    return int(ids.size), pos_count, ids_hash, labels_hash


def _decisions(logits, probs):
    return np.ascontiguousarray(probs >= 0.5), np.ascontiguousarray(logits >= 0.0)


def _compare_exact_runs(ref, other, label):
    ref_ids, ref_logits, ref_probs, ref_dec, ref_ldec = ref
    o_ids, o_logits, o_probs, o_dec, o_ldec = other
    _bitwise_equal(ref_ids, o_ids, label=f"{label}_ids")
    _bitwise_equal(ref_logits, o_logits, label=f"{label}_logits")
    _bitwise_equal(ref_probs, o_probs, label=f"{label}_probs")
    _bitwise_equal(ref_dec, o_dec, label=f"{label}_decisions")
    _bitwise_equal(ref_ldec, o_ldec, label=f"{label}_logit_decisions")


def _validate_flat_json(result):
    for key, val in result.items():
        if not isinstance(key, str):
            raise TypeError(f"Non-string key: {key!r}")
        if isinstance(val, np.generic):
            raise TypeError(f"Numpy scalar not allowed for {key}: {type(val).__name__}")
        if isinstance(val, (bool, int, str)):
            continue
        if isinstance(val, float):
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite float for {key}: {val}")
            continue
        raise TypeError(f"Non-JSON-safe flat value for {key}: {type(val).__name__}")


def run(ctx, bank, code, device):
    t = _import_mod("hgt_temporal")
    m = _import_mod("m444_model")

    valid_codes = set(m.codes())
    if code not in valid_codes:
        raise ValueError(f"Unsupported code: {code!r}")

    dev = _check_cuda_env(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    _seed_all(_SEED)
    model, spec = m.make(code, dev)
    parts = code.split("_")
    expected_task = {"T1": "transaction", "A1": "address"}.get(parts[1] if len(parts) > 1 else "")
    if expected_task is not None and spec.task != expected_task:
        raise RuntimeError(f"Spec task mismatch for {code}: {spec.task!r} != {expected_task!r}")
    _check_model_device(model, dev)

    param_count = int(sum(p.numel() for p in model.parameters()))
    analytical_raw = m.analytical(code)
    if isinstance(analytical_raw, bool) or not isinstance(analytical_raw, (int, np.integer)):
        raise TypeError(f"analytical({code!r}) must return an integer")
    analytical_count = int(analytical_raw)
    if param_count != analytical_count or param_count <= 0:
        raise RuntimeError(
            f"Parameter count mismatch for {code}: {param_count} != {analytical_count}"
        )

    baseline_params = _snapshot_params(model)
    registered_count = len(baseline_params)

    batches = list(t.train_batches(ctx, spec, _SEED, _EPOCH))
    if not batches:
        raise RuntimeError("No training batches available")
    selected = _select_batches(batches)

    def _train_step(cutoff, ids):
        _seed_all(_SEED)

        def _body():
            with torch.enable_grad():
                sub = t.sample(ctx, spec, cutoff, ids, _SEED, _EPOCH)
                _set_train(model)
                model.zero_grad(set_to_none=True)
                logits, loss = m.loss_for(model, ctx, bank, sub, ids, code, _SEED, dev)
                if logits.numel() != len(ids):
                    raise RuntimeError(f"Logits count mismatch: {logits.numel()} != {len(ids)}")
                if loss.numel() != 1:
                    raise RuntimeError(f"Expected scalar loss, got {loss.shape}")
                loss.backward()
                return sub, logits, loss

        (sub, logits, loss), dt = _timed_cuda(dev, _body)
        logits_np = _to_numpy(logits).copy()
        loss_np = _to_numpy(loss).copy()
        if not np.isfinite(logits_np).all():
            raise RuntimeError(f"Non-finite logits at cutoff {cutoff}")
        if not np.isfinite(loss_np).all():
            raise RuntimeError(f"Non-finite loss at cutoff {cutoff}")
        grads = _extract_grads(model)
        if not grads:
            raise RuntimeError(f"No gradients produced at cutoff {cutoff}")
        model.zero_grad(set_to_none=True)
        del logits, loss
        return sub, logits_np, loss_np, grads, dt

    warm_c, warm_ids = selected[0]
    _train_step(warm_c, warm_ids)
    _verify_params_unchanged(model, baseline_params, "warmup")

    train_times = []
    reached_union = set()
    nonzero_union = set()
    repeat_target = None

    for idx, (c, ids) in enumerate(selected):
        sub, logits_np, loss_np, grads, dt = _train_step(c, ids)
        train_times.append(dt)
        _verify_params_unchanged(model, baseline_params, f"train_{idx}")
        for name, grad_np in grads.items():
            reached_union.add(name)
            if np.any(grad_np != 0):
                nonzero_union.add(name)
        if idx == len(selected) - 1:
            repeat_target = (c, ids, sub, logits_np, loss_np, grads)

    if not nonzero_union:
        raise RuntimeError("All gradients are zero")
    if repeat_target is None:
        raise RuntimeError("No training batch executed for repeat check")

    rep_c, rep_ids, sub1, logits1, loss1, grads1 = repeat_target
    sub2, logits2, loss2, grads2, _ = _train_step(rep_c, rep_ids)
    _verify_params_unchanged(model, baseline_params, "train_repeat")
    if sub1.cutoff != sub2.cutoff:
        raise RuntimeError(f"Repeat cutoff mismatch: {sub1.cutoff} != {sub2.cutoff}")
    if sub1.num_seed_targets != sub2.num_seed_targets:
        raise RuntimeError("Repeat seed target count mismatch")
    _compare_nested_arrays(sub1.edge_index_dict, sub2.edge_index_dict, "edge_index_dict")
    _compare_nested_arrays(
        sub1.global_node_ids_by_type,
        sub2.global_node_ids_by_type,
        "global_node_ids_by_type",
    )
    _bitwise_equal(loss1, loss2, label="repeat_loss")
    _bitwise_equal(logits1, logits2, label="repeat_logits")
    _compare_nested_arrays(grads1, grads2, "repeat_grad")

    model.zero_grad(set_to_none=True)
    _set_eval(model)
    orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    (v_ids1, v_logits1, v_probs1), vt1 = _timed_cuda(
        dev, lambda: m.exact(model, ctx, bank, code, _SEED, dev)
    )
    val_meta1 = _validate_exact_outputs(v_ids1, v_logits1, v_probs1, ctx, spec)
    v_dec1, v_ldec1 = _decisions(v_logits1, v_probs1)
    ref_exact = (v_ids1, v_logits1, v_probs1, v_dec1, v_ldec1)

    _set_eval(model)
    (v_ids2, v_logits2, v_probs2), vt2 = _timed_cuda(
        dev, lambda: m.exact(model, ctx, bank, code, _SEED, dev)
    )
    val_meta2 = _validate_exact_outputs(v_ids2, v_logits2, v_probs2, ctx, spec)
    if val_meta2 != val_meta1:
        raise RuntimeError("Exact repeat validation metadata mismatch")
    v_dec2, v_ldec2 = _decisions(v_logits2, v_probs2)
    _compare_exact_runs(ref_exact, (v_ids2, v_logits2, v_probs2, v_dec2, v_ldec2), "exact_repeat")
    _verify_params_unchanged(model, baseline_params, "after_exact_repeat")
    _compare_nested_arrays(orig_state, model.state_dict(), "exact_model_state")

    _seed_all(_RELOAD_SEED)
    fresh, fresh_spec = m.make(code, dev)
    if fresh_spec.task != spec.task:
        raise RuntimeError(f"Fresh spec task mismatch: {fresh_spec.task!r} != {spec.task!r}")
    _check_model_device(fresh, dev)
    fresh.load_state_dict(orig_state, strict=True)
    _set_eval(fresh)
    _verify_params_unchanged(fresh, baseline_params, "fresh_loaded")

    (v_ids3, v_logits3, v_probs3), vt3 = _timed_cuda(
        dev, lambda: m.exact(fresh, ctx, bank, code, _SEED, dev)
    )
    val_meta3 = _validate_exact_outputs(v_ids3, v_logits3, v_probs3, ctx, spec)
    if val_meta3 != val_meta1:
        raise RuntimeError("Exact reload validation metadata mismatch")
    v_dec3, v_ldec3 = _decisions(v_logits3, v_probs3)
    _compare_exact_runs(ref_exact, (v_ids3, v_logits3, v_probs3, v_dec3, v_ldec3), "exact_reload")
    _verify_params_unchanged(fresh, baseline_params, "fresh_after_exact")
    _compare_nested_arrays(orig_state, fresh.state_dict(), "exact_fresh_state")
    _verify_params_unchanged(model, baseline_params, "final")

    allocated_mib = float(torch.cuda.max_memory_allocated(dev) / _MIB)
    reserved_mib = float(torch.cuda.max_memory_reserved(dev) / _MIB)
    mem_info = psutil.Process().memory_info()
    rss_mib = float(getattr(mem_info, "peak_wset", mem_info.rss) / _MIB)

    val_times = [vt1, vt2, vt3]
    train_batch_mean_s = float(statistics.fmean(train_times))
    val_mean_s = float(statistics.fmean(val_times))
    epoch_s = float(train_batch_mean_s * len(batches) + val_mean_s)
    val_count, val_pos_labels, val_ids_hash, val_labels_hash = val_meta1

    model = fresh = None
    del orig_state, baseline_params
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "code": str(code),
        "task": str(spec.task),
        "seed": _SEED,
        "params": param_count,
        "analytical_params": analytical_count,
        "batches_per_epoch": len(batches),
        "timed_batches": len(selected),
        "warmup_batches": 1,
        "train_batch_mean_s": train_batch_mean_s,
        "train_batch_min_s": float(min(train_times)),
        "train_batch_max_s": float(max(train_times)),
        "val_mean_s": val_mean_s,
        "val_min_s": float(min(val_times)),
        "val_max_s": float(max(val_times)),
        "epoch_s": epoch_s,
        "allocated_mib": allocated_mib,
        "reserved_mib": reserved_mib,
        "rss_mib": rss_mib,
        "val_count": val_count,
        "val_pos_labels": val_pos_labels,
        "val_ids_sha256": val_ids_hash,
        "val_labels_sha256": val_labels_hash,
        "grad_registered_count": registered_count,
        "grad_reached_count": len(reached_union),
        "grad_nonzero_count": len(nonzero_union),
        "updates": 0,
        "repeat_batch_bitwise": True,
        "exact_repeat_bitwise": True,
        "exact_reload_bitwise": True,
    }
    _validate_flat_json(result)
    return result
