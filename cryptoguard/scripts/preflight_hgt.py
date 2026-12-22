import gc
import os
import random
import statistics
import time

import numpy as np
import psutil
import torch

_SIX_GIB = 6 * 1024**3


def _seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_numpy(val):
    if isinstance(val, torch.Tensor):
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
    bytes_a = np.ascontiguousarray(arr_a).reshape(-1).view(np.uint8)
    bytes_b = np.ascontiguousarray(arr_b).reshape(-1).view(np.uint8)
    if not np.array_equal(bytes_a, bytes_b):
        raise RuntimeError(f"{label} bitwise mismatch")


def _compare_nested_arrays(dict_a, dict_b, prefix):
    keys_a = sorted(dict_a.keys())
    keys_b = sorted(dict_b.keys())
    if keys_a != keys_b:
        raise RuntimeError(f"{prefix} keys mismatch: {keys_a} != {keys_b}")
    for k in keys_a:
        _bitwise_equal(dict_a[k], dict_b[k], label=f"{prefix}[{k!r}]")


def _check_cuda_env(device):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Deterministic algorithms must be enabled")
    if getattr(torch.backends.cuda.matmul, "allow_tf32", True):
        raise RuntimeError("cuda.matmul.allow_tf32 must be False")
    if getattr(torch.backends.cudnn, "allow_tf32", True):
        raise RuntimeError("cudnn.allow_tf32 must be False")
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be set")
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX 4060 Laptop GPU" not in gpu_name:
        raise RuntimeError(f"Unsupported GPU: {gpu_name}")


def _prepare_cuda_memory(device):
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < _SIX_GIB:
        raise RuntimeError(
            f"Insufficient free CUDA memory: {free_bytes / (1024**3):.2f} GiB < 6.00 GiB"
        )
    fraction = min(1.0, _SIX_GIB / float(total_bytes))
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats(device)


def _select_batches(batches):
    nonempty = [(c, ids) for c, ids in batches if len(ids) > 0]
    if not nonempty:
        raise RuntimeError("No nonempty training batches available")
    largest = max(nonempty, key=lambda item: (len(item[1]), item[0]))
    latest = max(nonempty, key=lambda item: item[0])
    selected = [largest]
    if latest[0] != largest[0] or not np.array_equal(latest[1], largest[1]):
        selected.append(latest)
    return selected


def _timed_cuda(device, fn):
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - t0


def _snapshot_weights(model):
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters()}


def _verify_weights_unchanged(model, baseline, stage):
    for name, param in model.named_parameters():
        _bitwise_equal(param, baseline[name], label=f"weight[{name}]@{stage}")


def _extract_grads(model):
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite gradient in {name}")
            grads[name] = param.grad.detach().cpu().clone()
    return grads


def _validate_exact_outputs(ids, logits, probs, ctx, spec):
    if not (
        isinstance(ids, np.ndarray)
        and isinstance(logits, np.ndarray)
        and isinstance(probs, np.ndarray)
    ):
        raise TypeError("exact() must return numpy arrays")
    if ids.size == 0 or logits.size == 0 or probs.size == 0:
        raise RuntimeError("exact() returned empty array")
    if not (ids.ndim == 1 and logits.ndim == 1 and probs.ndim == 1):
        raise RuntimeError("exact() outputs must be 1D arrays")
    if not (len(ids) == len(logits) == len(probs)):
        raise RuntimeError("exact() output lengths are not aligned")
    if not (np.issubdtype(logits.dtype, np.floating) and np.issubdtype(probs.dtype, np.floating)):
        raise RuntimeError("logits and probs must be float arrays")
    if not (np.isfinite(ids).all() and np.isfinite(logits).all() and np.isfinite(probs).all()):
        raise RuntimeError("exact() outputs contain non-finite values")
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("exact() returned duplicate IDs")
    if spec.task == "transaction":
        mask = ctx.tx_val_labeled
    elif spec.task == "address":
        mask = ctx.addr_val_labeled
    else:
        raise RuntimeError(f"Unsupported task: {spec.task}")
    expected_ids = np.flatnonzero(mask)
    if not np.array_equal(ids, expected_ids):
        raise RuntimeError("exact() IDs do not match expected validation mask")


def run(ctx, spec, code, device):
    import hgt_temporal as t

    from cryptoguard.models.gnn.hgt import HGT

    _check_cuda_env(device)
    _prepare_cuda_memory(device)
    _seed_all(42)

    uniform = code.startswith("U-")
    model = HGT(ctx.in_channels_by_type(), spec.relations, spec.task, uniform=uniform).to(device)
    baseline_weights = _snapshot_weights(model)
    param_count = int(sum(p.numel() for p in model.parameters()))
    registered_names = [name for name, _ in model.named_parameters()]

    batches = list(t.train_batches(ctx, spec, 42, 1))
    selected = _select_batches(batches)

    train_times = []
    reached_union = set()
    nonzero_union = set()

    for c, ids in selected:

        def _step(c=c, ids=ids):
            sub = t.sample(ctx, spec, c, ids, 42, 1)
            model.train()
            model.zero_grad(set_to_none=True)
            logits, loss = t.loss_for(model, ctx, spec, sub, ids, device)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits")
            if not torch.isfinite(loss).all():
                raise RuntimeError("Non-finite loss")
            loss.backward()
            return sub, logits, loss

        _seed_all(42)
        (sub1, logits1, loss1), dt1 = _timed_cuda(device, _step)
        train_times.append(dt1)
        _verify_weights_unchanged(model, baseline_weights, "backward_1")
        grads1 = _extract_grads(model)

        _seed_all(42)
        (sub2, logits2, loss2), dt2 = _timed_cuda(device, _step)
        train_times.append(dt2)
        _verify_weights_unchanged(model, baseline_weights, "backward_2")
        grads2 = _extract_grads(model)

        _compare_nested_arrays(sub1.edge_index_dict, sub2.edge_index_dict, "edge_index_dict")
        _compare_nested_arrays(
            sub1.global_node_ids_by_type, sub2.global_node_ids_by_type, "global_node_ids_by_type"
        )
        _bitwise_equal(loss1, loss2, label="loss")
        _bitwise_equal(logits1, logits2, label="logits")
        if sorted(grads1.keys()) != sorted(grads2.keys()):
            raise RuntimeError("Gradient parameter sets differ across repeats")
        for name in grads1:
            _bitwise_equal(grads1[name], grads2[name], label=f"grad[{name}]")
            reached_union.add(name)
            if torch.any(grads1[name] != 0):
                nonzero_union.add(name)

    if not nonzero_union:
        raise RuntimeError("All gradients are zero")

    model.eval()
    orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    orig_ids, orig_logits, orig_probs = t.exact(model, ctx, spec, device)
    _validate_exact_outputs(orig_ids, orig_logits, orig_probs, ctx, spec)

    val_times = []
    for rep in range(3):
        fresh = HGT(ctx.in_channels_by_type(), spec.relations, spec.task, uniform=uniform).to(
            device
        )
        fresh.load_state_dict(orig_state, strict=True)
        fresh.eval()
        (rep_ids, rep_logits, rep_probs), dt = _timed_cuda(
            device, lambda m=fresh: t.exact(m, ctx, spec, device)
        )
        val_times.append(dt)
        _validate_exact_outputs(rep_ids, rep_logits, rep_probs, ctx, spec)
        _bitwise_equal(orig_ids, rep_ids, label=f"val_ids[{rep}]")
        _bitwise_equal(orig_logits, rep_logits, label=f"val_logits[{rep}]")
        _bitwise_equal(orig_probs, rep_probs, label=f"val_probs[{rep}]")

    peak_reserved = torch.cuda.max_memory_reserved(device)
    if peak_reserved > _SIX_GIB:
        raise RuntimeError(f"Peak reserved memory exceeded 6 GiB: {peak_reserved}")
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_cpu_mib = psutil.Process().memory_info().peak_wset / (1024**2)

    return {
        "code": str(code),
        "parameters": param_count,
        "batches_per_epoch": len(batches),
        "train_batch_s": float(statistics.median(train_times)),
        "train_batch_min_s": float(min(train_times)),
        "train_batch_max_s": float(max(train_times)),
        "validation_s": float(statistics.median(val_times)),
        "validation_min_s": float(min(val_times)),
        "validation_max_s": float(max(val_times)),
        "peak_allocated_mib": float(peak_allocated / (1024**2)),
        "peak_reserved_mib": float(peak_reserved / (1024**2)),
        "peak_cpu_mib": float(peak_cpu_mib),
        "validation_count": len(orig_ids),
        "repeatability": True,
        "grad_registered_count": len(registered_names),
        "grad_reached_count": len(reached_union),
        "grad_nonzero_count": len(nonzero_union),
    }
