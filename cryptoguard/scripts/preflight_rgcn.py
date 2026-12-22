from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import rgcn_temporal as t
import run_heterogeneous_graphsage as h
import torch

from cryptoguard.models.gnn.rgcn import RGCN

SEED = 42
PROBE_CUTOFFS: tuple[int, ...] = (5, 15, 25, 29)
EXPECTED_VAL_COUNTS: dict[str, int] = {
    "transaction": 3513,
    "address": 20290,
}
CONFIGS: tuple[tuple[str, str], ...] = (
    ("T0", "independent"),
    ("T1", "independent"),
    ("T2", "independent"),
    ("T2c", "independent"),
    ("A0", "independent"),
    ("A1", "independent"),
    ("A2", "independent"),
    ("A1c", "independent"),
    ("T2", "tied"),
    ("A2", "tied"),
    ("T2", "basis"),
    ("A2", "basis"),
)
OPTIMIZER_OVERHEAD_FACTOR = 1.2


def _edge_type_key(et: Any) -> str:
    if isinstance(et, str):
        return et
    if isinstance(et, (tuple, list)):
        return "__".join(str(part) for part in et)
    return str(et)


def _json_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, (int, np.integer)):
        return str(int(key))
    if isinstance(key, (tuple, list)):
        return _edge_type_key(key)
    return str(key)


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in preflight JSON payload: {obj}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numpy float in preflight JSON payload: {val}")
        return val
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, pathlib.Path):
        return obj.name
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {_json_key(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, set):
        return [_json_safe(v) for v in sorted(obj, key=str)]
    if hasattr(obj, "__dict__"):
        return _json_safe(vars(obj))
    return str(obj)


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return bool(torch.isfinite(obj).all().item())
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, (int, float, np.number)):
        return bool(math.isfinite(float(obj)))
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    raise TypeError(f"Unsupported type for finite check: {type(obj).__name__}")


def _len0(obj: Any) -> int:
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return int(obj.shape[0])
    return len(obj)


def _sampled_edge_counts(spec_relations: Any, edge_index_dict: dict[Any, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for et in spec_relations:
        ei = edge_index_dict.get(et)
        counts[_edge_type_key(et)] = (
            int(ei.shape[1]) if ei is not None and getattr(ei, "ndim", 0) == 2 else 0
        )
    for et, ei in edge_index_dict.items():
        key = _edge_type_key(et)
        if key not in counts:
            counts[key] = int(ei.shape[1]) if ei is not None and getattr(ei, "ndim", 0) == 2 else 0
    return counts


def _run_config(
    ctx: Any,
    spec: Any,
    code: str,
    mode: str,
    device: torch.device,
) -> dict[str, Any]:
    if spec.task not in EXPECTED_VAL_COUNTS:
        raise ValueError(f"{code}/{mode}: unexpected task {spec.task!r}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    h._seed_everything(SEED)

    model = RGCN(
        ctx.in_channels_by_type(),
        spec.relations,
        spec.task,
        hidden_dim=64,
        dropout=0.3,
        mode=mode,
        num_bases=1,
    ).to(device)

    param_count = int(sum(p.numel() for p in model.parameters()))
    relation_edge_counts = {
        _edge_type_key(et): int(ctx.store.relations[et].num_edges) for et in spec.relations
    }
    graph_sha256 = str(ctx.store.combined_graph_sha256(spec.relations))
    weights_sha256_before = str(h._model_weights_sha256(model))

    batches = list(t.train_batches(ctx, spec, SEED, 1))
    batches_per_epoch = len(batches)
    if batches_per_epoch == 0:
        raise RuntimeError(f"{code}/{mode}: no training batches returned")

    probe_by_cutoff: dict[int, Any] = {}
    for cutoff, ids in batches:
        c_int = int(cutoff)
        if c_int in PROBE_CUTOFFS and c_int not in probe_by_cutoff:
            probe_by_cutoff[c_int] = ids
    missing_cutoffs = [c for c in PROBE_CUTOFFS if c not in probe_by_cutoff]
    if missing_cutoffs:
        raise RuntimeError(f"{code}/{mode}: missing probe cutoffs {missing_cutoffs}")

    param_seen_finite_grad: dict[str, bool] = {name: False for name, _ in model.named_parameters()}
    probes: list[dict[str, Any]] = []
    batch_times: list[float] = []
    all_logits_finite = True
    all_losses_finite = True
    all_grads_finite = True

    for c in PROBE_CUTOFFS:
        ids = probe_by_cutoff[c]

        t_sample_start = time.perf_counter()
        sub = t.sample(ctx, spec, c, ids, SEED, 1)
        sample_s = time.perf_counter() - t_sample_start
        sampled_edges = _sampled_edge_counts(spec.relations, sub.edge_index_dict)

        model.train()
        model.zero_grad(set_to_none=True)

        torch.cuda.synchronize(device)
        t_fwd_start = time.perf_counter()
        logits, loss = t.loss_for(model, ctx, spec, sub, ids, device)
        torch.cuda.synchronize(device)
        forward_s = time.perf_counter() - t_fwd_start

        logits_finite = _all_finite(logits)
        loss_finite = _all_finite(loss)
        all_logits_finite = all_logits_finite and logits_finite
        all_losses_finite = all_losses_finite and loss_finite

        torch.cuda.synchronize(device)
        t_bwd_start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(device)
        backward_s = time.perf_counter() - t_bwd_start

        grads_finite = True
        for name, param in model.named_parameters():
            if param.grad is not None:
                is_fin = bool(torch.isfinite(param.grad).all().item())
                if is_fin:
                    param_seen_finite_grad[name] = True
                else:
                    grads_finite = False
        all_grads_finite = all_grads_finite and grads_finite

        model.zero_grad(set_to_none=True)
        del logits, loss, sub

        batch_s = sample_s + forward_s + backward_s
        batch_times.append(batch_s)
        probes.append(
            {
                "cutoff": c,
                "batch_targets": _len0(ids),
                "sampled_edges": sampled_edges,
                "sampled_edges_total": int(sum(sampled_edges.values())),
                "sample_s": round(sample_s, 6),
                "forward_s": round(forward_s, 6),
                "backward_s": round(backward_s, 6),
                "batch_s": round(batch_s, 6),
                "logits_finite": logits_finite,
                "loss_finite": loss_finite,
                "grads_finite": grads_finite,
            }
        )

    missing_grad_params = [name for name, seen in param_seen_finite_grad.items() if not seen]
    all_params_have_finite_grad = len(missing_grad_params) == 0

    model.eval()
    torch.cuda.synchronize(device)
    t_val_start = time.perf_counter()
    with torch.no_grad():
        val_ids, val_probs, val_stats = t.exact(model, ctx, spec, device)
    torch.cuda.synchronize(device)
    val_total_s = time.perf_counter() - t_val_start

    val_probs_finite = _all_finite(val_probs)
    val_ids_count = _len0(val_ids)
    val_probs_count = _len0(val_probs)
    expected_val_count = EXPECTED_VAL_COUNTS[spec.task]
    val_count_ok = (val_ids_count == expected_val_count) and (val_probs_count == expected_val_count)
    del val_ids, val_probs

    weights_sha256_after = str(h._model_weights_sha256(model))
    weights_unchanged = weights_sha256_before == weights_sha256_after
    all_params_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())

    torch.cuda.synchronize(device)
    cuda_max_allocated_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    cuda_max_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    peak_rss_mb = float(h._peak_rss_mb())

    del model, batches, probe_by_cutoff
    gc.collect()
    torch.cuda.empty_cache()

    if not all_logits_finite:
        raise RuntimeError(f"{code}/{mode}: non-finite logits detected in probe")
    if not all_losses_finite:
        raise RuntimeError(f"{code}/{mode}: non-finite loss detected in probe")
    if not all_grads_finite:
        raise RuntimeError(f"{code}/{mode}: non-finite gradient detected in probe")
    if not all_params_have_finite_grad:
        raise RuntimeError(
            f"{code}/{mode}: parameters missing finite gradient across probes: {missing_grad_params}"
        )
    if not all_params_finite:
        raise RuntimeError(f"{code}/{mode}: non-finite model parameter detected")
    if not val_probs_finite:
        raise RuntimeError(f"{code}/{mode}: non-finite exact validation probabilities")
    if not val_count_ok:
        raise RuntimeError(
            f"{code}/{mode}: exact validation count mismatch "
            f"(ids={val_ids_count}, probs={val_probs_count}, expected={expected_val_count})"
        )
    if not weights_unchanged:
        raise RuntimeError(f"{code}/{mode}: model weights changed during preflight")

    mean_batch_s = sum(batch_times) / len(batch_times)
    sec_per_epoch = mean_batch_s * batches_per_epoch * OPTIMIZER_OVERHEAD_FACTOR + val_total_s

    return {
        "code": code,
        "mode": mode,
        "task": spec.task,
        "parameters": param_count,
        "relation_edge_counts": relation_edge_counts,
        "graph_sha256": graph_sha256,
        "batches_per_epoch": batches_per_epoch,
        "probes": probes,
        "mean_batch_s": round(mean_batch_s, 6),
        "exact_validation": {
            "total_s": round(val_total_s, 6),
            "target_count": val_probs_count,
            "expected_target_count": expected_val_count,
            "count_ok": val_count_ok,
            "probs_finite": val_probs_finite,
            "per_cutoff": _json_safe(val_stats),
        },
        "memory": {
            "cuda_max_allocated_mib": round(cuda_max_allocated_mib, 3),
            "cuda_max_reserved_mib": round(cuda_max_reserved_mib, 3),
            "peak_rss_mb": round(peak_rss_mb, 3),
        },
        "sec_per_epoch": round(sec_per_epoch, 6),
        "weights_sha256": weights_sha256_after,
        "checks": {
            "weights_unchanged": weights_unchanged,
            "all_logits_finite": all_logits_finite,
            "all_losses_finite": all_losses_finite,
            "all_grads_finite": all_grads_finite,
            "all_params_have_finite_grad": all_params_have_finite_grad,
            "all_params_finite": all_params_finite,
            "val_probs_finite": val_probs_finite,
            "val_count_ok": val_count_ok,
        },
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for preflight_rgcn")
    device = torch.device("cuda")

    with contextlib.redirect_stdout(sys.stderr):
        h.verify_permission_basis(h.DEFAULT_PERMISSION_DOC)

        t_graph_start = time.perf_counter()
        ctx = h.prepare_hetero_context(
            include_projected_addr_control=True,
            projection_seed=SEED,
        )
        graph_build_s = time.perf_counter() - t_graph_start

        specs = {
            s.short_code: s
            for s in h.parse_variants_from_config(
                h.load_yaml_config(h.DEFAULT_CONFIG_PATH)
            ).values()
        }

        rows: list[dict[str, Any]] = []
        for code, mode in CONFIGS:
            if code not in specs:
                raise KeyError(f"Unknown variant short_code: {code}")
            rows.append(_run_config(ctx, specs[code], code, mode, device))

    payload = {
        "dataset_sha256": str(ctx.dataset_fingerprints["combined_required_sha256"]),
        "cohorts": _json_safe(ctx.cohorts),
        "features": _json_safe([ctx.tx_prep_meta, ctx.addr_prep_meta]),
        "graph_build_s": round(graph_build_s, 6),
        "rows": rows,
    }
    print(json.dumps(payload, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
