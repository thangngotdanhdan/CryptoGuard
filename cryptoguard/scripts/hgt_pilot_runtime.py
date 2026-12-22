import json
import os
import random
import time
from pathlib import Path

import hgt_temporal as t
import numpy as np
import preflight_hgt as pf
import psutil
import run_heterogeneous_graphsage as h
import torch

_MAX_RESERVED_BYTES = 6144 * 1024**2
_REQUIRED_ENV = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def _check_torch_rng(state, device, label):
    if (
        not isinstance(state, torch.Tensor)
        or state.dtype != torch.uint8
        or state.device.type != "cpu"
        or state.ndim != 1
        or state.numel() == 0
    ):
        raise RuntimeError(f"Invalid {label} RNG state tensor")
    expected = state.detach().clone()
    gen = torch.Generator(device=device)
    gen.set_state(expected.clone())
    restored = gen.get_state()
    if (
        not isinstance(restored, torch.Tensor)
        or restored.dtype != torch.uint8
        or restored.device.type != "cpu"
        or restored.shape != expected.shape
        or not torch.equal(restored, expected)
    ):
        raise RuntimeError(f"{label} RNG state byte roundtrip failed")


def _validate_rng_states(stage):
    ckpt = torch.load(stage / "best.pt", map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("rng_states"), dict):
        raise TypeError("best.pt missing dict 'rng_states'")
    rng = ckpt["rng_states"]
    for key in ("python", "numpy", "torch_cpu", "torch_cuda"):
        if key not in rng:
            raise RuntimeError(f"best.pt rng_states missing {key!r}")
    random.Random(0).setstate(rng["python"])
    np.random.RandomState(0).set_state(rng["numpy"])
    _check_torch_rng(rng["torch_cpu"], "cpu", "torch_cpu")
    cuda_states = rng["torch_cuda"]
    cuda_count = int(torch.cuda.device_count())
    if (
        not isinstance(cuda_states, (list, tuple))
        or cuda_count <= 0
        or len(cuda_states) != cuda_count
    ):
        raise RuntimeError(
            f"rng_states['torch_cuda'] length must equal CUDA device count ({cuda_count}) and > 0"
        )
    for idx, cuda_state in enumerate(cuda_states):
        _check_torch_rng(cuda_state, f"cuda:{idx}", f"torch_cuda[{idx}]")


def prepare(plan):
    for key, expected in _REQUIRED_ENV.items():
        actual = os.environ.get(key)
        if actual != expected:
            raise RuntimeError(f"{key} must be {expected!r}, got {actual!r}")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    pf._check_cuda_env(torch.device("cuda:0"))
    h.verify_permission_basis(h.DEFAULT_PERMISSION_DOC)
    ctx = h.prepare_hetero_context(include_projected_addr_control=True, projection_seed=42)

    if isinstance(ctx.store.max_time_step, bool) or ctx.store.max_time_step != 34:
        raise RuntimeError(f"ctx.store.max_time_step must be 34, got {ctx.store.max_time_step!r}")
    specs = t.specs()
    relations = getattr(ctx.store, "relations", None)
    if not isinstance(relations, dict) or not relations:
        raise RuntimeError("ctx.store.relations must be a non-empty dict")
    missing = [rel for spec in specs.values() for rel in spec.relations if rel not in relations]
    if missing:
        raise RuntimeError(f"Missing relation CSRs in ctx.store.relations: {missing!r}")
    for rel, csr in relations.items():
        if not hasattr(csr, "edge_ts") or csr.edge_ts is None:
            raise RuntimeError(f"Relation {rel!r} CSR missing edge_ts")
        ts = pf._to_numpy(csr.edge_ts)
        if ts.size and not np.all(ts <= 34):
            raise RuntimeError(f"Relation {rel!r} has edge_ts > 34")

    if not isinstance(plan, dict) or not isinstance(plan.get("preflight_metadata"), dict):
        raise TypeError("plan must contain dict 'preflight_metadata'")
    meta = plan["preflight_metadata"]
    if meta.get("dataset_sha256") != ctx.dataset_fingerprints["combined_required_sha256"]:
        raise RuntimeError("preflight_metadata.dataset_sha256 mismatch")
    if "cohorts" not in meta or _canon(meta["cohorts"]) != _canon(ctx.cohorts):
        raise RuntimeError("preflight_metadata.cohorts mismatch")

    features = meta.get("features")
    if not isinstance(features, dict):
        raise TypeError("preflight_metadata.features must be a dict")
    for fkey, ctx_meta in (
        ("tx_preprocessing", ctx.tx_prep_meta),
        ("addr_preprocessing", ctx.addr_prep_meta),
    ):
        plan_sub = features.get(fkey)
        if not isinstance(plan_sub, dict) or not plan_sub or not isinstance(ctx_meta, dict):
            raise RuntimeError(f"Invalid preflight_metadata.features.{fkey}")
        for k, v in plan_sub.items():
            if k not in ctx_meta or _canon(v) != _canon(ctx_meta[k]):
                raise RuntimeError(f"preflight_metadata.features.{fkey}[{k!r}] mismatch")

    expected_graphs = {
        code: ctx.store.combined_graph_sha256(tuple(spec.relations)) for code, spec in specs.items()
    }
    if meta.get("typed_graphs") != expected_graphs:
        raise RuntimeError("preflight_metadata.typed_graphs mismatch")
    if meta.get("source_fingerprint") != h.collect_source_fingerprint()["combined_sha256"]:
        raise RuntimeError("preflight_metadata.source_fingerprint mismatch")
    return ctx


def execute(ctx, plan, row, stage):
    seed = row.get("seed") if isinstance(row, dict) else getattr(row, "seed", None)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) != 42:
        raise RuntimeError(f"Row seed must be 42, got {seed!r}")
    if not isinstance(plan, dict) or not isinstance(plan.get("preflight_metadata"), dict):
        raise TypeError("plan must contain dict 'preflight_metadata'")

    stage = Path(stage)
    if stage.exists() and (not stage.is_dir() or any(stage.iterdir())):
        raise RuntimeError(f"Stage path must be an empty directory: {stage}")

    device = torch.device("cuda:0")
    pf._prepare_cuda_memory(device)
    pf._seed_all(42)
    stage.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    import hgt_pilot_fit

    hgt_pilot_fit.fit(ctx, row, stage, device)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    from hgt_pilot_audit import audit

    audit(stage)
    audit_s = time.perf_counter() - t0

    _validate_rng_states(stage)

    t0 = time.perf_counter()
    import hgt_pilot_verify

    replay = hgt_pilot_verify.verify(ctx, row, stage, device)
    verify_s = time.perf_counter() - t0
    if not isinstance(replay, dict) or replay.get("passed") is False:
        raise RuntimeError("verify() failed or returned invalid payload")

    peak_reserved = torch.cuda.max_memory_reserved(device)
    peak_reserved_mib = float(peak_reserved / (1024**2))
    if peak_reserved > _MAX_RESERVED_BYTES:
        raise RuntimeError(
            f"Peak reserved GPU memory exceeded 6144 MiB: {peak_reserved_mib:.2f} MiB"
        )
    peak_allocated_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    peak_cpu_mib = float(psutil.Process().memory_info().peak_wset / (1024**2))

    scalers = {
        "tx_scaler": {
            "mean_": pf._to_numpy(ctx.tx_scaler.mean_).tolist(),
            "scale_": pf._to_numpy(ctx.tx_scaler.scale_).tolist(),
        },
        "addr_scaler": {
            "mean_": pf._to_numpy(ctx.addr_scaler.mean_).tolist(),
            "scale_": pf._to_numpy(ctx.addr_scaler.scale_).tolist(),
        },
    }
    total_s = float(time.perf_counter() - t_start)
    payload = {
        "passed": True,
        "rng_restored_in_isolation": True,
        "seconds": total_s,
        "replay": replay,
        "timings": {
            "fit_s": float(fit_s),
            "audit_s": float(audit_s),
            "verify_s": float(verify_s),
            "total_s": total_s,
        },
        "peak_cpu_mib": peak_cpu_mib,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "preflight_metadata": json.loads(_canon(plan["preflight_metadata"])),
        "scalers": scalers,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    (stage / "verification.json").write_text(encoded + "\n", encoding="utf-8")
    return payload
