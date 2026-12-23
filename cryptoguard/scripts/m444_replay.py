"""Deterministic replay verification and independent cutoff scan for M4.4.4."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import hgt_pilot_scan
except ImportError:
    from scripts import hgt_pilot_scan

try:
    import hgt_study
except ImportError:
    from scripts import hgt_study

try:
    import m444_model
except ImportError:
    try:
        from scripts import m444_model
    except ImportError:
        m444_model = None

_NODE_TYPES: tuple[str, str] = ("transaction", "address")
_ARCHS: frozenset[str] = frozenset({"GS", "HGT"})
_TASKS: dict[str, str] = {"T1": "transaction", "A1": "address"}
_CONDITIONS: dict[str, str | None] = {
    "C0_BASE": None,
    "C1_DSE": "C1",
    "C2_NOISE": "C2",
}
_REQUIRED_VECTOR_KEYS: tuple[str, ...] = (
    "ids",
    "y",
    "steps",
    "logits",
    "probs",
    "d05",
    "dopt",
    "thresholds",
)
_PROB_TOL: float = 1e-5
_METRIC_TOL: float = 1e-10
_RELOAD_COUNT: int = 3
_ACTIVE_SPEC: ContextVar[tuple[str, int, Any] | None] = ContextVar("_ACTIVE_SPEC", default=None)


def _model_mod(*, optional: bool = False) -> Any:
    if m444_model is not None:
        return m444_model
    try:
        import m444_model as mod

        return mod
    except ImportError:
        try:
            from scripts import m444_model as mod

            return mod
        except ImportError:
            if optional:
                return None
            raise


def _parse_code(code: str) -> tuple[str, str, str | None]:
    if not isinstance(code, str):
        raise TypeError(f"Unknown code: {code!r}")
    parts = code.split("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Unknown code: {code!r}")
    arch, task_tag, cond_tag = parts
    if arch not in _ARCHS or task_tag not in _TASKS or cond_tag not in _CONDITIONS:
        raise ValueError(f"Unknown code: {code!r}")
    mod = _model_mod(optional=True)
    if mod is not None and hasattr(mod, "codes") and code not in set(mod.codes()):
        raise ValueError(f"Code {code!r} not in m444_model.codes()")
    return arch, _TASKS[task_tag], _CONDITIONS[cond_tag]


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    return int(seed)


def _spec_for(model: Any, code: str, expected_task: str) -> Any:
    active = _ACTIVE_SPEC.get()
    if active is not None and active[0] == code and active[1] == id(model):
        spec = active[2]
    else:
        mod = _model_mod()
        with torch.random.fork_rng(devices=[]):
            _, spec = mod.make(code, "cpu")
    if getattr(spec, "task", None) != expected_task:
        raise ValueError(f"Spec task {getattr(spec, 'task', None)!r} != {expected_task!r}")
    return spec


def _reconstruct_cohort(ctx: Any, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if task == "transaction":
        steps = np.asarray(ctx.tx_steps)
        y = np.asarray(ctx.y_tx)
        mask = getattr(ctx, "tx_val_labeled", None)
    elif task == "address":
        steps = np.asarray(ctx.addr_first_step)
        y = np.asarray(ctx.y_addr)
        mask = getattr(ctx, "addr_val_labeled", None)
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    if steps.ndim != 1 or y.shape != steps.shape:
        raise ValueError("Task step and label arrays must be 1D with matching lengths")
    if mask is None:
        val_mask = (steps >= 30) & (steps <= 34) & ((y == 0) | (y == 1))
    else:
        val_mask = np.asarray(mask)
        if val_mask.shape != steps.shape:
            raise ValueError("Validation mask shape does not match task arrays")
        if val_mask.dtype != np.bool_:
            if not np.issubdtype(val_mask.dtype, np.integer) or not np.all(
                (val_mask == 0) | (val_mask == 1)
            ):
                raise TypeError(f"Validation mask must be boolean or 0/1, got {val_mask.dtype}")
            val_mask = val_mask.astype(np.bool_)

    expected = (steps >= 30) & (steps <= 34) & np.isin(y, (0, 1))
    if not np.array_equal(expected, val_mask):
        raise ValueError("Incomplete validation cohort")
    val_ids = np.flatnonzero(val_mask).astype(np.int64, copy=False)
    if val_ids.size == 0:
        raise ValueError("Empty validation cohort")
    if val_ids.size > 1 and not np.all(val_ids[1:] > val_ids[:-1]):
        raise ValueError("Validation ids are not strictly ascending")

    val_y_raw = y[val_ids]
    if not np.all((val_y_raw == 0) | (val_y_raw == 1)):
        raise ValueError("Validation ids contain unknown labels")
    val_y = val_y_raw.astype(np.int64, copy=False)

    val_steps_raw = steps[val_ids]
    if np.issubdtype(val_steps_raw.dtype, np.bool_) or not np.issubdtype(
        val_steps_raw.dtype, np.integer
    ):
        raise TypeError(f"Task steps must have integer dtype, got {val_steps_raw.dtype}")
    if not np.all((val_steps_raw >= 30) & (val_steps_raw <= 34)):
        raise ValueError("Validation ids contain steps outside 30..34")
    val_steps = val_steps_raw.astype(np.int64, copy=False)

    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(val_ids, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(val_y, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(val_steps, dtype="<i8").tobytes())
    return val_ids, val_y, val_steps, digest.hexdigest()


def _base_features(ctx: Any, spec: Any) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if hasattr(ctx, "x_dict_for_variant"):
        x_raw = ctx.x_dict_for_variant(spec)
    else:
        x_raw = {"transaction": ctx.x_tx_scaled, "address": ctx.x_addr_scaled}
    x_base: dict[str, np.ndarray] = {}
    n_nodes: dict[str, int] = {}
    for nt in _NODE_TYPES:
        if nt not in x_raw:
            raise ValueError(f"Missing node features for {nt}")
        arr = np.asarray(x_raw[nt])
        if arr.ndim != 2:
            raise ValueError(f"Node features for {nt} must be 2D, got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(f"Node features for {nt} must be floating, got {arr.dtype}")
        x_base[nt] = arr
        n_nodes[nt] = int(arr.shape[0])
    return x_base, n_nodes


def _node_steps(ctx: Any, n_nodes: dict[str, int]) -> dict[str, np.ndarray]:
    steps_map = {
        "transaction": np.asarray(ctx.tx_steps),
        "address": np.asarray(ctx.addr_first_step),
    }
    for nt, arr in steps_map.items():
        if arr.ndim != 1 or arr.shape[0] != n_nodes[nt]:
            raise ValueError(
                f"Step array for {nt} shape {arr.shape} does not match node count {n_nodes[nt]}"
            )
        if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"Step array for {nt} must have integer dtype, got {arr.dtype}")
    return steps_map


def _cutoff_features(
    x_base: dict[str, np.ndarray],
    node_steps: dict[str, np.ndarray],
    n_nodes: dict[str, int],
    bank: Any,
    cutoff: int,
    condition: str | None,
    seed: int,
) -> dict[str, np.ndarray]:
    if cutoff > 34:
        raise ValueError(f"Cutoff {cutoff} exceeds maximum allowed step 34")
    out: dict[str, np.ndarray] = {}
    for nt in _NODE_TYPES:
        base = x_base[nt]
        steps = node_steps[nt]
        elig = np.flatnonzero((steps >= 1) & (steps <= cutoff)).astype(np.int64, copy=False)
        if condition is None:
            mat = np.zeros_like(base)
            if elig.size > 0:
                elig_base = base[elig]
                if not np.all(np.isfinite(elig_base)):
                    raise ValueError(f"Non-finite base features for {nt} at cutoff {cutoff}")
                mat[elig] = elig_base
        else:
            if bank is None:
                raise ValueError(f"Walk bank is required for condition {condition!r}")
            d_base = base.shape[1]
            mat = np.zeros((n_nodes[nt], d_base + 6), dtype=base.dtype)
            if elig.size > 0:
                elig_base = base[elig]
                if not np.all(np.isfinite(elig_base)):
                    raise ValueError(f"Non-finite base features for {nt} at cutoff {cutoff}")
                raw_extra = np.asarray(bank.extra(nt, cutoff, elig, condition, seed))
                if raw_extra.ndim != 2 or raw_extra.shape != (elig.size, 6):
                    raise ValueError(
                        f"bank.extra({nt!r}, {cutoff}, ...) returned shape {raw_extra.shape}, "
                        f"expected {(elig.size, 6)}"
                    )
                if not np.issubdtype(raw_extra.dtype, np.floating):
                    raise TypeError(f"bank.extra must return floating array, got {raw_extra.dtype}")
                extra = raw_extra.astype(base.dtype, copy=False)
                if not np.all(np.isfinite(extra)):
                    raise ValueError(f"Non-finite bank.extra values for {nt} at cutoff {cutoff}")
                mat[elig, :d_base] = elig_base
                mat[elig, d_base:] = extra
        out[nt] = mat
    return out


def scan(
    model: Any,
    ctx: Any,
    bank: Any,
    code: str,
    seed: int,
    device: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run independent cutoff scan via hgt_pilot_scan._build_cutoff_tensors."""
    _, task, condition = _parse_code(code)
    seed_int = _validate_seed(seed)
    dev = torch.device(device)
    dtype = hgt_pilot_scan._model_dtype(model, dev)
    np_dtype = np.float64 if dtype == torch.float64 else np.float32

    spec = _spec_for(model, code, task)
    val_ids, _, val_steps, _ = _reconstruct_cohort(ctx, task)
    x_base, n_nodes = _base_features(ctx, spec)
    node_steps = _node_steps(ctx, n_nodes)

    relations = tuple(spec.relations)
    if len(set(relations)) != len(relations):
        raise ValueError("Duplicate relations in spec.relations")
    for et in relations:
        if (
            not isinstance(et, tuple)
            or len(et) != 3
            or et[0] not in _NODE_TYPES
            or et[2] not in _NODE_TYPES
        ):
            raise ValueError(f"Invalid relation tuple: {et}")

    logits_out = np.empty(val_ids.size, dtype=np_dtype)
    covered = np.zeros(val_ids.size, dtype=bool)

    model.eval()
    with torch.inference_mode():
        for cutoff in range(30, 35):
            sel = val_steps == cutoff
            if not np.any(sel):
                continue
            if np.any(covered[sel]):
                raise ValueError(f"Duplicate validation coverage at cutoff {cutoff}")
            c_ids = val_ids[sel]
            raw_edges = hgt_pilot_scan._validate_raw_edges(
                ctx.store.materialize_cutoff_edge_index_dict(
                    cutoff=cutoff, edge_types=spec.relations
                ),
                relations,
                n_nodes,
            )
            for et in relations:
                src_t, _, dst_t = et
                ei = raw_edges[et]
                if ei.shape[1] == 0:
                    continue
                src_s = node_steps[src_t][ei[0]]
                dst_s = node_steps[dst_t][ei[1]]
                if np.any((src_s < 0) | (src_s > cutoff)) or np.any((dst_s < 0) | (dst_s > cutoff)):
                    raise ValueError(
                        f"Edge participation outside [0, {cutoff}] for {et} at cutoff {cutoff}"
                    )
            x_c_np = _cutoff_features(
                x_base, node_steps, n_nodes, bank, cutoff, condition, seed_int
            )
            x, edges = hgt_pilot_scan._build_cutoff_tensors(
                raw_edges, relations, spec.task, c_ids, x_c_np, n_nodes, dtype, dev
            )
            raw = model(x, edges)
            if raw.ndim != 1 or raw.shape[0] < c_ids.size:
                raise ValueError(
                    f"Expected 1D logits of length >= {c_ids.size}, got {tuple(raw.shape)}"
                )
            if raw.dtype != dtype:
                raise ValueError(f"Model output dtype {raw.dtype} != {dtype}")
            logits_out[sel] = raw[: c_ids.size].detach().cpu().numpy()
            covered[sel] = True

    if not np.all(covered):
        raise ValueError("Not all validation ids covered in cutoffs 30..34")
    if not np.all(np.isfinite(logits_out)):
        raise ValueError("Scan produced non-finite logits")
    with torch.no_grad():
        probs = torch.sigmoid(torch.from_numpy(logits_out)).numpy().astype(np_dtype, copy=False)
    return val_ids, logits_out, probs


def _resolve_stage_dir(stage: Any, code: str, seed: int) -> Path:
    base = Path(stage)
    if (base / "best.pt").is_file() or (base / "vectors.npz").is_file():
        return base
    if base.is_dir():
        candidates = (
            base / code / f"seed_{seed}",
            base / code / str(seed),
            base / f"{code}_seed{seed}",
            base / f"{code}_{seed}",
        )
        for cand in candidates:
            if (cand / "best.pt").is_file() and (cand / "vectors.npz").is_file():
                return cand
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_manifest_digest(data: Any, filename: str) -> str | None:
    if not isinstance(data, dict):
        return None
    stem_key = filename.replace(".", "_") + "_sha256"
    candidates = [data.get(filename), data.get(stem_key)]
    for container_key in ("files", "hashes", "sha256", "artifacts"):
        sub = data.get(container_key)
        if isinstance(sub, dict):
            candidates.append(sub.get(filename))
    for val in candidates:
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
        if isinstance(val, dict):
            inner = val.get("sha256")
            if isinstance(inner, str) and inner.strip():
                return inner.strip().lower()
    return None


def _verify_file_hashes(stage_dir: Path, digests: dict[str, str]) -> list[str]:
    checked: list[str] = []
    for fname, actual in digests.items():
        sidecar = stage_dir / f"{fname}.sha256"
        if sidecar.is_file():
            text = sidecar.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Empty sha256 sidecar: {sidecar.name}")
            if text.split()[0].lower() != actual:
                raise ValueError(f"SHA-256 mismatch for {fname} against {sidecar.name}")
            checked.append(sidecar.name)

    sums_file = stage_dir / "SHA256SUMS"
    if sums_file.is_file():
        matched = False
        for raw_line in sums_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            expected = parts[0].lower()
            name_part = Path(parts[1].lstrip("*")).name
            if name_part in digests:
                if expected != digests[name_part]:
                    raise ValueError(f"SHA-256 mismatch for {name_part} against {sums_file.name}")
                matched = True
        if matched:
            checked.append(sums_file.name)

    for manifest_name in ("hashes.json", "sha256.json", "manifest.json"):
        mpath = stage_dir / manifest_name
        if not mpath.is_file():
            continue
        data = json.loads(mpath.read_text(encoding="utf-8"))
        matched = False
        for fname, actual in digests.items():
            expected = _extract_manifest_digest(data, fname)
            if expected is not None:
                if expected != actual:
                    raise ValueError(f"SHA-256 mismatch for {fname} against {manifest_name}")
                matched = True
        if matched:
            checked.append(manifest_name)

    return checked


def _load_checkpoint(
    path: Path, map_location: torch.device, expected_sha256: str
) -> dict[str, Any]:
    if _sha256_file(path) != expected_sha256:
        raise ValueError(f"Checkpoint hash changed before torch.load: {path.name}")
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("best.pt must contain a dict with key 'model'")
    if not isinstance(ckpt["model"], dict):
        raise TypeError("best.pt['model'] must be a state_dict mapping")
    if any(torch.is_tensor(v) and not torch.all(torch.isfinite(v)) for v in ckpt["model"].values()):
        raise ValueError("best.pt['model'] contains non-finite values")
    return ckpt


def _as_binary_mask(arr: Any, name: str, n: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(f"{name} must be 1D of length {n}, got shape {a.shape}")
    if a.dtype == np.bool_:
        return a
    if np.issubdtype(a.dtype, np.integer):
        if not np.all((a == 0) | (a == 1)):
            raise ValueError(f"{name} must contain only 0/1 values")
        return a.astype(np.bool_)
    raise TypeError(f"{name} must have bool or integer dtype, got {a.dtype}")


def _extract_thresholds(arr: np.ndarray) -> tuple[float, float]:
    if arr.dtype != np.float64 or arr.shape != (2,):
        raise ValueError(f"thresholds must be float64 shape (2,), got {arr.dtype} {arr.shape}")
    t05_val, topt_val = float(arr[0]), float(arr[1])
    if not (math.isfinite(t05_val) and math.isfinite(topt_val)):
        raise ValueError("thresholds must be finite")
    if t05_val != 0.5:
        raise ValueError(f"Expected thresholds[0] == 0.5, got {t05_val!r}")
    if not (0.0 <= topt_val <= 1.0):
        raise ValueError(f"Optimal threshold out of [0, 1]: {topt_val!r}")
    return t05_val, topt_val


def _load_vectors(
    path: Path, val_ids: np.ndarray, val_y: np.ndarray, val_steps: np.ndarray
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as npz:
        missing = [k for k in _REQUIRED_VECTOR_KEYS if k not in npz.files]
        if missing:
            raise ValueError(f"vectors.npz missing keys: {missing}")
        raw = {k: np.array(npz[k], copy=True) for k in _REQUIRED_VECTOR_KEYS}

    n = val_ids.size
    for key, ref in (("ids", val_ids), ("y", val_y), ("steps", val_steps)):
        arr = raw[key]
        if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"vectors.npz[{key!r}] must have integer dtype, got {arr.dtype}")
        if arr.shape != (n,) or not np.array_equal(arr.astype(np.int64, copy=False), ref):
            raise ValueError(f"vectors.npz[{key!r}] does not match reconstructed validation cohort")

    logits = raw["logits"]
    probs = raw["probs"]
    if logits.shape != (n,) or logits.dtype != np.float32 or not np.all(np.isfinite(logits)):
        raise ValueError("vectors.npz['logits'] must be finite 1D float32")
    if (
        probs.shape != (n,)
        or probs.dtype != np.float32
        or not np.all(np.isfinite(probs))
        or not np.all((probs >= 0.0) & (probs <= 1.0))
    ):
        raise ValueError("vectors.npz['probs'] must be finite 1D float32 in [0, 1]")

    with torch.no_grad():
        sig_probs = torch.sigmoid(torch.from_numpy(logits.copy())).numpy().astype(np.float32)
    sig_diff = float(np.max(np.abs(probs.astype(np.float64) - sig_probs.astype(np.float64))))
    if sig_diff > _PROB_TOL:
        raise ValueError(f"vectors.npz probs inconsistent with sigmoid(logits): diff={sig_diff}")

    d05 = _as_binary_mask(raw["d05"], "d05", n)
    dopt = _as_binary_mask(raw["dopt"], "dopt", n)
    t05, topt = _extract_thresholds(raw["thresholds"])

    t_opt_ref = float(hgt_study._opt_threshold(val_y, probs))
    if abs(topt - t_opt_ref) > _METRIC_TOL or np.float32(topt) != np.float32(t_opt_ref):
        raise ValueError(f"vectors.npz optimal threshold {topt!r} != recomputed {t_opt_ref!r}")
    if not np.array_equal(d05, probs >= np.float32(0.5)):
        raise ValueError("vectors.npz['d05'] does not match probs >= 0.5")
    p64 = probs.astype(np.float64)
    if not np.array_equal(dopt, p64 >= topt) or not np.array_equal(dopt, p64 >= t_opt_ref):
        raise ValueError("vectors.npz['dopt'] does not match highest-F1 optimal threshold")

    logits_c = np.ascontiguousarray(logits, dtype=np.float32)
    probs_c = np.ascontiguousarray(probs, dtype=np.float32)
    logits_bytes = logits_c.tobytes()
    probs_bytes = probs_c.tobytes()
    return {
        "logits": logits_c,
        "probs": probs_c,
        "d05": d05,
        "dopt": dopt,
        "t05": t05,
        "topt": topt,
        "logits_bytes": logits_bytes,
        "probs_bytes": probs_bytes,
        "logits_sha256": hashlib.sha256(logits_bytes).hexdigest(),
        "probs_sha256": hashlib.sha256(probs_bytes).hexdigest(),
    }


def _metric_diff(name: str, a: float | None, b: float | None) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        raise ValueError(f"Metric {name} definedness mismatch: {a!r} vs {b!r}")
    return abs(float(a) - float(b))


def _opt_abs_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return abs(float(a) - float(b))


def _compare_metrics(ref_m: dict[str, Any], cand_m: dict[str, Any]) -> dict[str, float]:
    diffs: dict[str, float] = {
        "ap": _metric_diff("ap", ref_m["ap"], cand_m["ap"]),
        "roc_auc": _metric_diff("roc_auc", ref_m["roc_auc"], cand_m["roc_auc"]),
        "opt_threshold": _metric_diff(
            "opt_threshold", ref_m["at_opt"]["threshold"], cand_m["at_opt"]["threshold"]
        ),
    }
    for blk in ("at_0_5", "at_opt"):
        for key in ("f1", "precision", "recall", "mcc"):
            diffs[f"{blk}_{key}"] = _metric_diff(
                f"{blk}.{key}", ref_m[blk]["at_ge"][key], cand_m[blk]["at_ge"][key]
            )
    return diffs


@contextmanager
def _deterministic_context(dev: torch.device):
    if dev.type != "cuda":
        yield
        return
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def verify(
    ctx: Any,
    bank: Any,
    code: str,
    seed: int,
    stage: str | Path,
    device: Any,
) -> dict[str, Any]:
    """Verify staged best.pt and vectors.npz via reloads, FP32 scan, and CPU FP64 report."""
    arch, task, condition = _parse_code(code)
    seed_int = _validate_seed(seed)
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")

    stage_dir = _resolve_stage_dir(stage, code, seed_int)
    best_path = stage_dir / "best.pt"
    vec_path = stage_dir / "vectors.npz"
    if not best_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {best_path}")
    if not vec_path.is_file():
        raise FileNotFoundError(f"Missing vectors file: {vec_path}")

    best_sha256 = _sha256_file(best_path)
    vec_sha256 = _sha256_file(vec_path)
    sidecars_checked = _verify_file_hashes(
        stage_dir, {"best.pt": best_sha256, "vectors.npz": vec_sha256}
    )

    val_ids, val_y, val_steps, cohort_sha256 = _reconstruct_cohort(ctx, task)
    vec = _load_vectors(vec_path, val_ids, val_y, val_steps)
    ref_metrics = hgt_study.metrics(val_y, vec["probs"])
    if dev.type == "cuda" or (stage_dir / "metrics.json").is_file():
        saved = json.loads((stage_dir / "metrics.json").read_bytes())
        brier = float(np.mean((vec["probs"].astype(np.float64) - val_y) ** 2))
        if saved != {**ref_metrics, "brier": brier}:
            raise ValueError("Saved metrics disagree with archived decisions or scores")
        if not (stage_dir / "resources.json").is_file():
            raise ValueError("Missing resource record")

    mod = _model_mod()
    reload_runs: list[dict[str, Any]] = []
    last_model: Any = None
    last_spec: Any = None
    first_logits_bytes: bytes | None = None
    first_probs_bytes: bytes | None = None
    fork_devices = (
        [dev.index if dev.index is not None else torch.cuda.current_device()]
        if dev.type == "cuda"
        else []
    )

    with _deterministic_context(dev):
        for idx in range(_RELOAD_COUNT):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(seed_int)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(seed_int)
                model, spec = mod.make(code, dev)
            if getattr(spec, "task", None) != task:
                raise ValueError(f"Spec task {getattr(spec, 'task', None)!r} != {task!r}")
            ckpt = _load_checkpoint(best_path, dev, best_sha256)
            model.load_state_dict(ckpt["model"], strict=True)
            model.to(dev)
            model.eval()
            if hgt_pilot_scan._model_dtype(model, dev) != torch.float32:
                raise ValueError("Reloaded checkpoint model must be float32")

            r_ids_raw, r_logits_raw, r_probs_raw = mod.exact(model, ctx, bank, code, seed_int, dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            r_ids = np.asarray(r_ids_raw)
            r_logits = np.asarray(r_logits_raw)
            r_probs = np.asarray(r_probs_raw)
            if not np.array_equal(r_ids, val_ids):
                raise ValueError(f"Reload {idx} validation ids mismatch")
            if r_logits.shape != (val_ids.size,) or r_logits.dtype != np.float32:
                raise ValueError(f"Reload {idx} logits must be 1D float32")
            if r_probs.shape != (val_ids.size,) or r_probs.dtype != np.float32:
                raise ValueError(f"Reload {idx} probs must be 1D float32")
            if not (np.all(np.isfinite(r_logits)) and np.all(np.isfinite(r_probs))):
                raise ValueError(f"Reload {idx} produced non-finite values")

            r_logits_bytes = np.ascontiguousarray(r_logits, dtype=np.float32).tobytes()
            r_probs_bytes = np.ascontiguousarray(r_probs, dtype=np.float32).tobytes()
            if r_logits_bytes != vec["logits_bytes"]:
                raise ValueError(f"Reload {idx} logits bytes differ from vectors.npz")
            if r_probs_bytes != vec["probs_bytes"]:
                raise ValueError(f"Reload {idx} probs bytes differ from vectors.npz")
            if first_logits_bytes is None:
                first_logits_bytes = r_logits_bytes
                first_probs_bytes = r_probs_bytes
            elif r_logits_bytes != first_logits_bytes or r_probs_bytes != first_probs_bytes:
                raise ValueError(f"Reload {idx} bytes differ from reload 0")

            r_d05 = r_probs >= np.float32(0.5)
            r_topt = float(hgt_study._opt_threshold(val_y, r_probs))
            r_p64 = r_probs.astype(np.float64)
            r_dopt_frozen = r_p64 >= vec["topt"]
            r_dopt_recomp = r_p64 >= r_topt
            if not np.array_equal(r_d05, vec["d05"]):
                raise ValueError(f"Reload {idx} frozen >=0.5 decision mismatch")
            if not np.array_equal(r_dopt_frozen, vec["dopt"]) or not np.array_equal(
                r_dopt_recomp, vec["dopt"]
            ):
                raise ValueError(f"Reload {idx} frozen highest-F1 decision mismatch")

            reload_runs.append(
                {
                    "reload": idx,
                    "logits_exact_bytes": True,
                    "probs_exact_bytes": True,
                    "d05_flips": 0,
                    "dopt_flips": 0,
                    "logits_sha256": hashlib.sha256(r_logits_bytes).hexdigest(),
                    "probs_sha256": hashlib.sha256(r_probs_bytes).hexdigest(),
                }
            )
            last_model = model
            last_spec = spec

        tok = _ACTIVE_SPEC.set((code, id(last_model), last_spec))
        try:
            s_ids_raw, s_logits_raw, s_probs_raw = scan(last_model, ctx, bank, code, seed_int, dev)
        finally:
            _ACTIVE_SPEC.reset(tok)

    s_ids = np.asarray(s_ids_raw)
    s_logits = np.asarray(s_logits_raw)
    s_probs = np.asarray(s_probs_raw)
    if not np.array_equal(s_ids, val_ids):
        raise ValueError("FP32 scan validation ids mismatch")
    if s_logits.shape != (val_ids.size,) or s_logits.dtype != np.float32:
        raise ValueError("FP32 scan logits must be 1D float32")
    if s_probs.shape != (val_ids.size,) or s_probs.dtype != np.float32:
        raise ValueError("FP32 scan probs must be 1D float32")
    if not (
        np.all(np.isfinite(s_logits))
        and np.all(np.isfinite(s_probs))
        and np.all((s_probs >= 0.0) & (s_probs <= 1.0))
    ):
        raise ValueError("FP32 scan produced invalid logits or probs")

    fp32_max_logit_diff = float(
        np.max(np.abs(s_logits.astype(np.float64) - vec["logits"].astype(np.float64)))
    )
    fp32_max_prob_diff = float(
        np.max(np.abs(s_probs.astype(np.float64) - vec["probs"].astype(np.float64)))
    )
    if fp32_max_prob_diff > _PROB_TOL:
        raise ValueError(f"FP32 scan max prob diff {fp32_max_prob_diff} > {_PROB_TOL}")

    fp32_metrics = hgt_study.metrics(val_y, s_probs)
    fp32_metric_diffs = _compare_metrics(ref_metrics, fp32_metrics)
    fp32_opt_thr_diff = max(
        fp32_metric_diffs["opt_threshold"],
        abs(fp32_metrics["at_opt"]["threshold"] - vec["topt"]),
    )
    fp32_metric_diffs["opt_threshold"] = fp32_opt_thr_diff
    fp32_max_metric_diff = max(fp32_metric_diffs.values())
    if fp32_max_metric_diff > _METRIC_TOL:
        bad = {k: v for k, v in fp32_metric_diffs.items() if v > _METRIC_TOL}
        raise ValueError(f"FP32 scan metric/threshold diff > {_METRIC_TOL}: {bad}")

    s_topt = float(hgt_study._opt_threshold(val_y, s_probs))
    s_p64 = s_probs.astype(np.float64)
    fp32_flips_d05 = int(np.sum((s_probs >= np.float32(0.5)) != vec["d05"]))
    fp32_flips_dopt_frozen = int(np.sum((s_p64 >= vec["topt"]) != vec["dopt"]))
    fp32_flips_dopt_recomp = int(np.sum((s_p64 >= s_topt) != vec["dopt"]))
    if fp32_flips_d05 or fp32_flips_dopt_frozen or fp32_flips_dopt_recomp:
        raise ValueError(
            "FP32 scan produced frozen decision flips: "
            f"d05={fp32_flips_d05}, dopt_frozen={fp32_flips_dopt_frozen}, "
            f"dopt_recomputed={fp32_flips_dopt_recomp}"
        )

    param_count = int(sum(p.numel() for p in last_model.parameters()))
    analytical = int(mod.analytical(code)) if hasattr(mod, "analytical") else None

    cpu_dev = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_int)
        model_fp64, spec_fp64 = mod.make(code, cpu_dev)
    if getattr(spec_fp64, "task", None) != task:
        raise ValueError(f"Spec task {getattr(spec_fp64, 'task', None)!r} != {task!r}")
    ckpt_cpu = _load_checkpoint(best_path, cpu_dev, best_sha256)
    if dev.type == "cuda" or "rng_states" in ckpt_cpu:
        import random

        if (ckpt_cpu["code"], ckpt_cpu["seed"]) != (code, seed_int):
            raise ValueError("Checkpoint belongs to a different configuration")
        states = ckpt_cpu["rng_states"]
        random.Random(0).setstate(states["python"])
        np.random.RandomState(0).set_state(states["numpy"])
        generators = [("cpu", states["torch_cpu"])]
        if dev.type == "cuda":
            if len(states["torch_cuda"]) != torch.cuda.device_count():
                raise ValueError("Missing CUDA generator states")
            generators.extend((f"cuda:{i}", state) for i, state in enumerate(states["torch_cuda"]))
        for target, state in generators:
            if not torch.equal(torch.Generator(device=target).set_state(state).get_state(), state):
                raise ValueError("RNG restoration failed")

    model_fp64.load_state_dict(ckpt_cpu["model"], strict=True)
    model_fp64.to(device=cpu_dev, dtype=torch.float64)
    model_fp64.eval()

    tok = _ACTIVE_SPEC.set((code, id(model_fp64), spec_fp64))
    try:
        f64_ids_raw, f64_logits_raw, f64_probs_raw = scan(
            model_fp64, ctx, bank, code, seed_int, cpu_dev
        )
    finally:
        _ACTIVE_SPEC.reset(tok)

    f64_ids = np.asarray(f64_ids_raw)
    f64_logits = np.asarray(f64_logits_raw)
    f64_probs = np.asarray(f64_probs_raw)
    if not np.array_equal(f64_ids, val_ids):
        raise ValueError("CPU FP64 diagnostic validation ids mismatch")
    if f64_logits.shape != (val_ids.size,) or f64_logits.dtype != np.float64:
        raise ValueError("CPU FP64 diagnostic logits must be 1D float64")
    if f64_probs.shape != (val_ids.size,) or f64_probs.dtype != np.float64:
        raise ValueError("CPU FP64 diagnostic probs must be 1D float64")
    if not (
        np.all(np.isfinite(f64_logits))
        and np.all(np.isfinite(f64_probs))
        and np.all((f64_probs >= 0.0) & (f64_probs <= 1.0))
    ):
        raise ValueError("CPU FP64 diagnostic produced invalid logits or probs")

    f64_metrics = hgt_study.metrics(val_y, f64_probs)
    f64_topt = float(hgt_study._opt_threshold(val_y, f64_probs))
    f64_flips_d05 = int(np.sum((f64_probs >= np.float64(0.5)) != vec["d05"]))
    f64_flips_dopt_frozen = int(np.sum((f64_probs >= np.float64(vec["topt"])) != vec["dopt"]))
    f64_flips_dopt_recomp = int(np.sum((f64_probs >= f64_topt) != vec["dopt"]))

    if _sha256_file(best_path) != best_sha256:
        raise ValueError("best.pt changed during replay")
    if _sha256_file(vec_path) != vec_sha256:
        raise ValueError("vectors.npz changed during replay")

    report: dict[str, Any] = {
        "passed": True,
        "code": code,
        "arch": arch,
        "task": task,
        "condition": condition if condition is not None else "C0",
        "seed": seed_int,
        "device": str(dev),
        "bank_digest": getattr(bank, "digest", None),
        "param_count": param_count,
        "analytical_param_count": analytical,
        "hashes": {
            "best_pt_sha256": best_sha256,
            "vectors_npz_sha256": vec_sha256,
            "sidecars_checked": sidecars_checked,
        },
        "cohort": {
            "n": int(val_ids.size),
            "n_pos": int(np.sum(val_y == 1)),
            "n_neg": int(np.sum(val_y == 0)),
            "min_id": int(val_ids[0]),
            "max_id": int(val_ids[-1]),
            "cutoffs": [int(c) for c in sorted(set(val_steps.tolist()))],
            "sha256": cohort_sha256,
        },
        "reference": {
            "logits_sha256": vec["logits_sha256"],
            "probs_sha256": vec["probs_sha256"],
            "thresholds": {"at_0_5": vec["t05"], "at_opt": vec["topt"]},
            "metrics": ref_metrics,
        },
        "reloads": {
            "count": _RELOAD_COUNT,
            "all_logits_exact_bytes": True,
            "all_probs_exact_bytes": True,
            "all_d05_zero_flips": True,
            "all_dopt_zero_flips": True,
            "runs": reload_runs,
        },
        "fp32_scan": {
            "device": str(dev),
            "dtype": "float32",
            "max_logit_abs_diff": fp32_max_logit_diff,
            "max_prob_abs_diff": fp32_max_prob_diff,
            "max_metric_abs_diff": fp32_max_metric_diff,
            "opt_threshold": fp32_metrics["at_opt"]["threshold"],
            "opt_threshold_abs_diff": fp32_opt_thr_diff,
            "metric_abs_diffs": fp32_metric_diffs,
            "flips": {
                "d05": fp32_flips_d05,
                "dopt_frozen_threshold": fp32_flips_dopt_frozen,
                "dopt_recomputed": fp32_flips_dopt_recomp,
            },
            "metrics": fp32_metrics,
        },
        "cpu_fp64_diagnostic": {
            "device": "cpu",
            "dtype": "float64",
            "gating": False,
            "ap": f64_metrics["ap"],
            "ap_abs_diff": _opt_abs_diff(f64_metrics["ap"], ref_metrics["ap"]),
            "roc_auc": f64_metrics["roc_auc"],
            "roc_auc_abs_diff": _opt_abs_diff(f64_metrics["roc_auc"], ref_metrics["roc_auc"]),
            "max_logit_abs_diff": float(
                np.max(np.abs(f64_logits - vec["logits"].astype(np.float64)))
            ),
            "max_prob_abs_diff": float(np.max(np.abs(f64_probs - vec["probs"].astype(np.float64)))),
            "opt_threshold": f64_metrics["at_opt"]["threshold"],
            "opt_threshold_abs_diff": abs(f64_metrics["at_opt"]["threshold"] - vec["topt"]),
            "flips": {
                "d05": f64_flips_d05,
                "dopt_frozen_threshold": f64_flips_dopt_frozen,
                "dopt_recomputed": f64_flips_dopt_recomp,
            },
            "metrics": f64_metrics,
        },
    }
    json.dumps(report, allow_nan=False)
    return report
