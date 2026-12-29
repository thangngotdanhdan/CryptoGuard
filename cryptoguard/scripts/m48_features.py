"""Feature assembly, deterministic noise, temporal structural stats, and embedding extraction."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

VALID_TASKS: tuple[str, str] = ("transaction", "address")
VALID_ARMS: tuple[str, ...] = ("X", "Z", "XZ", "XN", "XS")
EMBEDDING_DIM: int = 64

_TWO_NEG_52: float = math.ldexp(1.0, -52)
_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_U64_MAX: int = (1 << 64) - 1


class SchemaError(ValueError):
    """Rejected input record, tensor or schema. Treat as an invalid fixture or artifact."""


def _validate_task(task: Any) -> str:
    if not isinstance(task, str) or task not in VALID_TASKS:
        raise SchemaError(f"task must be one of {VALID_TASKS}, got {task!r}")
    return task


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise SchemaError(f"seed must be an integer, got {type(seed).__name__}")
    return int(seed)


def _validate_int_1d(values: Any, name: str) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise SchemaError(f"{name} must be a 1D integer array, got ndim={values.ndim}")
        if not np.issubdtype(values.dtype, np.integer):
            raise SchemaError(f"{name} must have integer dtype, got {values.dtype}")
        if values.dtype == np.uint64:
            if values.size == 0 or int(values.max()) <= _I64_MAX:
                return np.ascontiguousarray(values, dtype=np.int64)
            return np.ascontiguousarray(values, dtype=np.uint64)
        return np.ascontiguousarray(values, dtype=np.int64)

    if values is None or isinstance(values, (str, bytes, bytearray, dict, set)):
        raise SchemaError(f"{name} must be a 1D integer sequence or ndarray")
    if not isinstance(values, Sequence):
        raise SchemaError(f"{name} must be a 1D integer sequence or ndarray")

    items = list(values)
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise SchemaError(f"{name} must contain only integers, got {type(item).__name__}")
    if not items:
        return np.empty((0,), dtype=np.int64)

    int_items = [int(v) for v in items]
    min_v = min(int_items)
    max_v = max(int_items)
    if _I64_MIN <= min_v and max_v <= _I64_MAX:
        return np.array(int_items, dtype=np.int64)
    if 0 <= min_v and max_v <= _U64_MAX:
        return np.array(int_items, dtype=np.uint64)
    raise SchemaError(f"{name} contains integers outside 64-bit range")


def _validate_real_1d(values: Any, name: str) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise SchemaError(f"{name} must be a 1D numeric array, got ndim={values.ndim}")
        if not (
            np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.floating)
        ):
            raise SchemaError(f"{name} must have real numeric dtype, got {values.dtype}")
        if np.issubdtype(values.dtype, np.floating) and not np.all(np.isfinite(values)):
            raise SchemaError(f"{name} must contain only finite values")
        return values

    if values is None or isinstance(values, (str, bytes, bytearray, dict, set)):
        raise SchemaError(f"{name} must be a 1D numeric sequence or ndarray")
    if not isinstance(values, Sequence):
        raise SchemaError(f"{name} must be a 1D numeric sequence or ndarray")

    items = list(values)
    all_int = True
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            raise SchemaError(f"{name} must contain only real numbers, got {type(item).__name__}")
        if isinstance(item, (float, np.floating)):
            all_int = False
            if not math.isfinite(float(item)):
                raise SchemaError(f"{name} must contain only finite values")
    if not items:
        return np.empty((0,), dtype=np.float64)
    if all_int:
        int_items = [int(v) for v in items]
        if _I64_MIN <= min(int_items) and max(int_items) <= _I64_MAX:
            return np.array(int_items, dtype=np.int64)
        if 0 <= min(int_items) and max(int_items) <= _U64_MAX:
            return np.array(int_items, dtype=np.uint64)

    arr = np.array(items, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise SchemaError(f"{name} must contain only finite values")
    return arr


def _validate_cutoff(cutoff: Any) -> int | float:
    if isinstance(cutoff, (bool, np.bool_)) or not isinstance(
        cutoff, (int, float, np.integer, np.floating)
    ):
        raise SchemaError(f"cutoff must be a finite real scalar, got {type(cutoff).__name__}")
    if isinstance(cutoff, (int, np.integer)):
        return int(cutoff)
    val = float(cutoff)
    if not math.isfinite(val):
        raise SchemaError(f"cutoff must be finite, got {cutoff!r}")
    return val


def _time_le_cutoff(edge_times: np.ndarray, cutoff: float) -> np.ndarray:
    if edge_times.size == 0:
        return np.empty((0,), dtype=bool)
    if np.issubdtype(edge_times.dtype, np.floating):
        et = edge_times.astype(np.float64, copy=False)
        try:
            cf = float(cutoff)
        except OverflowError:
            return np.ones(et.shape, dtype=bool) if cutoff > 0 else np.zeros(et.shape, dtype=bool)
        return et <= cf
    if np.issubdtype(edge_times.dtype, np.signedinteger):
        et = edge_times.astype(np.int64, copy=False)
        if isinstance(cutoff, int):
            if cutoff >= _I64_MAX:
                return np.ones(et.shape, dtype=bool)
            if cutoff < _I64_MIN:
                return np.zeros(et.shape, dtype=bool)
            return et <= np.int64(cutoff)
        if cutoff >= float(1 << 63):
            return np.ones(et.shape, dtype=bool)
        if cutoff < float(_I64_MIN):
            return np.zeros(et.shape, dtype=bool)
        return et <= np.int64(math.floor(cutoff))

    et = edge_times.astype(np.uint64, copy=False)
    if isinstance(cutoff, int):
        if cutoff < 0:
            return np.zeros(et.shape, dtype=bool)
        if cutoff >= _U64_MAX:
            return np.ones(et.shape, dtype=bool)
        return et <= np.uint64(cutoff)
    if cutoff < 0.0:
        return np.zeros(et.shape, dtype=bool)
    if cutoff >= float(1 << 64):
        return np.ones(et.shape, dtype=bool)
    return et <= np.uint64(math.floor(cutoff))


def _match_targets(unique_ids: np.ndarray, target_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_size = unique_ids.size
    if u_size == 0 or target_ids.size == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty

    if unique_ids.dtype == target_ids.dtype:
        pos = np.searchsorted(unique_ids, target_ids)
        in_bounds = pos < u_size
        matched = np.zeros(target_ids.size, dtype=bool)
        if np.any(in_bounds):
            matched[in_bounds] = unique_ids[pos[in_bounds]] == target_ids[in_bounds]
        edge_idx = np.flatnonzero(matched)
        return edge_idx, pos[edge_idx].astype(np.int64, copy=False)

    if unique_ids.dtype == np.int64:
        cand = np.flatnonzero(target_ids <= np.uint64(_I64_MAX))
        if cand.size == 0:
            empty = np.empty((0,), dtype=np.int64)
            return empty, empty
        sub_targets = target_ids[cand].astype(np.int64)
        pos = np.searchsorted(unique_ids, sub_targets)
        in_bounds = pos < u_size
        matched = np.zeros(cand.size, dtype=bool)
        if np.any(in_bounds):
            matched[in_bounds] = unique_ids[pos[in_bounds]] == sub_targets[in_bounds]
        local_hit = np.flatnonzero(matched)
        return cand[local_hit], pos[local_hit].astype(np.int64, copy=False)

    cand = np.flatnonzero(target_ids >= 0)
    if cand.size == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    sub_targets = target_ids[cand].astype(np.uint64)
    pos = np.searchsorted(unique_ids, sub_targets)
    in_bounds = pos < u_size
    matched = np.zeros(cand.size, dtype=bool)
    if np.any(in_bounds):
        matched[in_bounds] = unique_ids[pos[in_bounds]] == sub_targets[in_bounds]
    local_hit = np.flatnonzero(matched)
    return cand[local_hit], pos[local_hit].astype(np.int64, copy=False)


def _count_distinct_same_dtype(u_size: int, targets: np.ndarray, peers: np.ndarray) -> np.ndarray:
    if targets.size == 0:
        return np.zeros(u_size, dtype=np.int64)
    order = np.lexsort((peers, targets))
    t_sorted = targets[order]
    p_sorted = peers[order]
    is_new = np.empty(t_sorted.size, dtype=bool)
    is_new[0] = True
    if t_sorted.size > 1:
        is_new[1:] = (t_sorted[1:] != t_sorted[:-1]) | (p_sorted[1:] != p_sorted[:-1])
    return np.bincount(t_sorted[is_new], minlength=u_size).astype(np.int64, copy=False)


def _count_direction(
    u_size: int, chunks: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    if not chunks:
        zeros = np.zeros(u_size, dtype=np.int64)
        return zeros, zeros.copy()

    all_targets = np.concatenate([t for t, _ in chunks])
    edge_counts = np.bincount(all_targets, minlength=u_size).astype(np.int64, copy=False)

    dtypes = {p.dtype for _, p in chunks}
    if len(dtypes) == 1:
        all_peers = np.concatenate([p for _, p in chunks])
        distinct_counts = _count_distinct_same_dtype(u_size, all_targets, all_peers)
    else:
        neg_t: list[np.ndarray] = []
        neg_p: list[np.ndarray] = []
        nonneg_t: list[np.ndarray] = []
        nonneg_p: list[np.ndarray] = []
        for t, p in chunks:
            if p.dtype == np.int64:
                neg_mask = p < 0
                if np.any(neg_mask):
                    neg_t.append(t[neg_mask])
                    neg_p.append(p[neg_mask])
                if not np.all(neg_mask):
                    nonneg_t.append(t[~neg_mask])
                    nonneg_p.append(p[~neg_mask].astype(np.uint64))
            else:
                nonneg_t.append(t)
                nonneg_p.append(p)
        distinct_counts = np.zeros(u_size, dtype=np.int64)
        if neg_t:
            distinct_counts += _count_distinct_same_dtype(
                u_size, np.concatenate(neg_t), np.concatenate(neg_p)
            )
        if nonneg_t:
            distinct_counts += _count_distinct_same_dtype(
                u_size, np.concatenate(nonneg_t), np.concatenate(nonneg_p)
            )

    return edge_counts, distinct_counts


def _validate_matrix_2d(
    mat: Any,
    name: str,
    expected_rows: int,
    expected_cols: int | None = None,
) -> np.ndarray:
    if mat is None:
        raise SchemaError(f"{name} is required")

    if isinstance(mat, np.ndarray):
        arr = mat
    elif isinstance(mat, (str, bytes, bytearray, dict, set)):
        raise SchemaError(f"{name} must be a 2D numeric array")
    elif isinstance(mat, Sequence):
        rows = list(mat)
        for row in rows:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
                raise SchemaError(f"{name} must be a 2D numeric array")
            for val in row:
                if isinstance(val, (bool, np.bool_)) or not isinstance(
                    val, (int, float, np.integer, np.floating)
                ):
                    raise SchemaError(
                        f"{name} must contain only real numbers, got {type(val).__name__}"
                    )
        arr = np.asarray(rows)
    elif hasattr(mat, "__array__"):
        arr = np.asarray(mat)
    else:
        raise SchemaError(f"{name} must be a 2D numeric array")

    if arr.ndim != 2:
        raise SchemaError(f"{name} must be a 2D array, got ndim={arr.ndim}")
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise SchemaError(f"{name} must have real numeric dtype, got {arr.dtype}")
    if arr.shape[0] != expected_rows:
        raise SchemaError(
            f"{name} row count ({arr.shape[0]}) does not match expected ({expected_rows})"
        )
    if expected_cols is not None:
        if arr.shape[1] != expected_cols:
            raise SchemaError(f"{name} must have {expected_cols} columns, got {arr.shape[1]}")
    elif arr.shape[1] < 1:
        raise SchemaError(f"{name} must have at least 1 column, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise SchemaError(f"{name} contains non-finite values")
    if np.any(np.abs(arr.astype(np.float64)) > np.finfo(np.float32).max):
        raise SchemaError(f"{name} contains values non-finite in float32")
    out = np.array(arr, dtype=np.float32, order="C", copy=True)
    if not np.all(np.isfinite(out)):
        raise SchemaError(f"{name} contains values non-finite in float32")
    return out


def _validate_z_join(ids_arr: np.ndarray, z_ids: Any, z: Any) -> np.ndarray:
    if z_ids is None or z is None:
        raise SchemaError("z_ids and z are required for arms using embeddings")
    z_ids_arr = _validate_int_1d(z_ids, "z_ids")
    z_arr = _validate_matrix_2d(z, "z", expected_rows=z_ids_arr.size, expected_cols=EMBEDDING_DIM)

    if (
        ids_arr.dtype == z_ids_arr.dtype
        and ids_arr.shape == z_ids_arr.shape
        and np.array_equal(ids_arr, z_ids_arr)
    ):
        return z_arr

    if z_ids_arr.size > 1 and np.unique(z_ids_arr).size != z_ids_arr.size:
        raise SchemaError("z_ids contains duplicate IDs")
    if ids_arr.dtype != z_ids_arr.dtype:
        raise SchemaError("z_ids does not match target ids")

    ids_set = set(ids_arr.tolist())
    z_set = set(z_ids_arr.tolist())
    if ids_set - z_set:
        raise SchemaError("z_ids is missing target ids")
    if z_set - ids_set:
        raise SchemaError("z_ids contains unexpected ids not in targets")
    raise SchemaError("z_ids order does not match ids (wrong-order join)")


def noise(ids: Any, task: str, seed: int) -> np.ndarray:
    """Return Nx64 float32 deterministic independent Gaussian keyed by (id, task, seed)."""
    task_str = _validate_task(task)
    seed_int = _validate_seed(seed)
    ids_arr = _validate_int_1d(ids, "ids")

    n = ids_arr.size
    if n == 0:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    unique_ids, inv = np.unique(ids_arr, return_inverse=True)
    prefix = f"m48_noise:v1:{task_str}:{seed_int}:".encode("ascii")
    buf = b"".join(
        hashlib.shake_256(prefix + f"{int(nid)}".encode("ascii")).digest(EMBEDDING_DIM * 8)
        for nid in unique_ids.tolist()
    )
    raw_u64 = np.frombuffer(buf, dtype="<u8").reshape(unique_ids.size, EMBEDDING_DIM)
    # Top 52 bits yield exact float64 midpoints strictly inside (0, 1) with no rounding bias.
    u = ((raw_u64 >> np.uint64(12)).astype(np.float64) + 0.5) * _TWO_NEG_52
    half = EMBEDDING_DIM // 2
    u1 = u[:, :half]
    u2 = u[:, half:]
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = (2.0 * np.pi) * u2

    unique_noise = np.empty((unique_ids.size, EMBEDDING_DIM), dtype=np.float32)
    unique_noise[:, :half] = (radius * np.cos(theta)).astype(np.float32)
    unique_noise[:, half:] = (radius * np.sin(theta)).astype(np.float32)
    return np.ascontiguousarray(unique_noise[inv], dtype=np.float32)


def structural(ids: Any, cutoff: Any, incidences: Any) -> np.ndarray:
    """Return Nx4 float32 log1p(in_edges, out_edges, distinct_in_peers, distinct_out_peers)."""
    ids_arr = _validate_int_1d(ids, "ids")
    cutoff_val = _validate_cutoff(cutoff)

    if not isinstance(incidences, (list, tuple)):
        raise SchemaError("incidences must be a list or tuple of 4-tuples")

    validated_incidences: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, entry in enumerate(incidences):
        if not isinstance(entry, tuple) or len(entry) != 4:
            raise SchemaError(
                f"incidences[{idx}] must be a 4-tuple (direction, target_ids, peer_ids, edge_times)"
            )
        direction, target_ids, peer_ids, edge_times = entry
        if not isinstance(direction, str) or direction not in ("in", "out"):
            raise SchemaError(
                f"incidences[{idx}] direction must be 'in' or 'out', got {direction!r}"
            )
        t_arr = _validate_int_1d(target_ids, f"incidences[{idx}].target_ids")
        p_arr = _validate_int_1d(peer_ids, f"incidences[{idx}].peer_ids")
        e_arr = _validate_real_1d(edge_times, f"incidences[{idx}].edge_times")
        if not (t_arr.size == p_arr.size == e_arr.size):
            raise SchemaError(
                f"incidences[{idx}] arrays must have equal length, got "
                f"target_ids={t_arr.size}, peer_ids={p_arr.size}, edge_times={e_arr.size}"
            )
        validated_incidences.append((direction, t_arr, p_arr, e_arr))

    n = ids_arr.size
    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    unique_ids, inv = np.unique(ids_arr, return_inverse=True)
    u_size = unique_ids.size

    in_chunks: list[tuple[np.ndarray, np.ndarray]] = []
    out_chunks: list[tuple[np.ndarray, np.ndarray]] = []

    for direction, t_arr, p_arr, e_arr in validated_incidences:
        if t_arr.size == 0:
            continue
        time_mask = _time_le_cutoff(e_arr, cutoff_val)
        if not np.any(time_mask):
            continue
        t_valid = t_arr[time_mask]
        p_valid = p_arr[time_mask]
        edge_idx, local_targets = _match_targets(unique_ids, t_valid)
        if edge_idx.size == 0:
            continue
        matched_peers = p_valid[edge_idx]
        if direction == "in":
            in_chunks.append((local_targets, matched_peers))
        else:
            out_chunks.append((local_targets, matched_peers))

    in_edges, in_peers = _count_direction(u_size, in_chunks)
    out_edges, out_peers = _count_direction(u_size, out_chunks)

    counts = np.column_stack((in_edges, out_edges, in_peers, out_peers))
    unique_feats = np.log1p(counts.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(unique_feats[inv], dtype=np.float32)


def assemble(
    arm: str,
    ids: Any,
    raw: Any = None,
    z_ids: Any = None,
    z: Any = None,
    stats: Any = None,
    task: str | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Assemble contiguous finite float32 feature matrix for arms X, Z, XZ, XN, or XS."""
    if not isinstance(arm, str) or arm not in VALID_ARMS:
        raise SchemaError(f"arm must be one of {VALID_ARMS}, got {arm!r}")

    ids_arr = _validate_int_1d(ids, "ids")
    if ids_arr.size > 1 and np.unique(ids_arr).size != ids_arr.size:
        raise SchemaError("ids contains duplicate target IDs")
    n = ids_arr.size

    if arm == "X":
        return _validate_matrix_2d(raw, "raw", expected_rows=n)

    if arm == "Z":
        return _validate_z_join(ids_arr, z_ids, z)

    raw_arr = _validate_matrix_2d(raw, "raw", expected_rows=n)

    if arm == "XZ":
        z_arr = _validate_z_join(ids_arr, z_ids, z)
        out = np.ascontiguousarray(np.concatenate((raw_arr, z_arr), axis=1), dtype=np.float32)
    elif arm == "XN":
        noise_arr = noise(ids_arr, task, seed)
        out = np.ascontiguousarray(np.concatenate((raw_arr, noise_arr), axis=1), dtype=np.float32)
    else:
        stats_arr = _validate_matrix_2d(stats, "stats", expected_rows=n)
        out = np.ascontiguousarray(np.concatenate((raw_arr, stats_arr), axis=1), dtype=np.float32)

    if not np.all(np.isfinite(out)):
        raise SchemaError("assembled matrix contains non-finite values")
    return out


def extract(model: Any, x: Any, edges: Any, task: str, positions: Any):
    """Extract finite penultimate embeddings for positions from model.encode_nodes(x, edges)[task]."""
    import torch

    if not isinstance(task, str) or not task:
        raise SchemaError(f"task must be a non-empty string, got {task!r}")
    if model is None or not callable(getattr(model, "encode_nodes", None)):
        raise SchemaError("model must provide a callable encode_nodes(x, edges) method")

    if isinstance(positions, torch.Tensor):
        if positions.ndim != 1:
            raise SchemaError(f"positions must be 1D, got ndim={positions.ndim}")
        if positions.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise SchemaError(f"positions tensor must have integer dtype, got {positions.dtype}")
        pos_long = positions.detach().to(dtype=torch.long)
    else:
        pos_np = _validate_int_1d(positions, "positions")
        if pos_np.dtype == np.uint64:
            raise SchemaError("positions contains values outside int64 index range")
        pos_long = torch.from_numpy(pos_np.copy()).to(dtype=torch.long)

    if isinstance(model, torch.nn.Module):
        prev_states: list[tuple[Any, bool]] | None = [(m, m.training) for m in model.modules()]
        was_training = model.training
        model.eval()
    elif callable(getattr(model, "eval", None)):
        prev_states = None
        was_training = bool(getattr(model, "training", False))
        model.eval()
    else:
        raise SchemaError("model must be a torch.nn.Module or provide eval()")

    try:
        with torch.no_grad():
            encoded = model.encode_nodes(x, edges)
            if not isinstance(encoded, Mapping):
                raise SchemaError(
                    "model.encode_nodes(x, edges) must return a mapping of node types to Tensors"
                )
            if task not in encoded:
                raise SchemaError(
                    f"task {task!r} not found in encode_nodes output keys {tuple(encoded.keys())!r}"
                )
            emb = encoded[task]
            if not isinstance(emb, torch.Tensor):
                raise SchemaError(f"encode_nodes(x, edges)[{task!r}] must be a torch.Tensor")
            if emb.ndim != 2 or emb.shape[1] < 1:
                raise SchemaError(
                    f"embeddings must be a 2D Tensor with >=1 column, got shape {tuple(emb.shape)}"
                )
            if not emb.is_floating_point():
                raise SchemaError(f"embeddings must have floating dtype, got {emb.dtype}")

            pos_dev = pos_long.to(device=emb.device)
            if pos_dev.numel() > 0:
                min_pos = int(pos_dev.min().item())
                max_pos = int(pos_dev.max().item())
                if min_pos < 0 or max_pos >= emb.shape[0]:
                    raise SchemaError(
                        f"positions out of bounds for {emb.shape[0]} nodes "
                        f"(min={min_pos}, max={max_pos})"
                    )

            selected = emb[pos_dev].detach().contiguous()
            if selected.numel() > 0 and not bool(torch.isfinite(selected).all().item()):
                raise SchemaError("extracted embeddings contain non-finite values")
            return selected
    finally:
        if prev_states is not None:
            for module, module_was_training in prev_states:
                module.train(module_was_training)
        elif callable(getattr(model, "train", None)):
            model.train(was_training)
