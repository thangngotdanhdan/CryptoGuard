"""Milestone 4.4.4 paired AP contrasts, Brier-augmented metrics, and private validation subgroups."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import hgt_study
import numpy as np
from sklearn.metrics import average_precision_score

FAMILIES: tuple[str, ...] = ("GS", "HGT")
TASKS: tuple[str, ...] = ("T1", "A1")
CONDITIONS: tuple[str, ...] = ("C0_BASE", "C1_DSE", "C2_NOISE")
CODES: tuple[str, ...] = tuple(
    f"{fam}_{task}_{cond}" for fam in FAMILIES for task in TASKS for cond in CONDITIONS
)
SEEDS: tuple[int, ...] = (42, 123, 2024)
PAIRED_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("C1-C0", "C1_DSE", "C0_BASE"),
    ("C1-C2", "C1_DSE", "C2_NOISE"),
    ("C2-C0", "C2_NOISE", "C0_BASE"),
)

MAX_ALLOWED_STEP: int = 34
TRAIN_STEPS: tuple[int, ...] = tuple(range(1, 30))
VAL_STEPS: tuple[int, ...] = (30, 31, 32, 33, 34)

REL_TX_SPENDS_TO_TX: tuple[str, str, str] = ("transaction", "spends_to", "transaction")
REL_TX_REV_SPENDS_TO_TX: tuple[str, str, str] = ("transaction", "rev_spends_to", "transaction")
REL_ADDR_INPUT_TO_TX: tuple[str, str, str] = ("address", "input_to", "transaction")
REL_TX_REV_INPUT_TO_ADDR: tuple[str, str, str] = ("transaction", "rev_input_to", "address")
REL_TX_OUTPUT_TO_ADDR: tuple[str, str, str] = ("transaction", "output_to", "address")
REL_ADDR_REV_OUTPUT_TO_TX: tuple[str, str, str] = ("address", "rev_output_to", "transaction")

BIPARTITE_RELATIONS: tuple[tuple[str, str, str], ...] = (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_REV_INPUT_TO_ADDR,
    REL_TX_OUTPUT_TO_ADDR,
    REL_ADDR_REV_OUTPUT_TO_TX,
)
HETERO_RELATIONS: tuple[tuple[str, str, str], ...] = (
    REL_TX_SPENDS_TO_TX,
    REL_TX_REV_SPENDS_TO_TX,
    *BIPARTITE_RELATIONS,
)
_BIPARTITE_SET = frozenset(BIPARTITE_RELATIONS)

SMALL_GROUP_MIN_N: int = 25
SMALL_GROUP_MIN_POS: int = 5
SMALL_GROUP_MIN_NEG: int = 5


def _is_strict_int(val: Any) -> bool:
    return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))


def _is_strict_true(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_)) and bool(val) is True


class InvalidRecord(ValueError):
    """The supplied run record cannot contribute to a paired estimate."""


def _parse_finite_float(val: Any, field: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise InvalidRecord(f"{field} must be a real finite number, got {val!r}")
    if isinstance(val, (complex, np.complexfloating)):
        raise InvalidRecord(f"{field} must be real, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise InvalidRecord(f"{field} must be finite, got {val!r}")
    return fval


def metrics(y: Any, probs: Any) -> dict[str, Any]:
    """Compute hgt_study.metrics plus Brier score on validated binary labels and probabilities."""
    y_arr = np.asarray(y)
    p_arr = np.asarray(probs)
    if np.issubdtype(y_arr.dtype, np.bool_):
        raise InvalidRecord("y must not have boolean dtype")
    if np.issubdtype(p_arr.dtype, np.bool_):
        raise InvalidRecord("probs must not have boolean dtype")
    out = dict(hgt_study.metrics(y_arr, p_arr))
    y_f64 = y_arr.astype(np.float64, copy=False)
    p_f64 = p_arr.astype(np.float64, copy=False)
    out["brier"] = float(np.mean((p_f64 - y_f64) ** 2))
    return out


def _contrast_summary(
    *,
    name: str,
    kind: str,
    family: str,
    task: str,
    contrast: str,
    lhs: str,
    rhs: str,
    diffs_list: list[float],
) -> dict[str, Any]:
    arr = np.asarray(diffs_list, dtype=np.float64)
    return {
        "name": name,
        "kind": kind,
        "family": family,
        "task": task,
        "contrast": contrast,
        "lhs": lhs,
        "rhs": rhs,
        "seeds": list(SEEDS),
        "diffs": {seed: d for seed, d in zip(SEEDS, diffs_list, strict=True)},
        "n_seeds": len(SEEDS),
        "strict_wins": int(sum(1 for d in diffs_list if d > 0.0)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
    }


def contrasts(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute 12 paired validation AP contrasts plus 2 HGT-GS interactions, failing closed."""
    if isinstance(rows, (str, bytes, Mapping)):
        raise InvalidRecord("rows must be a sequence or iterable of row dicts")
    try:
        row_list = list(rows)
    except TypeError as exc:
        raise InvalidRecord("rows must be iterable") from exc

    expected_codes = set(CODES)
    expected_seeds = set(SEEDS)
    table: dict[tuple[str, int], float] = {}

    for idx, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            raise InvalidRecord(f"Row {idx} must be a mapping")
        for key in ("code", "seed", "ap", "verified"):
            if key not in row:
                raise InvalidRecord(f"Row {idx} missing required key {key!r}")

        code = row["code"]
        if not isinstance(code, str) or code not in expected_codes:
            raise InvalidRecord(f"Row {idx} has invalid code {code!r}")

        seed_raw = row["seed"]
        if not _is_strict_int(seed_raw):
            raise InvalidRecord(f"Row {idx} has non-integer seed {seed_raw!r}")
        seed = int(seed_raw)
        if seed not in expected_seeds:
            raise InvalidRecord(f"Row {idx} has invalid seed {seed!r}")

        if not _is_strict_true(row["verified"]):
            raise InvalidRecord(f"Row ({code}, {seed}) is unverified: {row['verified']!r}")

        ap = _parse_finite_float(row["ap"], f"ap for ({code}, {seed})")
        cell = (code, seed)
        if cell in table:
            raise InvalidRecord(f"Duplicate row for {cell!r}")
        table[cell] = ap

    expected_cells = {(code, seed) for code in CODES for seed in SEEDS}
    missing = sorted(expected_cells - table.keys())
    if missing:
        raise InvalidRecord(f"Incomplete rows; missing {len(missing)} cell(s), e.g. {missing[:3]}")

    out: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for task in TASKS:
            for label, lhs_cond, rhs_cond in PAIRED_CONDITIONS:
                lhs = f"{fam}_{task}_{lhs_cond}"
                rhs = f"{fam}_{task}_{rhs_cond}"
                diffs = [float(table[(lhs, s)] - table[(rhs, s)]) for s in SEEDS]
                out.append(
                    _contrast_summary(
                        name=f"{lhs} - {rhs}",
                        kind="paired",
                        family=fam,
                        task=task,
                        contrast=label,
                        lhs=lhs,
                        rhs=rhs,
                        diffs_list=diffs,
                    )
                )

    for task in TASKS:
        hgt_c1 = f"HGT_{task}_C1_DSE"
        hgt_c0 = f"HGT_{task}_C0_BASE"
        gs_c1 = f"GS_{task}_C1_DSE"
        gs_c0 = f"GS_{task}_C0_BASE"
        diffs = [
            float(
                (table[(hgt_c1, s)] - table[(hgt_c0, s)]) - (table[(gs_c1, s)] - table[(gs_c0, s)])
            )
            for s in SEEDS
        ]
        out.append(
            _contrast_summary(
                name=f"HGT_{task}(C1-C0) - GS_{task}(C1-C0)",
                kind="interaction",
                family="HGT-GS",
                task=task,
                contrast="HGT(C1-C0)-GS(C1-C0)",
                lhs=f"{hgt_c1} - {hgt_c0}",
                rhs=f"{gs_c1} - {gs_c0}",
                diffs_list=diffs,
            )
        )

    return out


def _ctx_task_arrays(ctx: Any, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if kind == "transaction":
        steps = np.asarray(ctx.tx_steps)
        y = np.asarray(ctx.y_tx)
        val_mask = np.asarray(ctx.tx_val_labeled)
    elif kind == "address":
        steps = np.asarray(ctx.addr_first_step)
        y = np.asarray(ctx.y_addr)
        val_mask = np.asarray(ctx.addr_val_labeled)
    else:
        raise InvalidRecord(f"Unsupported kind: {kind!r}; expected 'transaction' or 'address'")
    addr_first = np.asarray(ctx.addr_first_step)

    if (
        steps.ndim != 1
        or np.issubdtype(steps.dtype, np.bool_)
        or not np.issubdtype(steps.dtype, np.integer)
    ):
        raise InvalidRecord(f"Step array for {kind!r} must be a 1D integer array")
    if (
        addr_first.ndim != 1
        or np.issubdtype(addr_first.dtype, np.bool_)
        or not np.issubdtype(addr_first.dtype, np.integer)
    ):
        raise InvalidRecord("ctx.addr_first_step must be a 1D integer array")
    if y.ndim != 1 or y.shape != steps.shape:
        raise InvalidRecord(f"Label array for {kind!r} must be 1D with same length as steps")
    if (
        val_mask.ndim != 1
        or val_mask.shape != steps.shape
        or not np.issubdtype(val_mask.dtype, np.bool_)
    ):
        raise InvalidRecord(f"Validation mask for {kind!r} must be 1D boolean matching steps")
    return steps, y, val_mask, addr_first


def _validate_store_no_post_34(ctx: Any) -> Any:
    store = ctx.store
    max_step = getattr(store, "max_time_step", None)
    if not _is_strict_int(max_step) or int(max_step) < 1 or int(max_step) > MAX_ALLOWED_STEP:
        raise InvalidRecord(
            f"store.max_time_step must be an integer in [1, {MAX_ALLOWED_STEP}], got {max_step!r}"
        )
    max_step_int = int(max_step)

    tx_steps_ctx = np.asarray(ctx.tx_steps)
    addr_fs_ctx = np.asarray(ctx.addr_first_step)
    nfs_map = store.node_first_step_by_type
    for nt, ctx_arr in (("transaction", tx_steps_ctx), ("address", addr_fs_ctx)):
        if nt not in nfs_map:
            raise InvalidRecord(f"store.node_first_step_by_type missing {nt!r}")
        store_arr = np.asarray(nfs_map[nt])
        if store_arr.shape != ctx_arr.shape:
            raise InvalidRecord(f"store node_first_step shape mismatch for {nt!r}")
        le_ctx = ctx_arr <= MAX_ALLOWED_STEP
        le_store = store_arr <= MAX_ALLOWED_STEP
        if not np.array_equal(le_ctx, le_store) or not np.array_equal(
            ctx_arr[le_ctx], store_arr[le_store]
        ):
            raise InvalidRecord(
                f"store node_first_step disagrees with ctx for {nt!r} in steps <= 34"
            )

    for etype, csr in store.relations.items():
        edge_ts = np.asarray(csr.edge_ts)
        if edge_ts.size == 0:
            continue
        ts_min = int(np.min(edge_ts))
        ts_max = int(np.max(edge_ts))
        if ts_min < 1 or ts_max > max_step_int or ts_max > MAX_ALLOWED_STEP:
            raise InvalidRecord(
                f"Relation {etype!r} has edge timestamp outside [1, {max_step_int}]: "
                f"[{ts_min}, {ts_max}]"
            )
        src_fs = np.asarray(nfs_map[etype[0]])
        dst_fs = np.asarray(nfs_map[etype[2]])
        src_nodes = np.asarray(csr.src_neighbors)
        if int(np.max(src_fs[src_nodes])) > MAX_ALLOWED_STEP:
            raise InvalidRecord(f"Relation {etype!r} includes source node active after step 34")
        indptr = np.asarray(csr.indptr)
        active_dst = np.flatnonzero(np.diff(indptr) > 0)
        if active_dst.size > 0 and int(np.max(dst_fs[active_dst])) > MAX_ALLOWED_STEP:
            raise InvalidRecord(
                f"Relation {etype!r} includes destination node active after step 34"
            )

    return store


def _validate_val_cohort(
    steps: np.ndarray,
    y: np.ndarray,
    val_mask: np.ndarray,
    ids: Any,
    probs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected_ids = np.flatnonzero(val_mask).astype(np.int64)
    if expected_ids.size == 0:
        raise InvalidRecord("Validation cohort is empty")

    expected_steps = steps[expected_ids]
    if np.any((expected_steps < VAL_STEPS[0]) | (expected_steps > VAL_STEPS[-1])):
        raise InvalidRecord("Validation cohort contains nodes outside steps 30..34")

    ids_arr = np.asarray(ids)
    if (
        ids_arr.ndim != 1
        or np.issubdtype(ids_arr.dtype, np.bool_)
        or not np.issubdtype(ids_arr.dtype, np.integer)
    ):
        raise InvalidRecord("ids must be a 1D integer array")
    ids_i64 = ids_arr.astype(np.int64, copy=False)
    if not np.array_equal(ids_i64, expected_ids):
        raise InvalidRecord("ids must match the exact ordered validation cohort")

    if np.issubdtype(y.dtype, np.bool_) or not (
        np.issubdtype(y.dtype, np.integer) or np.issubdtype(y.dtype, np.floating)
    ):
        raise InvalidRecord("Labels must have numeric non-boolean dtype")
    y_val_raw = y[ids_i64]
    if not np.all(np.isfinite(y_val_raw)) or not np.all((y_val_raw == 0) | (y_val_raw == 1)):
        raise InvalidRecord("Ordered validation labels must all be binary 0 or 1")
    y_val = y_val_raw.astype(np.int64, copy=False)

    p_arr = np.asarray(probs)
    if p_arr.ndim != 1 or p_arr.size != ids_i64.size:
        raise InvalidRecord("probs must be a 1D array with same length as ids")
    if np.issubdtype(p_arr.dtype, np.bool_) or not (
        np.issubdtype(p_arr.dtype, np.floating) or np.issubdtype(p_arr.dtype, np.integer)
    ):
        raise InvalidRecord("probs must have numeric non-boolean dtype")
    if not np.issubdtype(p_arr.dtype, np.floating):
        p_arr = p_arr.astype(np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise InvalidRecord("probs must be finite")
    if not np.all((p_arr >= 0.0) & (p_arr <= 1.0)):
        raise InvalidRecord("probs must be within [0, 1]")

    return ids_i64, expected_steps.astype(np.int64, copy=False), y_val, p_arr


def _call_bank_raw(bank: Any, kind: str, c: int, step_ids: np.ndarray) -> np.ndarray:
    if c < 1 or c > MAX_ALLOWED_STEP:
        raise InvalidRecord(f"Cutoff {c} outside allowed range [1, {MAX_ALLOWED_STEP}]")
    raw_fn = getattr(bank, "raw", None)
    if not callable(raw_fn):
        raise InvalidRecord("bank.raw must be callable")
    raw = np.asarray(raw_fn(kind, int(c), step_ids))
    if raw.ndim != 2 or raw.shape != (step_ids.size, 6):
        raise InvalidRecord(
            f"bank.raw({kind!r}, {c}, ...) returned shape {raw.shape}, "
            f"expected ({step_ids.size}, 6)"
        )
    if np.issubdtype(raw.dtype, np.bool_) or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise InvalidRecord("bank.raw must return numeric non-boolean values")
    raw_f64 = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(raw_f64)) or np.any(raw_f64 < 0.0):
        raise InvalidRecord("bank.raw must return finite non-negative values")
    return raw_f64


def _eligible_neighbors_and_ts(
    csr: Any,
    dst_node: int,
    cutoff: int,
    src_first_step: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lo = int(csr.indptr[dst_node])
    hi = int(csr.indptr[dst_node + 1])
    if lo == hi:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
    ts_slice = csr.edge_ts[lo:hi]
    if ts_slice[0] > cutoff:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
    if ts_slice[-1] <= cutoff:
        cand = csr.src_neighbors[lo:hi]
        ts = ts_slice
    else:
        end_rel = int(np.searchsorted(ts_slice, cutoff, side="right"))
        if end_rel == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
        cand = csr.src_neighbors[lo : lo + end_rel]
        ts = ts_slice[:end_rel]
    if not getattr(csr, "causal_endpoints_verified", False):
        keep = (src_first_step[cand] > 0) & (src_first_step[cand] <= cutoff)
        if not np.all(keep):
            cand = cand[keep]
            ts = ts[keep]
    return cand, ts


def _bipartite_in_counts(
    csrs: list[tuple[Any, np.ndarray]],
    dst_node: int,
    cutoff: int,
) -> tuple[int, int]:
    n_before = 0
    n_at = 0
    for csr, src_fs in csrs:
        lo = int(csr.indptr[dst_node])
        hi = int(csr.indptr[dst_node + 1])
        if lo == hi:
            continue
        ts_slice = csr.edge_ts[lo:hi]
        if ts_slice[0] > cutoff:
            continue
        if ts_slice[-1] <= cutoff:
            end_rel = hi - lo
        else:
            end_rel = int(np.searchsorted(ts_slice, cutoff, side="right"))
            if end_rel == 0:
                continue
        if getattr(csr, "causal_endpoints_verified", False):
            lt_rel = int(np.searchsorted(ts_slice[:end_rel], cutoff, side="left"))
            n_before += lt_rel
            n_at += end_rel - lt_rel
        else:
            cand = csr.src_neighbors[lo : lo + end_rel]
            ts_sub = ts_slice[:end_rel]
            keep = (src_fs[cand] > 0) & (src_fs[cand] <= cutoff)
            ts_ok = ts_sub[keep]
            before_k = int(np.sum(ts_ok < cutoff))
            n_before += before_k
            n_at += int(ts_ok.size - before_k)
    return n_before, n_at


def _get_bip_counts(
    cache: dict[tuple[str, int], tuple[int, int]],
    bip_rels_by_dst: dict[str, list[tuple[Any, np.ndarray]]],
    nt: str,
    node: int,
    cutoff: int,
) -> tuple[int, int]:
    key = (nt, node)
    cached = cache.get(key)
    if cached is not None:
        return cached
    res = _bipartite_in_counts(bip_rels_by_dst[nt], node, cutoff)
    cache[key] = res
    return res


def _get_tx_inputs(
    cache: dict[int, np.ndarray],
    csr_input_to: Any,
    tx_node: int,
    cutoff: int,
    addr_fs: np.ndarray,
) -> np.ndarray:
    cached = cache.get(tx_node)
    if cached is not None:
        return cached
    if csr_input_to is None:
        arr = np.empty(0, dtype=np.int32)
    else:
        arr, _ = _eligible_neighbors_and_ts(csr_input_to, tx_node, cutoff, addr_fs)
    cache[tx_node] = arr
    return arr


def _bipartite_context_and_reuse(
    store: Any,
    kind: str,
    val_ids: np.ndarray,
    val_steps: np.ndarray,
    addr_first: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nfs = {
        "transaction": np.asarray(store.node_first_step_by_type["transaction"]),
        "address": np.asarray(store.node_first_step_by_type["address"]),
    }

    in_rels_by_dst: dict[str, list[tuple[tuple[str, str, str], Any, np.ndarray]]] = {
        "transaction": [],
        "address": [],
    }
    bip_rels_by_dst: dict[str, list[tuple[Any, np.ndarray]]] = {
        "transaction": [],
        "address": [],
    }
    for etype in HETERO_RELATIONS:
        csr = store.relations.get(etype)
        if csr is None:
            continue
        src_fs = nfs[etype[0]]
        in_rels_by_dst[etype[2]].append((etype, csr, src_fs))
        if etype in _BIPARTITE_SET:
            bip_rels_by_dst[etype[2]].append((csr, src_fs))

    csr_input_to = store.relations.get(REL_ADDR_INPUT_TO_TX)
    csr_rev_output_to = store.relations.get(REL_ADDR_REV_OUTPUT_TO_TX)
    csr_output_to = store.relations.get(REL_TX_OUTPUT_TO_ADDR)
    csr_rev_input_to = store.relations.get(REL_TX_REV_INPUT_TO_ADDR)

    n_val = val_ids.size
    n_before = np.zeros(n_val, dtype=np.int64)
    n_at = np.zeros(n_val, dtype=np.int64)
    has_adj = np.zeros(n_val, dtype=bool)
    reused_frac = np.full(n_val, np.nan, dtype=np.float64)

    for c in VAL_STEPS:
        pos = np.flatnonzero(val_steps == c)
        if pos.size == 0:
            continue
        bip_cache: dict[tuple[str, int], tuple[int, int]] = {}
        tx_inputs_cache: dict[int, np.ndarray] = {}

        for idx_i in pos.tolist():
            u = int(val_ids[idx_i])

            # 1) Exact 2-hop received bipartite relation context edges: before (< c) vs at (== c)
            b_u, a_u = _get_bip_counts(bip_cache, bip_rels_by_dst, kind, u, c)
            if kind == "address" and b_u > 0:
                raise InvalidRecord(
                    f"First-appearance address {u} at step {c} has {b_u} incident bipartite "
                    "edge(s) before its first appearance"
                )

            n1_tx: set[int] = set()
            n1_addr: set[int] = set()
            for etype, csr, src_fs in in_rels_by_dst[kind]:
                cand, _ = _eligible_neighbors_and_ts(csr, u, c, src_fs)
                if cand.size == 0:
                    continue
                if etype[0] == "transaction":
                    n1_tx.update(cand.tolist())
                else:
                    n1_addr.update(cand.tolist())
            if kind == "transaction":
                n1_tx.discard(u)
            else:
                n1_addr.discard(u)

            for t_nb in n1_tx:
                bt, at = _get_bip_counts(bip_cache, bip_rels_by_dst, "transaction", t_nb, c)
                b_u += bt
                a_u += at
            for a_nb in n1_addr:
                ba, aa = _get_bip_counts(bip_cache, bip_rels_by_dst, "address", a_nb, c)
                b_u += ba
                a_u += aa

            n_before[idx_i] = b_u
            n_at[idx_i] = a_u

            # 2) Fraction adjacent addresses reused before c (co-inputs of incident tx for address)
            adj_addrs: set[int] = set()
            if kind == "transaction":
                if csr_input_to is not None:
                    c_in, _ = _eligible_neighbors_and_ts(csr_input_to, u, c, nfs["address"])
                    adj_addrs.update(c_in.tolist())
                if csr_rev_output_to is not None:
                    c_out, _ = _eligible_neighbors_and_ts(csr_rev_output_to, u, c, nfs["address"])
                    adj_addrs.update(c_out.tolist())
            else:
                inc_txs: set[int] = set()
                if csr_output_to is not None:
                    t_out, _ = _eligible_neighbors_and_ts(csr_output_to, u, c, nfs["transaction"])
                    inc_txs.update(t_out.tolist())
                if csr_rev_input_to is not None:
                    t_in, _ = _eligible_neighbors_and_ts(csr_rev_input_to, u, c, nfs["transaction"])
                    inc_txs.update(t_in.tolist())
                for tx_nb in inc_txs:
                    c_in = _get_tx_inputs(tx_inputs_cache, csr_input_to, tx_nb, c, nfs["address"])
                    if c_in.size > 0:
                        adj_addrs.update(c_in.tolist())
                # First-appearance address: exclude self (own reuse is structurally impossible)
                adj_addrs.discard(u)

            if adj_addrs:
                has_adj[idx_i] = True
                n_reused = sum(1 for a in adj_addrs if 0 < int(addr_first[a]) < c)
                reused_frac[idx_i] = float(n_reused / len(adj_addrs))

    return n_before, n_at, has_adj, reused_frac


def _make_subgroup(
    *,
    kind: str,
    family: str,
    group: str,
    y_val: np.ndarray,
    p_arr: np.ndarray,
    mask: np.ndarray,
    **extra: Any,
) -> dict[str, Any]:
    n = int(np.sum(mask))
    if n == 0:
        n_pos = 0
        n_neg = 0
        ap: float | None = None
    else:
        y_sub = y_val[mask]
        n_pos = int(np.sum(y_sub == 1))
        n_neg = n - n_pos
        if n_pos == 0 or n_pos == n:
            ap = None
        else:
            ap = float(average_precision_score(y_sub, p_arr[mask]))
    rec: dict[str, Any] = {
        "kind": kind,
        "family": family,
        "group": group,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "ap": ap,
        "private_only": True,
        "public_release_allowed": False,
        "small_group": bool(
            n < SMALL_GROUP_MIN_N or n_pos < SMALL_GROUP_MIN_POS or n_neg < SMALL_GROUP_MIN_NEG
        ),
    }
    rec.update(extra)
    return rec


def _degree_masks(deg: np.ndarray) -> tuple[tuple[str, np.ndarray], ...]:
    return (
        ("0", deg == 0.0),
        ("1", (deg > 0.0) & (deg <= 1.0)),
        ("2-4", (deg > 1.0) & (deg <= 4.0)),
        ("5-15", (deg > 4.0) & (deg <= 15.0)),
        ("16+", deg > 15.0),
    )


def groups(ctx: Any, bank: Any, kind: str, ids: Any, probs: Any) -> list[dict[str, Any]]:
    """Compute private validation subgroup diagnostics for the exact ordered validation cohort."""
    steps, y, val_mask, addr_first = _ctx_task_arrays(ctx, kind)
    store = _validate_store_no_post_34(ctx)
    val_ids, val_steps, y_val, p_arr = _validate_val_cohort(steps, y, val_mask, ids, probs)

    # Validation DSE raw features strictly at each node's own step 30..34
    val_raw = np.empty((val_ids.size, 6), dtype=np.float64)
    for c in VAL_STEPS:
        sel = val_steps == c
        if np.any(sel):
            val_raw[sel] = _call_bank_raw(bank, kind, c, val_ids[sel])

    # Pooled training first-appearance 3-hop in+out raw quartiles (steps 1..29, incl unknown)
    train_3hop_parts: list[np.ndarray] = []
    for c in TRAIN_STEPS:
        tr_ids = np.flatnonzero(steps == c).astype(np.int64)
        if tr_ids.size > 0:
            r_tr = _call_bank_raw(bank, kind, c, tr_ids)
            train_3hop_parts.append(r_tr[:, 2] + r_tr[:, 5])
    if not train_3hop_parts:
        raise InvalidRecord(f"No training first-appearance nodes in steps 1..29 for kind={kind!r}")
    train_3hop = np.concatenate(train_3hop_parts)
    q1, q2, q3 = (
        float(x) for x in np.quantile(train_3hop, [0.25, 0.50, 0.75], method="inverted_cdf")
    )

    in1 = val_raw[:, 0]
    out1 = val_raw[:, 3]
    deg_sum = in1 + out1
    val_3hop = val_raw[:, 2] + val_raw[:, 5]

    n_before, n_at, has_adj, reused_frac = _bipartite_context_and_reuse(
        store, kind, val_ids, val_steps, addr_first
    )

    out: list[dict[str, Any]] = []

    # 1) Own step 30..34 (always includes 33)
    for c in VAL_STEPS:
        out.append(
            _make_subgroup(
                kind=kind,
                family="step",
                group=str(c),
                y_val=y_val,
                p_arr=p_arr,
                mask=(val_steps == c),
                step=c,
            )
        )

    # 2) Directed DSE in-degree and out-degree bins
    for gname, mask in _degree_masks(in1):
        out.append(
            _make_subgroup(
                kind=kind,
                family="dse_in_degree",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
            )
        )
    for gname, mask in _degree_masks(out1):
        out.append(
            _make_subgroup(
                kind=kind,
                family="dse_out_degree",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
            )
        )

    # 3) Directed DSE degree sum (low 0..4 / high 5+) and isolates
    for gname, mask in (("low_0_4", deg_sum <= 4.0), ("high_5+", deg_sum > 4.0)):
        out.append(
            _make_subgroup(
                kind=kind,
                family="dse_degree_sum",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
            )
        )
    for gname, mask in (("isolate", deg_sum == 0.0), ("non_isolate", deg_sum > 0.0)):
        out.append(
            _make_subgroup(
                kind=kind,
                family="dse_isolate",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
            )
        )

    # 4) 3-hop in+out raw quartiles (inverted_cdf on pooled first-appearance train incl unknown)
    cutpoints = [q1, q2, q3]
    q_masks = (
        ("Q1", val_3hop <= q1),
        ("Q2", (val_3hop > q1) & (val_3hop <= q2)),
        ("Q3", (val_3hop > q2) & (val_3hop <= q3)),
        ("Q4", val_3hop > q3),
    )
    for gname, mask in q_masks:
        out.append(
            _make_subgroup(
                kind=kind,
                family="dse_3hop_quartile",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
                cutpoints=list(cutpoints),
                quantile_method="inverted_cdf",
            )
        )

    # 5) Received bipartite relation context edges before vs at cutoff
    timing_masks = (
        ("none", (n_before == 0) & (n_at == 0)),
        ("at_only", (n_before == 0) & (n_at > 0)),
        ("before_only", (n_before > 0) & (n_at == 0)),
        ("before_and_at", (n_before > 0) & (n_at > 0)),
    )
    for gname, mask in timing_masks:
        b_tot = int(np.sum(n_before[mask]))
        a_tot = int(np.sum(n_at[mask]))
        e_tot = b_tot + a_tot
        out.append(
            _make_subgroup(
                kind=kind,
                family="bipartite_context_timing",
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
                edges_before_total=b_tot,
                edges_at_total=a_tot,
                edges_before_share=float(b_tot / e_tot) if e_tot > 0 else None,
            )
        )

    # 6) Fraction adjacent addresses reused before c (co-input addresses for address targets)
    reuse_family = "adjacent_addr_reuse" if kind == "transaction" else "co_input_addr_reuse"
    reuse_scope = (
        "adjacent_addresses" if kind == "transaction" else "co_input_addresses_of_incident_tx"
    )
    own_impossible = kind == "address"
    reuse_masks = (
        ("none", ~has_adj),
        ("0", has_adj & (reused_frac == 0.0)),
        ("(0,0.5]", has_adj & (reused_frac > 0.0) & (reused_frac <= 0.5)),
        ("(0.5,1)", has_adj & (reused_frac > 0.5) & (reused_frac < 1.0)),
        ("1", has_adj & (reused_frac == 1.0)),
    )
    for gname, mask in reuse_masks:
        valid_f = mask & has_adj
        mean_f = float(np.mean(reused_frac[valid_f])) if np.any(valid_f) else None
        out.append(
            _make_subgroup(
                kind=kind,
                family=reuse_family,
                group=gname,
                y_val=y_val,
                p_arr=p_arr,
                mask=mask,
                reuse_scope=reuse_scope,
                own_reuse_structurally_impossible=own_impossible,
                mean_reused_fraction=mean_f,
            )
        )

    # 7) Explicitly distinguish own reuse as structurally impossible for first-appearance address
    if kind == "address":
        out.append(
            _make_subgroup(
                kind=kind,
                family="own_addr_reuse",
                group="reused_before_c",
                y_val=y_val,
                p_arr=p_arr,
                mask=np.zeros(val_ids.size, dtype=bool),
                structurally_impossible=True,
                own_reuse_structurally_impossible=True,
            )
        )
        out.append(
            _make_subgroup(
                kind=kind,
                family="own_addr_reuse",
                group="first_appearance_only",
                y_val=y_val,
                p_arr=p_arr,
                mask=np.ones(val_ids.size, dtype=bool),
                structurally_impossible=False,
                own_reuse_structurally_impossible=True,
            )
        )

    return out
