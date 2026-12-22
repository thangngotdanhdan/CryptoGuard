import numpy as np
import torch

_NODE_TYPES = ("transaction", "address")


def _task_arrays(ctx, spec):
    if spec.task == "transaction":
        return ctx.tx_steps, ctx.y_tx, ctx.tx_val_labeled
    if spec.task == "address":
        return ctx.addr_first_step, ctx.y_addr, ctx.addr_val_labeled
    raise ValueError(f"Unsupported task: {spec.task}")


def _model_dtype(model, dev):
    dtypes = {t.dtype for t in (*model.parameters(), *model.buffers()) if t.is_floating_point()}
    if not dtypes:
        dtype = torch.float32
    elif len(dtypes) == 1:
        dtype = next(iter(dtypes))
    else:
        raise ValueError(f"Mixed model floating dtypes: {sorted(map(str, dtypes))}")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Unsupported model dtype: {dtype}")
    if dtype == torch.float64 and dev.type != "cpu":
        raise ValueError("FP64 scan is only supported on CPU")
    return dtype


def _validate_raw_edges(raw_edges, relations, n_nodes):
    if set(raw_edges.keys()) != set(relations):
        raise ValueError("Materialized edge_index_dict keys do not match spec.relations")
    out = {}
    for et in relations:
        src_t, _, dst_t = et
        ei = np.asarray(raw_edges[et])
        if ei.ndim != 2 or ei.shape[0] != 2:
            raise ValueError(f"Edge array for {et} must have shape (2, E), got {ei.shape}")
        if np.issubdtype(ei.dtype, np.bool_) or not np.issubdtype(ei.dtype, np.integer):
            raise TypeError(f"Edge array for {et} must have integer dtype, got {ei.dtype}")
        ei = ei.astype(np.int64, copy=False)
        if ei.shape[1] > 0:
            if np.any(ei[0] < 0) or np.any(ei[0] >= n_nodes[src_t]):
                raise ValueError(f"Source indices out of bounds for {et}")
            if np.any(ei[1] < 0) or np.any(ei[1] >= n_nodes[dst_t]):
                raise ValueError(f"Destination indices out of bounds for {et}")
        out[et] = ei
    return out


def _build_cutoff_tensors(raw_edges, relations, target_type, c_ids, x_np, n_nodes, dtype, dev):
    seen = {nt: np.zeros(n_nodes[nt], dtype=bool) for nt in _NODE_TYPES}
    seen[target_type][c_ids] = True
    ordered = {nt: [] for nt in _NODE_TYPES}
    ordered[target_type].append(c_ids)
    frontier = {nt: np.empty(0, dtype=np.int64) for nt in _NODE_TYPES}
    frontier[target_type] = c_ids
    collected = {et: [] for et in relations}

    for _ in range(2):
        in_frontier = {}
        for nt in _NODE_TYPES:
            mask = np.zeros(n_nodes[nt], dtype=bool)
            if frontier[nt].size:
                mask[frontier[nt]] = True
            in_frontier[nt] = mask
        discovered = {nt: np.zeros(n_nodes[nt], dtype=bool) for nt in _NODE_TYPES}
        for et in relations:
            src_t, _, dst_t = et
            if frontier[dst_t].size == 0:
                continue
            ei = raw_edges[et]
            if ei.shape[1] == 0:
                continue
            keep = in_frontier[dst_t][ei[1]]
            if np.any(keep):
                sub_ei = ei[:, keep]
                collected[et].append(sub_ei)
                discovered[src_t][sub_ei[0]] = True
        for nt in _NODE_TYPES:
            new_ids = np.flatnonzero(discovered[nt] & ~seen[nt]).astype(np.int64, copy=False)
            if new_ids.size:
                seen[nt][new_ids] = True
                ordered[nt].append(new_ids)
            frontier[nt] = new_ids

    gids = {}
    g2l = {}
    for nt in _NODE_TYPES:
        gids[nt] = np.concatenate(ordered[nt]) if ordered[nt] else np.empty(0, dtype=np.int64)
        inv = np.full(n_nodes[nt], -1, dtype=np.int64)
        inv[gids[nt]] = np.arange(gids[nt].size, dtype=np.int64)
        g2l[nt] = inv
    if gids[target_type].size < c_ids.size or not np.array_equal(
        gids[target_type][: c_ids.size], c_ids
    ):
        raise ValueError("Subgraph seed target prefix mismatch")

    x = {nt: torch.as_tensor(x_np[nt][gids[nt]], dtype=dtype, device=dev) for nt in _NODE_TYPES}
    edges = {}
    for et in relations:
        src_t, _, dst_t = et
        parts = collected[et]
        if not parts:
            edges[et] = torch.empty((2, 0), dtype=torch.long, device=dev)
            continue
        cat = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        order = np.lexsort((cat[1], cat[0]))
        g_src = cat[0][order]
        g_dst = cat[1][order]
        if g_src.size > 1:
            uniq = np.empty(g_src.size, dtype=bool)
            uniq[0] = True
            uniq[1:] = (g_src[1:] != g_src[:-1]) | (g_dst[1:] != g_dst[:-1])
            g_src = g_src[uniq]
            g_dst = g_dst[uniq]
            if g_src.size > 1 and not np.all(
                (g_src[1:] > g_src[:-1]) | ((g_src[1:] == g_src[:-1]) & (g_dst[1:] > g_dst[:-1]))
            ):
                raise ValueError(f"Non-canonical edges for {et}")
        l_src = g2l[src_t][g_src]
        l_dst = g2l[dst_t][g_dst]
        if np.any(l_src < 0) or np.any(l_dst < 0):
            raise ValueError(f"Unmapped edge endpoints for {et}")
        edges[et] = torch.as_tensor(np.stack((l_src, l_dst), axis=0), dtype=torch.long, device=dev)
    return x, edges


def scan(model, ctx, spec, device):
    dev = torch.device(device)
    dtype = _model_dtype(model, dev)
    np_dtype = np.float64 if dtype == torch.float64 else np.float32

    steps, y, val_mask = _task_arrays(ctx, spec)
    steps = np.asarray(steps)
    y = np.asarray(y)
    val_mask = np.asarray(val_mask)
    if steps.ndim != 1 or y.shape != steps.shape or val_mask.shape != steps.shape:
        raise ValueError("Task arrays must be 1D with matching lengths")

    x_raw = ctx.x_dict_for_variant(spec)
    x_np = {}
    n_nodes = {}
    for nt in _NODE_TYPES:
        if nt not in x_raw:
            raise ValueError(f"Missing node features for {nt}")
        arr = np.asarray(x_raw[nt])
        if arr.ndim != 2:
            raise ValueError(f"Node features for {nt} must be 2D, got {arr.shape}")
        x_np[nt] = arr
        n_nodes[nt] = arr.shape[0]
    if n_nodes[spec.task] != steps.shape[0]:
        raise ValueError("Feature row count does not match task array length")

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

    val_ids = np.flatnonzero(val_mask).astype(np.int64, copy=False)
    if not np.all(np.isin(y[val_ids], (0, 1))):
        raise ValueError("Validation ids contain unknown labels")

    logits_out = np.empty(val_ids.size, dtype=np_dtype)
    covered = np.zeros(val_ids.size, dtype=bool)
    val_steps = steps[val_ids]

    model.eval()
    with torch.inference_mode():
        for c in range(30, 35):
            sel = val_steps == c
            if not np.any(sel):
                continue
            if np.any(covered[sel]):
                raise ValueError(f"Duplicate validation coverage at cutoff {c}")
            c_ids = val_ids[sel]
            raw_edges = _validate_raw_edges(
                ctx.store.materialize_cutoff_edge_index_dict(cutoff=c, edge_types=spec.relations),
                relations,
                n_nodes,
            )
            x, edges = _build_cutoff_tensors(
                raw_edges, relations, spec.task, c_ids, x_np, n_nodes, dtype, dev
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
    with torch.no_grad():
        probs = torch.sigmoid(torch.from_numpy(logits_out)).numpy().astype(np_dtype, copy=False)
    return val_ids, logits_out, probs
