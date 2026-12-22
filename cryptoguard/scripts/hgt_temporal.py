import numpy as np
import run_heterogeneous_graphsage as h
import torch
import torch.nn.functional as F


def specs():
    raw = h.parse_variants_from_config(h.load_yaml_config(h.DEFAULT_CONFIG_PATH)).values()
    out = {}
    for s in raw:
        code = s.short_code.upper()
        if code in ("T1", "T2", "A1", "A2"):
            out[code] = s
    return out


def _task_arrays(ctx, spec):
    if spec.task == "transaction":
        return ctx.tx_steps, ctx.y_tx, ctx.tx_train_labeled, ctx.tx_val_labeled
    if spec.task == "address":
        return ctx.addr_first_step, ctx.y_addr, ctx.addr_train_labeled, ctx.addr_val_labeled
    raise ValueError(f"Unsupported task: {spec.task}")


def _validate_cutoff(c, lo=1, hi=29):
    if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
        raise TypeError(f"Invalid cutoff type: {type(c).__name__}")
    ci = int(c)
    if ci < lo or ci > hi:
        raise ValueError(f"Cutoff {ci} out of range [{lo}, {hi}]")
    return ci


def _validate_ids(ids, n_nodes):
    arr = np.asarray(ids)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("ids must be a non-empty 1D array")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("ids must have integer dtype")
    arr = arr.astype(np.int64, copy=False)
    if np.any(arr < 0) or np.any(arr >= n_nodes):
        raise ValueError("ids out of bounds")
    return arr


def _validate_supervision(steps, y, mask, ids, c):
    if not np.all(mask[ids]):
        raise ValueError("ids must all be labeled in mask")
    if not np.all(steps[ids] == c):
        raise ValueError("ids must all match cutoff step")
    if not np.all(np.isin(y[ids], (0, 1))):
        raise ValueError("ids must have binary labels (0 or 1)")


def train_batches(ctx, spec, seed, epoch):
    steps, _y, train_mask, _ = _task_arrays(ctx, spec)
    batches = []
    for c in range(1, 30):
        ids = np.flatnonzero(train_mask & (steps == c))
        if ids.size > 0:
            batches.append((c, ids))
    rng = np.random.default_rng(seed * 10007 + epoch)
    rng.shuffle(batches)
    for c, ids in batches:
        perm = rng.permutation(ids.size)
        shuffled = ids[perm]
        for start in range(0, shuffled.size, 1024):
            yield c, shuffled[start : start + 1024]


def sample(ctx, spec, c, ids, seed, epoch):
    ci = _validate_cutoff(c, 1, 29)
    steps, y, train_mask, _ = _task_arrays(ctx, spec)
    arr = _validate_ids(ids, steps.shape[0])
    _validate_supervision(steps, y, train_mask, arr, ci)
    sub = h.sample_k_hop_hetero_subgraph(
        store=ctx.store,
        target_node_type=spec.task,
        seed_targets=arr,
        edge_types=spec.relations,
        cutoff=ci,
        fanouts=(15, 10),
        fanout_policy="total_budget_waterfill",
        temporal_mode="cumulative_prefix",
        seed=seed,
        epoch=epoch,
    )
    if sub.cutoff != ci:
        raise ValueError(f"Subgraph cutoff {sub.cutoff} != {ci}")
    seed_prefix = sub.global_node_ids_by_type[spec.task][: arr.size]
    if not np.array_equal(seed_prefix, arr):
        raise ValueError("Subgraph seed prefix mismatch")
    return sub


def loss_for(model, ctx, spec, sub, ids, device):
    ci = _validate_cutoff(sub.cutoff, 1, 29)
    steps, y, train_mask, _ = _task_arrays(ctx, spec)
    arr = _validate_ids(ids, steps.shape[0])
    _validate_supervision(steps, y, train_mask, arr, ci)
    if sub.num_seed_targets != len(ids):
        raise ValueError(f"Subgraph seed target count {sub.num_seed_targets} != {len(ids)}")
    gids = sub.global_node_ids_by_type[spec.task]
    if gids.size < arr.size or not np.array_equal(gids[: arr.size], arr):
        raise ValueError("Subgraph seed prefix/count mismatch")
    x, edges = h._subgraph_to_device_tensors(sub, ctx.x_dict_for_variant(spec), device)
    logits = model(x, edges)[: arr.size]
    target = torch.as_tensor(y[arr], dtype=torch.float32, device=device)
    loss = F.binary_cross_entropy_with_logits(logits, target)
    return logits, loss


def exact(model, ctx, spec, device):
    steps, y, _, val_mask = _task_arrays(ctx, spec)
    val_ids = np.flatnonzero(val_mask)
    if not np.all(np.isin(y[val_ids], (0, 1))):
        raise ValueError("Validation ids contain unknown labels")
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
            if sub.cutoff != c:
                raise ValueError(f"Subgraph cutoff {sub.cutoff} != {c}")
            seed_prefix = sub.global_node_ids_by_type[spec.task][: c_ids.size]
            if not np.array_equal(seed_prefix, c_ids):
                raise ValueError("Subgraph seed prefix mismatch")
            x, edges = h._subgraph_to_device_tensors(sub, ctx.x_dict_for_variant(spec), device)
            c_logits = (
                model(x, edges)[: c_ids.size].detach().cpu().numpy().astype(np.float32, copy=False)
            )
            logits_out[sel] = c_logits
            covered[sel] = True
    if not np.all(covered):
        raise ValueError("Not all validation ids covered in cutoffs 30..34")
    probs = torch.sigmoid(torch.from_numpy(logits_out)).numpy().astype(np.float32, copy=False)
    return val_ids, logits_out, probs
