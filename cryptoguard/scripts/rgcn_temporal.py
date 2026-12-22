"""Temporal R-GCN training and exact evaluation helpers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

try:
    import run_heterogeneous_graphsage as h
except ImportError:  # pragma: no cover - package import fallback
    from . import run_heterogeneous_graphsage as h


def _target_arrays(ctx, spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (steps, labels, train_labeled_mask) for spec.task."""
    if spec.task == "transaction":
        return ctx.tx_steps, ctx.y_tx, ctx.tx_train_labeled
    if spec.task == "address":
        return ctx.addr_first_step, ctx.y_addr, ctx.addr_train_labeled
    raise ValueError(f"Unsupported task: {spec.task!r}")


def train_batches(ctx, spec, seed: int, epoch: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (cutoff, seed_ids) mini-batches for cutoffs 1..29."""
    steps, _, train_labeled = _target_arrays(ctx, spec)
    rng = np.random.default_rng(seed * 10007 + epoch)

    cutoff_ids: list[tuple[int, np.ndarray]] = []
    for c in range(1, 30):
        ids = np.flatnonzero((steps == c) & train_labeled).astype(np.int32, copy=False)
        if ids.size > 0:
            cutoff_ids.append((c, ids))

    order = rng.permutation(len(cutoff_ids))
    for idx in order:
        c, ids = cutoff_ids[int(idx)]
        perm = ids[rng.permutation(ids.size)]
        for start in range(0, perm.size, 1024):
            yield c, perm[start : start + 1024]


def _validate_seed_ids(ids: object) -> np.ndarray:
    """Validate that seed ids are non-empty 1D non-negative integral indices."""
    ids_arr = np.asarray(ids)
    if ids_arr.ndim != 1 or ids_arr.size == 0:
        raise ValueError("ids must be a non-empty 1D array")
    if not np.issubdtype(ids_arr.dtype, np.integer):
        raise ValueError(f"ids must have integral dtype, got {ids_arr.dtype}")
    if np.any(ids_arr < 0):
        raise ValueError("ids must be non-negative")
    return ids_arr.astype(np.int32, copy=False)


def _validate_binary_labels(labels: np.ndarray) -> None:
    """Validate that target labels are finite 0/1 values."""
    if not np.all(np.isfinite(labels) & ((labels == 0) | (labels == 1))):
        raise ValueError("Target labels must be finite 0/1 values")


def _val_arrays(ctx, spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (steps, labels, val_labeled_mask) for spec.task."""
    if spec.task == "transaction":
        return ctx.tx_steps, ctx.y_tx, ctx.tx_val_labeled
    if spec.task == "address":
        return ctx.addr_first_step, ctx.y_addr, ctx.addr_val_labeled
    raise ValueError(f"Unsupported task: {spec.task!r}")


def sample(ctx, spec, c: int, ids: np.ndarray, seed: int, epoch: int):
    """Validate cutoff/targets/alignment and sample a 2-hop cumulative-prefix subgraph."""
    cutoff = int(c)
    if cutoff < 1 or cutoff > 29:
        raise ValueError(f"Cutoff must be in 1..29, got {cutoff}")

    ids_arr = _validate_seed_ids(ids)

    steps, _, train_labeled = _target_arrays(ctx, spec)
    if not np.all(train_labeled[ids_arr]):
        raise ValueError("All seed targets must be train-labeled")
    if not np.all(steps[ids_arr] == cutoff):
        raise ValueError("All seed targets must belong to the requested cutoff")

    sub = h.sample_k_hop_hetero_subgraph(
        store=ctx.store,
        target_node_type=spec.task,
        seed_targets=ids_arr,
        edge_types=spec.relations,
        cutoff=cutoff,
        fanouts=(15, 10),
        fanout_policy="total_budget_waterfill",
        temporal_mode="cumulative_prefix",
        seed=seed,
        epoch=epoch,
    )
    if int(sub.cutoff) != cutoff:
        raise ValueError(f"Subgraph cutoff {sub.cutoff} != requested {cutoff}")
    if not np.array_equal(sub.global_node_ids_by_type[spec.task][: ids_arr.size], ids_arr):
        raise ValueError("Subgraph target node prefix does not match seed ids")
    return sub


def loss_for(model, ctx, spec, sub, ids: np.ndarray, device):
    """Compute seed logits and scalar BCEWithLogitsLoss without stepping any optimizer."""
    ids_arr = _validate_seed_ids(ids)
    cutoff = int(sub.cutoff)
    if cutoff < 1 or cutoff > 29:
        raise ValueError(f"Subgraph cutoff must be in 1..29, got {cutoff}")
    if int(sub.num_seed_targets) != ids_arr.size:
        raise ValueError(
            f"Subgraph num_seed_targets {sub.num_seed_targets} != len(ids) {ids_arr.size}"
        )
    if not np.array_equal(sub.global_node_ids_by_type[spec.task][: ids_arr.size], ids_arr):
        raise ValueError("Subgraph target node prefix does not match seed ids")

    steps, y_all, train_labeled = _target_arrays(ctx, spec)
    if not np.all(train_labeled[ids_arr]):
        raise ValueError("All seed targets must be train-labeled")
    if not np.all(steps[ids_arr] == cutoff):
        raise ValueError("All seed targets must belong to the subgraph cutoff")

    y_seed = y_all[ids_arr]
    _validate_binary_labels(y_seed)

    x, edges = h._subgraph_to_device_tensors(sub, ctx.x_dict_for_variant(spec), device)
    logits_all = model(x, edges)
    logits = logits_all[: ids_arr.size]

    targets = torch.as_tensor(y_seed, dtype=logits.dtype, device=device)
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    return logits, loss


def exact(model, ctx, spec, device):
    """Run exact cutoff evaluation via run_heterogeneous_graphsage."""
    steps, y_all, val_labeled = _val_arrays(ctx, spec)
    expected_val_ids = np.flatnonzero(val_labeled).astype(np.int32, copy=False)
    if expected_val_ids.size == 0:
        raise ValueError("Validation labeled mask must not be empty")
    val_steps = steps[expected_val_ids]
    if not np.all((val_steps >= 30) & (val_steps <= 34)):
        raise ValueError("All validation nodes must have steps in 30..34")
    _validate_binary_labels(y_all[expected_val_ids])

    res = h.eval_exact_hetero_cutoffs(model=model, ctx=ctx, spec=spec, device=device)
    if not isinstance(res, tuple) or len(res) != 3:
        raise ValueError("Exact evaluation must return a (ids, probs, stats) tuple")
    ids, probs, stats = res
    ids_arr = np.asarray(ids)
    if not np.array_equal(ids_arr, expected_val_ids):
        raise ValueError("Exact evaluation ids do not match val_labeled")
    probs_arr = np.asarray(probs)
    if (
        probs_arr.ndim != 1
        or probs_arr.shape != ids_arr.shape
        or not np.all(np.isfinite(probs_arr))
    ):
        raise ValueError("Exact evaluation produced invalid or non-finite probabilities")
    if not isinstance(stats, dict):
        raise TypeError("Exact evaluation stats must be a dict")
    expected_counts = {
        c: int(cnt) for c in range(30, 35) if (cnt := int(np.sum(val_steps == c))) > 0
    }
    actual_counts = {
        int(c): int(v["n_val_targets"])
        for c, v in stats.items()
        if isinstance(v, dict) and "n_val_targets" in v
    }
    if len(actual_counts) != len(stats) or actual_counts != expected_counts:
        raise ValueError("Exact evaluation per-cutoff counts mismatch")
    return res
