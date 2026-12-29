"""Cutoff-specific feature preparation and independent graph traversal."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from m445_review import c0, require, scan, v
from rgcn_v2_core import canonicalize_edge_index

h = c0.h
TASKS = ("transaction", "address")
SEEDS = (42, 123, 2024)
SPLITS = {"P": (1, 11), "select": (12, 14), "G": (15, 29), "validation": (30, 34)}
BLOCKS = ((15, 19), (20, 24), (25, 29), (30, 34))


def digest(*things):
    out = hashlib.sha256()
    for val in things:
        if isinstance(val, torch.Tensor):
            val = val.detach().cpu().numpy()
        if isinstance(val, np.ndarray):
            require(not val.dtype.hasobject, "object data")
            out.update(str((val.shape, val.dtype.str)).encode())
            out.update(memoryview(np.ascontiguousarray(val)).cast("B"))
        else:
            out.update(json.dumps(val, sort_keys=True, allow_nan=False).encode())
        out.update(b"\x00")
    return out.hexdigest()


def weights(net):
    return digest(*(x for k, t in sorted(net.state_dict().items()) for x in (k, t)))


def model(task, device):
    require(task in TASKS, "type")
    net, spec = c0.make("GS_" + ("T1" if task == "transaction" else "A1") + "_C0_BASE", device)
    require(spec.task == task and sum(p.numel() for p in net.parameters()) == 39617, "capacity")
    return net, spec


def window(clock, phase):
    lo, hi = SPLITS[phase]
    return (clock >= lo) & (clock <= hi)


def cohort(ctx, task, phase):
    require(task in TASKS, "task")
    _, clock, y, _, _ = v.fields(ctx, task)
    ids = np.flatnonzero(window(clock, phase) & np.isin(y, [0, 1]))
    return ids[np.lexsort((ids, clock[ids]))]


def audit_rows(ctx, task, phase, ids):
    require(
        ids.dtype == np.int64 and np.array_equal(ids, cohort(ctx, task, phase)), "identity/order"
    )


def transform(x, clock, phase, scale):
    require(phase in ("P", "G"), "fit partition")
    valid = (clock >= 1) & (clock <= 34)
    fit = window(clock, phase)
    require(len(x) == valid.sum() and fit.any(), "fit rows")
    a = np.asarray(x, dtype=np.float64)
    require(not np.isinf(a).any(), "infinite features")
    mask = fit[valid]
    med = np.nanmedian(a[mask], axis=0)
    require(np.isfinite(med).all(), "entirely missing training column")
    a = np.where(np.isnan(a), med, a)
    mu = a[mask].mean(0) if scale else np.zeros_like(med)
    sd = a[mask].std(0) if scale else np.ones_like(med)
    out = np.zeros((len(clock), len(med)), np.float32)
    out[valid] = (a - mu) / np.where(sd > 0, sd, 1)
    require(np.isfinite(out).all(), "transform")
    return out, digest(phase, np.flatnonzero(fit), med, mu, sd)


@dataclass
class View:
    ctx: object
    edges: dict
    features: dict
    pins: dict
    synthetic: bool

    def fingerprint(self, phase):
        return digest(phase, self.pins[phase], *(self.features[phase][t] for t in TASKS))

    def graph_pin(self):
        return digest(
            *(x for k in sorted(self.edges) for x in (k, *self.edges[k])),
            *(v.fields(self.ctx, t)[1] for t in TASKS),
        )


def prepare(dataset=None, *, required_sha256=None):
    synthetic = dataset is not None
    if not synthetic:
        h.verify_permission_basis(h.DEFAULT_PERMISSION_DOC)
        dataset, fps, _ = h.load_lightweight_elliptic_pp()
        require(
            required_sha256 is not None and fps["combined_required_sha256"] == required_sha256,
            "data pin",
        )
    ctx = h.prepare_hetero_context(
        dataset_override=dataset, train_end=11, val_end=34, include_projected_addr_control=False
    )
    if not synthetic:
        ctx.dataset_fingerprints = fps
    require(ctx.store.max_time_step == 34, "sealed")
    tx = h.select_transaction_feature_set(dataset.transactions, "tx_provenance_restricted_18")
    ai = np.flatnonzero(ctx.addr_permitted_mask)
    topo = h.extract_historical_topology_features(
        addr_tx=dataset.relations[h.REL_ADDR_INPUT_TO_TX],
        tx_addr=dataset.relations[h.REL_TX_OUTPUT_TO_ADDR],
        num_addresses=len(ctx.addr_ids),
        target_addr_indices=ai,
        target_cutoffs=ctx.addr_first_step[ai],
        cutoff_policy="first_appearance_step_close",
    )
    raw = {"transaction": tx.x[ctx.tx_permitted_mask], "address": topo.x}
    features = {}
    pins = {}
    for name in ("P", "G", "X"):
        features[name] = {}
        pins[name] = {}
        for t in TASKS:
            clock = v.fields(ctx, t)[1]
            features[name][t], pins[name][t] = transform(
                raw[t], clock, "P" if name == "P" else "G", name != "X"
            )
            require(features[name][t].shape[1] == (18 if t == "transaction" else 19), "width")
    edges = v.inventory(ctx)
    return View(ctx, edges, features, pins, synthetic)


def incidences(view, task):
    for rel in (h.REL_ADDR_INPUT_TO_TX, h.REL_TX_OUTPUT_TO_ADDR):
        u, w, time = view.edges[rel]
        yield ("in", w, u, time) if rel[2] == task else ("out", u, w, time)


def graph(
    view, spec, cut, ids, phase, device, independent=False, training=None, dtype=torch.float32
):
    ctx = view.ctx
    t = spec.task
    require(
        1 <= cut <= 34
        and phase in ("P", "G")
        and len(ids) > 0
        and ids.ndim == 1
        and ids.dtype == np.int64,
        "scope",
    )
    clock = v.fields(ctx, t)[1]
    require(
        len(np.unique(ids)) == len(ids)
        and ids.min() >= 0
        and ids.max() < len(clock)
        and (clock[ids] == cut).all(),
        "time or duplicate",
    )
    if training is not None:
        require(
            window(np.array([cut]), phase)[0] and np.isin(v.fields(ctx, t)[2][ids], [0, 1]).all(),
            "supervision",
        )
    if independent:
        nodes, pairs = scan(ctx, view.edges, spec, cut, ids)
        edges = {
            r: torch.as_tensor(
                np.stack([np.searchsorted(nodes[r[0]], u), np.searchsorted(nodes[r[2]], w)]),
                dtype=torch.long,
                device=device,
            )
            for r, (u, w) in pairs.items()
        }
    else:
        sub = h.sample_k_hop_hetero_subgraph(
            store=ctx.store,
            target_node_type=t,
            seed_targets=ids,
            edge_types=spec.relations,
            cutoff=cut,
            fanouts=(15, 10) if training else (10**9, 10**9),
            fanout_policy="per_relation" if not training else "total_budget_waterfill",
            temporal_mode="cumulative_prefix",
            seed=0 if not training else training[0],
            epoch=0 if not training else training[1],
        )
        c0._validate_seed_prefix(sub, t, ids)
        nodes = {k: np.sort(a) for k, a in sub.global_node_ids_by_type.items()}
        inv = {
            k: torch.as_tensor(np.argsort(np.argsort(a)), device=device)
            for k, a in sub.global_node_ids_by_type.items()
        }
        edges = {
            r: torch.stack([inv[r[0]][e[0]], inv[r[2]][e[1]]])
            for r, e in sub.edge_index_dict.items()
        }
    x = {}
    for k, a in nodes.items():
        steps = v.fields(ctx, k)[1][a]
        require(
            ((steps >= 1) & (steps <= cut)).all() and len(np.unique(a)) == len(a), "future features"
        )
        x[k] = torch.as_tensor(view.features[phase][k][a], device=device, dtype=dtype)
        require(torch.isfinite(x[k]).all(), "feature")
    pos = np.searchsorted(nodes[t], ids)
    require(np.array_equal(nodes[t][pos], ids), "missing")
    return (
        x,
        {k: canonicalize_edge_index(e) for k, e in edges.items()},
        torch.as_tensor(pos, device=device),
    )
