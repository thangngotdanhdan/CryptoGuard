"""Controlled two-head C0 model, matched streams and paired diagnostics."""

import hashlib

import numpy as np
import torch
from rgcn_v2_core import canonicalize_edge_index
from torch import nn

from cryptoguard.models.gnn.hetero_graphsage import HeteroSAGEConvLayer

TASKS = ("transaction", "address")
WEIGHTS = {
    "MT-TX": (1.0, 0.0),
    "MT-ADDR": (0.0, 1.0),
    "MT-EQUAL": (0.5, 0.5),
    "MT-TX75": (0.75, 0.25),
    "MT-ADDR75": (0.25, 0.75),
}


class MultiTask(nn.Module):
    def __init__(self, edges, dims=None, hidden=64, dropout=0.3):
        super().__init__()
        dims = dims or {"transaction": 18, "address": 19}
        if len(set(edges)) != 4 or any(
            sum(e[2] == t and e[0] != t for e in edges) != 2 for t in TASKS
        ):
            raise ValueError("bipartite schema")

        def layer(types):
            return HeteroSAGEConvLayer(
                hidden_dim=hidden,
                active_dst_types=types,
                active_relations=tuple(r for r in edges if r[2] in types),
                dropout=dropout,
            )

        self.projs = nn.ModuleDict({t: nn.Linear(dims[t], hidden) for t in TASKS})
        self.first = layer(TASKS)
        self.last = nn.ModuleDict({t: layer((t,)) for t in TASKS})
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, 1) for t in TASKS})

    def shared(self):
        yield from self.projs.parameters()
        yield from self.first.parameters()

    def forward(self, x, edges, task=None):
        if (
            not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
        ):
            raise RuntimeError("strict deterministic algorithms required")
        e = {r: canonicalize_edge_index(idx) for r, idx in edges.items()}
        h = self.first({t: self.projs[t](x[t]) for t in TASKS}, e)

        def head(t):
            return self.heads[t](self.last[t](h, e)[t]).squeeze(-1)

        return head(task) if task is not None else {t: head(t) for t in TASKS}


def masked(logits, labels, mask):
    if logits.shape != mask.shape or logits.shape != labels.shape or mask.dtype != torch.bool:
        raise ValueError("mask alignment")
    keep = mask & ((labels == 0) | (labels == 1))
    return (
        nn.functional.binary_cross_entropy_with_logits(logits[keep], labels[keep].to(logits.dtype))
        if keep.any()
        else None
    )


def objective(losses, weights):
    if tuple(weights) not in WEIGHTS.values():
        raise ValueError("unregistered weights")
    parts = [
        w * losses[t]
        for t, w in zip(TASKS, weights, strict=True)
        if w and losses.get(t) is not None
    ]
    return sum(parts) if parts else None


def stream(seed, task, epoch, step, cutoff):
    return (
        int.from_bytes(
            hashlib.sha256(f"{seed}:{task}:{epoch}:{step}:{cutoff}".encode()).digest()[:4], "big"
        )
        % 2147483647
    )


def schedule(cohorts, seed, epoch, k=150):
    steps = [{t: [] for t in TASKS} for _ in range(k)]
    for t in TASKS:
        parts = []
        for c, idx in sorted(cohorts[t].items()):
            if not 1 <= c <= 29 or idx.ndim != 1 or idx.dtype != np.int64 or (idx < 0).any():
                raise ValueError("training targets")
            shuffled = np.random.default_rng(stream(seed, t, epoch, -1, c)).permutation(idx)
            parts.append(np.column_stack((np.full(len(idx), c), shuffled)))
        if not parts:
            continue
        all_rows = np.concatenate(parts)
        if len(np.unique(all_rows[:, 1])) != len(all_rows):
            raise ValueError("duplicate exposures")
        order = np.random.default_rng(stream(seed, t, epoch, -2, 0)).permutation(k)
        for i, chunk in zip(order, np.array_split(all_rows, k), strict=True):
            for c in np.unique(chunk[:, 0]):
                steps[i][t].append((int(c), chunk[chunk[:, 0] == c, 1].copy()))
    return steps


def gradient_pair(losses, params):
    params = tuple(params)
    out = {"tx_norm": None, "addr_norm": None, "cosine": None, "conflict": None, "n_shared": 0}
    if any(losses.get(t) is None for t in TASKS):
        return out
    g = [
        torch.autograd.grad(losses[t], params, allow_unused=True, retain_graph=True) for t in TASKS
    ]
    pairs = [(x, y) for x, y in zip(*g, strict=True) if x is not None and y is not None]
    if not pairs:
        return out
    a, b = [
        torch.cat([z.detach().double().flatten() for z in side])
        for side in zip(*pairs, strict=True)
    ]
    na, nb = a.norm(), b.norm()
    if not torch.isfinite(na + nb):
        raise ValueError("nonfinite gradients")
    out.update(tx_norm=float(na), addr_norm=float(nb), n_shared=a.numel())
    if na > 0 and nb > 0:
        cs = float((a @ b) / (na * nb))
        out.update(cosine=cs, conflict=cs < 0)
    return out
