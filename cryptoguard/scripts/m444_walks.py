"""Cutoff-current auxiliary DSE, indexed by the frozen typed row mapping."""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.preprocessing import StandardScaler

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    REL_ADDR_PROJ_INTERACTS_TO_ADDR as AD,
)
from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    REL_TX_SPENDS_TO_TX as TX,
)
from cryptoguard.graph.encodings.directed_se import (
    DirectedSEConfig,
    compute_directed_structural_encoding,
)

KINDS = ("transaction", "address")


def counts(n, src, dst):
    """Group incoming 1..3 then outgoing 1..3, preserving cyclic walks."""
    raw = compute_directed_structural_encoding(
        n, src, dst, config=DirectedSEConfig(check_closed_walks=False)
    ).raw_walk_counts
    if not np.isfinite(raw).all() or (raw >= 2**53).any() or (raw < 0).any():
        raise ArithmeticError("Unsafe walk count")
    return raw


def _log(x):
    return np.log1p(x.astype(np.float64)).astype(np.float32)


class Bank:
    """Build once in RAM. No unverified deserialization or reuse across datasets."""

    def __init__(self, ctx):
        self._cache = {}
        self._noise = {}
        self.scalers = {}
        h = hashlib.sha256(b"m444:in123out123:binary-loopless:v1")
        self._steps = {}
        for kind, steps, rel in zip(KINDS, (ctx.tx_steps, ctx.addr_first_step), (TX, AD)):
            when = np.asarray(steps)
            permitted = (when >= 1) & (when <= 34)
            when = np.where(permitted, when, 0).astype(np.int16)
            self._steps[kind] = when
            h.update(kind.encode())
            h.update(when.tobytes())
            fit = []
            # A single block diagonal product for the disjoint transaction snapshots.
            for c in [34] if kind == KINDS[0] else range(1, 35):
                ids = np.flatnonzero((when > 0) & (when <= c)).astype(np.int32)
                edges = ctx.store.materialize_cutoff_edge_index_dict(cutoff=c, edge_types=(rel,))[
                    rel
                ]
                s, d = np.asarray(edges, dtype=np.int64)
                if (edges < 0).any() or (edges >= len(when)).any():
                    raise ValueError("Invalid auxiliary edge")
                if (when[edges] < 1).any() or (when[edges] > c).any():
                    raise ValueError("Future auxiliary endpoint")
                if rel == TX and not np.array_equal(when[s], when[d]):
                    raise ValueError("Transaction snapshots overlap")
                local = np.full(len(when), -1, dtype=np.int32)
                local[ids] = np.arange(len(ids))
                raw = counts(len(ids), local[s], local[d])
                if (raw >= 2**32).any():
                    raise OverflowError("Structural cache requires wider storage")
                buf = raw.astype(np.uint32)
                ids.flags.writeable = buf.flags.writeable = False
                self._cache[kind, c] = (ids, buf)
                h.update(np.array([c, len(ids), len(s)], dtype="<i8").tobytes())
                h.update(np.ascontiguousarray(edges, dtype="<i8").tobytes())
                h.update(buf.tobytes())
                if rel == TX:
                    fit.append(_log(buf[when[ids] <= 29]))
                elif c <= 29:
                    fit.append(_log(buf[when[ids] == c]))
            sc = StandardScaler().fit(np.vstack(fit))
            self.scalers[kind] = sc
            h.update(sc.mean_.tobytes() + sc.scale_.tobytes())
        self.digest = h.hexdigest()

    @property
    def nbytes(self):
        return sum(a.nbytes + b.nbytes for a, b in self._cache.values()) + sum(
            a.nbytes for a in self._steps.values()
        )

    def _ids(self, kind, c, ids):
        if kind not in KINDS or not isinstance(c, (int, np.integer)) or not 1 <= c <= 34:
            raise ValueError("Invalid cutoff or type")
        ix = np.asarray(ids)
        if ix.ndim != 1 or (ix.size and ix.dtype.kind not in "iu"):
            raise ValueError("Expected integer global indices")
        ix = ix.astype(np.int64, copy=False)
        steps = self._steps[kind]
        if (
            (ix < 0).any()
            or (ix >= len(steps)).any()
            or (steps[ix] < 1).any()
            or (steps[ix] > c).any()
        ):
            raise ValueError("Noneligible structural context")
        return ix

    def raw(self, kind, c, ids):
        ix = self._ids(kind, c, ids)
        order, buf = self._cache[kind, 34 if kind == KINDS[0] else c]
        return buf[np.searchsorted(order, ix)].astype(np.float64)

    def extra(self, kind, c, ids, condition, seed):
        ix = self._ids(kind, c, ids)
        if not ix.size:
            return np.empty((0, 6), dtype=np.float32)
        if condition == "C1":
            # Perform the scaling arithmetic in float64, matching frozen preprocessing.
            return (
                self.scalers[kind]
                .transform(_log(self.raw(kind, c, ix)).astype(np.float64))
                .astype(np.float32)
            )
        if condition != "C2":
            raise ValueError("Unknown augmentation")
        if (kind, seed) not in self._noise:
            seq = np.random.SeedSequence([444, seed, KINDS.index(kind)])
            rng = np.random.Generator(np.random.PCG64(seq))
            self._noise[kind, seed] = rng.standard_normal(
                (len(self._steps[kind]), 6), dtype=np.float32
            )
        return self._noise[kind, seed][ix]


def build(ctx):
    return Bank(ctx)
