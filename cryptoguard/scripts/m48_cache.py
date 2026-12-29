"""Content-addressed feature bundles and temporal provenance verification."""

import hashlib
import io
import os
import tempfile
from pathlib import Path

import numpy as np
from m48_graph import (
    BLOCKS,
    SEEDS,
    TASKS,
    audit_rows,
    cohort,
    digest,
    incidences,
    require,
    v,
)
from m48_neural import scope

ARMS = ("X", "Z", "XZ", "XN", "XS", "G")


def matrix():
    return [
        {
            "stage": "A" if seed == 42 else "B",
            "seed": seed,
            "task": t,
            "arm": k,
            "op": f"{t}-{seed}-{k}",
            "depends": f"{t}-{seed}-P" if k in ("Z", "XZ") else "",
            "reported": k != "P",
        }
        for seed in SEEDS
        for t in TASKS
        for k in ("P", *ARMS)
    ]


def provenance(view, task, seed, checkpoint, weight_sha, plan):
    return {
        "task": task,
        "seed": seed,
        "checkpoint": checkpoint,
        "weights": weight_sha,
        "plan": plan,
        "prefix": scope(view, task, seed, "P"),
        "feature": view.fingerprint("P"),
        "graph": view.graph_pin(),
        "train": [1, 11],
        "selection": [12, 14],
        "blocks": [list(x) for x in BLOCKS],
        "width": 64,
    }


def validate(view, task, seed, record, expected):
    require(record == expected and record["task"] == task and record["seed"] == seed, "provenance")
    require(
        record["train"] == [1, 11]
        and record["selection"] == [12, 14]
        and record["blocks"] == [list(x) for x in BLOCKS],
        "overlap",
    )
    require(
        record["prefix"] == scope(view, task, seed, "P")
        and record["feature"] == view.fingerprint("P")
        and record["graph"] == view.graph_pin(),
        "cache context",
    )


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    return hashlib.sha256(data).hexdigest()


def verify_rows(view, task, part, ids, steps, z):
    require(part in ("G", "validation"), "part")
    audit_rows(view.ctx, task, part, ids)
    require(np.array_equal(steps, v.fields(view.ctx, task)[1][ids]), "time")
    require(
        z.shape == (len(ids), 64) and z.dtype in (np.float32, np.float64) and np.isfinite(z).all(),
        "invalid embedding",
    )


def write_cache(path, view, record, refs, fp):
    arrays = {"header": np.array(digest(record))}
    for part in ("G", "validation"):
        for precision, source in (("native", refs), ("fp64", fp)):
            item = source[part]
            ids, steps, z = [item[k].numpy() for k in ("ids", "steps", "z")]
            verify_rows(view, record["task"], part, ids, steps, z)
            require(z.dtype == (np.float32 if precision == "native" else np.float64), "precision")
            arrays[part + "_ids"] = ids
            arrays[part + "_steps"] = steps
            arrays[part + "_" + precision] = z
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return atomic(path, buf.getvalue())


def load_cache(path, pin, view, task, seed, record, expected):
    validate(view, task, seed, record, expected)
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "cache digest")
    out = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as src:
        require(src["header"].item() == digest(expected), "cache header")
        for part in ("G", "validation"):
            ids = src[part + "_ids"]
            steps = src[part + "_steps"]
            for precision in ("native", "fp64"):
                z = src[part + "_" + precision]
                verify_rows(view, task, part, ids, steps, z)
                require(
                    z.dtype == (np.float32 if precision == "native" else np.float64), "precision"
                )
                out[part, precision] = (ids, z)
    return out


def structure(view, task, ids):
    from m48_features import structural

    clock = v.fields(view.ctx, task)[1]
    require(np.all((clock[ids] >= 15) & (clock[ids] <= 34)), "XS cutoff")
    pairs = list(incidences(view, task))
    out = np.empty((len(ids), 4), np.float32)
    for c in np.unique(clock[ids]):
        take = clock[ids] == c
        out[take] = structural(ids[take], int(c), pairs)
    require(np.isfinite(out).all(), "structure")
    return out


def columns(view, task, arm):
    require(task in TASKS and arm in ARMS[:-1], "arm")
    names = view.ctx.tx_feature_names if task == "transaction" else view.ctx.addr_feature_names
    raw = [f"X{i:02}" for i in range(len(names))]
    z = [f"Z{i:02}" for i in range(64)]
    return {
        "X": raw,
        "XZ": raw + z,
        "Z": z,
        "XN": raw + [f"N{i:02}" for i in range(64)],
        "XS": raw + ["S_in", "S_out", "S_in_peers", "S_out_peers"],
    }[arm]


def design(view, task, seed, arm, part, cache=None, precision="native"):
    from m48_features import assemble

    require(seed in SEEDS and part in ("G", "validation"), "partition")
    ids = cohort(view.ctx, task, part)
    raw = view.features["X"][task][ids]
    zid, z = cache[part, precision] if arm in ("Z", "XZ") else (None, None)
    if zid is not None:
        audit_rows(view.ctx, task, part, zid)
    stats = structure(view, task, ids) if arm == "XS" else None
    mat = assemble(arm, ids, raw, zid, z, stats, task, seed)
    names = columns(view, task, arm)
    require(mat.shape == (len(ids), len(names)) and np.isfinite(mat).all(), "design")
    return ids, mat, names
