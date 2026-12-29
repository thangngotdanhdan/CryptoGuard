"""GraphSAGE extraction, replay and training on in-memory fixtures only."""

import copy
from pathlib import Path

import numpy as np
import torch
from m48_graph import SEEDS, SPLITS, TASKS, cohort, digest, graph, model, require, v, weights
from m445_review import compare, metrics
from m445_state import restore, save
from rgcn_v2_core import assert_deterministic, setup

EPOCHS = 30
BATCH = 1024


def scope(view, task, seed, phase):
    require(phase in ("P", "G") and task in TASKS and seed in SEEDS, "scope")
    fit = cohort(view.ctx, task, phase)
    sel = cohort(view.ctx, task, "select") if phase == "P" else np.empty(0, dtype=np.int64)
    labels = v.fields(view.ctx, task)[2]
    return digest(
        "m48-v1",
        task,
        seed,
        phase,
        SPLITS,
        view.graph_pin(),
        view.fingerprint(phase),
        fit,
        sel,
        labels[fit],
        labels[sel],
    )


def batches(view, task, phase, epoch, seed):
    ids = cohort(view.ctx, task, phase)
    clock = v.fields(view.ctx, task)[1]
    rng = np.random.default_rng([seed, epoch])
    for c in np.unique(clock[ids]):
        ix = rng.permutation(ids[clock[ids] == c])
        for j in range(0, len(ix), BATCH):
            yield int(c), ix[j : j + BATCH]


def forward_loss(view, net, spec, phase, device, seed, epoch, c, ix):
    x, e, pos = graph(view, spec, c, ix, phase, device, training=(seed, epoch))
    y = torch.as_tensor(v.fields(view.ctx, spec.task)[2][ix], device=device, dtype=torch.float32)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x, e)[pos], y)
    require(torch.isfinite(loss), "loss")
    return loss


@torch.no_grad()
def infer(view, net, spec, phase, segment, device, alt=False):
    from m48_features import extract

    require(
        (phase, segment) in [("P", "select"), ("P", "G"), ("P", "validation"), ("G", "validation")],
        "extraction partition",
    )
    require(not any(m.training for m in net.modules()), "eval")
    require(net.target_node_type == spec.task, "head")
    pin = weights(net)
    ids = cohort(view.ctx, spec.task, segment)
    steps = v.fields(view.ctx, spec.task)[1][ids]
    vectors = []
    scores = []
    for cut in np.unique(steps):
        group = ids[steps == cut]
        x, e, pos = graph(
            view, spec, int(cut), group, phase, device, alt, dtype=next(net.parameters()).dtype
        )
        z = extract(net, x, e, spec.task, pos)
        require(z.shape == (len(group), 64) and torch.isfinite(z).all(), "representation")
        vectors.append(z.cpu())
        scores.append(net.head(z).flatten().cpu())
    require(weights(net) == pin, "mutated encoder")
    logits = torch.cat(scores)
    require(torch.isfinite(logits).all(), "scores")
    return {
        "ids": torch.from_numpy(ids),
        "steps": torch.from_numpy(steps),
        "z": torch.cat(vectors),
        "logits": logits,
        "probabilities": logits.sigmoid(),
    }


def labeled(view, task, archive):
    return {
        **archive,
        "labels": torch.as_tensor(v.fields(view.ctx, task)[2][archive["ids"].numpy()]),
    }


def verify_repr(a, b, native):
    for k in ("ids", "steps"):
        require(torch.equal(a[k], b[k]), "order")
    for k in ("z", "logits", "probabilities"):
        require(torch.isfinite(b[k]).all() and a[k].shape == b[k].shape, "finite replay")
        if native:
            require(
                torch.equal(
                    a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8)
                ),
                "bits",
            )
        else:
            require((a[k] - b[k]).abs().max() <= 1e-5, "traversal drift")


def audit(view, task, seed, phase, device, path, pin, progress):
    check = "select" if phase == "P" else "validation"
    parts = [check, "G", "validation"] if phase == "P" else [check]

    def reload_net():
        net, spec = model(task, device)
        opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0005)
        state = restore(path, net, opt, pin)
        net.load_state_dict(state["best_state"], strict=True)
        require(weights(net) == progress["weight_sha"], "weight pin")
        return net.eval(), spec

    net, spec = reload_net()
    refs = {p: infer(view, net, spec, phase, p, device) for p in parts}
    require(torch.equal(refs[check]["logits"], progress["selected_logits"]), "selected state")
    ref = labeled(view, task, refs[check])
    out = {}
    for i in range(3):
        net, spec = reload_net()
        for p in parts:
            b = infer(view, net, spec, phase, p, device)
            verify_repr(refs[p], b, True)
            if p == check:
                out[str(i)] = compare(ref, labeled(view, task, b), "native")
    for p in parts:
        b = infer(view, net, spec, phase, p, device, True)
        verify_repr(refs[p], b, False)
        if p == check:
            out["independent"] = compare(ref, labeled(view, task, b), "independent")
    net.cpu().double()
    fp = {p: infer(view, net, spec, phase, p, "cpu", True) for p in parts}
    out["fp64"] = compare(ref, labeled(view, task, fp[check]), "fp64")
    out["embedding_drift"] = {p: float((fp[p]["z"] - refs[p]["z"]).abs().max()) for p in parts}
    return refs, fp, out


def fit_fixture(view, task, seed, phase, path, epochs=2, stop=None, device="cpu"):
    require(
        view.synthetic
        and view.ctx.dataset_fingerprints["combined_required_sha256"]
        == "synthetic_in_memory_dataset",
        "synthetic only",
    )
    require(1 <= epochs <= EPOCHS, "epochs")
    return _fit(view, task, seed, phase, path, device, epochs, stop, "synthetic")


def _fit(view, task, seed, phase, path, device, epochs, stop, plan):
    require(view.synthetic and plan == "synthetic", "synthetic fixtures only")
    pin = digest(scope(view, task, seed, phase), plan, epochs, BATCH)
    setup(seed)
    net, spec = model(task, device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0005)
    p = {"epoch": 1, "next_batch": 0, "updates": 0, "best": -1.0, "history": []}
    if Path(path).exists():
        p = restore(path, net, opt, pin)
    else:
        save(path, net, opt, p, pin)
    while p["epoch"] <= epochs:
        ep = p["epoch"]
        net.train()
        for i, (cut, ids) in enumerate(batches(view, task, phase, ep, seed)):
            if i < p["next_batch"]:
                continue
            assert_deterministic()
            opt.zero_grad(set_to_none=True)
            loss = forward_loss(view, net, spec, phase, device, seed, ep, cut, ids)
            loss.backward()
            require(
                all(w.grad is None or torch.isfinite(w.grad).all() for w in net.parameters()),
                "gradient",
            )
            opt.step()
            p.update(updates=p["updates"] + 1, next_batch=i + 1)
            if stop == p["updates"] or p["updates"] % 25 == 0:
                save(path, net, opt, p, pin)
            if stop == p["updates"]:
                return None
        if phase == "P" or ep == epochs:
            seg = "select" if phase == "P" else "validation"
            ref = labeled(view, task, infer(view, net.eval(), spec, phase, seg, device))
            score = metrics(ref["labels"], ref["probabilities"])["ap"]
            p["history"].append(score)
            if score > p["best"]:
                p.update(
                    best=score,
                    selected=ep,
                    best_state=copy.deepcopy(net.state_dict()),
                    selected_logits=ref["logits"],
                    weight_sha=weights(net),
                )
        p.update(epoch=ep + 1, next_batch=0)
        save(path, net, opt, p, pin)
    return p, audit(view, task, seed, phase, device, path, pin, p)
