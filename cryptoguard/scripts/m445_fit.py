"""Deterministic epoch adapter. No production entry point or grant."""

import copy
import time

import numpy as np
import torch
from m445_core import TASKS, WEIGHTS, MultiTask, gradient_pair, masked, objective, schedule, stream
from m445_review import audit, batch, c0, cohorts, exact, metrics, require
from m445_state import restore, save
from rgcn_v2_core import setup


def factory():
    return MultiTask(c0._get_spec("T1").relations)


def update(net, opt, ctx, chunks, totals, arm, seed, epoch, i, k, diagnose):
    net.train()
    opt.zero_grad(set_to_none=True)
    losses = {}
    logs = {}
    device = next(net.parameters()).device
    for t, w in zip(TASKS, WEIGHTS[arm], strict=True):
        if not w or not chunks[t]:
            continue
        start = time.perf_counter()
        count = 0
        pieces = []
        for cutoff, ids in chunks[t]:
            key = stream(seed, t, epoch, i, cutoff)
            x, e, y = batch(ctx, t, cutoff, ids, key, epoch, device)
            torch.manual_seed(key)
            logits = net(x, e, t)[: len(ids)]
            part = masked(logits, y, torch.ones_like(y, dtype=torch.bool))
            require(part is not None and torch.isfinite(part), "supervision")
            pieces.append(part * len(ids))
            count += len(ids)
        total = sum(pieces)
        losses[t] = total * (k / totals[t])
        logs[t] = {
            "n": count,
            "loss_sum": float(total.detach()),
            "forward_seconds": time.perf_counter() - start,
        }
    if diagnose:
        logs["diagnostics"] = gradient_pair(losses, net.shared())
    loss = objective(losses, WEIGHTS[arm])
    if loss is None:
        return logs
    loss.backward()
    require(
        all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None),
        "gradient",
    )
    opt.step()
    logs["updated"] = True
    return logs


def selection(arm, ap):
    active = [ap[t] for t, w in zip(TASKS, WEIGHTS[arm], strict=True) if w]
    require(all(np.isfinite(x) and 0 <= x <= 1 for x in active), "AP")
    return sum(active) / len(active)


def fit_fixture(
    ctx,
    arm,
    seed,
    path,
    pin,
    epochs=2,
    k=3,
    resume=False,
    stop_after=None,
    diagnose=True,
    device="cpu",
):
    """Exercise the adapter on a marked synthetic fixture only. Real fits remain locked."""
    require(
        ctx.dataset_fingerprints.get("combined_required_sha256") == "synthetic_in_memory_dataset",
        "synthetic only",
    )
    require(seed in (42, 123, 2024) and arm in WEIGHTS and 1 <= epochs <= 200 and k > 0, "design")
    groups = cohorts(ctx)
    totals = {t: sum(map(len, g.values())) for t, g in groups.items()}
    setup(seed)
    net = factory().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0005)
    key = f"{pin}/{arm}/{seed}/{epochs}/{k}/{device}"
    progress = {
        "epoch": 1,
        "next_step": 0,
        "updates": 0,
        "best": -1.0,
        "best_epoch": 0,
        "history": [],
        "chunks": [],
    }
    if resume:
        progress = restore(path, net, opt, key)
    else:
        require(not path.exists(), "existing trial")
    while progress["epoch"] <= epochs and progress["epoch"] - progress["best_epoch"] <= 20:
        epoch = progress["epoch"]
        steps = schedule(groups, seed, epoch, k)
        for i in range(progress["next_step"], k):
            log = update(net, opt, ctx, steps[i], totals, arm, seed, epoch, i, k, diagnose)
            progress["chunks"].append(log)
            progress["updates"] += int(log.get("updated", False))
            progress["next_step"] = i + 1
            if (i + 1) % 25 == 0 and i + 1 < k:
                save(path, net, opt, progress, key)
            if progress["updates"] == stop_after:
                save(path, net, opt, progress, key)
                return None
        archive = {t: exact(ctx, net, t) for t, w in zip(TASKS, WEIGHTS[arm], strict=True) if w}
        stats = {t: metrics(z["labels"], z["probabilities"]) for t, z in archive.items()}
        score = selection(arm, {t: z["ap"] for t, z in stats.items()})
        progress["history"].append({"epoch": epoch, "score": score, "metrics": stats})
        if score > progress["best"]:
            progress.update(
                best=score, best_epoch=epoch, state=copy.deepcopy(net.state_dict()), archive=archive
            )
        progress.update(epoch=epoch + 1, next_step=0)
        save(path, net, opt, progress, key)

    def reload_selected():
        return restore(path, net, opt, key)["state"]

    progress["audit"] = audit(ctx, factory, reload_selected, progress["archive"], device)
    return progress
