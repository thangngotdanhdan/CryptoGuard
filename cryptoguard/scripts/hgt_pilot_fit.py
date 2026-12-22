import hashlib
import inspect
import json
import math
import random
import time
from pathlib import Path

import hgt_study
import hgt_temporal as t
import numpy as np
import torch

from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    _compute_cumulative_csr_bounds as bounds,
)
from cryptoguard.models.gnn.hgt import HGT


def _cpu_clone(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: _cpu_clone(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu_clone(v) for v in x)
    return x


def _cuda_mib(device):
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = torch.cuda.max_memory_allocated(device) / 1048576.0
    res = torch.cuda.max_memory_reserved(device) / 1048576.0
    if res > 6144.0:
        raise MemoryError(f"CUDA peak reserved {res:.2f} MiB exceeds 6144 MiB")
    return alloc, res


def _build_hgt(in_ch, relations, task, cfg, uniform, device):
    kw = {"uniform": uniform}
    try:
        items = list(inspect.signature(HGT).parameters.items())[3:]
        names = {k for k, p in items if p.kind != inspect.Parameter.POSITIONAL_ONLY}
    except (TypeError, ValueError):
        names = set()
    for keys, val in (
        (("width", "hidden_channels", "hidden_dim", "hidden_size", "hidden"), cfg["width"]),
        (("heads", "num_heads", "n_heads"), cfg["heads"]),
        (("layers", "num_layers", "n_layers"), cfg["layers"]),
        (("dropout", "dropout_p", "drop_rate"), cfg["dropout"]),
    ):
        for k in keys:
            if k in names:
                kw[k] = val
                break
    return HGT(in_ch, relations, task, **kw).to(device)


def _truncation(ctx, spec, sub, c, ids):
    gids, ed, n_seeds, ci = sub.global_node_ids_by_type, sub.edge_index_dict, ids.size, int(c)
    f1 = {spec.task: ids}
    avail1 = sum(
        int(np.asarray(bounds(ctx.store.relations[et], f1[et[2]], ci)[2]).sum())
        for et in spec.relations
        if et[2] in f1 and f1[et[2]].size
    )
    src_parts, samp1, samp_tot = {}, 0, 0
    for et in spec.relations:
        ei = ed.get(et)
        if ei is None:
            continue
        arr = np.asarray(ei, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Invalid edge_index shape for {et}: {arr.shape}")
        samp_tot += int(arr.shape[1])
        if arr.shape[1] == 0 or et[2] != spec.task:
            continue
        m = arr[1] < n_seeds
        if not np.any(m):
            continue
        samp1 += int(m.sum())
        sloc = arr[0][m]
        if et[0] == spec.task:
            sloc = sloc[sloc >= n_seeds]
        if sloc.size:
            src_parts.setdefault(et[0], []).append(np.asarray(gids[et[0]], dtype=np.int64)[sloc])
    f2 = {nt: np.unique(np.concatenate(parts)) for nt, parts in src_parts.items()}
    avail2 = sum(
        int(np.asarray(bounds(ctx.store.relations[et], f2[et[2]], ci)[2]).sum())
        for et in spec.relations
        if et[2] in f2 and f2[et[2]].size
    )
    return avail1, avail2, samp1, samp_tot - samp1


def fit(ctx, row, out, device):
    if not isinstance(out, Path) or not out.is_dir() or any(out.iterdir()):
        raise ValueError("out must be an existing empty Path")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    req = ("code", "seed", "config", "uniform", "relation_triples")
    if not isinstance(row, dict) or any(k not in row for k in req):
        raise ValueError("row must be a dict with required keys")
    code, seed, cfg, uniform, triples = (row[k] for k in req)
    if not isinstance(code, str) or code not in hgt_study.CODES:
        raise ValueError(f"Unsupported code: {code!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != 42:
        raise ValueError(f"Pilot requires seed 42 only, got {seed!r}")
    if not isinstance(uniform, bool) or uniform != code.startswith("U-"):
        raise ValueError(f"Invalid uniform flag {uniform!r} for {code!r}")
    exp_cfg = hgt_study.config(code, seed)
    if cfg != exp_cfg or any(type(cfg[k]) is not type(exp_cfg[k]) for k in exp_cfg):
        raise ValueError("row config mismatch")
    specs = t.specs()
    short = code[2:]
    if short not in specs:
        raise ValueError(f"Missing spec for {short!r}")
    spec = specs[short]
    exp_task = "transaction" if short[0] == "T" else "address"
    if spec.task != exp_task:
        raise ValueError(f"Spec task mismatch: {spec.task!r} != {exp_task!r}")
    if (
        not isinstance(triples, list)
        or not triples
        or any(
            not isinstance(r, list) or len(r) != 3 or not all(isinstance(s, str) for s in r)
            for r in triples
        )
        or [tuple(r) for r in triples] != list(spec.relations)
    ):
        raise ValueError("relation_triples mismatch")
    in_ch = ctx.in_channels_by_type()
    if (
        not isinstance(in_ch, dict)
        or spec.task not in in_ch
        or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0
            for v in in_ch.values()
        )
    ):
        raise ValueError("Invalid ctx.in_channels_by_type()")
    for et in spec.relations:
        if et[0] not in in_ch or et[2] not in in_ch or et not in ctx.store.relations:
            raise ValueError(f"Relation {et!r} incompatible with ctx")

    if spec.task == "transaction":
        steps, y_all, tr_mask, va_mask = (
            ctx.tx_steps,
            ctx.y_tx,
            ctx.tx_train_labeled,
            ctx.tx_val_labeled,
        )
    else:
        steps, y_all, tr_mask, va_mask = (
            ctx.addr_first_step,
            ctx.y_addr,
            ctx.addr_train_labeled,
            ctx.addr_val_labeled,
        )
    exp_train, exp_val = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    if exp_train.size == 0 or exp_val.size == 0:
        raise ValueError("Empty train or validation split")

    model = _build_hgt(in_ch, spec.relations, spec.task, cfg, uniform, device)
    opt = hgt_study.optimizer(model)
    _cuda_mib(device)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    best_ap, best, no_improve, epochs_run = -math.inf, None, 0, 0
    max_alloc, max_res = 0.0, 0.0
    with open(out / "history.jsonl", "w", encoding="utf-8") as hist:
        for epoch in range(1, cfg["max_epochs"] + 1):
            epochs_run = epoch
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            model.train()
            hasher, seen_ids = hashlib.sha256(), []
            exp_tot = {nt: 0 for nt in in_ch}
            exp_mask = {nt: np.zeros(0, dtype=bool) for nt in in_ch}
            a1_s = a2_s = s1_s = s2_s = updates = grad_none = 0
            loss_wsum = loss_bsum = gn_max = 0.0
            active_g, nonzero_g = set(), set()

            for c, ids in t.train_batches(ctx, spec, seed, epoch):
                ids_arr = np.asarray(ids, dtype=np.int64)
                sub = t.sample(ctx, spec, c, ids_arr, seed, epoch)
                hasher.update(f"c:{int(c)}\n".encode())
                for nt in sorted(sub.global_node_ids_by_type):
                    arr = np.ascontiguousarray(sub.global_node_ids_by_type[nt], dtype=np.int64)
                    hasher.update(f"n:{nt}:{arr.shape}:".encode())
                    hasher.update(arr.tobytes())
                    exp_tot[nt] = exp_tot.get(nt, 0) + int(arr.size)
                    if arr.size:
                        mk = exp_mask.get(nt, np.zeros(0, dtype=bool))
                        mx = int(arr.max())
                        if mx >= mk.size:
                            nm = np.zeros(mx + 1, dtype=bool)
                            nm[: mk.size] = mk
                            mk = nm
                        mk[arr] = True
                        exp_mask[nt] = mk
                for et in sorted(sub.edge_index_dict):
                    arr = np.ascontiguousarray(sub.edge_index_dict[et], dtype=np.int64)
                    hasher.update(f"e:{et}:{arr.shape}:".encode())
                    hasher.update(arr.tobytes())
                a1, a2, s1, s2 = _truncation(ctx, spec, sub, c, ids_arr)
                a1_s += a1
                a2_s += a2
                s1_s += s1
                s2_s += s2

                opt.zero_grad(set_to_none=True)
                logits, loss = t.loss_for(model, ctx, spec, sub, ids_arr, device)
                if not torch.isfinite(logits).all() or not torch.isfinite(loss).all():
                    raise FloatingPointError("Non-finite logits or loss")
                loss.backward()
                gn2 = 0.0
                for name, p in trainable:
                    if p.grad is None:
                        grad_none += 1
                        continue
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f"Non-finite grad in {name}")
                    active_g.add(name)
                    if bool(torch.any(p.grad != 0)):
                        nonzero_g.add(name)
                    gn2 += float(p.grad.detach().double().pow(2).sum().item())
                gn_max = max(gn_max, math.sqrt(gn2))
                opt.step()
                for p in model.parameters():
                    if not torch.isfinite(p.detach()).all():
                        raise FloatingPointError("Non-finite parameter")
                _cuda_mib(device)
                lv = float(loss.detach().item())
                loss_bsum += lv
                loss_wsum += lv * int(ids_arr.size)
                updates += 1
                seen_ids.append(ids_arr)

            if updates == 0 or not np.array_equal(np.sort(np.concatenate(seen_ids)), exp_train):
                raise ValueError("Incomplete or duplicate train coverage")
            train_s = time.perf_counter() - t0

            ti0 = time.perf_counter()
            val_ids, val_logits, val_probs = t.exact(model, ctx, spec, device)
            if (
                not np.array_equal(val_ids, exp_val)
                or val_logits.shape != val_ids.shape
                or val_probs.shape != val_ids.shape
            ):
                raise ValueError("Validation output shape or id mismatch")
            if not np.all(np.isfinite(val_logits)) or not np.all(np.isfinite(val_probs)):
                raise FloatingPointError("Non-finite validation logits or probs")
            val_y = np.asarray(y_all[val_ids], dtype=np.int64)
            val_steps = np.asarray(steps[val_ids], dtype=np.int64)
            vm = hgt_study.metrics(val_y, val_probs)
            ap = vm["ap"]
            if ap is None or not math.isfinite(ap):
                raise FloatingPointError("Non-finite validation AP")
            inference_s = time.perf_counter() - ti0
            p_alloc, p_res = _cuda_mib(device)
            max_alloc, max_res = max(max_alloc, p_alloc), max(max_res, p_res)

            is_best = ap > best_ap
            if is_best:
                best_ap, no_improve = ap, 0
                best = {
                    "ckpt": {
                        "model": _cpu_clone(model.state_dict()),
                        "optimizer": _cpu_clone(opt.state_dict()),
                        "epoch": epoch,
                        "seed": seed,
                        "rng_states": {
                            "python": random.getstate(),
                            "numpy": np.random.get_state(),
                            "torch_cpu": torch.get_rng_state().clone(),
                            "torch_cuda": (
                                [s.clone() for s in torch.cuda.get_rng_state_all()]
                                if device.type == "cuda" and torch.cuda.is_available()
                                else []
                            ),
                        },
                    },
                    "ids": np.asarray(val_ids, dtype=np.int64).copy(),
                    "y": val_y.copy(),
                    "steps": val_steps.copy(),
                    "logits": np.array(val_logits, copy=True),
                    "probs": np.array(val_probs, copy=True),
                    "metrics": vm,
                }
            else:
                no_improve += 1

            avail_tot, samp_tot = a1_s + a2_s, s1_s + s2_s
            rec = {
                "epoch": epoch,
                "ap": float(ap),
                "loss": float(loss_wsum / exp_train.size),
                "updates": updates,
                "seconds": time.perf_counter() - t0,
                "inference_s": inference_s,
                "train_s": train_s,
                "loss_batch_mean": float(loss_bsum / updates),
                "roc_auc": vm["roc_auc"],
                "sample_hash": hasher.hexdigest(),
                "train_nodes": int(exp_train.size),
                "exposure_total": exp_tot,
                "exposure_unique": {nt: int(mk.sum()) for nt, mk in exp_mask.items()},
                "available_edges": avail_tot,
                "sampled_edges": samp_tot,
                "truncated_edges": avail_tot - samp_tot,
                "available_edges_by_hop": [a1_s, a2_s],
                "sampled_edges_by_hop": [s1_s, s2_s],
                "truncated_edges_by_hop": [a1_s - s1_s, a2_s - s2_s],
                "grad_params_total": len(trainable),
                "grad_params_active": len(active_g),
                "grad_params_nonzero": len(nonzero_g),
                "grad_none_events": grad_none,
                "grad_norm_max": gn_max,
                "peak_allocated_mib": p_alloc,
                "peak_reserved_mib": p_res,
                "is_best": is_best,
                "no_improve": no_improve,
            }
            hist.write(json.dumps(rec, allow_nan=False) + "\n")
            hist.flush()
            if no_improve >= cfg["patience"]:
                break

    if best is None:
        raise RuntimeError("No best epoch recorded")
    torch.save(best["ckpt"], out / "best.pt")
    bp, bm = best["probs"], best["metrics"]
    t05 = bp.dtype.type(bm["at_0_5"]["threshold"])
    topt = bp.dtype.type(bm["at_opt"]["threshold"])
    np.savez(
        out / "vectors.npz",
        ids=best["ids"],
        y=best["y"],
        steps=best["steps"],
        logits=best["logits"],
        probs=bp,
        d05=bp >= t05,
        dopt=bp >= topt,
        thresholds=np.array([float(t05), float(topt)], dtype=np.float64),
    )
    (out / "metrics.json").write_text(
        json.dumps(bm, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "code": code,
        "seed": seed,
        "best_epoch": best["ckpt"]["epoch"],
        "best_ap": float(best_ap),
        "epochs_run": epochs_run,
        "peak_allocated_mib": max_alloc,
        "peak_reserved_mib": max_res,
    }
