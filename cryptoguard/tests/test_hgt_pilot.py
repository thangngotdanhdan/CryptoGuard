import csv
import json
import shutil
from pathlib import Path

import hgt_pilot_audit
import hgt_pilot_fit
import hgt_pilot_verify
import hgt_study
import hgt_temporal as t
import numpy as np
import pytest
import torch
from test_hgt_temporal import _all_relations, _make_ctx

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _cpu_env():
    torch.set_num_threads(1)
    torch.manual_seed(42)


def _ctx():
    ctx = _make_ctx(_all_relations(t.specs()))
    ctx.in_channels_by_type = lambda: {"transaction": 18, "address": 19}
    return ctx


def _row(code: str, seed: int = 42) -> dict:
    spec = t.specs()[code.split("-", 1)[1]]
    return {
        "code": code,
        "seed": seed,
        "uniform": code.startswith("U"),
        "config": hgt_study.config(code, seed),
        "relation_triples": list(map(list, spec.relations)),
    }


def _ap(rec):
    if not isinstance(rec, dict):
        return None
    vals = [rec.get(k) for k in ("val_ap", "ap", "validation_ap")] + [
        rec[k].get("ap")
        for k in ("val_metrics", "metrics", "val", "eval")
        if isinstance(rec.get(k), dict)
    ]
    return next((float(v) for v in vals if v is not None and v != ""), None)


def _history(out_dir: Path, fit_res):
    cands = []
    for p in sorted(out_dir.glob("*.jsonl")):
        cands.append(
            [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        )
    for p in [out_dir / "history.json", *sorted(out_dir.glob("*.json"))]:
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            cands.extend(
                [d]
                if isinstance(d, list)
                else [v for v in d.values() if isinstance(v, list)]
                if isinstance(d, dict)
                else []
            )
    for p in sorted(out_dir.glob("*.csv")):
        cands.append(list(csv.DictReader(p.read_text(encoding="utf-8").splitlines())))
    cands.extend(
        [fit_res]
        if isinstance(fit_res, list)
        else list(fit_res.values())
        if isinstance(fit_res, dict)
        else []
    )
    return next(c for c in cands if isinstance(c, list) and c and _ap(c[0]) is not None)


@pytest.mark.parametrize("code", hgt_study.CODES)
def test_pilot_fit_audit_verify(code: str, tmp_path: Path):
    ctx, row = _ctx(), _row(code)
    aps = [_ap(r) for r in _history(tmp_path, hgt_pilot_fit.fit(ctx, row, tmp_path, CPU))]
    assert all(a is not None and np.isfinite(a) for a in aps)
    best, stale = float("-inf"), 0
    for ap in aps:
        assert stale < 20
        best, stale = (ap, 0) if ap > best else (best, stale + 1)
    assert len(aps) == min(aps.index(max(aps)) + 21, 200)
    hgt_pilot_audit.audit(tmp_path)
    assert (
        isinstance(hgt_pilot_verify.verify(ctx, row, tmp_path, CPU), dict)
        and (tmp_path / "independent.npz").is_file()
    )


def test_verify_fails_on_altered_logits(tmp_path: Path):
    ctx, row, orig, bad = _ctx(), _row("H-T1"), tmp_path / "orig", tmp_path / "bad"
    orig.mkdir()
    hgt_pilot_fit.fit(ctx, row, orig, CPU)
    shutil.copytree(orig, bad)
    assert isinstance(hgt_pilot_verify.verify(ctx, row, orig, CPU), dict)
    assert (orig / "independent.npz").is_file() and not (bad / "independent.npz").exists()
    vp = bad / "vectors.npz"
    with np.load(vp) as z:
        data = {k: z[k].copy() for k in z.files}
    key = "logits" if "logits" in data else next(k for k in data if "logit" in k)
    arr = data[key]
    u = np.uint32 if arr.dtype == np.float32 else np.uint64
    bits, idx = arr.view(u).copy(), int(np.argmax(np.abs(arr)))
    hi = abs(float(arr.flat[idx])) > 1e-4
    bits.reshape(-1)[idx] ^= u(1 << ((22 if hi else 30) if u is np.uint32 else (51 if hi else 62)))
    np.savez(vp, **{**data, key: bits.view(arr.dtype)})
    with pytest.raises(ValueError, match="Bitwise mismatch vs vectors"):
        hgt_pilot_verify.verify(ctx, row, bad, CPU)


def test_reject_wrong_seed(tmp_path: Path):
    row = _row("H-T1")
    row["seed"], row["config"] = 99, {**row["config"], "seed": 99}
    with pytest.raises(ValueError, match="Pilot requires seed 42 only"):
        hgt_pilot_fit.fit(_ctx(), row, tmp_path, CPU)


def test_reject_nonfinite_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig = t.loss_for

    def _nan(*a, **k):
        logits, loss = orig(*a, **k)
        return logits, loss * float("nan")

    monkeypatch.setattr(t, "loss_for", _nan)
    if hasattr(hgt_pilot_fit, "loss_for"):
        monkeypatch.setattr(hgt_pilot_fit, "loss_for", _nan)
    with pytest.raises(FloatingPointError, match="Non-finite logits or loss"):
        hgt_pilot_fit.fit(_ctx(), _row("H-T1"), tmp_path, CPU)
