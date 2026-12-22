from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rgcn_replay


class _DummyScaler:
    def __init__(self, mean: list[float], scale: list[float]) -> None:
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)


class _DummyModel(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)


def _score_fn(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    mean_p = float(np.mean(p_arr))
    pos_rate = float(np.mean(y_arr))
    return {
        "ap": mean_p * 0.5 + pos_rate * 0.5,
        "roc_auc": 0.75,
        "f1_05": 0.6,
        "f1_opt": 0.65,
        "precision_opt": 0.7,
        "recall_opt": 0.6,
        "mcc_opt": 0.4,
        "threshold_opt": 0.45,
    }


def _make_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()

    ids = np.array(["a", "b", "c", "d", "e", "f"])
    steps = np.array([29, 30, 31, 32, 33, 34])
    y = np.array([0, 0, 1, 0, 1, 1], dtype=np.int64)
    tr = np.array([True, False, False, False, False, False])
    va = np.array([False, True, True, True, True, True])
    idx = np.flatnonzero(va)
    p = np.array([0.1, 0.8, 0.2, 0.9, 0.7], dtype=np.float64)

    metrics = _score_fn(y[idx], p)
    dec05 = (p >= 0.5).astype(np.int64)
    dec_opt = (p >= metrics["threshold_opt"]).astype(np.int64)

    np.savez(
        run_dir / "scores.npz",
        indices=idx,
        ids=ids[idx],
        steps=steps[idx],
        y=y[idx],
        p=p,
        decision05=dec05,
        decision_opt=dec_opt,
    )

    model = _DummyModel()
    torch.save(model.state_dict(), run_dir / "weights.pt")
    param_count = sum(int(par.numel()) for par in model.parameters())

    history = [
        {"epoch": e, "updates": 4, "loss": 0.5 / e, "val_ap": 0.8 if e == 2 else 0.7}
        for e in range(1, 23)
    ]
    (run_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")

    summary = {
        "run_id": "r1",
        "seed": 42,
        "code": "T1",
        "mode": "directed",
        "held_out_evaluated": False,
        "best_epoch": 2,
        "epochs": 22,
        "updates": 88,
        "parameters": param_count,
        **metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    prep = {
        "tx_prep_meta": {"v": 1},
        "addr_prep_meta": {"v": 2},
        "tx_scaler": {"mean_": [0.0, 1.0], "scale_": [1.0, 2.0]},
        "addr_scaler": {"mean_": [0.5], "scale_": [1.5]},
    }
    (run_dir / "preprocessing.json").write_text(json.dumps(prep), encoding="utf-8")

    ctx = SimpleNamespace(
        tx_prep_meta={"v": 1},
        addr_prep_meta={"v": 2},
        tx_scaler=_DummyScaler([0.0, 1.0], [1.0, 2.0]),
        addr_scaler=_DummyScaler([0.5], [1.5]),
        in_channels_by_type=lambda: {"tx": 2, "addr": 1},
    )
    spec = SimpleNamespace(task="transaction", relations=["tx_to_tx"])
    run = {"run_id": "r1", "config": {"code": "T1", "mode": "directed", "seed": 42}}
    row = {"parameters": param_count, "batches_per_epoch": 4}

    monkeypatch.setattr(rgcn_replay, "RGCN", _DummyModel)
    monkeypatch.setattr(rgcn_replay.v, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(rgcn_replay.v, "fields", lambda _c, _t: (ids, steps, y, tr, va))
    monkeypatch.setattr(rgcn_replay.v, "score", _score_fn)
    monkeypatch.setattr(
        rgcn_replay.t,
        "exact",
        lambda _m, _c, _s, _d: (idx.copy(), p.copy(), {"ok": True}),
    )
    monkeypatch.setattr(
        rgcn_replay.v,
        "full",
        lambda _c, _e, _s, _m, c, _i: p[steps[idx] == c].copy(),
    )
    monkeypatch.setattr(
        rgcn_replay.v,
        "perturb",
        lambda _c, _s, _m, c, _i, _pr: {"cutoff": int(c), "changed_if_future_allowed": 1},
    )

    return ctx, None, spec, run, run_dir, row


def test_replay_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, edges, spec, run, run_dir, row = _make_fixture(tmp_path, monkeypatch)
    out = rgcn_replay.replay(ctx, edges, spec, run, run_dir, row)
    assert out["replay_error"] == 0.0
    assert out["prefix_error"] == 0.0
    assert out["metric_error"] == 0.0
    assert len(out["controls"]) == 4
    assert len(out["cutoffs"]) == 5
    assert out["cutoffs"][0]["ap"] is None
    assert out["cutoffs"][0]["reason"] == "single_class"
    assert out["replay_deltas"]["decision05_diffs"] == 0
    assert out["prefix_deltas"]["decision_opt_diffs"] == 0


def test_replay_tampered_summary_metric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, edges, spec, run, run_dir, row = _make_fixture(tmp_path, monkeypatch)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["ap"] = float(summary["ap"]) + 1e-6
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="Saved metrics"):
        rgcn_replay.replay(ctx, edges, spec, run, run_dir, row)


def test_replay_tampered_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, edges, spec, run, run_dir, row = _make_fixture(tmp_path, monkeypatch)
    npz_path = run_dir / "scores.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["decision05"][0] = 1 - data["decision05"][0]
    np.savez(npz_path, **data)

    with pytest.raises(ValueError, match="decision05"):
        rgcn_replay.replay(ctx, edges, spec, run, run_dir, row)


def test_replay_tampered_history_patience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, edges, spec, run, run_dir, row = _make_fixture(tmp_path, monkeypatch)
    hist_path = run_dir / "history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8"))
    history.pop()
    hist_path.write_text(json.dumps(history), encoding="utf-8")

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["epochs"] = len(history)
    summary["updates"] = len(history) * 4
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="patience 20"):
        rgcn_replay.replay(ctx, edges, spec, run, run_dir, row)


def test_replay_non_t1_no_perturb_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, edges, spec, run, run_dir, row = _make_fixture(tmp_path, monkeypatch)
    run["config"]["code"] = "m441"
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["code"] = "m441"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    def _fail_perturb(*_args, **_kwargs):
        raise AssertionError("v.perturb must not be called for non-T1")

    monkeypatch.setattr(rgcn_replay.v, "perturb", _fail_perturb)
    out = rgcn_replay.replay(ctx, edges, spec, run, run_dir, row)
    assert out["controls"] == []
