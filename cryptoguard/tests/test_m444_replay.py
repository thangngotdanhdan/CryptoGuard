import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hashlib
from pathlib import Path
from types import SimpleNamespace

import hgt_study
import m444_replay
import numpy as np
import pytest
import torch

_CODE = "GS_T1_C0_BASE"
_RELS = (
    ("transaction", "to", "transaction"),
    ("address", "sends", "transaction"),
    ("transaction", "receives", "address"),
)
_STEPS = [32, 30, 34, 31, 33, 30, 32, 34]


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)

    def forward(self, x, edges):
        return self.lin(x["transaction"] if isinstance(x, dict) else x).squeeze(-1)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _patch_npz(path: Path, **updates) -> None:
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.array(z[k], copy=True) for k in z.files}
    for k, v in updates.items():
        d.pop(k, None) if v is None else d.__setitem__(k, v)
    np.savez(path, **d)


def _stage(tmp_path: Path, monkeypatch, logits_val, y_val, steps_val=None, name="s"):
    lv = np.asarray(logits_val, dtype=np.float32)
    yv = np.asarray(y_val, dtype=np.int64)
    sv = np.asarray(_STEPS[: lv.size] if steps_val is None else steps_val, dtype=np.int64)
    tx_steps = np.concatenate([[0], sv[:2], [31], sv[2:], [35]]).astype(np.int64)
    y_tx = np.concatenate([[-1], yv[:2], [-1], yv[2:], [1]]).astype(np.int64)
    val_ids = np.flatnonzero(
        (tx_steps >= 30) & (tx_steps <= 34) & ((y_tx == 0) | (y_tx == 1))
    ).astype(np.int64)
    x_tx = np.zeros((tx_steps.size, 2), dtype=np.float32)
    x_tx[val_ids, 0], x_tx[-1, 0] = lv, 9.0
    ctx = SimpleNamespace(
        tx_steps=tx_steps,
        y_tx=y_tx,
        addr_first_step=np.array([0, 30, 35], dtype=np.int64),
        y_addr=np.array([-1, 1, 0], dtype=np.int64),
        x_tx_scaled=x_tx,
        x_addr_scaled=np.zeros((3, 2), dtype=np.float32),
        store=SimpleNamespace(
            materialize_cutoff_edge_index_dict=lambda cutoff, edge_types: {
                et: np.array([[0], [0]], dtype=np.int64) for et in edge_types
            }
        ),
    )
    spec = SimpleNamespace(task="transaction", relations=_RELS)
    m = _TinyModel()
    with torch.no_grad():
        m.lin.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.float32))
        m.lin.bias.zero_()

    def exact(mod, c, bank, code, seed, dev):
        with torch.inference_mode():
            lg = (
                mod(
                    {
                        "transaction": torch.as_tensor(
                            c.x_tx_scaled[val_ids], dtype=torch.float32, device=dev
                        )
                    },
                    {},
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            pr = torch.sigmoid(torch.from_numpy(lg)).numpy().astype(np.float32)
        return val_ids.copy(), lg, pr

    stub = SimpleNamespace(
        codes=lambda: (_CODE,),
        make=lambda code, dev: (_TinyModel().to(dev), spec),
        exact=exact,
        analytical=lambda code: 3,
    )
    monkeypatch.setattr(m444_replay, "m444_model", stub)
    st = tmp_path / name
    st.mkdir(exist_ok=True)
    torch.save({"model": m.state_dict()}, st / "best.pt")
    ids, lg, pr = exact(m, ctx, None, _CODE, 7, torch.device("cpu"))
    topt = float(hgt_study._opt_threshold(yv, pr))
    np.savez(
        st / "vectors.npz",
        ids=ids,
        y=yv,
        steps=sv,
        logits=lg,
        probs=pr,
        d05=(pr >= np.float32(0.5)),
        dopt=(pr.astype(np.float64) >= topt),
        thresholds=np.array([0.5, topt], dtype=np.float64),
    )
    return ctx, st, stub


def test_exact_parity(tmp_path: Path, monkeypatch):
    ctx, st, stub = _stage(
        tmp_path,
        monkeypatch,
        [-2.0, -0.5, 1.5, -1.0, 0.8, -0.2, 0.4, 2.0],
        [0, 0, 1, 0, 1, 0, 1, 1],
    )
    assert {p.name for p in st.iterdir()} == {"best.pt", "vectors.npz"}
    pre = (_sha(st / "best.pt"), _sha(st / "vectors.npz"))
    rep = m444_replay.verify(ctx, None, _CODE, 7, st, "cpu")
    assert rep["passed"] is True and pre == (_sha(st / "best.pt"), _sha(st / "vectors.npz"))
    assert rep["hashes"]["sidecars_checked"] == [] and rep["reloads"]["count"] == 3
    assert (
        rep["fp32_scan"]["max_prob_abs_diff"] == 0.0
        and rep["cpu_fp64_diagnostic"]["gating"] is False
    )
    orig, calls = stub.exact, [0]

    def drift(*a):
        ids, lg, pr = orig(*a)
        calls[0] += 1
        if calls[0] == 2:
            lg = lg.copy()
            lg[0] = np.nextafter(lg[0], np.float32(np.inf))
            pr = torch.sigmoid(torch.from_numpy(lg)).numpy().astype(np.float32)
        return ids, lg, pr

    stub.exact = drift
    with pytest.raises(ValueError, match="bytes differ"):
        m444_replay.verify(ctx, None, _CODE, 7, st, "cpu")


@pytest.mark.parametrize(
    "kind",
    [
        "bad_pt",
        "no_model_key",
        "weight_drift",
        "bad_npz",
        "missing_key",
        "thr_dtype",
        "thr_val",
        "mid_tamper",
    ],
)
def test_corruption(tmp_path: Path, monkeypatch, kind: str):
    ctx, st, _ = _stage(
        tmp_path,
        monkeypatch,
        [-2.0, -0.5, 1.5, -1.0, 0.8, -0.2, 0.4, 2.0],
        [0, 0, 1, 0, 1, 0, 1, 1],
        name=kind,
    )
    if kind == "bad_pt":
        (st / "best.pt").write_bytes(b"corrupt")
    elif kind == "no_model_key":
        torch.save({"other": {}}, st / "best.pt")
    elif kind == "weight_drift":
        ck = torch.load(st / "best.pt", map_location="cpu", weights_only=True)
        ck["model"]["lin.bias"] = ck["model"]["lin.bias"] + 0.1
        torch.save(ck, st / "best.pt")
    elif kind == "bad_npz":
        (st / "vectors.npz").write_bytes(b"corrupt")
    elif kind == "missing_key":
        _patch_npz(st / "vectors.npz", dopt=None)
    elif kind == "thr_dtype":
        with np.load(st / "vectors.npz", allow_pickle=False) as z:
            _patch_npz(st / "vectors.npz", thresholds=z["thresholds"].astype(np.float32))
    elif kind == "thr_val":
        _patch_npz(st / "vectors.npz", thresholds=np.array([0.5, 0.99], dtype=np.float64))
    elif kind == "mid_tamper":
        orig = m444_replay.scan

        def tamper(*a):
            out = orig(*a)
            with (st / "vectors.npz").open("ab") as f:
                f.write(b"\x00")
            return out

        monkeypatch.setattr(m444_replay, "scan", tamper)
    exc = Exception if kind in ("bad_pt", "bad_npz") else ValueError
    with pytest.raises(exc):
        m444_replay.verify(ctx, None, _CODE, 7, st, "cpu")
