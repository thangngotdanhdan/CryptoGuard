from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rgcn_protocol_repeats import identical, repeat


class _FakeRGCN(nn.Module):
    def __init__(self, drift: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.tensor([[1.0, -0.5, 0.25]], dtype=torch.float32))
        self.calls = 0
        self.drift = drift

    def forward(
        self,
        x: dict[str, torch.Tensor],
        ei: dict[tuple[str, str, str], torch.Tensor],
    ) -> torch.Tensor:
        self.calls += 1
        out = self.proj(x["node"]).squeeze(-1)
        if self.drift != 0.0:
            out = out + self.drift * float(self.calls - 1)
        return out


def _sample_inputs() -> tuple[dict[str, torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
    x = {
        "node": torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [0.5, -1.0, 0.0],
                [-2.0, 0.0, 4.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
    }
    ei = {("node", "rel", "node"): torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.int64)}
    return x, ei


def _with_determinism(enabled: bool, warn_only: bool):
    prev_enabled = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()

    class _Ctx:
        def __enter__(self):
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

        def __exit__(self, exc_type, exc_val, exc_tb):
            torch.use_deterministic_algorithms(prev_enabled, warn_only=prev_warn)

    return _Ctx()


def test_repeat_identical_and_reordered_targets() -> None:
    model = _FakeRGCN().eval()
    x, ei = _sample_inputs()
    targets = np.array([3, 1, 0], dtype=np.int64)

    with _with_determinism(True, False):
        res = repeat(model, x, ei, targets)

    assert model.calls == 3
    assert res["logits"].shape == (3, 3)
    assert res["p"].shape == (3, 3)
    assert res["logits"].dtype == np.float32
    assert res["p"].dtype == np.float32
    assert res["logits"].flags["C_CONTIGUOUS"]
    assert res["p"].flags["C_CONTIGUOUS"]
    assert identical(res["logits"])
    assert identical(res["p"])

    expected_logits = np.array([0.0, 1.0, 0.75], dtype=np.float32)
    np.testing.assert_allclose(res["logits"][0], expected_logits, rtol=0.0, atol=0.0)


def test_identical_distinguishes_signed_zero_and_one_ulp() -> None:
    pos_zero = np.float32(0.0)
    neg_zero = np.float32(-0.0)
    arr_zero = np.array([[pos_zero, 1.0], [neg_zero, 1.0], [pos_zero, 1.0]], dtype=np.float32)
    assert not identical(arr_zero)

    one = np.float32(1.0)
    one_ulp = np.nextafter(one, np.float32(2.0))
    arr_ulp = np.array([[one, 2.0], [one_ulp, 2.0], [one, 2.0]], dtype=np.float32)
    assert not identical(arr_ulp)

    arr_same = np.array([[one, neg_zero], [one, neg_zero], [one, neg_zero]], dtype=np.float32)
    assert identical(arr_same)


def test_determinism_and_eval_gates() -> None:
    x, ei = _sample_inputs()
    targets = np.array([0, 1], dtype=np.int64)

    model_train = _FakeRGCN().train()
    with _with_determinism(True, False), pytest.raises(RuntimeError):
        repeat(model_train, x, ei, targets)

    model_eval = _FakeRGCN().eval()
    with _with_determinism(False, False), pytest.raises(RuntimeError):
        repeat(model_eval, x, ei, targets)

    with _with_determinism(True, True), pytest.raises(RuntimeError):
        repeat(model_eval, x, ei, targets)


def test_smoke_retains_deliberately_different_valid_calls() -> None:
    model = _FakeRGCN(drift=0.25).eval()
    x, ei = _sample_inputs()
    targets = np.array([0, 2], dtype=np.int64)

    with _with_determinism(True, False):
        res = repeat(model, x, ei, targets)

    assert model.calls == 3
    assert not identical(res["logits"])
    assert not identical(res["p"])
    assert not np.array_equal(res["p"][0], res["p"][1])


def test_invalid_inputs_rejected() -> None:
    model = _FakeRGCN().eval()
    x, ei = _sample_inputs()

    with _with_determinism(True, False):
        with pytest.raises(ValueError):
            repeat(model, x, ei, np.array([-1, 0], dtype=np.int64))
        with pytest.raises(ValueError):
            repeat(model, x, ei, np.array([0, 4], dtype=np.int64))

        class _Float64Model(nn.Module):
            def forward(self, x_in, ei_in):
                return x_in["node"][:, 0].to(torch.float64)

        with pytest.raises(ValueError):
            repeat(_Float64Model().eval(), x, ei, np.array([0, 1], dtype=np.int64))
