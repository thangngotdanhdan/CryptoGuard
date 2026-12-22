"""Synthetic unit tests for hgt_study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hgt_study


def test_configs_and_pairs() -> None:
    configs = [hgt_study.config(code, seed) for code in hgt_study.CODES for seed in hgt_study.SEEDS]
    assert len(configs) == 18
    assert len({(c["code"], c["seed"]) for c in configs}) == 18
    assert len(hgt_study.PAIRS) == 8
    for cfg in configs:
        json.dumps(cfg)
        assert cfg["lr"] == 0.001
        assert cfg["weight_decay"] == 0.0005
        assert cfg["max_epochs"] == 200
        assert cfg["patience"] == 20
        assert cfg["batch_size"] == 1024
        assert cfg["neighbor_sampling"] == "total_budget_waterfill"
        assert cfg["neighbor_fanout"] == [15, 10]
        assert cfg["exact_validation"] is True
        assert cfg["width"] == 64
        assert cfg["heads"] == 4
        assert cfg["layers"] == 2
        assert cfg["dropout"] == 0.3


def test_optimizer_factory() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 1)
    opt = hgt_study.optimizer(model)
    assert isinstance(opt, torch.optim.Adam)
    assert opt.defaults["lr"] == 0.001
    assert opt.defaults["weight_decay"] == 0.0005


def test_metrics_ties_margins_float32() -> None:
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    p = np.array([0.5, 0.5, 0.8, 0.2, 0.9, 0.1], dtype=np.float32)
    res = hgt_study.metrics(y, p)
    json.dumps(res)
    assert res["dtype"] == "float32"
    at_half = res["at_0_5"]
    assert at_half["ties"] == {"pos": 1, "neg": 1}
    expected_below = float(np.float32(0.5) - np.float32(0.2))
    expected_above = float(np.float32(0.8) - np.float32(0.5))
    assert at_half["nearest_margin_below"] == pytest.approx(expected_below, rel=0, abs=0)
    assert at_half["nearest_margin_above"] == pytest.approx(expected_above, rel=0, abs=0)
    assert at_half["at_ge"]["tp"] == 3
    assert at_half["strict_gt"]["tp"] == 2
    assert at_half["prev_representable"]["threshold"] == float(
        np.nextafter(np.float32(0.5), np.float32(-np.inf))
    )
    assert at_half["next_representable"]["threshold"] == float(
        np.nextafter(np.float32(0.5), np.float32(np.inf))
    )


def test_metrics_undefined_and_invalid() -> None:
    res_zero_pos = hgt_study.metrics([0, 0, 0], np.array([0.1, 0.5, 0.9], dtype=np.float32))
    assert res_zero_pos["ap"] is None
    assert res_zero_pos["roc_auc"] is None
    assert res_zero_pos["at_0_5"]["at_ge"]["recall"] is None

    res_all_pos = hgt_study.metrics([1, 1, 1], np.array([0.1, 0.5, 0.9], dtype=np.float32))
    assert res_all_pos["ap"] == pytest.approx(1.0)
    assert res_all_pos["roc_auc"] is None

    for bad in (
        np.array([0.1, np.nan, 0.5]),
        np.array([0.1, np.inf, 0.5]),
        np.array([-0.1, 0.2, 0.5]),
        np.array([0.1, 1.01, 0.5]),
    ):
        with pytest.raises(ValueError):
            hgt_study.metrics([0, 1, 0], bad)


def test_opt_threshold_matches_bruteforce_with_ties() -> None:
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.9, 0.7, 0.7, 0.7, 0.3, 0.3, 0.1], dtype=np.float32)
    res = hgt_study.metrics(y, p)

    best_f1 = -1.0
    candidates: list[tuple[float, float]] = []
    for thr in np.unique(p):
        pred = p >= thr
        tp = int(np.sum((y == 1) & pred))
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & (~pred)))
        f1 = (2 * tp) / (2 * tp + fp + fn)
        candidates.append((float(thr), f1))
        best_f1 = max(best_f1, f1)
    expected_thr = max(t for t, f1 in candidates if f1 >= best_f1 - 1e-12)
    assert res["at_opt"]["threshold"] == pytest.approx(expected_thr, rel=0, abs=0)


def test_paired_statistics_and_mismatch_rejection() -> None:
    all_codes = set(hgt_study.CODES) | {rhs for _, rhs in hgt_study.PAIRS}
    table: dict[tuple[str, int], tuple[str, float]] = {}
    for code in all_codes:
        for seed in hgt_study.SEEDS:
            base = 0.80 if code.startswith("H") else 0.75
            if code in ("H-T2", "H-A2"):
                base = 0.82
            table[(code, seed)] = (f"hash-{seed}", base + 0.001 * (seed % 7))

    out = hgt_study.paired(table)
    assert len(out) == 8
    first = out["H-T1 - G-T1"]
    assert first["mean_pp"] == pytest.approx(5.0)
    assert first["favorable"] == 3

    bad_hash = dict(table)
    bad_hash[("G-T1", 42)] = ("wrong-hash", 0.75)
    with pytest.raises(ValueError):
        hgt_study.paired(bad_hash)

    missing = dict(table)
    del missing[("G-T1", 42)]
    with pytest.raises(ValueError):
        hgt_study.paired(missing)
