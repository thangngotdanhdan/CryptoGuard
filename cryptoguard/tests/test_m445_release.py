"""Check the five-study benchmark and matched transfer effects offline."""

import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports/heterogeneous/mtl"


def rows(name):
    return list(csv.DictReader((DIR / (name + ".csv")).read_text("utf8").splitlines()))


def test_benchmark():
    data = rows("benchmark")
    assert len({(x["study"], x["configuration"]) for x in data}) * 3 == 129
    assert len(data) == 46
    for task, winner in (("address", "HGT_A1_C1_DSE"), ("transaction", "MT-TX")):
        assert (
            max((x for x in data if x["task"] == task), key=lambda x: float(x["ap_mean"]))[
                "configuration"
            ]
            == winner
        )
    assert len(list((ROOT / "notebooks").glob("12*.ipynb"))) == 1


def test_paired_release():
    data = rows("aggregate")
    scores = {(x["arm"], x["task"]): float(x["ap_mean"]) for x in data}
    assert len(scores) == 8
    pairs = rows("pairs")
    assert len(pairs) == 10
    for x in pairs:
        task = x["task"]
        diff = scores[x["arm"], task] - scores[x["reference"], task]
        values = [float(x[k]) for k in ("d1", "d2", "d3")]
        assert float(x["mean"]) == pytest.approx(100 * diff, abs=0.000102)
        assert sum(values) / 3 == pytest.approx(float(x["mean"]), abs=0.0000011)
        if x["reference"] != "MT-EQUAL":
            assert all(v > 0 if task == "address" else v < 0 for v in values)
