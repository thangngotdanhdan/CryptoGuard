"""Aggregate release arithmetic, chronology and synthetic ties."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "cryptoguard/reports/temporal_gnn"


def rows(file):
    return list(csv.DictReader((BASE / (file + ".csv")).read_text("utf8").splitlines()))


def test_inventory():
    manifest = json.loads((BASE / "integrity.json").read_bytes())
    snapshot = BASE.parent / "controlled_comparison/m410_document_snapshot.json"
    archive = json.loads(snapshot.read_bytes())
    expected = {
        "cryptoguard/docs/TRACK_B_ROADMAP.md",
        "cryptoguard/README.md",
        ".gitattributes",
        "cryptoguard/notebooks/README.md",
        "README.md",
        "cryptoguard/tests/test_m410_release.py",
    }
    assert set(archive) == expected
    assert expected <= set(manifest["files"])
    for key, h in manifest["files"].items():
        f = ROOT / key
        assert f.resolve().is_relative_to(ROOT)
        raw = archive[key].encode("utf8") if key in expected else f.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == h
    book = json.loads(
        (ROOT / "cryptoguard/notebooks/15_elliptic_pp_temporal_gnn.ipynb").read_bytes()
    )
    out = [o for c in book["cells"] for o in c.get("outputs", [])]
    assert len(out) == 7 and all("image/png" in o["data"] for o in out)


def test_accounting():
    hist = rows("benchmark")
    past = list(
        csv.DictReader(
            (BASE.parent / "temporal_stacking/benchmark.csv").read_text("utf8").splitlines()
        )
    )
    assert len(hist) == 76 and hist[:70] == past
    for task in ("transaction", "address"):
        f, t0 = [
            next(
                float(x["ap_mean"])
                for x in hist
                if x["task"] == task and x["study"] == study and x["configuration"] == arm
            )
            for study, arm in [("M4.8.1", "F"), ("M4.10", "T0")]
        ]
        assert math.isclose(f, t0, abs_tol=1e-12)
    assert 201 + sum(3 for x in hist[70:] if x["configuration"] != "T0") == 213


def test_paired():
    agg = {(r["task"], r["arm"]): r for r in rows("aggregate")}
    assert len(agg) == 6 and len(rows("paired")) == 54
    for r in rows("paired"):
        left, right = r["contrast"].split("-")
        metric = r["metric"] + "_mean"
        expected = float(agg[r["task"], left][metric]) - float(agg[r["task"], right][metric])
        assert abs(expected - float(r["mean"])) < 1e-10
        if metric == "ap_mean":
            assert abs(100 * expected - float(r["mean_pp"])) < 1e-9
            assert float(r["fp64_reversals"]) == 0


def test_tied_pairs():
    import numpy as np
    from m410_math import group_stats

    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    p = np.array([0.7, 0.7, 0.2, 0.5, 0.5, 0.6, 0.6, 0.5])
    x = np.array([1, 1, 1, 2, 2, 2, 3, 4])
    compared = [
        (p[i], p[j])
        for i in range(len(y))
        for j in range(len(y))
        if y[i] == 1 and y[j] == 0 and x[i] == x[j]
    ]
    actual = group_stats(x[:, None], y, p)
    assert actual["excluded"] == 2 and actual["pairs"] == len(compared)
    assert actual["concordance"] == sum(
        1 if u > v else 0.5 if u == v else 0 for u, v in compared
    ) / len(compared)
    assert group_stats(x[:, None], y, p * 0)["concordance"] == 0.5
