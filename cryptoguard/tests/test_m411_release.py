"""Public integrity and aggregate arithmetic for the controlled comparison."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "cryptoguard/reports/controlled_comparison"
EXPECTED = {
    "cryptoguard/reports/controlled_comparison/benchmark.csv",
    "cryptoguard/README.md",
    "cryptoguard/notebooks/16_elliptic_pp_controlled_comparison.ipynb",
    "README.md",
    "cryptoguard/tests/test_m411_controls.py",
    "cryptoguard/docs/TRACK_B_ROADMAP.md",
    "cryptoguard/reports/controlled_comparison/snapshot_ap.csv",
    "cryptoguard/scripts/m411_controls.py",
    "cryptoguard/docs/M411_COMPARISON.md",
    "cryptoguard/reports/controlled_comparison/coverage.csv",
    ".gitattributes",
    "cryptoguard/tests/test_m411_release.py",
    "cryptoguard/reports/controlled_comparison/m410_document_snapshot.json",
    "cryptoguard/reports/controlled_comparison/aggregate.csv",
    "cryptoguard/notebooks/README.md",
    "cryptoguard/reports/controlled_comparison/paired.csv",
    "cryptoguard/tests/test_m410_release.py",
}


def rows(name):
    with (BASE / (name + ".csv")).open(encoding="utf8", newline="") as data:
        return list(csv.DictReader(data))


def test_current_inventory():
    files = json.loads((BASE / "integrity.json").read_bytes())["files"]
    assert set(files) == EXPECTED
    for name, digest in files.items():
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    book = json.loads(
        (ROOT / "cryptoguard/notebooks/16_elliptic_pp_controlled_comparison.ipynb").read_bytes()
    )
    outputs = [o for cell in book["cells"] for o in cell.get("outputs", [])]
    assert len(outputs) == 4 and all(
        set(o["data"]) == {"image/png"} and o["output_type"] == "display_data" for o in outputs
    )
    assert len({o["data"]["image/png"] for o in outputs}) == 4


def test_unique_experiments():
    previous = (BASE.parent / "temporal_gnn/benchmark.csv").read_bytes()
    assert (BASE / "benchmark.csv").read_bytes().startswith(previous)
    hist = rows("benchmark")
    assert len(hist) == 80
    assert [(r["study"], r["configuration"], r["task"]) for r in hist[76:]] == [
        ("M4.11", arm, t) for t in ("transaction", "address") for arm in ("R", "P")
    ]
    keys = {
        (r["study"], r["configuration"], "shared" if r["study"] == "MTL" else r["task"])
        for r in hist
        if (r["study"], r["configuration"]) != ("M4.10", "T0")
    }
    assert len(keys) == 75 and len(keys) * 3 == 225
    for r in rows("aggregate"):
        mapping = {"S2": "T0", "S3": "T1", "S4": "T2"}
        arm = r["arm"]
        ref = next(
            h
            for h in hist
            if h["task"] == r["task"]
            and h["configuration"] == mapping.get(arm, arm)
            and h["study"] == ("M4.10" if arm in mapping else "M4.11")
        )
        for field, col in [("ap_mean", "ap_mean"), ("ap_std", "ap_sd")]:
            assert abs(float(r[field]) - float(ref[col])) < 1e-12


def test_contrasts():
    agg = {(r["task"], r["arm"]): r for r in rows("aggregate")}
    pairs = rows("paired")
    assert len(agg) == 10 and len(pairs) == 90
    primary = {}
    for r in pairs:
        left, right = r["contrast"].split("-")
        t = r["task"]
        field = r["metric"] + "_mean"
        delta = float(agg[t, left][field]) - float(agg[t, right][field])
        assert math.isclose(delta, float(r["mean"]), rel_tol=0, abs_tol=1e-10)
        assert sum(int(r[k]) for k in ("positive", "ties", "negative")) == 3
        if r["endpoint"] == "primary":
            assert r["contrast"] == "S3-P" and field == "ap_mean" and r["verdict"] == "inconclusive"
            assert abs(100 * delta - float(r["mean_pp"])) < 1e-9
            primary[t] = round(100 * delta, 3)
    assert primary == {"transaction": -0.039, "address": -2.586}
    assert len(rows("coverage")) == 8 and len(rows("snapshot_ap")) == 10
    for r in rows("coverage"):
        assert (
            0
            < float(r["changed_targets_per_targets"])
            <= float(r["reuse_targets_per_targets"])
            <= 1
        )
