"""Offline checks for aggregate-only Notebook 13."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "cryptoguard/reports/hybrid"


def rows(name):
    return list(csv.DictReader((BASE / (name + ".csv")).read_text("utf8").splitlines()))


def test_public_manifest():
    files = json.loads((BASE / "integrity.json").read_text("utf8"))["files"]
    # Check previous bytes of shared documents against the original M4.8 manifest.
    archive = json.loads(
        (ROOT / "cryptoguard/reports/temporal_stacking/m48_document_snapshot.json").read_text(
            "utf8"
        )
    )
    assert set(archive) == {
        ".gitattributes",
        "README.md",
        "cryptoguard/README.md",
        "cryptoguard/notebooks/README.md",
        "cryptoguard/docs/TRACK_B_ROADMAP.md",
        "cryptoguard/tests/test_m48_release.py",
    }
    for path, digest in files.items():
        assert (ROOT / path).resolve().is_relative_to(ROOT)
        raw = archive[path].encode("utf8") if path in archive else (ROOT / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest


def test_accepted_counts_and_paired_effects():
    hist = rows("benchmark")
    assert len(hist) == 58
    # Multi-task heads share one fit. Hybrid arms are fitted separately by task.
    historical = {(r["study"], r["configuration"]) for r in hist if r["study"] != "M4.8"}
    hybrid = {(r["task"], r["configuration"]) for r in hist if r["study"] == "M4.8"}
    assert (len(historical), len(hybrid)) == (43, 12)
    assert 3 * (len(historical) + len(hybrid)) == 165
    means = {(r["task"], r["arm"]): float(r["ap_mean"]) for r in rows("aggregate")}
    assert len(means) == 12
    comps = rows("paired")
    assert len({(r["task"], r["contrast"]) for r in comps}) == 10
    for r in comps:
        t = r["task"]
        x, y = r["contrast"].split("-")
        assert math.isclose(100 * (means[t, x] - means[t, y]), float(r["mean_pp"]), abs_tol=1e-10)
        assert r["stable"] == "True"
        if y == "X":
            assert int(r["wins"]) == 3
    for r in hist:
        if r["study"] == "M4.8":
            assert means[r["task"], r["configuration"]] == float(r["ap_mean"])


def test_groups_and_calibration():
    g = rows("group_means")
    for task in ("transaction", "address"):
        for arm in ("X", "XZ", "Z", "XS", "XN"):
            sub = [r for r in g if r["task"] == task and r["arm"] == arm]
            assert math.isclose(sum(float(r["gain_share"]) for r in sub), 1)
    assert all(float(r["splits"]) == 0 for r in g if r["task"] == "address" and r["group"] == "S")
    data = {r["arm"]: r for r in rows("aggregate") if r["task"] == "address"}
    for name in ("ece_mean", "brier_mean"):
        assert float(data["X"][name]) < float(data["XZ"][name])
