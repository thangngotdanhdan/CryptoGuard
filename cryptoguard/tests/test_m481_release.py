"""Public aggregate integrity and temporal benchmark accounting."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "cryptoguard/reports/temporal_stacking"


def rows(name):
    return list(csv.DictReader((BASE / (name + ".csv")).read_text("utf8").splitlines()))


def test_snapshot():
    files = json.loads((BASE / "integrity.json").read_bytes())["files"]
    archive = json.loads((BASE.parent / "temporal_gnn/m481_document_snapshot.json").read_bytes())
    assert set(archive) == {
        ".gitattributes",
        "README.md",
        "cryptoguard/README.md",
        "cryptoguard/notebooks/README.md",
        "cryptoguard/docs/TRACK_B_ROADMAP.md",
        "cryptoguard/tests/test_m481_release.py",
    }
    for name, digest in files.items():
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT)
        raw = archive[name].encode("utf8") if name in archive else path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
    book = json.loads(
        (ROOT / "cryptoguard/notebooks/14_elliptic_pp_temporal_stacking.ipynb").read_bytes()
    )
    outputs = [o for c in book["cells"] for o in c.get("outputs", [])]
    assert all(o["output_type"] == "display_data" for o in outputs)
    assert len({"".join(o["data"]["image/png"]) for o in outputs if "image/png" in o["data"]}) == 9


def test_lineage_and_signs():
    hist = rows("benchmark")
    frozen = list(
        csv.DictReader((BASE.parent / "hybrid/benchmark.csv").read_text("utf8").splitlines())
    )
    assert hist[:58] == frozen and len(hist) == 70
    assert len({(x["study"], x["configuration"]) for x in hist[:46]}) == 43
    assert len({(x["study"], x["task"], x["configuration"]) for x in hist[46:]}) == 24
    assert all(x["configuration"] in "BDEFGH" for x in hist[58:])
    means = {(x["task"], x["arm"]): float(x["ap_mean"]) for x in rows("aggregate")}
    assert len(means) == 16
    for x in hist[46:]:
        arm = (
            {"X": "A", "XZ": "C"}.get(x["configuration"])
            if x["study"] == "M4.8"
            else x["configuration"]
        )
        if arm:
            assert math.isclose(means[x["task"], arm], float(x["ap_mean"]), abs_tol=1e-12)
    pairs = rows("paired")
    assert len(pairs) == 16
    for x in pairs:
        a, b = x["contrast"].split("-")
        expected = 100 * (means[x["task"], a] - means[x["task"], b])
        assert math.isclose(expected, float(x["mean"]), abs_tol=1e-10)
        assert x["reversal"] == "False"
        if x["tier"] == "primary":
            assert x["wins"] == "3" and x["status"] == "favorable"
    assert len(rows("blocks")) == 24 and len(rows("costs")) == 12
