"""Data-free regression checks for the accepted R-GCN release."""

import csv
import hashlib
import json

from render_heterogeneous import ROOT, figures


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_rgcn_public_inputs():
    package = ROOT.parents[1]
    manifest = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
    for path, expected in manifest["public_sha256"].items():
        payload = (package / path).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(payload).hexdigest() == expected, path
    assert [p.name for p in (package / "notebooks").glob("09*.ipynb")] == [
        "09_elliptic_pp_rgcn.ipynb"
    ]
    for name, svg in figures():
        assert (ROOT / name).read_text(encoding="utf-8") == svg


def test_rgcn_release_scope():
    combined = read_rows("validation_ap.csv")
    metrics = read_rows("rgcn_metrics.csv")
    pairs = read_rows("rgcn_pairs.csv")
    assert len({(r["model"], r["configuration"]) for r in combined}) * 3 == 114
    expected = {"GraphSAGE": 8, "R-GCN v2": 12, "HGT": 6, "DSE": 12}
    assert len(combined) == sum(expected.values())
    for model, count in expected.items():
        assert sum(r["model"] == model for r in combined) == count
    corrected = {r["configuration"]: r for r in combined if r["model"] == "R-GCN v2"}
    assert len({r["condition"] for r in metrics}) == len(metrics) == 12
    for row in metrics:
        benchmark = corrected[row["condition"]]
        assert benchmark["task"] == (
            "address" if row["condition"].startswith("A") else "transaction"
        )
        for key in ("ap_mean", "ap_sd"):
            assert row[key] == benchmark[key]
    assert len({(r["left"], r["right"]) for r in pairs}) == len(pairs) == 16
    assert [(r["left"], r["right"]) for r in pairs if r["status"] != "STABLE"] == [
        ("T2_independent", "T1_independent")
    ]
    for name in ("contrasts.csv", "validation_runs.csv"):
        assert {r["model"] for r in read_rows(name)} == {"HGT"}


def test_rgcn_public_adapters():
    import rgcn_v2_audit
    import rgcn_v2_fit
    import rgcn_v2_sensitivity

    assert callable(rgcn_v2_audit.verify)
    assert callable(rgcn_v2_fit.fit)
    assert callable(rgcn_v2_sensitivity.assess)
