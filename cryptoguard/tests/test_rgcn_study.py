"""Synthetic unit tests for rgcn_study.py."""

from __future__ import annotations

import copy
import json
import math

import pytest
from rgcn_study import PLANNED_CONFIGS, SEEDS, build_plan, paired_ap


def _make_variants() -> dict[str, dict[str, object]]:
    spends = [
        ["transaction", "spends_to", "transaction"],
        ["transaction", "rev_spends_to", "transaction"],
    ]
    projected = [
        ["address", "proj_interacts_to", "address"],
        ["address", "rev_proj_interacts_to", "address"],
    ]
    bipartite = [
        ["address", "input_to", "transaction"],
        ["transaction", "rev_input_to", "address"],
        ["transaction", "output_to", "address"],
        ["address", "rev_output_to", "transaction"],
    ]
    return {
        "T0": {"task": "transaction", "relations": spends, "auxiliary_feature_mode": "none"},
        "T1": {"task": "transaction", "relations": bipartite, "auxiliary_feature_mode": "real"},
        "T2": {
            "task": "transaction",
            "relations": spends + bipartite,
            "auxiliary_feature_mode": "real",
        },
        "T2c": {
            "task": "transaction",
            "relations": spends + bipartite,
            "auxiliary_feature_mode": "constant_ones",
        },
        "A0": {"task": "address", "relations": projected, "auxiliary_feature_mode": "none"},
        "A1": {"task": "address", "relations": bipartite, "auxiliary_feature_mode": "real"},
        "A2": {
            "task": "address",
            "relations": spends + bipartite,
            "auxiliary_feature_mode": "real",
        },
        "A1c": {
            "task": "address",
            "relations": bipartite,
            "auxiliary_feature_mode": "constant_ones",
        },
    }


def _make_preflight() -> dict[str, object]:
    return {
        "dataset_hash": "a" * 64,
        "cohort_hash": "b" * 64,
        "feature_hash": "c" * 64,
        "rows": [
            {"code": code, "mode": mode, "parameters": 1024} for code, mode in PLANNED_CONFIGS
        ],
    }


def _make_inputs() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, dict[str, object]],
    dict[str, str],
    dict[str, object],
]:
    design = {"study": "elliptic_pp_rgcn", "seeds": list(SEEDS)}
    preflight = _make_preflight()
    variants = _make_variants()
    sources = {"configs/rgcn_study.json": "d" * 64}
    environment = {"python": "3.11", "framework": "synthetic"}
    return design, preflight, variants, sources, environment


def test_build_plan_structure_and_determinism() -> None:
    design, preflight, variants, sources, environment = _make_inputs()
    plan_a = build_plan(design, preflight, variants, sources, environment)
    plan_b = build_plan(design, preflight, variants, sources, environment)

    assert plan_a == plan_b
    assert plan_a["status"] == "awaiting_authorization"
    assert plan_a["training_authorized"] is False
    assert plan_a["protocol"] == design
    assert len(plan_a["runs"]) == 36
    assert len(plan_a["pairs"]) == 16

    destinations = [r["destination"] for r in plan_a["runs"]]
    assert len(set(destinations)) == 36
    assert all(d.startswith("cryptoguard/experiments/elliptic_pp/gnn/rgcn/") for d in destinations)
    json.dumps(plan_a, allow_nan=False)

    expected_keys = {
        "code",
        "mode",
        "seed",
        "hidden_dim",
        "num_bases",
        "train_end",
        "val_end",
        "fanouts",
        "dropout",
    }
    first_cfg = plan_a["runs"][0]["config"]
    assert set(first_cfg.keys()) == expected_keys
    assert first_cfg["hidden_dim"] == 64
    assert first_cfg["num_bases"] == 1
    assert first_cfg["train_end"] == 29
    assert first_cfg["val_end"] == 34
    assert first_cfg["fanouts"] == [15, 10]
    assert first_cfg["dropout"] == 0.3


@pytest.mark.parametrize(
    ("code", "bad_aux"),
    [
        ("T0", "real"),
        ("A0", "constant_ones"),
        ("T1", "none"),
        ("T2c", "real"),
        ("A1c", "none"),
    ],
)
def test_build_plan_rejects_wrong_auxiliary_feature_mode(code: str, bad_aux: str) -> None:
    design, preflight, variants, sources, environment = _make_inputs()
    variants[code]["auxiliary_feature_mode"] = bad_aux
    with pytest.raises(ValueError, match="auxiliary_feature_mode"):
        build_plan(design, preflight, variants, sources, environment)


def test_build_plan_rejects_bad_roster_and_relations() -> None:
    design, preflight, variants, sources, environment = _make_inputs()

    bad_preflight = copy.deepcopy(preflight)
    rows = bad_preflight["rows"]
    assert isinstance(rows, list)
    rows.pop()
    with pytest.raises(ValueError, match="missing preflight"):
        build_plan(design, bad_preflight, variants, sources, environment)

    dup_preflight = copy.deepcopy(preflight)
    dup_rows = dup_preflight["rows"]
    assert isinstance(dup_rows, list)
    dup_rows.append(copy.deepcopy(dup_rows[0]))
    with pytest.raises(ValueError, match="duplicate preflight"):
        build_plan(design, dup_preflight, variants, sources, environment)

    bad_variants = copy.deepcopy(variants)
    bad_variants["T0"]["relations"] = [
        ["address", "proj_interacts_to", "address"],
        ["address", "rev_proj_interacts_to", "address"],
    ]
    with pytest.raises(ValueError, match="relation"):
        build_plan(design, preflight, bad_variants, sources, environment)


def test_paired_ap_stats_and_validation() -> None:
    scores = {
        "T2_independent": {42: 0.80, 123: 0.82, 2024: 0.85},
        "T1_independent": {42: 0.75, 123: 0.82, 2024: 0.80},
    }
    res = paired_ap(scores, [("T2_independent", "T1_independent")])
    assert len(res) == 1
    entry = res[0]
    assert entry["wins"] == 2
    assert math.isclose(entry["mean"], (0.05 + 0.0 + 0.05) / 3.0)
    assert entry["sd"] > 0.0

    bad_seed_scores = {
        "T2_independent": {42: 0.80, 123: 0.82, 999: 0.85},
        "T1_independent": {42: 0.75, 123: 0.82, 2024: 0.80},
    }
    with pytest.raises(ValueError, match="seed"):
        paired_ap(bad_seed_scores, [("T2_independent", "T1_independent")])

    nan_scores = {
        "T2_independent": {42: float("nan"), 123: 0.82, 2024: 0.85},
        "T1_independent": {42: 0.75, 123: 0.82, 2024: 0.80},
    }
    with pytest.raises(ValueError, match="non-finite"):
        paired_ap(nan_scores, [("T2_independent", "T1_independent")])

    oob_scores = {
        "T2_independent": {42: 1.2, 123: 0.82, 2024: 0.85},
        "T1_independent": {42: 0.75, 123: 0.82, 2024: 0.80},
    }
    with pytest.raises(ValueError, match="out of"):
        paired_ap(oob_scores, [("T2_independent", "T1_independent")])

    bad_type_scores = {
        "T2_independent": {42: True, 123: 0.82, 2024: 0.85},
        "T1_independent": {42: 0.75, 123: 0.82, 2024: 0.80},
    }
    with pytest.raises(TypeError, match="non-numeric AP"):
        paired_ap(bad_type_scores, [("T2_independent", "T1_independent")])  # type: ignore[arg-type]


def test_build_plan_rejects_extra_and_nonpositive_preflight_and_type_errors() -> None:
    design, preflight, variants, sources, environment = _make_inputs()

    extra_preflight = copy.deepcopy(preflight)
    extra_rows = extra_preflight["rows"]
    assert isinstance(extra_rows, list)
    extra_rows.append({"code": "T0", "mode": "tied", "parameters": 1024})
    with pytest.raises(ValueError, match="unexpected preflight"):
        build_plan(design, extra_preflight, variants, sources, environment)

    for bad_param in (0, -5):
        bad_param_preflight = copy.deepcopy(preflight)
        bad_rows = bad_param_preflight["rows"]
        assert isinstance(bad_rows, list)
        bad_rows[0]["parameters"] = bad_param
        with pytest.raises(ValueError, match="positive"):
            build_plan(design, bad_param_preflight, variants, sources, environment)

    with pytest.raises(TypeError, match="design must be a dict"):
        build_plan([], preflight, variants, sources, environment)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="environment must be a dict"):
        build_plan(design, preflight, variants, sources, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="preflight must be a dict"):
        build_plan(design, [], variants, sources, environment)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="variants must be a dict"):
        build_plan(design, preflight, [], sources, environment)  # type: ignore[arg-type]
