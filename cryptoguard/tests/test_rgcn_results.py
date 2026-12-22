"""Standalone synthetic tests for rgcn_results."""

from __future__ import annotations

import json
import math
import statistics
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rgcn_results

SEEDS = (42, 123, 2024)
INDEPENDENT_CODES = ("T0", "T1", "T2", "T2c", "A0", "A1", "A2", "A1c")
TIED_BASIS_CODES = ("T2", "A2")


def _all_conditions() -> list[tuple[str, str]]:
    conds = [(c, "independent") for c in INDEPENDENT_CODES]
    for c in TIED_BASIS_CODES:
        conds.append((c, "tied"))
        conds.append((c, "basis"))
    return conds


def _make_synthetic_inputs() -> tuple[dict, list[dict], list[dict]]:
    runs = []
    summaries = []
    matched_references: dict[str, dict[str, float]] = {}
    frozen = []

    for cond_idx, (code, mode) in enumerate(_all_conditions()):
        for seed_idx, seed in enumerate(SEEDS):
            run_id = f"{code}_{mode}_{seed}"
            runs.append({"run_id": run_id, "config": {"code": code, "mode": mode, "seed": seed}})
            ap = 0.70 + 0.01 * cond_idx + 0.002 * seed_idx
            summaries.append(
                {
                    "run_id": run_id,
                    "code": code,
                    "mode": mode,
                    "seed": seed,
                    "parameters": 1000 + 100 * cond_idx,
                    "best_epoch": 10 + seed_idx,
                    "epochs": 20 + seed_idx,
                    "updates": 200 + 10 * seed_idx,
                    "seconds": 5.0 + cond_idx + 0.5 * seed_idx,
                    "peak_cpu_mib": 500.0 + 10.0 * cond_idx + seed_idx,
                    "peak_cuda_mib": 1000.0 + 20.0 * cond_idx + seed_idx,
                    "reserved_mib": 1200.0 + 20.0 * cond_idx + seed_idx,
                    "held_out_evaluated": False,
                    "ap": ap,
                    "roc_auc": 0.80 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "f1_05": 0.65 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "f1_opt": 0.68 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "precision_opt": 0.70 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "recall_opt": 0.66 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "mcc_opt": 0.50 + 0.005 * cond_idx + 0.001 * seed_idx,
                    "threshold_opt": 0.45 + 0.002 * seed_idx,
                }
            )

    for code_idx, code in enumerate(INDEPENDENT_CODES):
        matched_references[code] = {}
        for seed_idx, seed in enumerate(SEEDS):
            f_ap = 0.60 + 0.01 * code_idx + 0.001 * seed_idx
            matched_references[code][str(seed)] = f_ap
            frozen.append(
                {
                    "code": code.lower(),
                    "seed": str(seed),
                    "ap": f"{f_ap:.12f}",
                    "parameters": str(900 + 50 * code_idx),
                    "train_duration_sec": f"{3.0 + code_idx + 0.2 * seed_idx}",
                    "peak_cuda_mb": f"{800.0 + 15.0 * code_idx + seed_idx}",
                    "peak_cpu_rss_mb": f"{400.0 + 10.0 * code_idx + seed_idx}",
                    "total_epochs": str(15 + seed_idx),
                    "optimizer_steps": str(150 + 5 * seed_idx),
                }
            )

    pairs = [
        ["T1_independent", "T0_independent"],
        ["T2_independent", "T1_independent"],
        ["T2c_independent", "T2_independent"],
        ["A1_independent", "A0_independent"],
        ["A2_independent", "A1_independent"],
        ["A1c_independent", "A1_independent"],
        ["T2_tied", "T2_independent"],
        ["T2_basis", "T2_independent"],
        ["A2_tied", "A2_independent"],
        ["A2_basis", "A2_independent"],
        ["T0_independent", "T0_frozen"],
        ["T1_independent", "T1_frozen"],
        ["T2_independent", "T2_frozen"],
        ["T2c_independent", "T2c_frozen"],
        ["A0_independent", "A0_frozen"],
        ["A1c_independent", "A1c_frozen"],
    ]

    plan = {
        "runs": runs,
        "pairs": pairs,
        "protocol": {"matched_references": matched_references},
    }
    return plan, summaries, frozen


class TestRgcnResults(unittest.TestCase):
    def test_valid_analyze_and_json_ready(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        result = rgcn_results.analyze(plan, summaries, frozen)

        self.assertEqual(set(result.keys()), {"pairs", "conditions", "resources"})
        self.assertEqual(len(result["pairs"]), 16)
        self.assertEqual(len(result["conditions"]), 12)
        json.dumps(result)

        # Verify paired sign and order
        first_pair = result["pairs"][0]
        self.assertEqual(first_pair["lhs"], "T1_independent")
        self.assertEqual(first_pair["rhs"], "T0_independent")
        self.assertTrue(all(d > 0 for d in first_pair["deltas"]))
        self.assertGreater(first_pair["mean"], 0.0)

        # Verify seed order and sample SD (ddof=1) on first condition
        t0 = result["conditions"][0]
        self.assertEqual(t0["condition"], "T0_independent")
        expected_aps = [0.70, 0.702, 0.704]
        self.assertEqual(t0["ap_by_seed"], expected_aps)
        self.assertAlmostEqual(t0["ap_sd"], statistics.stdev(expected_aps), places=12)
        self.assertIn("frozen_seconds_total", t0)

        # Verify cost totals
        expected_seconds_total = sum(r["seconds"] for r in summaries)
        self.assertAlmostEqual(
            result["resources"]["seconds_total"], expected_seconds_total, places=12
        )
        expected_frozen_seconds = sum(float(r["train_duration_sec"]) for r in frozen)
        self.assertAlmostEqual(
            result["resources"]["frozen_seconds_total"], expected_frozen_seconds, places=12
        )

    def test_rejects_incomplete_summaries(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries[:-1], frozen)

    def test_rejects_duplicate_summary(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        summaries[-1] = dict(summaries[0])
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries, frozen)

    def test_rejects_held_out_true(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        summaries[0]["held_out_evaluated"] = True
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries, frozen)

    def test_rejects_non_finite_summary(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        summaries[0]["ap"] = math.nan
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries, frozen)

    def test_rejects_frozen_ap_mismatch(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        frozen[0]["ap"] = "0.999999"
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries, frozen)

    def test_rejects_duplicate_frozen(self) -> None:
        plan, summaries, frozen = _make_synthetic_inputs()
        frozen[-1] = dict(frozen[0])
        with self.assertRaises(ValueError):
            rgcn_results.analyze(plan, summaries, frozen)


if __name__ == "__main__":
    unittest.main()
