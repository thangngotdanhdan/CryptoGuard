"""Unit tests for m48_stats pure-NumPy statistics."""

from __future__ import annotations

import json
import unittest

import m48_stats
import numpy as np
from m48_stats import ARMS, EMBEDDING_DIM, SEEDS, TASKS, calibration, diagnostics, summarize


def _assert_json_ready(test_case: unittest.TestCase, obj: object) -> None:
    """Verify object contains only plain JSON types and serializes with allow_nan=False."""
    encoded = json.dumps(obj, allow_nan=False)
    test_case.assertIsInstance(encoded, str)

    def _walk(node: object) -> None:
        if node is None or isinstance(node, (bool, int, float, str)):
            test_case.assertNotIsInstance(node, np.generic)
            return
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if isinstance(node, dict):
            for k, v in node.items():
                test_case.assertIsInstance(k, str)
                _walk(v)
            return
        test_case.fail(f"Non-JSON type encountered: {type(node)!r}")

    _walk(obj)


def _make_full_rows(
    ap_fn=None,
    ap64_fn=None,
) -> list[dict[str, object]]:
    """Build a valid 36-row summary input grid."""
    arm_base = {"X": 0.70, "Z": 0.65, "XZ": 0.78, "XN": 0.72, "XS": 0.74, "G": 0.68}
    seed_offset = {42: -0.01, 123: 0.0, 2024: 0.02}
    task_offset = {"transaction": 0.0, "address": -0.05}
    rows: list[dict[str, object]] = []
    for task in TASKS:
        for arm in ARMS:
            for seed in SEEDS:
                default_ap = round(arm_base[arm] + seed_offset[seed] + task_offset[task], 6)
                ap = default_ap if ap_fn is None else ap_fn(task, arm, seed, default_ap)
                ap64 = ap if ap64_fn is None else ap64_fn(task, arm, seed, ap)
                rows.append(
                    {
                        "task": task,
                        "arm": arm,
                        "seed": seed,
                        "ap": ap,
                        "ap64": ap64,
                    }
                )
    return rows


class TestDiagnostics(unittest.TestCase):
    """Tests for diagnostics(raw, z, steps)."""

    def test_rich_dataset_and_drift(self) -> None:
        rng = np.random.default_rng(7)
        steps = np.concatenate(
            [
                np.full(10, 12),
                np.repeat(np.arange(15, 20), 6),
                np.repeat(np.arange(20, 25), 6),
                np.repeat(np.arange(25, 30), 6),
                np.repeat(np.arange(30, 35), 6),
                np.full(5, 40),
            ]
        )
        n = steps.size
        raw = rng.normal(0.0, 1.0, size=(n, 5))
        raw[:, 0] = 0.0  # all-zero exact constant
        raw[:, 1] = 2.0 + rng.normal(0.0, 1e-8, size=n)  # near-constant

        # Apply progressive shift across the drift windows before linking z[:, 4] to raw[:, 2]
        raw[(steps >= 30) & (steps <= 34), 2:] += 2.0
        z = rng.normal(0.0, 1.0, size=(n, EMBEDDING_DIM))
        z[(steps >= 20) & (steps <= 24), 10:] += 0.5
        z[(steps >= 25) & (steps <= 29), 10:] += 1.5
        z[(steps >= 30) & (steps <= 34), 10:] += 3.0
        z[:, 0] = 0.0  # exact zero dim
        z[:, 1] = 5.0 + rng.normal(0.0, 1e-9, size=n)  # near-constant dim
        z[:, 2] = 3.0 * z[:, 3] - 1.0  # redundant within z
        z[:, 4] = -2.0 * raw[:, 2] + 0.5  # redundant with raw

        res = diagnostics(raw, z, steps)
        _assert_json_ready(self, res)

        self.assertEqual(res["n_samples"], n)
        self.assertEqual(res["raw_dim"], 5)
        self.assertEqual(res["z_dim"], EMBEDDING_DIM)
        self.assertTrue(res["missingness"]["raw"]["all_finite"])
        self.assertTrue(res["missingness"]["z"]["all_finite"])
        self.assertTrue(res["missingness"]["steps"]["all_finite"])

        self.assertIn(0, res["zeros"]["raw"]["all_zero_dims"])
        self.assertIn(0, res["zeros"]["z"]["all_zero_dims"])
        self.assertEqual(res["variance"]["raw"]["per_dim"][0], 0.0)
        self.assertEqual(res["variance"]["z"]["per_dim"][0], 0.0)
        self.assertEqual(res["near_constants"]["raw"]["constant_dims"], [0])
        self.assertEqual(res["near_constants"]["raw"]["near_constant_dims"], [0, 1])
        self.assertEqual(res["near_constants"]["z"]["constant_dims"], [0])
        self.assertEqual(res["near_constants"]["z"]["near_constant_dims"], [0, 1])

        self.assertGreater(res["effective_rank"]["z"]["effective_rank"], 10.0)
        self.assertLessEqual(res["effective_rank"]["z"]["effective_rank"], EMBEDDING_DIM)

        self.assertAlmostEqual(res["correlations"]["z"]["max_abs_corr"], 1.0, places=12)
        self.assertGreaterEqual(res["correlations"]["z"]["redundant_pair_count"], 1)
        self.assertGreaterEqual(res["correlations"]["z"]["redundant_dim_count"], 1)
        self.assertAlmostEqual(res["correlations"]["raw_z"]["max_abs_corr"], 1.0, places=12)
        self.assertGreaterEqual(res["correlations"]["raw_z"]["z_redundant_with_raw_count"], 1)

        drift = res["drift"]
        self.assertEqual(drift["window_labels"], ["15-19", "20-24", "25-29", "30-34"])
        self.assertEqual(drift["in_window_count"], 120)
        self.assertEqual(drift["out_of_window_count"], 15)
        self.assertEqual(drift["missing_windows"], [])
        d_first = drift["vs_baseline"]["15-19->20-24"]["z"]
        d_last = drift["vs_baseline"]["15-19->30-34"]["z"]
        self.assertGreater(d_last["centroid_l2"], d_first["centroid_l2"])
        self.assertGreater(d_last["mean_ks"], d_first["mean_ks"])
        self.assertGreater(d_last["mean_wasserstein1"], d_first["mean_wasserstein1"])

    def test_exact_effective_rank(self) -> None:
        # 16 rows with 4 exact orthogonal equal-norm centered components in R^64
        n = 16
        basis = np.zeros((n, 4), dtype=np.float64)
        for k in range(4):
            period = 2 ** (k + 1)
            idx = np.arange(n)
            basis[:, k] = np.where((idx // (period // 2)) % 2 == 0, 1.0, -1.0)
        z = np.zeros((n, EMBEDDING_DIM), dtype=np.float64)
        z[:, :4] = basis
        raw = basis[:, :2].copy()
        steps = np.repeat(np.array([15, 20, 25, 30]), 4)

        res = diagnostics(raw, z, steps)
        _assert_json_ready(self, res)
        self.assertAlmostEqual(res["effective_rank"]["z"]["effective_rank"], 4.0, places=12)
        self.assertAlmostEqual(
            res["effective_rank"]["z"]["covariance_effective_rank"], 4.0, places=12
        )
        self.assertAlmostEqual(res["effective_rank"]["z"]["participation_ratio"], 4.0, places=12)
        self.assertEqual(res["effective_rank"]["z"]["numerical_rank"], 4)
        self.assertAlmostEqual(res["effective_rank"]["raw"]["effective_rank"], 2.0, places=12)

    def test_constant_zero_and_nonzero(self) -> None:
        steps = np.array([15, 16, 20, 21, 25, 26, 30, 31])
        n = steps.size

        for val in (0.0, 0.3, -7.5):
            raw = np.full((n, 3), val, dtype=np.float64)
            z = np.full((n, EMBEDDING_DIM), val, dtype=np.float64)
            res = diagnostics(raw, z, steps)
            _assert_json_ready(self, res)

            self.assertEqual(res["variance"]["raw"]["per_dim"], [0.0, 0.0, 0.0])
            self.assertEqual(res["variance"]["z"]["total_variance"], 0.0)
            self.assertEqual(res["near_constants"]["raw"]["constant_count"], 3)
            self.assertEqual(res["near_constants"]["z"]["constant_count"], EMBEDDING_DIM)
            self.assertEqual(res["effective_rank"]["raw"]["effective_rank"], 0.0)
            self.assertEqual(res["effective_rank"]["z"]["effective_rank"], 0.0)
            self.assertEqual(res["correlations"]["z"]["defined_pair_count"], 0)
            self.assertIsNone(res["correlations"]["z"]["mean_abs_corr"])
            self.assertEqual(res["correlations"]["raw_z"]["defined_pair_count"], 0)
            self.assertIsNone(res["correlations"]["raw_z"]["mean_abs_corr"])

            expected_zero_rate = 1.0 if val == 0.0 else 0.0
            self.assertEqual(res["zeros"]["z"]["total_rate"], expected_zero_rate)

            adj = res["drift"]["adjacent"]["15-19->20-24"]["z"]
            self.assertEqual(adj["centroid_l2"], 0.0)
            self.assertEqual(adj["mean_ks"], 0.0)
            self.assertEqual(adj["mean_wasserstein1"], 0.0)
            self.assertEqual(adj["mean_standardized_shift"], 0.0)
            if val == 0.0:
                self.assertIsNone(adj["centroid_cosine_distance"])
            else:
                self.assertEqual(adj["centroid_cosine_distance"], 0.0)

    def test_step_shifted_constants_and_missing_windows(self) -> None:
        steps = np.array([15, 19, 25, 29])
        raw = np.array([[0.0], [0.0], [3.0], [3.0]])
        z = np.vstack([np.zeros((2, EMBEDDING_DIM)), np.full((2, EMBEDDING_DIM), 3.0)])
        res = diagnostics(raw, z, steps)
        _assert_json_ready(self, res)

        self.assertEqual(res["drift"]["present_windows"], ["15-19", "25-29"])
        self.assertEqual(res["drift"]["missing_windows"], ["20-24", "30-34"])
        self.assertFalse(res["drift"]["adjacent"]["15-19->20-24"]["comparable"])
        comp = res["drift"]["vs_baseline"]["15-19->25-29"]["z"]
        self.assertEqual(comp["mean_ks"], 1.0)
        self.assertAlmostEqual(comp["mean_wasserstein1"], 3.0, places=12)
        self.assertIsNone(comp["mean_standardized_shift"])
        self.assertEqual(comp["degenerate_shifted_dim_count"], EMBEDDING_DIM)

    def test_single_sample(self) -> None:
        raw = np.array([[1.0, 2.0]])
        z = np.ones((1, EMBEDDING_DIM))
        steps = np.array([17])
        res = diagnostics(raw, z, steps)
        _assert_json_ready(self, res)
        self.assertEqual(res["effective_rank"]["z"]["effective_rank"], 0.0)
        self.assertEqual(res["variance"]["z"]["total_variance"], 0.0)
        self.assertEqual(res["drift"]["windows"]["15-19"]["count"], 1)

    def test_invalid_inputs_rejected(self) -> None:
        raw_ok = np.ones((4, 3))
        z_ok = np.ones((4, EMBEDDING_DIM))
        steps_ok = np.array([15, 20, 25, 30])

        # Non-finite in raw, z, steps
        for bad_val in (np.nan, np.inf, -np.inf):
            raw_bad = raw_ok.copy()
            raw_bad[0, 0] = bad_val
            with self.assertRaises(ValueError):
                diagnostics(raw_bad, z_ok, steps_ok)

            z_bad = z_ok.copy()
            z_bad[1, 5] = bad_val
            with self.assertRaises(ValueError):
                diagnostics(raw_ok, z_bad, steps_ok)

            steps_bad = steps_ok.astype(float)
            steps_bad[2] = bad_val
            with self.assertRaises(ValueError):
                diagnostics(raw_ok, z_ok, steps_bad)

        # None inside raw
        with self.assertRaises(ValueError):
            diagnostics([[1.0, None], [2.0, 3.0]], np.ones((2, EMBEDDING_DIM)), [15, 20])

        # Wrong shapes and dimensions
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, np.ones((4, 32)), steps_ok)
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, np.ones((3, EMBEDDING_DIM)), steps_ok)
        with self.assertRaises(ValueError):
            diagnostics(np.ones((4,)), z_ok, steps_ok)
        with self.assertRaises(ValueError):
            diagnostics(np.empty((0, 3)), np.empty((0, EMBEDDING_DIM)), np.empty((0,)))
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, np.array([15, 20, 25]))
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, np.array([15.5, 20.0, 25.0, 30.0]))
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, np.array([True, False, True, False]))
        with self.assertRaises(ValueError):
            diagnostics(raw_ok.astype(complex), z_ok, steps_ok)
        with self.assertRaises(ValueError):
            diagnostics(
                np.array([["1.0", "2.0"], ["3.0", "4.0"]]), np.ones((2, EMBEDDING_DIM)), [15, 20]
            )
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, ["15", "20", "25", "30"])
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, steps_ok, near_const_std=-1.0)
        with self.assertRaises(ValueError):
            diagnostics(raw_ok, z_ok, steps_ok, redundancy_corr=1.2)


class TestCalibration(unittest.TestCase):
    """Tests for calibration(y, p)."""

    def test_exact_ten_bins_and_boundaries(self) -> None:
        # 6 samples hitting exact boundary points: 0.0, 0.1, 0.3, 0.5, 0.9, 1.0
        p = np.array([0.0, 0.1, 0.3, 0.5, 0.9, 1.0])
        y = np.array([0, 0, 1, 0, 1, 1])
        res = calibration(y, p)
        _assert_json_ready(self, res)

        self.assertEqual(res["n_samples"], 6)
        self.assertEqual(res["n_bins"], 10)
        self.assertEqual(len(res["bins"]), 10)
        counts = [b["count"] for b in res["bins"]]
        self.assertEqual(counts, [1, 1, 0, 1, 0, 1, 0, 0, 0, 2])
        self.assertEqual(res["nonempty_bins"], 5)

        # Bin contributions:
        # bin 0: |0.0 - 0.0| * 1/6 = 0
        # bin 1: |0.1 - 0.0| * 1/6 = 0.1/6
        # bin 3: |0.3 - 1.0| * 1/6 = 0.7/6
        # bin 5: |0.5 - 0.0| * 1/6 = 0.5/6
        # bin 9: |0.95 - 1.0| * 2/6 = 0.1/6
        expected_ece = (0.0 + 0.1 + 0.7 + 0.5 + 0.1) / 6.0
        self.assertAlmostEqual(res["ece"], expected_ece, places=12)
        self.assertAlmostEqual(res["mce"], 0.7, places=12)
        self.assertAlmostEqual(
            sum(b["ece_contribution"] for b in res["bins"]), res["ece"], places=12
        )
        self.assertIsNone(res["bins"][2]["mean_pred"])
        self.assertIsNone(res["bins"][2]["empirical_rate"])
        self.assertTrue(res["bins"][9]["right_inclusive"])
        self.assertFalse(res["bins"][0]["right_inclusive"])

    def test_constant_cases(self) -> None:
        # Constant y=0, constant p=0.25
        res1 = calibration([0, 0, 0, 0], [0.25, 0.25, 0.25, 0.25])
        _assert_json_ready(self, res1)
        self.assertAlmostEqual(res1["ece"], 0.25, places=12)
        self.assertAlmostEqual(res1["mce"], 0.25, places=12)
        self.assertAlmostEqual(res1["signed_ece"], 0.25, places=12)
        self.assertAlmostEqual(res1["brier_score"], 0.0625, places=12)
        self.assertEqual(res1["nonempty_bins"], 1)
        self.assertEqual(res1["bins"][2]["count"], 4)

        # Constant y=1, constant p=1.0 (perfect)
        res2 = calibration([1, 1, 1], [1.0, 1.0, 1.0])
        _assert_json_ready(self, res2)
        self.assertEqual(res2["ece"], 0.0)
        self.assertEqual(res2["brier_score"], 0.0)
        self.assertEqual(res2["bins"][9]["count"], 3)

        # Constant y=0, constant p=0.0 (perfect)
        res3 = calibration([0, 0], [0.0, 0.0])
        _assert_json_ready(self, res3)
        self.assertEqual(res3["ece"], 0.0)
        self.assertEqual(res3["bins"][0]["count"], 2)

        # Constant y=1, constant p=0.0 (worst)
        res4 = calibration([1, 1], [0.0, 0.0])
        _assert_json_ready(self, res4)
        self.assertEqual(res4["ece"], 1.0)
        self.assertEqual(res4["mce"], 1.0)
        self.assertEqual(res4["signed_ece"], -1.0)
        self.assertEqual(res4["brier_score"], 1.0)

        # Constant p=0.5 with balanced binary labels (perfect calibration)
        res5 = calibration([True, False, True, False], [0.5, 0.5, 0.5, 0.5])
        _assert_json_ready(self, res5)
        self.assertEqual(res5["ece"], 0.0)
        self.assertEqual(res5["brier_score"], 0.25)
        self.assertEqual(res5["bins"][5]["count"], 4)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            calibration([], [])
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.5])
        with self.assertRaises(ValueError):
            calibration([[0, 1]], [[0.2, 0.8]])
        with self.assertRaises(ValueError):
            calibration([0, 2], [0.2, 0.8])
        with self.assertRaises(ValueError):
            calibration([0.0, 0.5], [0.2, 0.8])
        with self.assertRaises(ValueError):
            calibration([0, 1], [-0.01, 0.5])
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.5, 1.01])
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.5, np.nan])
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.5, np.inf])
        with self.assertRaises(ValueError):
            calibration([0, np.nan], [0.5, 0.5])
        with self.assertRaises(ValueError):
            calibration([0, 1], [True, False])
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.5 + 0j, 0.2 + 0j])
        with self.assertRaises(ValueError):
            calibration(["0", "1"], [0.2, 0.8])
        with self.assertRaises(ValueError):
            calibration([0, 1], ["0.2", "0.8"])


class TestSummarize(unittest.TestCase):
    """Tests for summarize(rows)."""

    def test_conclusive_full_36_summary(self) -> None:
        rows = _make_full_rows()
        res = summarize(rows)
        _assert_json_ready(self, res)

        self.assertEqual(res["n_rows"], 36)
        self.assertTrue(res["fp64_complete"])
        self.assertEqual(res["missing_fp64_count"], 0)
        self.assertFalse(res["any_inconclusive"])
        self.assertEqual(res["inconclusive_comparisons"], [])

        tx_xz = res["tasks"]["transaction"]["arms"]["XZ"]
        expected_vals = [0.77, 0.78, 0.80]
        self.assertAlmostEqual(tx_xz["mean_ap"], sum(expected_vals) / 3.0, places=12)
        self.assertAlmostEqual(
            tx_xz["sample_sd_ap"],
            float(np.std(expected_vals, ddof=1)),
            places=12,
        )
        self.assertEqual(tx_xz["individual_ap"], {"42": 0.77, "123": 0.78, "2024": 0.80})

        pair_x = res["tasks"]["transaction"]["paired_xz_minus_other"]["X"]
        self.assertAlmostEqual(pair_x["mean_delta_ap"], 0.08, places=12)
        self.assertAlmostEqual(pair_x["mean_delta_pp"], 8.0, places=12)
        self.assertAlmostEqual(pair_x["sample_sd_delta_ap"], 0.0, places=12)
        self.assertAlmostEqual(pair_x["sample_sd_delta_pp"], 0.0, places=12)
        self.assertEqual(pair_x["wins"], 3)
        self.assertEqual(pair_x["losses"], 0)
        self.assertEqual(pair_x["ties"], 0)
        self.assertEqual(pair_x["win_rate"], 1.0)
        self.assertFalse(pair_x["inconclusive"])
        self.assertEqual(pair_x["status"], "conclusive")
        self.assertEqual(pair_x["direction"], "positive")

    def test_constant_all_equal_ties_conclusive(self) -> None:
        rows = _make_full_rows(
            ap_fn=lambda t, a, s, d: 0.75,
            ap64_fn=lambda t, a, s, ap: 0.75,
        )
        res = summarize(rows)
        _assert_json_ready(self, res)
        self.assertFalse(res["any_inconclusive"])

        pair = res["tasks"]["address"]["paired_xz_minus_other"]["Z"]
        self.assertEqual(pair["mean_delta_ap"], 0.0)
        self.assertEqual(pair["sample_sd_delta_ap"], 0.0)
        self.assertEqual(pair["mean_delta_pp"], 0.0)
        self.assertEqual(pair["wins"], 0)
        self.assertEqual(pair["losses"], 0)
        self.assertEqual(pair["ties"], 3)
        self.assertEqual(pair["sign_sensitivity"]["seed_signs_ap"], {"42": 0, "123": 0, "2024": 0})
        self.assertEqual(pair["sign_sensitivity"]["mean_sign_ap"], 0)
        self.assertFalse(pair["sign_sensitivity"]["any_seed_sign_change"])
        self.assertFalse(pair["sign_sensitivity"]["mean_sign_changed"])
        self.assertFalse(pair["inconclusive"])
        self.assertEqual(pair["direction"], "tie")

    def test_seed_sign_change_and_tie_transitions_inconclusive(self) -> None:
        # 1) Transaction XZ vs X: tie -> positive on seed 123 (including ties)
        # 2) Transaction XZ vs Z: positive -> tie on seed 42
        # 3) Address XZ vs X: seed sign flip + -> - on seed 42 while mean stays positive
        # 4) Address XZ vs Z: negative -> tie on seed 2024
        rows = _make_full_rows()
        by_key = {(r["task"], r["arm"], r["seed"]): r for r in rows}

        # Tie -> positive on transaction XZ vs X seed 123
        by_key[("transaction", "X", 123)]["ap"] = by_key[("transaction", "XZ", 123)]["ap"]
        by_key[("transaction", "X", 123)]["ap64"] = by_key[("transaction", "XZ", 123)]["ap"] - 1e-6

        # Positive -> tie on transaction XZ vs Z seed 42
        by_key[("transaction", "Z", 42)]["ap64"] = by_key[("transaction", "XZ", 42)]["ap64"]

        # Seed sign flip (+ -> -) on address XZ vs X seed 42, mean remains positive
        by_key[("address", "X", 42)]["ap"] = by_key[("address", "XZ", 42)]["ap"] - 0.005
        by_key[("address", "X", 42)]["ap64"] = by_key[("address", "XZ", 42)]["ap64"] + 0.005

        # Negative -> tie on address XZ vs Z seed 2024
        by_key[("address", "Z", 2024)]["ap"] = by_key[("address", "XZ", 2024)]["ap"] + 0.01
        by_key[("address", "Z", 2024)]["ap64"] = by_key[("address", "XZ", 2024)]["ap64"]

        res = summarize(rows)
        _assert_json_ready(self, res)
        self.assertTrue(res["any_inconclusive"])

        tx_x = res["tasks"]["transaction"]["paired_xz_minus_other"]["X"]
        self.assertTrue(tx_x["inconclusive"])
        self.assertEqual(tx_x["ties"], 1)
        self.assertEqual(tx_x["wins"], 2)
        self.assertEqual(tx_x["sign_sensitivity"]["seed_signs_ap"]["123"], 0)
        self.assertEqual(tx_x["sign_sensitivity"]["seed_signs_ap64"]["123"], 1)
        self.assertEqual(tx_x["sign_sensitivity"]["seed_sign_changed_seeds"], [123])
        self.assertIn("seed_sign_change", tx_x["inconclusive_reasons"])

        tx_z = res["tasks"]["transaction"]["paired_xz_minus_other"]["Z"]
        self.assertTrue(tx_z["inconclusive"])
        self.assertEqual(tx_z["sign_sensitivity"]["seed_signs_ap"]["42"], 1)
        self.assertEqual(tx_z["sign_sensitivity"]["seed_signs_ap64"]["42"], 0)
        self.assertIn("seed_sign_change", tx_z["inconclusive_reasons"])

        addr_x = res["tasks"]["address"]["paired_xz_minus_other"]["X"]
        self.assertTrue(addr_x["inconclusive"])
        self.assertTrue(addr_x["sign_sensitivity"]["any_seed_sign_change"])
        self.assertFalse(addr_x["sign_sensitivity"]["mean_sign_changed"])
        self.assertEqual(addr_x["inconclusive_reasons"], ["seed_sign_change"])

        addr_z = res["tasks"]["address"]["paired_xz_minus_other"]["Z"]
        self.assertTrue(addr_z["inconclusive"])
        self.assertEqual(addr_z["losses"], 1)
        self.assertEqual(addr_z["sign_sensitivity"]["seed_signs_ap"]["2024"], -1)
        self.assertEqual(addr_z["sign_sensitivity"]["seed_signs_ap64"]["2024"], 0)
        self.assertEqual(addr_z["inconclusive_reasons"], ["seed_sign_change"])

        # Unaffected comparison stays conclusive
        self.assertFalse(res["tasks"]["address"]["paired_xz_minus_other"]["G"]["inconclusive"])

    def test_mean_sign_change_without_seed_sign_change(self) -> None:
        # Seeds keep identical signs (+1, -1, 0), yet mean changes from +1 to -1 and +1 to 0
        rows = _make_full_rows()
        by_key = {(r["task"], r["arm"], r["seed"]): r for r in rows}

        # Transaction XZ vs X: binary-exact deltas ap = [+0.125, -0.0625, 0], ap64 = [+0.0625, -0.125, 0]
        base = 0.5
        for seed, d_ap, d_64 in (
            (42, 0.125, 0.0625),
            (123, -0.0625, -0.125),
            (2024, 0.0, 0.0),
        ):
            by_key[("transaction", "X", seed)]["ap"] = base
            by_key[("transaction", "X", seed)]["ap64"] = base
            by_key[("transaction", "XZ", seed)]["ap"] = base + d_ap
            by_key[("transaction", "XZ", seed)]["ap64"] = base + d_64

        # Address XZ vs X: binary-exact deltas ap = [+0.125, -0.0625, 0] (mean > 0),
        # ap64 = [+0.0625, -0.0625, 0] (mean == 0)
        for seed, d_ap, d_64 in (
            (42, 0.125, 0.0625),
            (123, -0.0625, -0.0625),
            (2024, 0.0, 0.0),
        ):
            by_key[("address", "X", seed)]["ap"] = base
            by_key[("address", "X", seed)]["ap64"] = base
            by_key[("address", "XZ", seed)]["ap"] = base + d_ap
            by_key[("address", "XZ", seed)]["ap64"] = base + d_64

        res = summarize(rows)
        _assert_json_ready(self, res)

        tx_x = res["tasks"]["transaction"]["paired_xz_minus_other"]["X"]
        self.assertFalse(tx_x["sign_sensitivity"]["any_seed_sign_change"])
        self.assertTrue(tx_x["sign_sensitivity"]["mean_sign_changed"])
        self.assertEqual(tx_x["sign_sensitivity"]["mean_sign_ap"], 1)
        self.assertEqual(tx_x["sign_sensitivity"]["mean_sign_ap64"], -1)
        self.assertTrue(tx_x["inconclusive"])
        self.assertEqual(tx_x["inconclusive_reasons"], ["mean_sign_change"])

        addr_x = res["tasks"]["address"]["paired_xz_minus_other"]["X"]
        self.assertFalse(addr_x["sign_sensitivity"]["any_seed_sign_change"])
        self.assertTrue(addr_x["sign_sensitivity"]["mean_sign_changed"])
        self.assertEqual(addr_x["sign_sensitivity"]["mean_sign_ap"], 1)
        self.assertEqual(addr_x["sign_sensitivity"]["mean_sign_ap64"], 0)
        self.assertTrue(addr_x["inconclusive"])
        self.assertEqual(addr_x["inconclusive_reasons"], ["mean_sign_change"])

    def test_missing_fp64_inconclusive(self) -> None:
        rows = _make_full_rows()
        # Missing via None on address G seed 2024, and missing key on transaction XZ seed 42
        for r in rows:
            if (r["task"], r["arm"], r["seed"]) == ("address", "G", 2024):
                r["ap64"] = None
            if (r["task"], r["arm"], r["seed"]) == ("transaction", "XZ", 42):
                del r["ap64"]

        res = summarize(rows)
        _assert_json_ready(self, res)

        self.assertFalse(res["fp64_complete"])
        self.assertEqual(res["missing_fp64_count"], 2)
        self.assertTrue(res["any_inconclusive"])

        # All 5 transaction comparisons are inconclusive because XZ is missing ap64
        tx = res["tasks"]["transaction"]
        self.assertEqual(len(tx["inconclusive_comparisons"]), 5)
        for other in m48_stats.OTHER_ARMS:
            comp = tx["paired_xz_minus_other"][other]
            self.assertTrue(comp["inconclusive"])
            self.assertEqual(comp["inconclusive_reasons"], ["missing_fp64"])
            self.assertEqual(comp["missing_ap64_seeds"], [42])
            self.assertIsNone(comp["mean_delta_ap64"])

        # Only G on address is inconclusive
        addr = res["tasks"]["address"]
        self.assertEqual(addr["inconclusive_comparisons"], ["G"])
        self.assertTrue(addr["paired_xz_minus_other"]["G"]["inconclusive"])
        self.assertFalse(addr["paired_xz_minus_other"]["X"]["inconclusive"])

    def test_invalid_rows_rejected(self) -> None:
        base = _make_full_rows()

        # Not an iterable of dicts
        with self.assertRaises(ValueError):
            summarize("not-rows")
        with self.assertRaises(ValueError):
            summarize({"task": "transaction"})
        with self.assertRaises(ValueError):
            summarize([1, 2, 3])

        # Missing one row (35)
        with self.assertRaises(ValueError):
            summarize(base[:-1])

        # Extra duplicate row (37)
        with self.assertRaises(ValueError):
            summarize(base + [dict(base[0])])

        # 36 rows with duplicate + missing
        dup_36 = [dict(r) for r in base]
        dup_36[-1] = dict(dup_36[0])
        with self.assertRaises(ValueError):
            summarize(dup_36)

        # Invalid task / arm / seed
        for field, bad_val in (
            ("task", "node"),
            ("arm", "Y"),
            ("seed", 99),
            ("seed", "42"),
            ("seed", True),
            ("seed", 42.0),
            ("ap", None),
            ("ap", -0.01),
            ("ap", 1.01),
            ("ap", float("nan")),
            ("ap", float("inf")),
            ("ap", True),
            ("ap", "0.5"),
            ("ap64", -0.1),
            ("ap64", 1.5),
            ("ap64", float("nan")),
            ("ap64", float("-inf")),
            ("ap64", False),
            ("ap64", "0.5"),
        ):
            mutated = [dict(r) for r in base]
            mutated[0][field] = bad_val
            with self.assertRaises(ValueError, msg=f"Failed to reject {field}={bad_val!r}"):
                summarize(mutated)

        # Missing required key
        for req in ("task", "arm", "seed", "ap"):
            mutated = [dict(r) for r in base]
            del mutated[0][req]
            with self.assertRaises(ValueError):
                summarize(mutated)


if __name__ == "__main__":
    unittest.main()
