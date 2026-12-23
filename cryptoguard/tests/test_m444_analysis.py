from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if (SCRIPT_DIR := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hgt_study
import m444_analysis as m444

AP_TABLE: dict[str, tuple[float, float, float]] = {
    "GS_T1_C0_BASE": (0.50, 0.53, 0.46),
    "GS_T1_C1_DSE": (0.55, 0.63, 0.61),
    "GS_T1_C2_NOISE": (0.55, 0.53, 0.41),
    "GS_A1_C0_BASE": (0.40, 0.44, 0.37),
    "GS_A1_C1_DSE": (0.38, 0.44, 0.39),
    "GS_A1_C2_NOISE": (0.42, 0.46, 0.39),
    "HGT_T1_C0_BASE": (0.60, 0.62, 0.58),
    "HGT_T1_C1_DSE": (0.73, 0.82, 0.85),
    "HGT_T1_C2_NOISE": (0.65, 0.62, 0.53),
    "HGT_A1_C0_BASE": (0.30, 0.35, 0.28),
    "HGT_A1_C1_DSE": (0.23, 0.31, 0.27),
    "HGT_A1_C2_NOISE": (0.31, 0.33, 0.23),
}

EXPECTED_14 = (
    ("GS_T1_C1_DSE - GS_T1_C0_BASE", "paired", (0.05, 0.10, 0.15), 3, 0.10, 0.05),
    ("GS_T1_C1_DSE - GS_T1_C2_NOISE", "paired", (0.00, 0.10, 0.20), 2, 0.10, 0.10),
    ("GS_T1_C2_NOISE - GS_T1_C0_BASE", "paired", (0.05, 0.00, -0.05), 1, 0.00, 0.05),
    ("GS_A1_C1_DSE - GS_A1_C0_BASE", "paired", (-0.02, 0.00, 0.02), 1, 0.00, 0.02),
    ("GS_A1_C1_DSE - GS_A1_C2_NOISE", "paired", (-0.04, -0.02, 0.00), 0, -0.02, 0.02),
    ("GS_A1_C2_NOISE - GS_A1_C0_BASE", "paired", (0.02, 0.02, 0.02), 3, 0.02, 0.00),
    ("HGT_T1_C1_DSE - HGT_T1_C0_BASE", "paired", (0.13, 0.20, 0.27), 3, 0.20, 0.07),
    ("HGT_T1_C1_DSE - HGT_T1_C2_NOISE", "paired", (0.08, 0.20, 0.32), 3, 0.20, 0.12),
    ("HGT_T1_C2_NOISE - HGT_T1_C0_BASE", "paired", (0.05, 0.00, -0.05), 1, 0.00, 0.05),
    ("HGT_A1_C1_DSE - HGT_A1_C0_BASE", "paired", (-0.07, -0.04, -0.01), 0, -0.04, 0.03),
    ("HGT_A1_C1_DSE - HGT_A1_C2_NOISE", "paired", (-0.08, -0.02, 0.04), 1, -0.02, 0.06),
    ("HGT_A1_C2_NOISE - HGT_A1_C0_BASE", "paired", (0.01, -0.02, -0.05), 1, -0.02, 0.03),
    ("HGT_T1(C1-C0) - GS_T1(C1-C0)", "interaction", (0.08, 0.10, 0.12), 3, 0.10, 0.02),
    ("HGT_A1(C1-C0) - GS_A1(C1-C0)", "interaction", (-0.05, -0.04, -0.03), 0, -0.04, 0.01),
)


def _make_rows() -> list[dict[str, object]]:
    return [
        {"code": c, "seed": s, "ap": ap, "verified": True}
        for c, vs in AP_TABLE.items()
        for s, ap in zip(m444.SEEDS, vs, strict=True)
    ]


class TestM444Analysis(unittest.TestCase):
    def test_contrasts_14_known_answers_and_shuffled(self) -> None:
        rows = _make_rows()
        got = m444.contrasts(rows)
        self.assertEqual(len(got), 14)
        for rec, (name, kind, diffs, wins, mean, sd) in zip(got, EXPECTED_14, strict=True):
            self.assertEqual(
                (rec["name"], rec["kind"], rec["n_seeds"], rec["seeds"], rec["strict_wins"]),
                (name, kind, 3, list(m444.SEEDS), wins),
            )
            self.assertAlmostEqual(rec["mean"], mean, places=12)
            self.assertAlmostEqual(rec["sd"], sd, places=12)
            for seed, exp_d in zip(m444.SEEDS, diffs, strict=True):
                self.assertAlmostEqual(rec["diffs"][seed], exp_d, places=12)
        shuffled = list(rows)
        random.Random(7).shuffle(shuffled)
        self.assertNotEqual(shuffled, rows)
        self.assertEqual(m444.contrasts(shuffled), got)
        self.assertEqual(m444.contrasts(iter(shuffled)), got)

    def test_contrasts_missing_duplicate_invalid(self) -> None:
        base = _make_rows()
        edits = (
            ("code", "BAD"),
            ("seed", 999),
            ("seed", True),
            ("verified", False),
            ("verified", 1),
            ("ap", float("nan")),
            ("ap", float("inf")),
            ("ap", True),
            ("ap", "0.5"),
        )
        bad = [
            base[:-1],
            base + [dict(base[0])],
            {},
            [{k: v for k, v in base[0].items() if k != "ap"}, *base[1:]],
            *[[{**base[0], k: v}, *base[1:]] for k, v in edits],
        ]
        for case in bad:
            with self.assertRaises(ValueError):
                m444.contrasts(case)  # type: ignore[arg-type]

    def test_groups_undefined_and_defined_subgroup_ap(self) -> None:
        tx_steps = np.array([1, 30, 31, 32, 32, 32], dtype=np.int64)
        addr_steps = np.array([1, 30, 31], dtype=np.int64)
        store = SimpleNamespace(
            max_time_step=34,
            relations={},
            node_first_step_by_type={"transaction": tx_steps, "address": addr_steps},
        )
        ctx = SimpleNamespace(
            store=store,
            tx_steps=tx_steps,
            y_tx=np.array([0, 0, 1, 1, 0, 1], dtype=np.int64),
            tx_val_labeled=np.array([False, True, True, True, True, True]),
            addr_first_step=addr_steps,
            y_addr=np.array([0, 0, 1], dtype=np.int64),
            addr_val_labeled=np.array([False, True, True]),
        )
        bank = SimpleNamespace(raw=lambda _k, _c, s: np.zeros((len(s), 6), dtype=np.float64))
        tx_g = m444.groups(ctx, bank, "transaction", [1, 2, 3, 4, 5], [0.2, 0.8, 0.9, 0.6, 0.2])
        step = {g["group"]: g for g in tx_g if g["family"] == "step"}
        self.assertEqual((step["30"]["ap"], step["31"]["ap"], step["33"]["ap"]), (None, None, None))
        self.assertAlmostEqual(step["32"]["ap"], 5.0 / 6.0, places=12)
        for g in tx_g:
            self.assertTrue(
                g["private_only"] and g["small_group"] and not g["public_release_allowed"]
            )
            self.assertIs(g["ap"] is None, g["n"] == 0 or g["n_pos"] in (0, g["n"]))
        addr_g = m444.groups(ctx, bank, "address", [1, 2], [0.2, 0.8])
        own = {g["group"]: g for g in addr_g if g["family"] == "own_addr_reuse"}
        self.assertIsNone(own["reused_before_c"]["ap"])
        self.assertAlmostEqual(own["first_appearance_only"]["ap"], 1.0, places=12)

    def test_metrics_brier(self) -> None:
        for y_v, p_v, exp in (
            ([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6], 0.085),
            ([0, 1, 1, 0], [0.2, 0.8, 0.3, 0.7], 0.265),
        ):
            y, p = np.array(y_v, dtype=np.int64), np.array(p_v, dtype=np.float64)
            out, base = m444.metrics(y, p), hgt_study.metrics(y, p)
            self.assertAlmostEqual(out["brier"], exp, places=12)
            self.assertEqual({k: out[k] for k in base}, base)
        for by, bp in (([False, True], [0.2, 0.8]), ([0, 1], [False, True])):
            with self.assertRaises(ValueError):
                m444.metrics(np.array(by), np.array(bp))


if __name__ == "__main__":
    unittest.main()
