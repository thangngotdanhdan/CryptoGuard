from __future__ import annotations

import statistics
import unittest
from typing import Any

from m481_analysis import summarize

TASKS: tuple[str, str] = ("transaction", "address")
ARMS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
SEEDS: tuple[int, int, int] = (42, 123, 2024)


def _build_records(
    target_task: str,
    ap_deltas: tuple[float, float, float],
    ap64_deltas: tuple[float, float, float],
) -> list[dict[str, Any]]:
    if target_task not in TASKS:
        raise ValueError(f"Unsupported task {target_task!r}; expected one of {TASKS}.")
    if len(ap_deltas) != len(SEEDS) or len(ap64_deltas) != len(SEEDS):
        raise ValueError(f"Expected {len(SEEDS)} seed deltas for both ap and ap64.")
    records: list[dict[str, Any]] = []
    for t_idx, task in enumerate(TASKS):
        for s_idx, seed in enumerate(SEEDS):
            base_ap = 0.50 + 0.08 * t_idx + 0.03 * s_idx
            base_ap64 = 0.42 + 0.08 * t_idx + 0.03 * s_idx
            for a_idx, arm in enumerate(ARMS):
                if arm == "G":
                    ap, ap64 = base_ap, base_ap64
                elif arm == "E":
                    d_ap = ap_deltas[s_idx] if task == target_task else 0.005 * (s_idx + 1)
                    d_ap64 = ap64_deltas[s_idx] if task == target_task else 0.005 * (s_idx + 1)
                    ap, ap64 = base_ap + d_ap, base_ap64 + d_ap64
                else:
                    shift = 0.002 * a_idx + 0.001 * ((a_idx + s_idx) % 3)
                    ap, ap64 = base_ap + shift, base_ap64 + shift
                records.append(
                    {
                        "task": task,
                        "arm": arm,
                        "seed": seed,
                        "metrics": {"ap": round(ap, 6), "ap64": round(ap64, 6)},
                    }
                )
    return records


class TestPublicPairs(unittest.TestCase):
    def _assert_pair(
        self,
        task: str,
        ap_deltas: tuple[float, float, float],
        ap64_deltas: tuple[float, float, float],
        expected_wins: int,
        expected_status: str,
    ) -> None:
        records = _build_records(task, ap_deltas, ap64_deltas)
        self.assertEqual(len(records), 48, "Synthetic input must contain 48 records.")
        comp = summarize(records)["tasks"][task]["comparisons"]["E-G"]
        for key in ("mean", "sd", "wins", "status"):
            self.assertIn(key, comp, f"Missing key {key!r} in {task} E-G comparison.")
        deltas_pp = [delta * 100.0 for delta in ap_deltas]
        self.assertAlmostEqual(
            comp["mean"], statistics.mean(deltas_pp), places=6, msg=f"{task} E-G mean mismatch."
        )
        self.assertAlmostEqual(
            comp["sd"], statistics.stdev(deltas_pp), places=6, msg=f"{task} E-G sample SD mismatch."
        )
        self.assertEqual(comp["wins"], expected_wins, f"{task} E-G wins mismatch.")
        self.assertEqual(comp["status"], expected_status, f"{task} E-G status mismatch.")

    def test_stable_favorable(self) -> None:
        self._assert_pair(
            "transaction", (0.035, 0.040, 0.045), (0.030, 0.035, 0.040), 3, "favorable"
        )

    def test_mixed_inconclusive(self) -> None:
        self._assert_pair(
            "address", (-0.010, 0.020, 0.050), (0.030, 0.035, 0.040), 2, "inconclusive"
        )

    def test_ap64_reversal_inconclusive(self) -> None:
        self._assert_pair(
            "transaction", (0.035, 0.040, 0.045), (-0.030, -0.035, -0.040), 3, "inconclusive"
        )


if __name__ == "__main__":
    unittest.main()
