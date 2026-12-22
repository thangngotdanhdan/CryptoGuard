import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rgcn_protocol_bounds as rpb


class TestRGCNProtocolBounds(unittest.TestCase):
    def test_gamma_precisions_and_singularity(self) -> None:
        g32 = rpb.gamma(1, bits=32)
        g64 = rpb.gamma(1, bits=64)
        self.assertEqual(g32, Fraction(1, 2**24 - 1))
        self.assertEqual(g64, Fraction(1, 2**53 - 1))
        self.assertGreater(g32, g64)

        with self.assertRaises(ValueError):
            rpb.gamma(2**24, bits=32)
        with self.assertRaises(ValueError):
            rpb.gamma(-1, bits=32)
        with self.assertRaises(ValueError):
            rpb.gamma(1, bits=16)

    def test_zero_degree_mean_radius(self) -> None:
        self.assertEqual(rpb.mean_radius([], [], bits=32), Fraction(0))
        self.assertEqual(rpb.mean_radius([], [], bits=64), Fraction(0))

    def test_cancellation_mean_and_add(self) -> None:
        # Large opposing values cancel in exact sum, but rounding depends on magnitudes in mean.
        r_mean = rpb.mean_radius([1e6, -1e6], [0, 0], bits=32)
        self.assertGreater(r_mean, Fraction(0))
        r_add = rpb.add_radius(1e6, -1e6, 0, 0, bits=32)
        self.assertEqual(r_add, Fraction(1, 2**150))

    def test_underflow_gradual_subnormal(self) -> None:
        r32 = rpb.add_radius(0.0, 0.0, 0.0, 0.0, bits=32)
        r64 = rpb.add_radius(0.0, 0.0, 0.0, 0.0, bits=64)
        self.assertEqual(r32, Fraction(1, 2**150))
        self.assertEqual(r64, Fraction(1, 2**1075))

    def test_overflow_and_nonfinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rpb.add_radius(float("nan"), 1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            rpb.dot_radius([float("inf")], [1.0], [0.0], [0.0])
        with self.assertRaises(OverflowError):
            rpb.add_radius(3.4e38, 3.4e38, 0.0, 0.0, bits=32)

    def test_dot_radius_propagated_cross_term(self) -> None:
        r = rpb.dot_radius([2], [3], [Fraction(1, 10)], [Fraction(1, 5)], bits=64)
        expected_prop = 3 * Fraction(1, 10) + 2 * Fraction(1, 5) + Fraction(1, 50)
        self.assertGreater(r, expected_prop)

    def test_relu_and_unknown_sigmoid(self) -> None:
        self.assertEqual(rpb.relu_radius(Fraction(1, 8)), Fraction(1, 8))
        self.assertIsNone(rpb.sigmoid_radius(Fraction(1, 8), None))
        self.assertIsNone(rpb.sigmoid_radius(None, Fraction(1, 16)))
        self.assertEqual(
            rpb.sigmoid_radius(Fraction(1, 4), Fraction(1, 16)),
            Fraction(1, 8),
        )

    def test_gate_decisions(self) -> None:
        # Exceeds hard cap -> FAIL
        self.assertEqual(rpb.gate(0, Fraction(1, 10000), 1, 1, True), "FAIL")
        # Exceeds certified sum -> FAIL
        self.assertEqual(
            rpb.gate(0, Fraction(1, 1000000), Fraction(1, 10**7), Fraction(1, 10**7), True), "FAIL"
        )
        # Unknown budget inside hard cap -> INCONCLUSIVE
        self.assertEqual(
            rpb.gate(0, Fraction(1, 1000000), None, Fraction(1, 1000), True), "INCONCLUSIVE"
        )
        # Unsupported path inside hard cap -> INCONCLUSIVE even if provisional sum insufficient
        self.assertEqual(
            rpb.gate(0, Fraction(1, 1000000), Fraction(1, 10**7), Fraction(1, 10**7), False),
            "INCONCLUSIVE",
        )
        # Supported and within both limits -> PASS
        self.assertEqual(
            rpb.gate(0, Fraction(1, 1000000), Fraction(1, 1000), Fraction(1, 1000), True), "PASS"
        )

    def test_mean_radius_division_cross_term_exact(self) -> None:
        u = Fraction(1, 2**24)
        eta = Fraction(1, 2**150)
        g1 = rpb.gamma(1, bits=32)
        abs_sum = Fraction(2)
        local_sum = g1 * abs_sum + eta / (1 - u)
        expected = (local_sum / 2) + u * ((abs_sum + local_sum) / 2) + eta
        self.assertEqual(rpb.mean_radius([1, 1], [0, 0], bits=32), expected)
        self.assertGreater(expected, (local_sum / 2) + u * (abs_sum / 2) + eta)


if __name__ == "__main__":
    unittest.main()
