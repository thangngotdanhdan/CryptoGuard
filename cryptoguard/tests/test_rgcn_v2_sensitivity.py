import math

import pytest
import rgcn_v2_sensitivity as sensitivity
from rgcn_v2_sensitivity import assess


def test_exact_84_way_tie_identical_reference():
    threshold = 0.5
    native = [0.25] * 10 + [threshold] * 84 + [0.75] * 6
    reference = list(native)

    result = assess(native, reference, threshold)

    assert set(result.keys()) == {
        "max_error",
        "flips",
        "ties",
        "lower_flips",
        "upper_flips",
    }
    assert result == {
        "max_error": 0.0,
        "flips": 0,
        "ties": 84,
        "lower_flips": 0,
        "upper_flips": 84,
    }
    assert isinstance(result["max_error"], float)


def test_exact_84_way_tie_with_ulp_reference_drift():
    threshold = 0.5
    below = math.nextafter(threshold, -math.inf)
    above = math.nextafter(threshold, math.inf)

    native = [0.1] * 8 + [threshold] * 84 + [0.9] * 8
    ref_down = [0.1] * 8 + [below] * 84 + [0.9] * 8
    ref_up = [0.1] * 8 + [above] * 84 + [0.9] * 8

    res_down = assess(native, ref_down, threshold)
    assert res_down == {
        "max_error": threshold - below,
        "flips": 84,
        "ties": 84,
        "lower_flips": 0,
        "upper_flips": 84,
    }

    res_up = assess(native, ref_up, threshold)
    assert res_up == {
        "max_error": above - threshold,
        "flips": 0,
        "ties": 84,
        "lower_flips": 0,
        "upper_flips": 84,
    }


def test_exact_84_way_tie_non_dyadic_threshold():
    threshold = 0.3
    native = [threshold] * 84
    reference = [threshold] * 84

    result = assess(native, reference, threshold)

    assert result == {
        "max_error": 0.0,
        "flips": 0,
        "ties": 84,
        "lower_flips": 0,
        "upper_flips": 84,
    }


def test_lower_and_upper_nextafter_flips():
    threshold = 0.3
    below_1 = math.nextafter(threshold, -math.inf)
    below_2 = math.nextafter(below_1, -math.inf)
    above_1 = math.nextafter(threshold, math.inf)

    native = [below_2, below_1, below_1, threshold, above_1]
    reference = [below_2, threshold, below_1, below_1, above_1]

    result = assess(native, reference, threshold)

    assert result == {
        "max_error": threshold - below_1,
        "flips": 2,
        "ties": 1,
        "lower_flips": 2,
        "upper_flips": 1,
    }


def test_boundary_thresholds_zero_and_one():
    tiny = math.nextafter(0.0, math.inf)
    res_zero = assess([0.0, -0.0, tiny, 1], [0, 0.0, 0.0, 1.0], 0)
    assert res_zero == {
        "max_error": tiny,
        "flips": 0,
        "ties": 2,
        "lower_flips": 0,
        "upper_flips": 2,
    }

    below_one = math.nextafter(1.0, -math.inf)
    res_one = assess([below_one, 1.0, 0.5], [1.0, 1.0, 0.5], 1.0)
    assert res_one == {
        "max_error": 1.0 - below_one,
        "flips": 1,
        "ties": 1,
        "lower_flips": 1,
        "upper_flips": 1,
    }


def test_max_error_without_decision_flips():
    result = assess([0.1, 0.9], [0.4, 0.6], 0.5)
    assert result["max_error"] == pytest.approx(0.3)
    assert result["flips"] == 0
    assert result["ties"] == 0
    assert result["lower_flips"] == 0
    assert result["upper_flips"] == 0


def test_validation_lengths():
    with pytest.raises(ValueError):
        assess([], [], 0.5)
    with pytest.raises(ValueError):
        assess([0.5], [0.5, 0.6], 0.5)
    with pytest.raises(ValueError):
        assess([0.5, 0.6], [0.5], 0.5)


@pytest.mark.parametrize(
    "bad_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1e-12,
        math.nextafter(0.0, -math.inf),
        1.0 + 1e-12,
        math.nextafter(1.0, math.inf),
    ],
)
def test_validation_non_finite_and_out_of_range(bad_value):
    with pytest.raises(ValueError):
        assess([bad_value], [0.5], 0.5)
    with pytest.raises(ValueError):
        assess([0.5], [bad_value], 0.5)
    with pytest.raises(ValueError):
        assess([0.5], [0.5], bad_value)


def test_validation_types():
    with pytest.raises(TypeError):
        assess("0.5", [0.5], 0.5)
    with pytest.raises(TypeError):
        assess([0.5], "0.5", 0.5)
    with pytest.raises(TypeError):
        assess([True], [0.5], 0.5)
    with pytest.raises(TypeError):
        assess([0.5], [False], 0.5)
    with pytest.raises(TypeError):
        assess([0.5], [0.5], True)
    with pytest.raises(TypeError):
        assess(["0.5"], [0.5], 0.5)
    with pytest.raises(TypeError):
        assess([0.5], [None], 0.5)


def test_protocol_docstring_distinguishes_verification_tiers():
    doc = (sensitivity.__doc__ or "").lower()
    assert "bitwise replay" in doc
    assert "fp64 sensitivity" in doc
    assert "formal guarantees" in doc
    assert "protocol" in doc
