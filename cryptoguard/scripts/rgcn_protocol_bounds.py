"""Rigorous independent scalar outward-rounded bound primitives for R-GCN verification protocol v1.0.

Assumptions and Scope:
- Arithmetic follows gradual IEEE 754 round-to-nearest-even without fast-math.
- Unsupported environments/configurations that CANNOT be certified (must be marked
  unsupported or return None / 'INCONCLUSIVE'):
  * fast-math / unsafe-math optimizations
  * TF32 or reduced-precision tensor cores
  * unknown or unverified sigmoid kernel error
  * subnormal flushing (FTZ / DAZ)
  * unverified implementation paths
- All bounds are computed using exact ``fractions.Fraction`` arithmetic on finite
  inputs. Observed deviations are never used to infer kernel guarantees or budgets.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction

Number = int | float | Fraction

_UNIT_ROUNDOFF = {
    32: Fraction(1, 2**24),
    64: Fraction(1, 2**53),
}

# Half of minimum positive subnormal: 2^-150 for binary32, 2^-1075 for binary64.
_UNDERFLOW_ETA = {
    32: Fraction(1, 2**150),
    64: Fraction(1, 2**1075),
}

_MAX_FINITE = {
    32: Fraction((2**24 - 1) * 2**104),
    64: Fraction((2**53 - 1) * 2**971),
}

HARD_CAP = Fraction(1, 100000)


def _check_bits(bits: int) -> tuple[Fraction, Fraction, Fraction]:
    if bits not in _UNIT_ROUNDOFF:
        raise ValueError(f"Unsupported precision bits={bits}; expected 32 or 64.")
    return _UNIT_ROUNDOFF[bits], _UNDERFLOW_ETA[bits], _MAX_FINITE[bits]


def _to_finite_fraction(
    value: Number, max_finite: Fraction | None = None, name: str = "value"
) -> Fraction:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool.")
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, int):
        frac = Fraction(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        frac = Fraction(value)
    else:
        raise TypeError(f"{name} must be int, float, or Fraction, got {type(value).__name__}.")
    if max_finite is not None and abs(frac) > max_finite:
        raise OverflowError(f"{name} exceeds maximum finite value for precision.")
    return frac


def _to_nonneg_fraction(
    value: Number, max_finite: Fraction | None = None, name: str = "error"
) -> Fraction:
    frac = _to_finite_fraction(value, max_finite=max_finite, name=name)
    if frac < 0:
        raise ValueError(f"{name} must be nonnegative, got {frac}.")
    return frac


def gamma(k: int, bits: int = 32) -> Fraction:
    """Return exact gamma_k = (k * u) / (1 - k * u); reject k * u >= 1."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"k must be a nonnegative integer, got {k!r}.")
    u, _, _ = _check_bits(bits)
    ku = k * u
    if ku >= 1:
        raise ValueError(f"gamma singularity: k * u = {ku} >= 1.")
    return ku / (1 - ku)


def mean_radius(values: Iterable[Number], errors: Iterable[Number], bits: int = 32) -> Fraction:
    """Outward-rounded absolute radius for mean aggregation over d neighbors."""
    u, eta, max_finite = _check_bits(bits)
    vals = [_to_finite_fraction(v, max_finite=max_finite, name="value") for v in values]
    errs = [_to_nonneg_fraction(e, max_finite=max_finite, name="error") for e in errors]
    if len(vals) != len(errs):
        raise ValueError("values and errors must have the same length.")
    d = len(vals)
    if d == 0:
        return Fraction(0)
    if d > (2**24 if bits == 32 else 2**53):
        raise OverflowError("Degree exceeds maximum exact representable integer for precision.")

    abs_sum = sum(abs(v) for v in vals)
    if abs_sum > max_finite:
        raise OverflowError("Intermediate sum exceeds maximum finite value for precision.")

    g = gamma(d - 1, bits)
    # Safe amplification for (d - 1) additions' underflow error.
    underflow_sum = (d - 1) * eta / (1 - (d - 1) * u) if d > 1 else Fraction(0)
    local_sum = g * abs_sum + underflow_sum
    if abs_sum + local_sum > max_finite:
        raise OverflowError("Rounded intermediate sum exceeds maximum finite value for precision.")
    prop_sum = sum(errs)
    total_before_div = local_sum + prop_sum

    # One division by d applied to the already rounded sum: relative rounding u + underflow eta.
    return (total_before_div / d) + u * ((abs_sum + local_sum) / d) + eta


def dot_radius(
    x: Iterable[Number],
    w: Iterable[Number],
    ex: Iterable[Number],
    ew: Iterable[Number],
    bits: int = 32,
) -> Fraction:
    """Outward-rounded absolute radius for dot product sum_i x_i * w_i."""
    u, eta, max_finite = _check_bits(bits)
    xs = [_to_finite_fraction(v, max_finite=max_finite, name="x") for v in x]
    ws = [_to_finite_fraction(v, max_finite=max_finite, name="w") for v in w]
    exs = [_to_nonneg_fraction(v, max_finite=max_finite, name="ex") for v in ex]
    ews = [_to_nonneg_fraction(v, max_finite=max_finite, name="ew") for v in ew]

    n = len(xs)
    if not (len(ws) == len(exs) == len(ews) == n):
        raise ValueError("x, w, ex, and ew must have the same length.")
    if n == 0:
        return Fraction(0)

    abs_prod_sum = Fraction(0)
    prop_sum = Fraction(0)
    for xi, wi, exi, ewi in zip(xs, ws, exs, ews):
        prod = abs(xi * wi)
        if prod > max_finite:
            raise OverflowError("Product exceeds maximum finite value for precision.")
        abs_prod_sum += prod
        prop_sum += abs(wi) * exi + abs(xi) * ewi + exi * ewi

    if abs_prod_sum > max_finite:
        raise OverflowError("Dot product accumulation exceeds maximum finite value for precision.")

    g = gamma(2 * n, bits)
    underflow_term = (2 * n) * eta / (1 - (2 * n) * u)
    local_dot = g * abs_prod_sum + underflow_term
    if abs_prod_sum + local_dot > max_finite:
        raise OverflowError("Rounded dot product exceeds maximum finite value for precision.")
    return local_dot + prop_sum


def add_radius(a: Number, b: Number, ea: Number, eb: Number, bits: int = 32) -> Fraction:
    """Outward-rounded absolute radius for a single floating-point addition a + b."""
    u, eta, max_finite = _check_bits(bits)
    fa = _to_finite_fraction(a, max_finite=max_finite, name="a")
    fb = _to_finite_fraction(b, max_finite=max_finite, name="b")
    fea = _to_nonneg_fraction(ea, max_finite=max_finite, name="ea")
    feb = _to_nonneg_fraction(eb, max_finite=max_finite, name="eb")

    exact_sum = fa + fb
    if abs(exact_sum) > max_finite:
        raise OverflowError("Sum exceeds maximum finite value for precision.")

    return u * abs(exact_sum) + fea + feb + eta


def relu_radius(radius: Number) -> Fraction:
    """ReLU is 1-Lipschitz; radius is unchanged."""
    return _to_nonneg_fraction(radius, name="radius")


def sigmoid_radius(
    logit_radius: Number | None,
    kernel_error: Number | None,
) -> Fraction | None:
    """Sigmoid bound: (1/4) * logit_radius + kernel_error, or None if unknown."""
    if logit_radius is None or kernel_error is None:
        return None
    lr = _to_nonneg_fraction(logit_radius, name="logit_radius")
    ke = _to_nonneg_fraction(kernel_error, name="kernel_error")
    return Fraction(1, 4) * lr + ke


def gate(
    p: Number,
    q: Number,
    b1: Number | None,
    b2: Number | None,
    supported: bool,
) -> str:
    """Protocol verification gate returning 'PASS', 'FAIL', or 'INCONCLUSIVE'."""
    fp = _to_finite_fraction(p, name="p")
    fq = _to_finite_fraction(q, name="q")
    diff = abs(fp - fq)

    fb1 = _to_nonneg_fraction(b1, name="b1") if b1 is not None else None
    fb2 = _to_nonneg_fraction(b2, name="b2") if b2 is not None else None

    if diff > HARD_CAP:
        return "FAIL"
    if not supported or fb1 is None or fb2 is None:
        return "INCONCLUSIVE"
    if diff > fb1 + fb2:
        return "FAIL"
    return "PASS"
