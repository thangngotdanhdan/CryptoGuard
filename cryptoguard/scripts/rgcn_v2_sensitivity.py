"""Empirical FP64 threshold-decision sensitivity assessment.

Approved Empirical Numerical Verification Protocol
==========================================================

This module provides a pure-Python function (:func:`assess`) for quantifying
observed discrepancy and 1-ULP cutoff sensitivity for inclusive binary
decisions (``p >= threshold``) over probabilities in ``[0.0, 1.0]``. It
contains no project data and embeds no domain-specific assumptions.

Verification reporting should explicitly distinguish three tiers of evidence:

1. Bitwise Replay (Deterministic Reproducibility)
   - Scope: Re-executing the identical artifact on a pinned hardware/ISA,
     compiler, math-library, and threading/reduction stack with frozen inputs
     and a frozen cutoff.
   - Criterion: Compare raw bytes separately. A zero numerical difference can hide signed zero differences.
   - Limitation: Confirms exact repeatability only within the pinned
     environment. Passing bitwise replay does not establish decision
     stability across platforms, library updates, or floating-point reduction
     orders; exact ties at the cutoff replay with zero error while remaining
     1 ULP away from flipping.

2. FP64 Sensitivity (Empirical Discrepancy and 1-ULP Boundary Analysis)
   - Scope: Comparing ``native`` FP64 probabilities against a ``reference``
     evaluation (e.g., an alternate backend, platform, or precision) and
     probing the frozen cutoff at adjacent IEEE-754 binary64 neighbors
     ``math.nextafter(threshold, -math.inf)`` and
     ``math.nextafter(threshold, math.inf)``.
   - Metrics:
       * ``max_error``: Observed L-infinity probability difference
         ``max(|native[i] - reference[i]|)``.
       * ``flips``: Count of inclusive decision disagreements between
         ``native`` and ``reference`` at ``threshold``.
       * ``ties``: Count of ``native`` probabilities equal to ``threshold``.
       * ``lower_flips`` / ``upper_flips``: Count of ``native`` inclusive
         decision changes when shifting ``threshold`` to its immediate lower
         or upper ``nextafter`` neighbor.
   - Limitation: Observational and sample-bound. It exposes local cliff
     behavior (such as multi-way exact ties and the directional asymmetry of
     inclusive ``>=`` thresholding) on observed outputs, but cannot rule out
     larger error accumulation or flips on unseen inputs.

3. Formal Guarantees (Mathematical / Mechanized Verification)
   - Scope: Sound static or mechanized floating-point verification (e.g.,
     interval/affine arithmetic, IEEE-754 SMT encodings, or proof tools such
     as Flocq, Gappa, or FPTaylor) over a specified input domain, operation
     graph, and rounding model.
   - Criterion: A proved worst-case error bound ``delta`` ensuring that any
     input whose margin satisfies ``|p - threshold| > delta`` cannot change
     its decision under any conforming execution.
   - Distinction: Bitwise replay and empirical FP64 sensitivity are
     diagnostic checks; they guide risk assessment and margin analysis but
     never substitute for formal guarantees.

Draft Reporting Checklist
-------------------------
- State the frozen cutoff, sample size, and inclusive decision rule
  (``p >= threshold``).
- Report ``max_error``, ``flips``, ``ties``, ``lower_flips``, and
  ``upper_flips`` together rather than ``max_error`` or ``flips`` alone.
- Flag any non-zero ``ties``, ``lower_flips``, or ``upper_flips`` as
  empirical 1-ULP boundary fragility requiring further sensitivity analysis
  or formal error bounding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["assess"]


def _validate_probability(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number, got {type(value).__name__}")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite and in [0.0, 1.0], got {value!r}") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if as_float < 0.0 or as_float > 1.0:
        raise ValueError(f"{label} must be in [0.0, 1.0], got {value!r}")
    return 0.0 if as_float == 0.0 else as_float


def _validate_probabilities(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of probabilities")
    return [_validate_probability(item, f"{name}[{idx}]") for idx, item in enumerate(values)]


def assess(
    native: Sequence[float],
    reference: Sequence[float],
    threshold: float,
) -> dict[str, int | float]:
    """Assess FP64 threshold sensitivity for native vs reference probabilities.

    Parameters
    ----------
    native:
        Non-empty sequence of native probabilities in ``[0.0, 1.0]``.
    reference:
        Non-empty sequence of reference probabilities in ``[0.0, 1.0]`` with
        the same length as ``native``.
    threshold:
        Frozen inclusive cutoff in ``[0.0, 1.0]`` (decision is
        ``p >= threshold``).

    Returns
    -------
    dict
        Mapping containing ``max_error``, ``flips``, ``ties``,
        ``lower_flips``, and ``upper_flips``.
    """
    if isinstance(native, (str, bytes, bytearray)) or not isinstance(native, Sequence):
        raise TypeError("native must be a sequence of probabilities")
    if isinstance(reference, (str, bytes, bytearray)) or not isinstance(reference, Sequence):
        raise TypeError("reference must be a sequence of probabilities")
    if len(native) != len(reference):
        raise ValueError(
            f"native and reference must have equal length, got {len(native)} and {len(reference)}"
        )
    if len(native) == 0:
        raise ValueError("native and reference must not be empty")

    cutoff = _validate_probability(threshold, "threshold")
    native_vals = _validate_probabilities(native, "native")
    reference_vals = _validate_probabilities(reference, "reference")

    lower_cutoff = math.nextafter(cutoff, -math.inf)
    upper_cutoff = math.nextafter(cutoff, math.inf)

    max_error = 0.0
    flips = 0
    ties = 0
    lower_flips = 0
    upper_flips = 0

    for n_val, r_val in zip(native_vals, reference_vals):
        err = abs(n_val - r_val)
        max_error = max(max_error, err)

        n_dec = n_val >= cutoff
        r_dec = r_val >= cutoff
        if n_dec != r_dec:
            flips += 1

        if n_val == cutoff:
            ties += 1

        if (n_val >= lower_cutoff) != n_dec:
            lower_flips += 1

        if (n_val >= upper_cutoff) != n_dec:
            upper_flips += 1

    return {
        "max_error": max_error,
        "flips": flips,
        "ties": ties,
        "lower_flips": lower_flips,
        "upper_flips": upper_flips,
    }
