"""Small, dependency-light chronological split helpers for Elliptic snapshots.

These helpers assign snapshot-level chronological time-step partitions
(default: train 1–29, validation 30–34, test 35–49).

Retrospective snapshot classification vs. real-time transaction scoring
-----------------------------------------------------------------------
Chronological splitting by time step enforces snapshot-level temporal
separation, which corresponds to **retrospective snapshot classification**
after each time-step snapshot closes. Chronological splitting alone does
**not** eliminate within-snapshot transaction-level temporal leakage (for
example, intra-snapshot edges or the dataset's 72 precomputed neighborhood
features may incorporate downstream transactions within the same snapshot).
See ``docs/EXPERIMENT_PROTOCOL.md`` for full leakage safeguards.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from cryptoguard.data.validation import validate_strict_int64


@dataclass(frozen=True)
class TemporalSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def build_temporal_split(
    time_steps: Iterable[int],
    *,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
) -> TemporalSplit:
    """Return disjoint boolean masks for time steps ``1..test_end``.

    Args:
        time_steps: One integer time step per node (1-based Elliptic steps).
        train_end: Last training time step (inclusive, default 29).
        val_end: Last validation time step (inclusive, default 34).
        test_end: Last testing time step (inclusive, default 49).

    Raises:
        ValueError: If boundaries are invalid or ``time_steps`` contains empty,
            non-integer, boolean, masked, complex, datetime, or out-of-range
            values.
    """
    if not (1 <= train_end < val_end < test_end):
        raise ValueError("Expected 1 <= train_end < val_end < test_end")

    times = validate_strict_int64(
        time_steps,
        name="time_step",
        min_value=1,
        max_value=test_end,
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(times) == 0:
        raise ValueError("time_steps must be a non-empty one-dimensional sequence")

    train = np.array(times <= train_end, dtype=bool, copy=True)
    val = np.array((times > train_end) & (times <= val_end), dtype=bool, copy=True)
    test = np.array((times > val_end) & (times <= test_end), dtype=bool, copy=True)
    if not np.all(train.astype(np.int8) + val.astype(np.int8) + test.astype(np.int8) == 1):
        raise AssertionError("Every node must be assigned to exactly one time split")
    return TemporalSplit(train=train, val=val, test=test)
