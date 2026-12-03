"""Chronological snapshot splitting, labeled masks, and split summaries.

Assigns disjoint train (1-29), validation (30-34), and test (35-49) masks and
excludes unknown labels (-1) from supervised evaluation masks. See
docs/data_leakage.md for snapshot-level framing and leakage caveats.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    UNKNOWN_LABEL,
    _as_valid_labels,
    validate_strict_int64,
)


@dataclass(frozen=True)
class TemporalSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class LabeledTemporalMasks:
    """Pairs chronological time-window masks with labeled-only evaluation masks."""

    time_split: TemporalSplit
    train_labeled: np.ndarray
    val_labeled: np.ndarray
    test_labeled: np.ndarray
    unknown_label: int = UNKNOWN_LABEL
    train_end: int = 29
    val_end: int = 34
    test_end: int = 49

    @property
    def train_time(self) -> np.ndarray:
        return self.time_split.train

    @property
    def val_time(self) -> np.ndarray:
        return self.time_split.val

    @property
    def test_time(self) -> np.ndarray:
        return self.time_split.test


def build_temporal_split(
    time_steps: Iterable[int],
    *,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
) -> TemporalSplit:
    """Return disjoint chronological boolean masks for 1-based steps ``1..test_end``.

    Provides snapshot-level separation only; does not prevent within-snapshot
    feature or graph leakage (see docs/data_leakage.md).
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


def build_labeled_temporal_masks(
    time_steps: Iterable[int],
    y: Iterable[int],
    *,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    unknown_label: int = UNKNOWN_LABEL,
) -> LabeledTemporalMasks:
    """Build chronological time masks and exclude unknown nodes from labeled masks."""
    time_split = build_temporal_split(
        time_steps,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )
    labels = _as_valid_labels(y, expected_len=len(time_split.train), unknown_label=unknown_label)
    labeled = labels != unknown_label

    return LabeledTemporalMasks(
        time_split=time_split,
        train_labeled=np.array(time_split.train & labeled, dtype=bool, copy=True),
        val_labeled=np.array(time_split.val & labeled, dtype=bool, copy=True),
        test_labeled=np.array(time_split.test & labeled, dtype=bool, copy=True),
        unknown_label=unknown_label,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )


def summarize_split(
    y: Iterable[int],
    masks: LabeledTemporalMasks,
) -> dict[str, dict[str, int | float]]:
    """Summarize node and class counts across train, validation, and test windows."""
    unknown_label = masks.unknown_label
    labels = _as_valid_labels(y, expected_len=len(masks.train_time), unknown_label=unknown_label)
    windows = (
        ("train", masks.train_time),
        ("val", masks.val_time),
        ("test", masks.test_time),
    )

    summary: dict[str, dict[str, int | float]] = {}
    for name, window_mask in windows:
        split_labels = labels[window_mask]
        licit = int(np.sum(split_labels == LICIT_LABEL))
        illicit = int(np.sum(split_labels == ILLICIT_LABEL))
        unknown = int(np.sum(split_labels == unknown_label))
        labeled = licit + illicit
        summary[name] = {
            "total": len(split_labels),
            "labeled": labeled,
            "unknown": unknown,
            "licit": licit,
            "illicit": illicit,
            "illicit_rate": float(illicit / labeled) if labeled > 0 else 0.0,
        }
    return summary


__all__ = [
    "LabeledTemporalMasks",
    "TemporalSplit",
    "build_labeled_temporal_masks",
    "build_temporal_split",
    "summarize_split",
]
