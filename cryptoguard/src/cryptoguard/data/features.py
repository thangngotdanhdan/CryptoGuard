"""Elliptic feature-set definitions, selection, and provenance validation.

Supports both ``local_only`` (93 local features) and ``local_plus_aggregated``
(165 total features). See docs/dataset.md and docs/data_leakage.md for caveats.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from cryptoguard.data.validation import (
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    _validate_feature_matrix,
)

FeatureSet = Literal["local_only", "local_plus_aggregated"]

FEATURE_SET_DIMS: dict[FeatureSet, int] = {
    "local_only": NUM_LOCAL_FEATURES,
    "local_plus_aggregated": NUM_TOTAL_FEATURES,
}

FEATURE_SET_NOTES: dict[FeatureSet, str] = {
    "local_only": (
        "93 local numerical transaction features (feature_1..feature_93). Excludes the "
        "72 precomputed 1-hop neighborhood aggregates. Still subject to the released "
        "dataset's prior normalization provenance and snapshot-level framing."
    ),
    "local_plus_aggregated": (
        "165 numerical features: 93 local features plus 72 precomputed 1-hop "
        "neighborhood aggregates (feature_94..feature_165). The 72 neighborhood "
        "features may include downstream transaction information within the same "
        "time-step snapshot; chronological splitting alone does not eliminate "
        "transaction-level temporal leakage (retrospective snapshot classification, "
        "not real-time transaction scoring)."
    ),
}


def _validate_feature_set_provenance(
    num_cols: int,
    feature_set: str | None,
) -> FeatureSet | None:
    if feature_set is None:
        return None
    if feature_set not in FEATURE_SET_DIMS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of {list(FEATURE_SET_DIMS)}"
        )
    expected_cols = FEATURE_SET_DIMS[feature_set]
    if num_cols != expected_cols:
        raise ValueError(
            f"Feature-set provenance mismatch: feature_set={feature_set!r} requires "
            f"exactly {expected_cols} columns, got {num_cols}."
        )
    return feature_set  # type: ignore[return-value]


def select_feature_set(
    x: np.ndarray,
    feature_set: FeatureSet = "local_plus_aggregated",
) -> np.ndarray:
    """Return an owned float32 copy containing the requested Elliptic feature subset.

    Unscaled features from this function can be passed directly to tree-based
    baselines (Random Forest, XGBoost).
    """
    if feature_set not in FEATURE_SET_DIMS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of {list(FEATURE_SET_DIMS)}"
        )

    arr = _validate_feature_matrix(x)
    if arr.shape[1] != NUM_TOTAL_FEATURES:
        raise ValueError(f"Expected {NUM_TOTAL_FEATURES} raw features, got shape {arr.shape}")

    num_cols = FEATURE_SET_DIMS[feature_set]
    return np.array(arr[:, :num_cols], dtype=np.float32, copy=True, order="C")


__all__ = [
    "FEATURE_SET_DIMS",
    "FEATURE_SET_NOTES",
    "FeatureSet",
    "select_feature_set",
]
