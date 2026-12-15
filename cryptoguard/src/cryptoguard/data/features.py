"""Elliptic feature-set definitions, selection, and provenance validation.

Supports both ``local_only`` (93 features, ``0:93``) and ``local_plus_aggregated``
(165 total features, ``0:165``) under Track A (Released-Data Archival Benchmark).

Provenance summary (Milestone 3.9 audit; see docs/DATA_PROVENANCE.md):
- ``feature_1..feature_21`` (21): basic transaction features (18 recovered, 3 unresolved:
  ``feature_3, 7, 15``).
- ``feature_22..feature_93`` (72): address-level lifetime statistics computed at fixed
  observation block ``575,059`` (Safar et al., 2026) — present in both feature sets.
- ``feature_94..feature_129`` (36): predecessor (input) 1-hop aggregates (30 recovered,
  6 unresolved: ``feature_112..117``).
- ``feature_130..feature_165`` (36): successor (spending) 1-hop aggregates (30 recovered,
  6 unresolved: ``feature_148..153``), including spends outside the released graph.
- Upstream whole-release z-scoring was applied across all 49 time steps prior to release.

See docs/DATA_PROVENANCE.md, docs/BENCHMARK_LIMITATIONS.md, and docs/data_leakage.md.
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
        "93 numerical features (feature_1..feature_93): 21 basic transaction features "
        "(18 recovered, 3 unresolved: feature_3, 7, 15) plus 72 address-level statistics "
        "(feature_22..feature_93) computed at fixed observation block 575,059, with "
        "upstream whole-release standardization. Excludes the 72 precomputed 1-hop "
        "neighborhood aggregates, but does not satisfy transaction-arrival or historical "
        "snapshot-close causality (Track A release-era retrospective archival benchmark)."
    ),
    "local_plus_aggregated": (
        "165 numerical features: the 93 local_only features (including fixed-block "
        "575,059 address statistics in feature_22..feature_93) plus 72 precomputed 1-hop "
        "neighborhood aggregates comprising 36 predecessor aggregates "
        "(feature_94..feature_129; 6 unresolved) and 36 downstream successor aggregates "
        "(feature_130..feature_165; 6 unresolved, including spends outside the released "
        "graph), with upstream whole-release standardization. Chronological splitting "
        "alone does not eliminate temporal leakage (Track A release-era retrospective "
        "archival benchmark, not real-time or historical snapshot-close scoring)."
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
