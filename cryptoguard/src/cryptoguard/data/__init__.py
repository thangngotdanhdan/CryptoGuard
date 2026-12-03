"""Data loading, temporal splitting, and preprocessing package.

NumPy-only utilities are exported eagerly; pandas-backed loader symbols are
loaded lazily via ``__getattr__`` (see docs/architecture.md).
"""

from __future__ import annotations

from typing import Any

from cryptoguard.data.features import (
    FEATURE_SET_DIMS,
    FEATURE_SET_NOTES,
    FeatureSet,
    select_feature_set,
)
from cryptoguard.data.partitioning import (
    GraphTemporalPartitions,
    attach_masks_to_graph,
    count_cross_timestep_edges,
    filter_edges_by_mask,
    partition_graph_by_time,
)
from cryptoguard.data.preprocessing import (
    FitScope,
    PreprocessedFeatures,
    PreprocessedGraphPartitions,
    prepare_feature_sets,
    preprocess_features,
    preprocess_graph_partitions,
)
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.data.temporal_split import (
    LabeledTemporalMasks,
    TemporalSplit,
    build_labeled_temporal_masks,
    build_temporal_split,
    summarize_split,
)
from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_AGGREGATED_FEATURES,
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
    validate_strict_int64,
)

_LAZY_LOADER_EXPORTS = frozenset(
    {
        "EllipticData",
        "load_elliptic",
        "validate_edge_indices",
        "validate_temporal_edges",
        "validate_time_steps",
        "validate_transaction_ids",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_LOADER_EXPORTS:
        from cryptoguard.data import elliptic_loader

        return getattr(elliptic_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FEATURE_SET_DIMS",
    "FEATURE_SET_NOTES",
    "ILLICIT_LABEL",
    "LICIT_LABEL",
    "NUM_AGGREGATED_FEATURES",
    "NUM_LOCAL_FEATURES",
    "NUM_TOTAL_FEATURES",
    "UNKNOWN_LABEL",
    "EllipticData",
    "FeatureSet",
    "FitScope",
    "GraphTemporalPartitions",
    "LabeledTemporalMasks",
    "PreprocessedFeatures",
    "PreprocessedGraphPartitions",
    "TemporalSplit",
    "TrainOnlyStandardScaler",
    "attach_masks_to_graph",
    "build_labeled_temporal_masks",
    "build_temporal_split",
    "count_cross_timestep_edges",
    "filter_edges_by_mask",
    "load_elliptic",
    "partition_graph_by_time",
    "prepare_feature_sets",
    "preprocess_features",
    "preprocess_graph_partitions",
    "select_feature_set",
    "summarize_split",
    "validate_edge_indices",
    "validate_strict_int64",
    "validate_temporal_edges",
    "validate_time_steps",
    "validate_transaction_ids",
]
