"""Data loading, temporal splitting, and preprocessing utilities.

Lightweight Day 4 utilities and strict validation primitives are exported
eagerly using NumPy only. Pandas-backed Elliptic CSV loader symbols are
exposed lazily via module-level ``__getattr__`` so lightweight ``.[dev]`` CI
environments stay green without requiring optional ML dependencies.
"""

from __future__ import annotations

from typing import Any

from cryptoguard.data.preprocessing import (
    FEATURE_SET_DIMS,
    FEATURE_SET_NOTES,
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_AGGREGATED_FEATURES,
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
    FeatureSet,
    FitScope,
    GraphTemporalPartitions,
    LabeledTemporalMasks,
    PreprocessedFeatures,
    PreprocessedGraphPartitions,
    TrainOnlyStandardScaler,
    attach_masks_to_graph,
    build_labeled_temporal_masks,
    count_cross_timestep_edges,
    filter_edges_by_mask,
    partition_graph_by_time,
    prepare_feature_sets,
    preprocess_features,
    preprocess_graph_partitions,
    select_feature_set,
    summarize_split,
)
from cryptoguard.data.temporal_split import TemporalSplit, build_temporal_split
from cryptoguard.data.validation import validate_strict_int64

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
    "EllipticData",
    "FEATURE_SET_DIMS",
    "FEATURE_SET_NOTES",
    "FeatureSet",
    "FitScope",
    "GraphTemporalPartitions",
    "ILLICIT_LABEL",
    "LICIT_LABEL",
    "LabeledTemporalMasks",
    "NUM_AGGREGATED_FEATURES",
    "NUM_LOCAL_FEATURES",
    "NUM_TOTAL_FEATURES",
    "PreprocessedFeatures",
    "PreprocessedGraphPartitions",
    "TemporalSplit",
    "TrainOnlyStandardScaler",
    "UNKNOWN_LABEL",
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
