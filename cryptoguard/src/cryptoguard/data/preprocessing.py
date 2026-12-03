"""High-level orchestration for Elliptic feature and graph-partition preprocessing.

Combines feature selection, train-only standardization, and temporal graph
partitioning using NumPy only at import time, and explicitly re-exports
relocated public symbols for backward compatibility. See docs/architecture.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from cryptoguard.data.features import (
    FEATURE_SET_DIMS,
    FEATURE_SET_NOTES,
    FeatureSet,
    _validate_feature_set_provenance,
    select_feature_set,
)
from cryptoguard.data.partitioning import (
    GraphTemporalPartitions,
    attach_masks_to_graph,
    count_cross_timestep_edges,
    filter_edges_by_mask,
    partition_graph_by_time,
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
)

if TYPE_CHECKING:
    from torch_geometric.data import Data

FitScope = Literal["train_time", "train_labeled"]


@dataclass(frozen=True)
class PreprocessedFeatures:
    """Bundled standardized features and the train-fitted scaler that produced them."""

    x: np.ndarray
    feature_set: FeatureSet
    scaler: TrainOnlyStandardScaler
    fit_scope: FitScope


@dataclass(frozen=True)
class PreprocessedGraphPartitions:
    """Scaled separate PyG graph partitions sharing a single train-only scaler."""

    train: Data
    val: Data
    test: Data
    feature_set: FeatureSet
    scaler: TrainOnlyStandardScaler
    fit_scope: FitScope


def preprocess_features(
    x: np.ndarray,
    masks: LabeledTemporalMasks,
    *,
    feature_set: FeatureSet = "local_plus_aggregated",
    fit_on: FitScope = "train_time",
) -> PreprocessedFeatures:
    """Slice a feature set and standardize it using only training-window statistics."""
    if fit_on not in ("train_time", "train_labeled"):
        raise ValueError("fit_on must be either 'train_time' or 'train_labeled'")

    x_selected = select_feature_set(x, feature_set)
    expected_nodes = len(masks.train_time)
    if x_selected.shape[0] != expected_nodes:
        raise ValueError(
            f"x has {x_selected.shape[0]} rows, but masks expect {expected_nodes} nodes"
        )

    fit_mask = masks.train_time if fit_on == "train_time" else masks.train_labeled
    scaler = TrainOnlyStandardScaler()
    x_scaled = scaler.fit_transform(x_selected, fit_mask)

    return PreprocessedFeatures(
        x=x_scaled,
        feature_set=feature_set,
        scaler=scaler,
        fit_scope=fit_on,
    )


def prepare_feature_sets(
    x: np.ndarray,
    masks: LabeledTemporalMasks,
    *,
    fit_on: FitScope = "train_time",
) -> dict[FeatureSet, PreprocessedFeatures]:
    """Prepare both ``local_only`` (93) and ``local_plus_aggregated`` (165) feature sets."""
    return {
        "local_only": preprocess_features(x, masks, feature_set="local_only", fit_on=fit_on),
        "local_plus_aggregated": preprocess_features(
            x, masks, feature_set="local_plus_aggregated", fit_on=fit_on
        ),
    }


def preprocess_graph_partitions(
    partitions: GraphTemporalPartitions,
    *,
    feature_set: FeatureSet = "local_plus_aggregated",
    fit_on: FitScope = "train_time",
) -> PreprocessedGraphPartitions:
    """Fit ``TrainOnlyStandardScaler`` exclusively on ``partitions.train`` and scale all splits."""
    import torch

    if feature_set not in FEATURE_SET_DIMS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of {list(FEATURE_SET_DIMS)}"
        )
    if fit_on not in ("train_time", "train_labeled"):
        raise ValueError("fit_on must be either 'train_time' or 'train_labeled'")

    def _slice_partition_x(part: Data) -> np.ndarray:
        arr = part.x.detach().cpu().numpy()
        _validate_feature_set_provenance(
            int(arr.shape[1]) if arr.ndim == 2 else -1,
            getattr(part, "feature_set", None),
        )
        if arr.ndim == 2 and arr.shape[0] == 0:
            if arr.shape[1] != NUM_TOTAL_FEATURES:
                raise ValueError(
                    f"Expected {NUM_TOTAL_FEATURES} raw features, got shape {arr.shape}"
                )
            return np.empty((0, FEATURE_SET_DIMS[feature_set]), dtype=np.float32)
        return select_feature_set(arr, feature_set)

    train_raw = _slice_partition_x(partitions.train)
    val_raw = _slice_partition_x(partitions.val)
    test_raw = _slice_partition_x(partitions.test)

    scaler = TrainOnlyStandardScaler()
    if fit_on == "train_time":
        scaler.fit(train_raw)
    else:
        if getattr(partitions.train, "supervised_mask", None) is None:
            raise ValueError("Training partition is missing 'supervised_mask'")
        fit_mask = partitions.train.supervised_mask.detach().cpu().numpy()
        scaler.fit(train_raw, fit_mask)

    def _apply(part: Data, raw_slice: np.ndarray) -> Data:
        cloned = part.clone()
        cloned.x = torch.from_numpy(scaler.transform(raw_slice))
        cloned.feature_set = feature_set
        cloned.validate(raise_on_error=True)
        return cloned

    return PreprocessedGraphPartitions(
        train=_apply(partitions.train, train_raw),
        val=_apply(partitions.val, val_raw),
        test=_apply(partitions.test, test_raw),
        feature_set=feature_set,
        scaler=scaler,
        fit_scope=fit_on,
    )


__all__ = [
    "FEATURE_SET_DIMS",
    "FEATURE_SET_NOTES",
    "ILLICIT_LABEL",
    "LICIT_LABEL",
    "NUM_AGGREGATED_FEATURES",
    "NUM_LOCAL_FEATURES",
    "NUM_TOTAL_FEATURES",
    "UNKNOWN_LABEL",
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
    "partition_graph_by_time",
    "prepare_feature_sets",
    "preprocess_features",
    "preprocess_graph_partitions",
    "select_feature_set",
    "summarize_split",
]
