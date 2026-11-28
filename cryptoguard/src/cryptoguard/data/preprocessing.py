"""Leakage-resistant preprocessing, feature-set selection, and graph partitioning.

This module intentionally depends only on the Python standard library and NumPy
at import time so lightweight CI environments (``.[dev]``) stay green without
requiring pandas, scikit-learn, torch, or torch_geometric.

Feature configurations and temporal leakage caveats
---------------------------------------------------
The original Elliptic Bitcoin dataset provides 165 anonymized numerical node
features per transaction (``feature_1`` through ``feature_165``):

- ``local_only`` (93 features, columns ``0:93``):
  Local transaction features only. Excludes the 72 precomputed 1-hop
  neighborhood summary features.
- ``local_plus_aggregated`` (165 features, columns ``0:165``):
  All 93 local transaction features plus 72 precomputed 1-hop neighborhood
  aggregated features (``feature_94`` through ``feature_165``).

**Important leakage caveats:**
1. The **72 precomputed neighborhood features** aggregate statistics across
   adjacent transactions within the same time-step snapshot and may incorporate
   **downstream** transaction information occurring after a given transaction
   arrived within that snapshot.
2. Released Elliptic features already appear normalized in the published CSVs;
   whether that original normalization used training-only periods is unknown.
3. **Chronological splitting alone does not eliminate transaction-level
   temporal leakage.** Splitting by time steps (train 1–29, val 30–34, test
   35–49) enforces *snapshot-level* temporal isolation only.
4. **Retrospective snapshot classification vs. real-time transaction scoring:**
   Evaluating on complete Elliptic snapshots—especially with
   ``local_plus_aggregated`` features or full-snapshot message passing—models
   *retrospective snapshot classification* after a snapshot closes, not
   *real-time transaction scoring* at transaction arrival time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from cryptoguard.data.temporal_split import TemporalSplit, build_temporal_split
from cryptoguard.data.validation import (
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_AGGREGATED_FEATURES,
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
    validate_strict_int64,
)

if TYPE_CHECKING:
    from torch_geometric.data import Data

FeatureSet = Literal["local_only", "local_plus_aggregated"]
FitScope = Literal["train_time", "train_labeled"]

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

_FLOAT32_MAX = float(np.finfo(np.float32).max)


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


def _as_valid_labels(y: Iterable[int], *, expected_len: int, unknown_label: int) -> np.ndarray:
    labels = validate_strict_int64(
        y,
        name="y",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(labels) != expected_len:
        raise ValueError("y must be a 1D array with the same length as time_steps")

    allowed = np.array([unknown_label, LICIT_LABEL, ILLICIT_LABEL], dtype=np.int64)
    if not np.all(np.isin(labels, allowed)):
        raise ValueError(
            f"y contains unsupported label values; expected only {allowed.tolist()}"
        )
    return labels


def _validate_feature_matrix(
    x: np.ndarray,
    *,
    allow_empty_rows: bool = False,
) -> np.ndarray:
    if np.ma.isMaskedArray(x):
        if np.ma.is_masked(x):
            masked_count = int(np.sum(np.ma.getmaskarray(x)))
            raise ValueError(f"x contains {masked_count} masked/missing value(s)")
        arr = np.asarray(x.data)
    else:
        arr = np.asarray(x)

    if arr.ndim != 2 or arr.shape[1] == 0 or (not allow_empty_rows and arr.shape[0] == 0):
        raise ValueError("x must be a non-empty 2D numeric array")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError("x must contain numeric values")
    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError("x contains NaN or infinite values")
    return arr


def _validate_bool_mask(mask: np.ndarray, *, expected_len: int, name: str) -> np.ndarray:
    if np.ma.isMaskedArray(mask):
        if np.ma.is_masked(mask):
            masked_count = int(np.sum(np.ma.getmaskarray(mask)))
            raise ValueError(f"{name} contains {masked_count} masked/missing value(s)")
        arr = np.asarray(mask.data)
    else:
        arr = np.asarray(mask)

    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(f"{name} must be a 1D boolean array of length {expected_len}")
    if arr.dtype != np.bool_:
        raise ValueError(f"{name} must have boolean dtype")
    return arr


def _validate_edge_endpoints(
    src: Iterable[int],
    dst: Iterable[int],
    *,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    src_arr = validate_strict_int64(
        src,
        name="src",
        allow_integral_floats=False,
        allow_strings=False,
    )
    dst_arr = validate_strict_int64(
        dst,
        name="dst",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(src_arr) != len(dst_arr):
        raise ValueError("src and dst must be 1D arrays of equal length")
    if len(src_arr) > 0:
        if num_nodes <= 0:
            raise ValueError("Edge indices are out of bounds for an empty node array")
        if np.any((src_arr < 0) | (src_arr >= num_nodes)) or np.any(
            (dst_arr < 0) | (dst_arr >= num_nodes)
        ):
            raise ValueError("Edge indices are out of bounds for the node array")
    return src_arr, dst_arr


def _is_constant_feature(
    var: np.ndarray,
    mean: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Match scikit-learn's Chan-Golub-LeVeque constant/near-constant feature detector."""
    eps = np.finfo(np.float64).eps
    upper_bound = n_samples * eps * var + (n_samples * mean * eps) ** 2
    return var <= upper_bound


def _validate_graph_mask_alignment(graph: Data, masks: LabeledTemporalMasks) -> None:
    """Ensure ``masks`` match ``graph.time_step`` and ``graph.y`` when present."""
    num_nodes = int(graph.num_nodes)
    if num_nodes != len(masks.train_time):
        raise ValueError(
            f"Graph has {num_nodes} nodes, but masks expect {len(masks.train_time)}"
        )

    graph_time = getattr(graph, "time_step", None)
    graph_y = getattr(graph, "y", None)

    if graph_time is not None:
        expected_split = build_temporal_split(
            graph_time.detach().cpu().numpy(),
            train_end=masks.train_end,
            val_end=masks.val_end,
            test_end=masks.test_end,
        )
        if not (
            np.array_equal(expected_split.train, masks.train_time)
            and np.array_equal(expected_split.val, masks.val_time)
            and np.array_equal(expected_split.test, masks.test_time)
        ):
            raise ValueError(
                "Provided temporal masks do not align with graph.time_step."
            )

    if graph_y is not None:
        labels = _as_valid_labels(
            graph_y.detach().cpu().numpy(),
            expected_len=num_nodes,
            unknown_label=masks.unknown_label,
        )
        labeled = labels != masks.unknown_label
        if not (
            np.array_equal(masks.train_time & labeled, masks.train_labeled)
            and np.array_equal(masks.val_time & labeled, masks.val_labeled)
            and np.array_equal(masks.test_time & labeled, masks.test_labeled)
        ):
            raise ValueError(
                "Provided supervised masks do not align with graph.y and unknown_label."
            )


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
        raise ValueError(
            f"Expected {NUM_TOTAL_FEATURES} raw features, got shape {arr.shape}"
        )

    num_cols = FEATURE_SET_DIMS[feature_set]
    return np.array(arr[:, :num_cols], dtype=np.float32, copy=True, order="C")


class TrainOnlyStandardScaler:
    """StandardScaler fitted strictly on training samples using float64 accumulation.

    Matches ``sklearn.preprocessing.StandardScaler`` mean, variance, and
    constant/near-constant scale handling without requiring scikit-learn at
    import time.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_samples_seen_: int | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        x: np.ndarray,
        fit_mask: np.ndarray | None = None,
    ) -> TrainOnlyStandardScaler:
        """Estimate feature mean and std on training rows using float64 accumulation.

        Args:
            x: 2D numeric feature matrix.
            fit_mask: Optional 1D boolean mask selecting training rows. When
                ``None``, all rows of ``x`` are treated as the training matrix
                (e.g., an already-isolated training graph partition).
        """
        arr = _validate_feature_matrix(x)
        if fit_mask is not None:
            mask = _validate_bool_mask(fit_mask, expected_len=arr.shape[0], name="fit_mask")
            if not np.any(mask):
                raise ValueError("fit_mask must select at least one training sample")
            x_fit = arr[mask].astype(np.float64, copy=False)
        else:
            x_fit = arr.astype(np.float64, copy=False)

        n_samples = int(x_fit.shape[0])
        mean = np.mean(x_fit, axis=0)
        var = np.var(x_fit, axis=0, ddof=0)
        std = np.sqrt(var)

        # Match sklearn StandardScaler: clamp exact-zero and near-constant scales to 1.0.
        eps = np.finfo(np.float64).eps
        constant_mask = _is_constant_feature(var, mean, n_samples) | (std < 10.0 * eps)
        scale = np.where(constant_mask, 1.0, std)

        self.mean_ = mean
        self.var_ = var
        self.scale_ = scale
        self.n_samples_seen_ = n_samples
        self.n_features_in_ = int(arr.shape[1])
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize ``x`` using parameters fitted on training samples only."""
        if self.mean_ is None or self.scale_ is None or self.n_features_in_ is None:
            raise ValueError("TrainOnlyStandardScaler must be fitted before calling transform")

        arr = _validate_feature_matrix(x, allow_empty_rows=True)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}"
            )

        if arr.shape[0] == 0:
            return np.empty((0, self.n_features_in_), dtype=np.float32)

        scaled64 = (arr.astype(np.float64, copy=False) - self.mean_) / self.scale_
        if not np.isfinite(scaled64).all():
            raise ValueError("Scaled features contain NaN or infinite values")
        if np.any(np.abs(scaled64) > _FLOAT32_MAX):
            raise ValueError("Scaled features exceed float32 finite range")

        return np.array(scaled64, dtype=np.float32, copy=True, order="C")

    def fit_transform(
        self,
        x: np.ndarray,
        fit_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit on training samples and return standardized features."""
        return self.fit(x, fit_mask).transform(x)


@dataclass(frozen=True)
class PreprocessedFeatures:
    """Bundled standardized features and the train-fitted scaler that produced them."""

    x: np.ndarray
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
        "local_only": preprocess_features(
            x, masks, feature_set="local_only", fit_on=fit_on
        ),
        "local_plus_aggregated": preprocess_features(
            x, masks, feature_set="local_plus_aggregated", fit_on=fit_on
        ),
    }


def count_cross_timestep_edges(
    src: Iterable[int],
    dst: Iterable[int],
    time_step: Iterable[int],
) -> int:
    """Count directed edges whose endpoints belong to different time steps."""
    times = validate_strict_int64(
        time_step,
        name="time_step",
        allow_integral_floats=False,
        allow_strings=False,
    )
    if len(times) == 0:
        raise ValueError("time_step must be a non-empty 1D array")

    src_arr, dst_arr = _validate_edge_endpoints(src, dst, num_nodes=len(times))
    if len(src_arr) == 0:
        return 0
    return int(np.sum(times[src_arr] != times[dst_arr]))


def filter_edges_by_mask(
    src: Iterable[int],
    dst: Iterable[int],
    node_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return directed edges whose source and destination both satisfy ``node_mask``."""
    if np.ma.isMaskedArray(node_mask):
        if np.ma.is_masked(node_mask):
            raise ValueError("node_mask contains masked/missing value(s)")
        mask = np.asarray(node_mask.data)
    else:
        mask = np.asarray(node_mask)

    if mask.ndim != 1 or len(mask) == 0 or mask.dtype != np.bool_:
        raise ValueError("node_mask must be a non-empty 1D boolean array")

    src_arr, dst_arr = _validate_edge_endpoints(src, dst, num_nodes=len(mask))
    keep = mask[src_arr] & mask[dst_arr]
    return src_arr[keep].copy(), dst_arr[keep].copy()


def summarize_split(
    y: Iterable[int],
    masks: LabeledTemporalMasks,
) -> dict[str, dict[str, int | float]]:
    """Summarize node and class counts across train, validation, and test windows."""
    unknown_label = masks.unknown_label
    labels = _as_valid_labels(
        y, expected_len=len(masks.train_time), unknown_label=unknown_label
    )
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
            "total": int(len(split_labels)),
            "labeled": labeled,
            "unknown": unknown,
            "licit": licit,
            "illicit": illicit,
            "illicit_rate": float(illicit / labeled) if labeled > 0 else 0.0,
        }
    return summary


def attach_masks_to_graph(
    graph: Data,
    masks: LabeledTemporalMasks,
    *,
    x_scaled: np.ndarray | None = None,
    feature_set: str | None = None,
) -> Data:
    """Clone a PyG Data object and attach owned mask tensors and optional scaled features.

    Note:
        Attaching masks to a full graph keeps validation and test nodes inside
        the same ``Data`` object. For strict inductive graph evaluation where
        held-out nodes are physically absent during training, use
        ``partition_graph_by_time()`` instead.
    """
    import torch

    _validate_graph_mask_alignment(graph, masks)
    new_graph = graph.clone()
    num_nodes = int(new_graph.num_nodes)

    new_graph.train_mask = torch.from_numpy(
        np.array(masks.train_labeled, dtype=bool, copy=True, order="C")
    )
    new_graph.val_mask = torch.from_numpy(
        np.array(masks.val_labeled, dtype=bool, copy=True, order="C")
    )
    new_graph.test_mask = torch.from_numpy(
        np.array(masks.test_labeled, dtype=bool, copy=True, order="C")
    )

    new_graph.train_time_mask = torch.from_numpy(
        np.array(masks.train_time, dtype=bool, copy=True, order="C")
    )
    new_graph.val_time_mask = torch.from_numpy(
        np.array(masks.val_time, dtype=bool, copy=True, order="C")
    )
    new_graph.test_time_mask = torch.from_numpy(
        np.array(masks.test_time, dtype=bool, copy=True, order="C")
    )

    if x_scaled is not None:
        arr = _validate_feature_matrix(x_scaled)
        if arr.shape[0] != num_nodes:
            raise ValueError(
                f"x_scaled has {arr.shape[0]} rows, expected {num_nodes}"
            )
        owned_x = np.array(arr, dtype=np.float32, copy=True, order="C")
        new_graph.x = torch.from_numpy(owned_x)

    if feature_set is not None:
        new_graph.feature_set = feature_set

    new_graph.validate(raise_on_error=True)
    return new_graph


@dataclass(frozen=True)
class GraphTemporalPartitions:
    """Strictly separated PyG graph partitions for inductive temporal evaluation."""

    train: Data
    val: Data
    test: Data
    masks: LabeledTemporalMasks


@dataclass(frozen=True)
class PreprocessedGraphPartitions:
    """Scaled separate PyG graph partitions sharing a single train-only scaler."""

    train: Data
    val: Data
    test: Data
    feature_set: FeatureSet
    scaler: TrainOnlyStandardScaler
    fit_scope: FitScope


def _extract_graph_partition(
    graph: Data,
    node_mask: np.ndarray,
    *,
    split_name: str,
    unknown_label: int,
    x_override: np.ndarray | None = None,
    feature_set: str | None = None,
) -> Data:
    """Build an independent PyG ``Data`` subgraph with locally remapped edge indices."""
    import torch
    from torch_geometric.data import Data

    num_nodes = int(graph.num_nodes)
    mask_copy = np.array(node_mask, dtype=bool, copy=True, order="C")
    mask_tensor = torch.from_numpy(mask_copy)
    orig_node_idx = torch.nonzero(mask_tensor, as_tuple=False).view(-1).to(dtype=torch.long)

    global_to_local = torch.full((num_nodes,), -1, dtype=torch.long)
    global_to_local[orig_node_idx] = torch.arange(orig_node_idx.numel(), dtype=torch.long)

    edge_index = graph.edge_index
    if edge_index.numel() > 0:
        edge_mask = mask_tensor[edge_index[0]] & mask_tensor[edge_index[1]]
        local_src = global_to_local[edge_index[0, edge_mask]]
        local_dst = global_to_local[edge_index[1, edge_mask]]
        local_edge_index = torch.stack([local_src, local_dst], dim=0).contiguous()
    else:
        local_edge_index = torch.empty((2, 0), dtype=torch.long)

    if x_override is not None:
        idx_np = orig_node_idx.numpy()
        part_x = torch.from_numpy(
            np.array(x_override[idx_np], dtype=np.float32, copy=True, order="C")
        )
    else:
        part_x = graph.x[orig_node_idx].detach().clone()

    part_y = graph.y[orig_node_idx].detach().clone()
    part_time_step = graph.time_step[orig_node_idx].detach().clone()
    part_tx_id = graph.tx_id[orig_node_idx].detach().clone()

    unlabeled_mask = part_y == unknown_label
    supervised_mask = ~unlabeled_mask

    partition = Data(
        x=part_x,
        edge_index=local_edge_index,
        y=part_y,
        time_step=part_time_step,
        tx_id=part_tx_id,
        orig_node_idx=orig_node_idx.clone(),
        supervised_mask=supervised_mask,
        unlabeled_mask=unlabeled_mask,
        num_nodes=int(orig_node_idx.numel()),
    )
    partition.split_name = split_name
    if feature_set is not None:
        partition.feature_set = feature_set
    partition.validate(raise_on_error=True)
    return partition


def partition_graph_by_time(
    graph: Data,
    masks: LabeledTemporalMasks | None = None,
    *,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    unknown_label: int = UNKNOWN_LABEL,
    x_scaled: np.ndarray | None = None,
    feature_set: str | None = None,
) -> GraphTemporalPartitions:
    """Split a directed PyG graph into strictly isolated train/val/test ``Data`` graphs.

    Each returned partition is an independent PyG ``Data`` object containing:
    - All nodes in its temporal window (including isolated and unlabeled context nodes).
    - Only directed edges strictly within that partition, remapped to local
      indices ``0 .. partition.num_nodes - 1`` with original orientation preserved.
    - Preserved original ``tx_id`` and full-graph ``orig_node_idx`` alignment.
    - ``supervised_mask`` (labeled nodes only) and ``unlabeled_mask`` (unknown nodes).
    - Independent owned tensor storage (no shared memory with inputs).
    """
    required_attrs = ("x", "edge_index", "y", "time_step", "tx_id")
    missing = [attr for attr in required_attrs if getattr(graph, attr, None) is None]
    if missing:
        raise ValueError(f"Graph is missing required attribute(s): {missing}")

    graph.validate(raise_on_error=True)

    time_steps_np = graph.time_step.detach().cpu().numpy()
    labels_np = graph.y.detach().cpu().numpy()

    if masks is None:
        resolved_masks = build_labeled_temporal_masks(
            time_steps_np,
            labels_np,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            unknown_label=unknown_label,
        )
    else:
        _validate_graph_mask_alignment(graph, masks)
        resolved_masks = masks

    edge_index = graph.edge_index
    if edge_index.numel() > 0:
        src_steps = graph.time_step[edge_index[0]]
        dst_steps = graph.time_step[edge_index[1]]
        cross_time = src_steps != dst_steps
        if bool(cross_time.any()):
            bad_count = int(cross_time.sum().item())
            raise ValueError(
                f"Cannot partition graph with cross-time-step edges: "
                f"found {bad_count} invalid edge(s)."
            )

    x_override: np.ndarray | None = None
    if x_scaled is not None:
        arr = _validate_feature_matrix(x_scaled)
        if arr.shape[0] != int(graph.num_nodes):
            raise ValueError(
                f"x_scaled has {arr.shape[0]} rows, expected {int(graph.num_nodes)}"
            )
        x_override = arr

    train_graph = _extract_graph_partition(
        graph,
        resolved_masks.train_time,
        split_name="train",
        unknown_label=resolved_masks.unknown_label,
        x_override=x_override,
        feature_set=feature_set,
    )
    val_graph = _extract_graph_partition(
        graph,
        resolved_masks.val_time,
        split_name="val",
        unknown_label=resolved_masks.unknown_label,
        x_override=x_override,
        feature_set=feature_set,
    )
    test_graph = _extract_graph_partition(
        graph,
        resolved_masks.test_time,
        split_name="test",
        unknown_label=resolved_masks.unknown_label,
        x_override=x_override,
        feature_set=feature_set,
    )

    return GraphTemporalPartitions(
        train=train_graph,
        val=val_graph,
        test=test_graph,
        masks=resolved_masks,
    )


def preprocess_graph_partitions(
    partitions: GraphTemporalPartitions,
    *,
    feature_set: FeatureSet = "local_plus_aggregated",
    fit_on: FitScope = "train_time",
) -> PreprocessedGraphPartitions:
    """Fit ``TrainOnlyStandardScaler`` exclusively on ``partitions.train`` and scale all splits."""
    import torch

    if fit_on not in ("train_time", "train_labeled"):
        raise ValueError("fit_on must be either 'train_time' or 'train_labeled'")

    def _slice_partition_x(part: Data) -> np.ndarray:
        arr = part.x.detach().cpu().numpy()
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
