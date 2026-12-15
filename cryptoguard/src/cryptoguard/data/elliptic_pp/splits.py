"""Chronological transaction splits, candidate address split protocols, and preprocessing.

Reuses ``build_labeled_temporal_masks`` and ``TrainOnlyStandardScaler`` from the
shared ``cryptoguard.data`` package while keeping transaction and address feature
dimensionalities strictly separate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from cryptoguard.data.elliptic_pp.schema import (
    DEFAULT_TEST_END,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    UNKNOWN_LABEL,
    AddressTable,
    AddressTimeTable,
    TransactionTable,
)
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.data.temporal_split import (
    LabeledTemporalMasks,
    TemporalSplit,
    build_labeled_temporal_masks,
)

AddressSplitProtocol = Literal[
    "first_appearance_cohort",
    "temporal_observation",
    "strict_non_overlapping_window",
]

MissingValueStrategy = Literal["raise", "train_median", "train_mean", "native"]


@dataclass(frozen=True)
class AddressSplitResult:
    """Split masks and recurrence audit statistics for an address split protocol."""

    protocol: AddressSplitProtocol
    unit: Literal["unique_address", "address_time_observation"]
    masks: LabeledTemporalMasks
    excluded_mask: np.ndarray  # bool mask of rows excluded (e.g., unobserved or cross-split)
    recurring_train_val_addresses: int
    recurring_train_test_addresses: int
    recurring_val_test_addresses: int
    protocol_note: str


@dataclass
class PreprocessedNodeMatrix:
    """Preprocessed numerical feature matrix for a single node type (transaction or address)."""

    node_type: str
    x: np.ndarray  # float32, shape (N, D_selected)
    feature_names: tuple[str, ...]
    scaled: bool
    missing_strategy: MissingValueStrategy
    fit_sample_count: int
    imputed_columns: dict[str, float]
    constant_columns_in_fit: tuple[str, ...]
    scaler: TrainOnlyStandardScaler | None


def build_transaction_split(
    transactions: TransactionTable,
    *,
    train_end: int = DEFAULT_TRAIN_END,
    val_end: int = DEFAULT_VAL_END,
    test_end: int = DEFAULT_TEST_END,
) -> LabeledTemporalMasks:
    """Build canonical chronological transaction split (1-29 / 30-34 / 35-49)."""
    return build_labeled_temporal_masks(
        transactions.time_step.astype(np.int64, copy=False),
        transactions.y.astype(np.int64, copy=False),
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
        unknown_label=UNKNOWN_LABEL,
    )


def build_address_split(
    addresses: AddressTable,
    address_time: AddressTimeTable,
    *,
    protocol: AddressSplitProtocol = "first_appearance_cohort",
    train_end: int = DEFAULT_TRAIN_END,
    val_end: int = DEFAULT_VAL_END,
    test_end: int = DEFAULT_TEST_END,
) -> AddressSplitResult:
    """Construct one of the three candidate address-classification split protocols.

    - ``first_appearance_cohort`` (Protocol A — recommended primary Track B archival):
      Assigns each unique address by ``first_seen_step``. Zero address overlap across
      splits, though address-disjointness is NOT equivalent to real-world entity-disjointness.
    - ``temporal_observation`` (Protocol B):
      Assigns each ``(address, time_step)`` observation row chronologically. Recurring
      addresses can appear in multiple partitions (explicitly counted).
    - ``strict_non_overlapping_window`` (Protocol C — address-disjoint window control):
      Assigns unique addresses whose entire observed activity [first_seen, last_seen]
      falls within a single partition; cross-partition recurring addresses are excluded
      into ``excluded_mask`` rather than assumed entity-disjoint.
    """
    if not (1 <= train_end < val_end < test_end):
        raise ValueError("Expected 1 <= train_end < val_end < test_end")

    # Compute recurring address overlaps across raw temporal windows for transparent reporting
    obs_idx = address_time.address_idx
    obs_ts = address_time.time_step
    in_tr = np.zeros(addresses.num_nodes, dtype=bool)
    in_va = np.zeros(addresses.num_nodes, dtype=bool)
    in_te = np.zeros(addresses.num_nodes, dtype=bool)
    in_tr[obs_idx[obs_ts <= train_end]] = True
    in_va[obs_idx[(obs_ts > train_end) & (obs_ts <= val_end)]] = True
    in_te[obs_idx[(obs_ts > val_end) & (obs_ts <= test_end)]] = True

    rec_tr_va = int(np.sum(in_tr & in_va))
    rec_tr_te = int(np.sum(in_tr & in_te))
    rec_va_te = int(np.sum(in_va & in_te))

    if protocol == "temporal_observation":
        masks = build_labeled_temporal_masks(
            address_time.time_step.astype(np.int64, copy=False),
            address_time.y.astype(np.int64, copy=False),
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            unknown_label=UNKNOWN_LABEL,
        )
        return AddressSplitResult(
            protocol=protocol,
            unit="address_time_observation",
            masks=masks,
            excluded_mask=np.zeros(address_time.num_observations, dtype=bool),
            recurring_train_val_addresses=rec_tr_va,
            recurring_train_test_addresses=rec_tr_te,
            recurring_val_test_addresses=rec_va_te,
            protocol_note=(
                "Protocol B: Chronological split over (address, time_step) observations. "
                "Recurring addresses appear across splits; evaluates observation-level "
                "archival scoring, not unseen-address generalization."
            ),
        )

    first = addresses.first_seen_step
    last = addresses.last_seen_step
    y_addr = addresses.y
    labeled = y_addr != UNKNOWN_LABEL
    unobserved = first < 1

    if protocol == "first_appearance_cohort":
        train_m = (~unobserved) & (first <= train_end)
        val_m = (~unobserved) & (first > train_end) & (first <= val_end)
        test_m = (~unobserved) & (first > val_end) & (first <= test_end)
        excluded = unobserved
        note = (
            "Protocol A (Recommended Primary Track B Archival Protocol): Unique addresses "
            "assigned by first observed time step. Disjoint address sets across splits, "
            "but released features may aggregate across later steps and address-disjoint "
            "does not imply real-world entity-disjoint."
        )
    elif protocol == "strict_non_overlapping_window":
        train_m = (~unobserved) & (last <= train_end)
        val_m = (~unobserved) & (first > train_end) & (last <= val_end)
        test_m = (~unobserved) & (first > val_end) & (last <= test_end)
        excluded = ~(train_m | val_m | test_m)
        note = (
            "Protocol C (Strict Single-Window Address Control): Retains only unique "
            "addresses whose full observed [first_seen, last_seen] span lies inside one "
            "partition; excludes cross-split recurring addresses into excluded_mask. "
            "Still does not certify real-world entity-disjointness."
        )
    else:
        raise ValueError(f"Unsupported address split protocol: {protocol!r}")

    masks = LabeledTemporalMasks(
        time_split=TemporalSplit(train=train_m, val=val_m, test=test_m),
        train_labeled=train_m & labeled,
        val_labeled=val_m & labeled,
        test_labeled=test_m & labeled,
        unknown_label=UNKNOWN_LABEL,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )
    return AddressSplitResult(
        protocol=protocol,
        unit="unique_address",
        masks=masks,
        excluded_mask=excluded,
        recurring_train_val_addresses=rec_tr_va,
        recurring_train_test_addresses=rec_tr_te,
        recurring_val_test_addresses=rec_va_te,
        protocol_note=note,
    )


def preprocess_node_features(
    x: np.ndarray,
    feature_names: Sequence[str],
    *,
    fit_mask: np.ndarray,
    node_type: str,
    selected_features: Sequence[str] | None = None,
    include_time_step: bool = False,
    time_step: np.ndarray | None = None,
    scale: bool = True,
    missing_strategy: MissingValueStrategy = "train_median",
) -> PreprocessedNodeMatrix:
    """Train-only preprocessing for either transaction or address numerical features.

    - Fits imputation and standardization strictly on ``fit_mask`` rows (training only).
    - Keeps transaction and address dimensionalities independent (never forces matching dims).
    - Excludes IDs, labels, split identifiers, and ``time_step`` by default; ``time_step``
      is appended only when ``include_time_step=True`` is explicitly requested.
    - Supports unscaled copies (``scale=False``) for tree-based models.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix for {node_type}, got shape {arr.shape}.")
    if arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature matrix has {arr.shape[1]} cols, expected {len(feature_names)} names."
        )

    mask = np.asarray(fit_mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != arr.shape[0]:
        raise ValueError(f"fit_mask shape {mask.shape} does not match feature rows {arr.shape[0]}.")
    if not np.any(mask):
        raise ValueError(f"fit_mask selects 0 rows for {node_type}.")

    # Select configurable feature group in deterministic order
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    if selected_features is not None:
        missing_names = [n for n in selected_features if n not in name_to_idx]
        if missing_names:
            raise ValueError(f"Unknown feature(s) for {node_type}: {missing_names}")
        col_indices = [name_to_idx[n] for n in selected_features]
        out_names = list(selected_features)
        work = np.array(arr[:, col_indices], dtype=np.float32, copy=True, order="C")
    else:
        out_names = list(feature_names)
        work = np.array(arr, dtype=np.float32, copy=True, order="C")

    if include_time_step:
        if time_step is None or len(time_step) != arr.shape[0]:
            raise ValueError("include_time_step=True requires a matching 1D time_step array.")
        ts_col = np.asarray(time_step, dtype=np.float32).reshape(-1, 1)
        work = np.concatenate([work, ts_col], axis=1)
        out_names.append("time_step")

    if np.any(np.isinf(work)):
        raise ValueError(f"Infinite values detected in {node_type} feature matrix.")

    # Train-only missing-value handling
    imputed_columns: dict[str, float] = {}
    nan_mask = np.isnan(work)
    if np.any(nan_mask):
        if missing_strategy == "native":
            if scale:
                raise ValueError("missing_strategy='native' is only permitted when scale=False.")
        elif missing_strategy == "raise":
            bad_cols = [out_names[j] for j in range(work.shape[1]) if np.any(nan_mask[:, j])]
            raise ValueError(
                f"NaN values detected in {node_type} columns {bad_cols[:5]} "
                "(missing_strategy='raise')."
            )
        else:
            fit_slice = work[mask]
            for j in range(work.shape[1]):
                if not np.any(nan_mask[:, j]):
                    continue
                valid_fit = fit_slice[:, j]
                valid_fit = valid_fit[~np.isnan(valid_fit)]
                if len(valid_fit) == 0:
                    fill_val = 0.0
                elif missing_strategy == "train_median":
                    fill_val = float(np.median(valid_fit.astype(np.float64)))
                elif missing_strategy == "train_mean":
                    fill_val = float(np.mean(valid_fit.astype(np.float64)))
                else:
                    raise ValueError(f"Unsupported missing_strategy: {missing_strategy!r}")
                work[nan_mask[:, j], j] = np.float32(fill_val)
                imputed_columns[out_names[j]] = fill_val

    # Detect constant columns strictly within fit_mask (ignoring NaNs for native mode)
    fit_vals = work[mask]
    const_list: list[str] = []
    for j in range(work.shape[1]):
        col_f = fit_vals[:, j]
        col_f = col_f[~np.isnan(col_f)]
        if len(col_f) == 0 or float(np.min(col_f)) == float(np.max(col_f)):
            const_list.append(out_names[j])
    const_cols = tuple(const_list)

    scaler: TrainOnlyStandardScaler | None = None
    if scale:
        scaler = TrainOnlyStandardScaler()
        work = scaler.fit_transform(work, fit_mask=mask)

    return PreprocessedNodeMatrix(
        node_type=node_type,
        x=work,
        feature_names=tuple(out_names),
        scaled=scale,
        missing_strategy=missing_strategy,
        fit_sample_count=int(np.sum(mask)),
        imputed_columns=imputed_columns,
        constant_columns_in_fit=const_cols,
        scaler=scaler,
    )


__all__ = [
    "AddressSplitProtocol",
    "AddressSplitResult",
    "MissingValueStrategy",
    "PreprocessedNodeMatrix",
    "build_address_split",
    "build_transaction_split",
    "preprocess_node_features",
]
