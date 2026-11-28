"""Regression tests for Day 4 graph partitioning, mask attachment, and strict validation."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from cryptoguard.data import (
    FEATURE_SET_NOTES,
    ILLICIT_LABEL,
    LICIT_LABEL,
    NUM_AGGREGATED_FEATURES,
    NUM_LOCAL_FEATURES,
    NUM_TOTAL_FEATURES,
    UNKNOWN_LABEL,
    TrainOnlyStandardScaler,
    attach_masks_to_graph,
    build_labeled_temporal_masks,
    build_temporal_split,
    count_cross_timestep_edges,
    filter_edges_by_mask,
    partition_graph_by_time,
    preprocess_features,
    preprocess_graph_partitions,
    summarize_split,
)


def _make_sample_elliptic_data():
    from cryptoguard.data.elliptic_loader import EllipticData

    rng = np.random.default_rng(123)
    # 8 nodes across train (1, 29), val (30, 34), test (35, 49)
    # Includes isolated nodes (node 2 in train, node 4 in val, node 7 in test)
    # and unlabeled (-1) nodes in every partition.
    tx_ids = np.array(
        [2**53 + 11, 102, 103, 104, 201, 202, 301, 2**53 + 22],
        dtype=np.int64,
    )
    time_steps = np.array([1, 1, 29, 1, 30, 34, 35, 49], dtype=np.int64)
    y = np.array(
        [
            ILLICIT_LABEL,
            UNKNOWN_LABEL,
            LICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
            ILLICIT_LABEL,
            LICIT_LABEL,
            UNKNOWN_LABEL,
        ],
        dtype=np.int64,
    )
    x = rng.normal(loc=1.5, scale=2.5, size=(len(tx_ids), NUM_TOTAL_FEATURES)).astype(
        np.float32
    )
    # Directed intra-time-step edges only (in train: 0->1, 3->0; val/test have none or intra)
    # Add an extra node in val/test with an edge? Let's make node 4 & 5 same time_step=30
    time_steps[5] = 30
    time_steps[7] = 35
    src = np.array([0, 3, 4, 6], dtype=np.int64)
    dst = np.array([1, 0, 5, 7], dtype=np.int64)
    return EllipticData(
        x=x,
        y=y,
        src=src,
        dst=dst,
        time_step=time_steps,
        tx_ids=tx_ids,
        tx_to_idx={int(tx_id): i for i, tx_id in enumerate(tx_ids)},
    )


def test_lightweight_import_does_not_load_heavy_ml_packages():
    code = (
        "import sys, cryptoguard.data as d; "
        "heavy = [m for m in ('pandas', 'sklearn', 'torch', 'torch_geometric') "
        "if m in sys.modules]; "
        "assert heavy == [], f'Unexpected heavy imports: {heavy}'; "
        "assert 'load_elliptic' in d.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_lazy_loader_export_from_data_package():
    pytest.importorskip("pandas")
    from cryptoguard.data import EllipticData, load_elliptic

    assert callable(load_elliptic)
    assert EllipticData is not None


def test_leakage_documentation_notes_present():
    assert NUM_LOCAL_FEATURES == 93
    assert NUM_AGGREGATED_FEATURES == 72
    assert NUM_TOTAL_FEATURES == 165
    assert "downstream" in FEATURE_SET_NOTES["local_plus_aggregated"].lower()
    assert "retrospective" in FEATURE_SET_NOTES["local_plus_aggregated"].lower()


@pytest.mark.parametrize(
    "bad_steps",
    [
        [True, 2, 30, 35],
        np.ma.array([1, 30, 35], mask=[False, True, False]),
        [1 + 0j, 2 + 0j],
        np.array([1, 2], dtype="datetime64[ns]"),
        np.array([1, 2], dtype="timedelta64[ns]"),
    ],
)
def test_temporal_split_rejects_mixed_bool_masked_and_unsafe_types(bad_steps):
    with pytest.raises(ValueError):
        build_temporal_split(bad_steps)


def test_labeled_masks_reject_mixed_bool_masked_and_accept_uint8():
    steps = [1, 30, 35]
    with pytest.raises(ValueError):
        build_labeled_temporal_masks(steps, [True, 0, -1])
    with pytest.raises(ValueError):
        build_labeled_temporal_masks(
            steps, np.ma.array([0, 1, 0], mask=[False, True, False])
        )

    # Unsigned integer arrays must not crash with OverflowError.
    masks = build_labeled_temporal_masks(steps, np.array([0, 1, 0], dtype=np.uint8))
    assert masks.train_labeled.tolist() == [True, False, False]
    assert masks.val_labeled.tolist() == [False, True, False]
    assert masks.test_labeled.tolist() == [False, False, True]


def test_edge_helpers_reject_mixed_bool_and_masked_arrays():
    mask = np.array([True, True, False])
    with pytest.raises(ValueError):
        filter_edges_by_mask([True, 0], [0, 1], mask)
    with pytest.raises(ValueError):
        filter_edges_by_mask(
            np.ma.array([0, 1], mask=[False, True]),
            np.array([0, 1]),
            mask,
        )
    with pytest.raises(ValueError):
        count_cross_timestep_edges([True], [0], [1, 30])


def test_summarize_split_honors_custom_unknown_label():
    masks = build_labeled_temporal_masks([1, 2, 30, 35], [99, 1, 0, 99], unknown_label=99)
    summary = summarize_split([99, 1, 0, 99], masks)
    assert summary["train"] == {
        "total": 2,
        "labeled": 1,
        "unknown": 1,
        "licit": 0,
        "illicit": 1,
        "illicit_rate": 1.0,
    }
    assert summary["test"]["unknown"] == 1


def test_scaler_matches_sklearn_on_near_constant_and_guards_overflow_and_empty():
    sklearn_pre = pytest.importorskip("sklearn.preprocessing")
    StandardScaler = sklearn_pre.StandardScaler

    # Near-constant float64 feature (variance within float64 rounding error)
    x_near = np.array(
        [[1e8, 1.0], [1e8 + 1e-8, 1.0], [1e8, 1.0], [1e8 + 1.0, 2.0]],
        dtype=np.float64,
    )
    fit_mask = np.array([True, True, True, False])

    custom = TrainOnlyStandardScaler().fit(x_near, fit_mask)
    sk = StandardScaler().fit(x_near[fit_mask])
    np.testing.assert_allclose(custom.scale_, sk.scale_)
    np.testing.assert_allclose(custom.transform(x_near), sk.transform(x_near).astype(np.float32))

    # Optional fit_mask=None fits directly on an isolated training matrix
    direct = TrainOnlyStandardScaler().fit(x_near[fit_mask])
    np.testing.assert_allclose(direct.mean_, custom.mean_)
    np.testing.assert_allclose(direct.scale_, custom.scale_)

    # Empty 0-row transform returns (0, D) float32 array
    empty_out = custom.transform(np.empty((0, 2), dtype=np.float32))
    assert empty_out.shape == (0, 2)
    assert empty_out.dtype == np.float32

    # Extreme float64->float32 overflow raises ValueError cleanly (no RuntimeWarning)
    x_ov = np.array([[0.0, 1.0], [1.0, 2.0], [1e40, 3.0]], dtype=np.float64)
    scaler_ov = TrainOnlyStandardScaler().fit(x_ov, np.array([True, True, False]))
    with pytest.raises(ValueError, match="float32 finite range"):
        scaler_ov.transform(x_ov)


def test_attach_masks_to_graph_memory_isolation_and_alignment_checks():
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds = _make_sample_elliptic_data()
    graph = build_graph(ds)
    masks = build_labeled_temporal_masks(ds.time_step, ds.y)
    prep = preprocess_features(ds.x, masks, feature_set="local_only", fit_on="train_time")

    # Make inputs read-only to verify zero PyTorch non-writable UserWarnings.
    for arr in (
        masks.train_labeled,
        masks.val_labeled,
        masks.test_labeled,
        masks.train_time,
        masks.val_time,
        masks.test_time,
        prep.x,
    ):
        arr.setflags(write=False)

    attached = attach_masks_to_graph(graph, masks, x_scaled=prep.x, feature_set="local_only")
    assert not np.shares_memory(attached.train_mask.numpy(), masks.train_labeled)
    assert not np.shares_memory(attached.train_time_mask.numpy(), masks.train_time)
    assert not np.shares_memory(attached.x.numpy(), prep.x)
    assert attached.x.shape == (len(ds.tx_ids), NUM_LOCAL_FEATURES)
    assert attached.feature_set == "local_only"

    # Mismatched masks must be rejected.
    wrong_time_masks = build_labeled_temporal_masks(ds.time_step[::-1], ds.y[::-1])
    with pytest.raises(ValueError, match="align"):
        attach_masks_to_graph(graph, wrong_time_masks)

    wrong_label_masks = build_labeled_temporal_masks(
        ds.time_step,
        np.full(len(ds.y), UNKNOWN_LABEL, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="align"):
        attach_masks_to_graph(graph, wrong_label_masks)


def test_partition_graph_by_time_isolates_splits_and_remaps_directed_edges():
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds = _make_sample_elliptic_data()
    full_graph = build_graph(ds)
    parts = partition_graph_by_time(full_graph)

    # Disjoint and exhaustive node coverage (including isolated node 2 and unlabeled nodes)
    assert parts.train.num_nodes == 4  # indices 0, 1, 2, 3
    assert parts.val.num_nodes == 2  # indices 4, 5
    assert parts.test.num_nodes == 2  # indices 6, 7
    assert parts.train.num_nodes + parts.val.num_nodes + parts.test.num_nodes == full_graph.num_nodes
    assert parts.train.num_edges + parts.val.num_edges + parts.test.num_edges == full_graph.num_edges

    # No validation or test nodes exist in the training partition
    assert bool((parts.train.time_step <= 29).all())
    assert bool(((parts.val.time_step >= 30) & (parts.val.time_step <= 34)).all())
    assert bool((parts.test.time_step >= 35).all())

    train_ids = set(parts.train.tx_id.tolist())
    val_ids = set(parts.val.tx_id.tolist())
    test_ids = set(parts.test.tx_id.tolist())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert (train_ids | val_ids | test_ids) == set(ds.tx_ids.tolist())

    # Isolated node 2 (txId=103) and unlabeled node 1 (txId=102) preserved in train
    assert 103 in train_ids
    assert 102 in train_ids
    assert parts.train.supervised_mask.tolist() == [True, False, True, True]
    assert parts.train.unlabeled_mask.tolist() == [False, True, False, False]

    # Directed edge orientation and local remapping preserved exactly by tx_id
    for part in (parts.train, parts.val, parts.test):
        if part.num_edges > 0:
            local_pairs = list(
                zip(
                    part.tx_id[part.edge_index[0]].tolist(),
                    part.tx_id[part.edge_index[1]].tolist(),
                    strict=True,
                )
            )
            full_pairs = set(
                zip(
                    ds.tx_ids[ds.src].tolist(),
                    ds.tx_ids[ds.dst].tolist(),
                    strict=True,
                )
            )
            assert set(local_pairs).issubset(full_pairs)
            assert not np.shares_memory(part.x.numpy(), full_graph.x.numpy())


def test_preprocess_graph_partitions_fits_exclusively_on_train_partition():
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds = _make_sample_elliptic_data()
    full_graph = build_graph(ds)
    parts = partition_graph_by_time(full_graph)

    # Corrupt val and test features after partitioning; train scaler must be unaffected.
    parts_corrupted = partition_graph_by_time(full_graph)
    parts_corrupted.val.x.fill_(1e5)
    parts_corrupted.test.x.fill_(-1e5)

    clean = preprocess_graph_partitions(parts, feature_set="local_only", fit_on="train_time")
    corrupted = preprocess_graph_partitions(
        parts_corrupted, feature_set="local_only", fit_on="train_time"
    )

    assert clean.train.x.shape == (parts.train.num_nodes, NUM_LOCAL_FEATURES)
    assert clean.val.x.shape == (parts.val.num_nodes, NUM_LOCAL_FEATURES)
    assert clean.test.x.shape == (parts.test.num_nodes, NUM_LOCAL_FEATURES)
    np.testing.assert_array_equal(clean.scaler.mean_, corrupted.scaler.mean_)
    np.testing.assert_array_equal(clean.scaler.scale_, corrupted.scaler.scale_)
    assert clean.scaler.n_samples_seen_ == parts.train.num_nodes
    assert clean.train.feature_set == "local_only"

    # fit_on="train_labeled" fits strictly on supervised_mask nodes in train
    labeled_only = preprocess_graph_partitions(
        parts, feature_set="local_plus_aggregated", fit_on="train_labeled"
    )
    assert labeled_only.scaler.n_samples_seen_ == int(parts.train.supervised_mask.sum().item())
    assert labeled_only.train.x.shape == (parts.train.num_nodes, NUM_TOTAL_FEATURES)
