"""Regression tests for Day 4 graph partitioning, mask attachment, and strict validation."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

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
    # 8 nodes across train (1, 29), val (30), test (35)
    # Includes isolated node 2 in train and unlabeled (-1) nodes in every partition.
    tx_ids = np.array(
        [2**53 + 11, 102, 103, 104, 201, 202, 301, 2**53 + 22],
        dtype=np.int64,
    )
    time_steps = np.array([1, 1, 29, 1, 30, 30, 35, 35], dtype=np.int64)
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
    x = rng.normal(loc=1.5, scale=2.5, size=(len(tx_ids), NUM_TOTAL_FEATURES)).astype(np.float32)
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


def _fixed_weight_two_layer_mp(x, edge_index):
    """Deterministic fixed-weight two-layer directed message passing (no training)."""
    import torch

    num_nodes, in_dim = x.shape
    hidden_dim = 8
    out_dim = 4

    gen = torch.Generator().manual_seed(2026)
    w1_self = torch.randn((in_dim, hidden_dim), generator=gen, dtype=torch.float32) * 0.1
    w1_neigh = torch.randn((in_dim, hidden_dim), generator=gen, dtype=torch.float32) * 0.1
    w2_self = torch.randn((hidden_dim, out_dim), generator=gen, dtype=torch.float32) * 0.1
    w2_neigh = torch.randn((hidden_dim, out_dim), generator=gen, dtype=torch.float32) * 0.1

    def _agg(h):
        agg = torch.zeros_like(h)
        deg = torch.zeros((num_nodes, 1), dtype=h.dtype)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            agg.index_add_(0, dst, h[src])
            deg.index_add_(0, dst, torch.ones((src.numel(), 1), dtype=h.dtype))
        return agg / deg.clamp(min=1.0)

    h1 = torch.relu(x @ w1_self + _agg(x) @ w1_neigh)
    return h1 @ w2_self + _agg(h1) @ w2_neigh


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
        build_labeled_temporal_masks(steps, np.ma.array([0, 1, 0], mask=[False, True, False]))

    # Unsigned integer arrays must not crash with OverflowError.
    masks = build_labeled_temporal_masks(steps, np.array([0, 1, 0], dtype=np.uint8))
    assert masks.train_labeled.tolist() == [True, False, False]
    assert masks.val_labeled.tolist() == [False, True, False]
    assert masks.test_labeled.tolist() == [False, False, True]


@pytest.mark.parametrize("bad_unknown", [LICIT_LABEL, ILLICIT_LABEL, True, False])
def test_unknown_label_sentinel_cannot_collide_with_supervised_classes(bad_unknown):
    with pytest.raises(ValueError, match="unknown_label"):
        build_labeled_temporal_masks([1, 30, 35], [0, 1, 0], unknown_label=bad_unknown)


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


def test_scaler_matches_sklearn_on_constant_small_variable_and_near_constant_columns():
    sklearn_pre = pytest.importorskip("sklearn.preprocessing")
    StandardScaler = sklearn_pre.StandardScaler

    # Col 0: genuinely small non-constant [-1e-16, 0, 1e-16] -> scale ~ 8.165e-17
    # Col 1: exact constant [5.0, 5.0, 5.0] -> scale == 1.0
    # Col 2: near-constant with large mean [1e8, 1e8 + 1e-8, 1e8] -> scale == 1.0
    x = np.array(
        [
            [-1e-16, 5.0, 1e8],
            [0.0, 5.0, 1e8 + 1e-8],
            [1e-16, 5.0, 1e8],
            [2e-16, 7.0, 1e8 + 1.0],
        ],
        dtype=np.float64,
    )
    fit_mask = np.array([True, True, True, False])

    custom = TrainOnlyStandardScaler().fit(x, fit_mask)
    sk = StandardScaler().fit(x[fit_mask])

    assert custom.scale_ is not None
    assert custom.scale_[0] == pytest.approx(np.sqrt(2.0 / 3.0) * 1e-16, rel=1e-12)
    assert custom.scale_[1] == 1.0
    assert custom.scale_[2] == 1.0
    np.testing.assert_allclose(custom.mean_, sk.mean_, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(custom.scale_, sk.scale_, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(custom.transform(x), sk.transform(x).astype(np.float32))

    # Optional fit_mask=None fits directly on an isolated training matrix
    direct = TrainOnlyStandardScaler().fit(x[fit_mask])
    np.testing.assert_allclose(direct.mean_, custom.mean_)
    np.testing.assert_allclose(direct.scale_, custom.scale_)

    # Empty 0-row transform returns (0, D) float32 array
    empty_out = custom.transform(np.empty((0, 3), dtype=np.float32))
    assert empty_out.shape == (0, 3)
    assert empty_out.dtype == np.float32

    # Extreme float64->float32 overflow raises ValueError cleanly (no RuntimeWarning)
    x_ov = np.array([[0.0, 1.0], [1.0, 2.0], [1e40, 3.0]], dtype=np.float64)
    scaler_ov = TrainOnlyStandardScaler().fit(x_ov, np.array([True, True, False]))
    with pytest.raises(ValueError, match="float32 finite range"):
        scaler_ov.transform(x_ov)


def test_build_graph_rejects_masked_features_and_invalid_labels():
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds = _make_sample_elliptic_data()

    # Masked feature matrix with masked entry must be rejected
    masked_x = np.ma.array(ds.x.copy(), mask=False)
    masked_x.mask[0, 0] = True
    with pytest.raises(ValueError, match="masked"):
        build_graph(replace(ds, x=masked_x))

    # Unmasked MaskedArray is unwrapped cleanly
    unmasked_x = np.ma.array(ds.x.copy(), mask=False)
    g = build_graph(replace(ds, x=unmasked_x))
    assert g.x.shape == ds.x.shape

    # Labels outside {-1, 0, 1} must be rejected
    for bad_label in (2, -2, 99):
        bad_y = ds.y.copy()
        bad_y[0] = bad_label
        with pytest.raises(ValueError, match="Invalid graph labels"):
            build_graph(replace(ds, y=bad_y))


def test_attach_masks_to_graph_memory_isolation_alignment_and_external_tx_id_checks():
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

    attached = attach_masks_to_graph(
        graph,
        masks,
        x_scaled=prep.x,
        x_scaled_tx_ids=ds.tx_ids,
        feature_set="local_only",
    )
    assert not np.shares_memory(attached.train_mask.numpy(), masks.train_labeled)
    assert not np.shares_memory(attached.train_time_mask.numpy(), masks.train_time)
    assert not np.shares_memory(attached.x.numpy(), prep.x)
    assert attached.x.shape == (len(ds.tx_ids), NUM_LOCAL_FEATURES)
    assert attached.feature_set == "local_only"

    # External x_scaled without x_scaled_tx_ids must be rejected
    with pytest.raises(ValueError, match="x_scaled_tx_ids is required"):
        attach_masks_to_graph(graph, masks, x_scaled=prep.x, feature_set="local_only")

    # Swapping a training row (row 0) with a test row (row 7) must be rejected
    swapped_x = prep.x.copy()
    swapped_tx_ids = ds.tx_ids.copy()
    swapped_x[[0, 7]] = swapped_x[[7, 0]]
    swapped_tx_ids[[0, 7]] = swapped_tx_ids[[7, 0]]
    with pytest.raises(ValueError, match="misaligned"):
        attach_masks_to_graph(
            graph,
            masks,
            x_scaled=swapped_x,
            x_scaled_tx_ids=swapped_tx_ids,
            feature_set="local_only",
        )

    # Duplicate or mismatched external tx IDs must be rejected
    dup_ids = ds.tx_ids.copy()
    dup_ids[1] = dup_ids[0]
    with pytest.raises(ValueError, match="duplicate"):
        attach_masks_to_graph(
            graph, masks, x_scaled=prep.x, x_scaled_tx_ids=dup_ids, feature_set="local_only"
        )

    wrong_ids = ds.tx_ids.copy()
    wrong_ids[0] = 999999999
    with pytest.raises(ValueError, match="exact set"):
        attach_masks_to_graph(
            graph, masks, x_scaled=prep.x, x_scaled_tx_ids=wrong_ids, feature_set="local_only"
        )

    # x_scaled_tx_ids without x_scaled must be rejected
    with pytest.raises(ValueError, match="without x_scaled"):
        attach_masks_to_graph(graph, masks, x_scaled_tx_ids=ds.tx_ids)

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


def test_feature_set_provenance_consistency_enforced_across_graph_apis():
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds = _make_sample_elliptic_data()
    graph = build_graph(ds)
    masks = build_labeled_temporal_masks(ds.time_step, ds.y)
    prep_local = preprocess_features(ds.x, masks, feature_set="local_only", fit_on="train_time")
    prep_full = preprocess_features(
        ds.x, masks, feature_set="local_plus_aggregated", fit_on="train_time"
    )

    # 165 raw columns labeled as local_only (expects 93) -> rejected
    with pytest.raises(ValueError, match="provenance mismatch"):
        attach_masks_to_graph(graph, masks, feature_set="local_only")

    # 165 external columns labeled as local_only -> rejected
    with pytest.raises(ValueError, match="provenance mismatch"):
        attach_masks_to_graph(
            graph,
            masks,
            x_scaled=prep_full.x,
            x_scaled_tx_ids=ds.tx_ids,
            feature_set="local_only",
        )

    # 93 external columns labeled as local_plus_aggregated (expects 165) -> rejected
    with pytest.raises(ValueError, match="provenance mismatch"):
        attach_masks_to_graph(
            graph,
            masks,
            x_scaled=prep_local.x,
            x_scaled_tx_ids=ds.tx_ids,
            feature_set="local_plus_aggregated",
        )

    # Replacing x with 93 cols on a graph already tagged local_plus_aggregated without updating
    # feature_set must also be rejected
    tagged_full = attach_masks_to_graph(graph, masks, feature_set="local_plus_aggregated")
    with pytest.raises(ValueError, match="provenance mismatch"):
        attach_masks_to_graph(tagged_full, masks, x_scaled=prep_local.x, x_scaled_tx_ids=ds.tx_ids)

    # Stale inconsistent feature_set on input graph rejected by partition_graph_by_time
    corrupted_meta = graph.clone()
    corrupted_meta.feature_set = "local_only"  # 165 cols != 93
    with pytest.raises(ValueError, match="provenance mismatch"):
        partition_graph_by_time(corrupted_meta)

    # partition_graph_by_time no longer accepts unverified external x_scaled overrides
    with pytest.raises(TypeError):
        partition_graph_by_time(graph, masks, x_scaled=prep_local.x)  # type: ignore[call-arg]


def test_partition_graph_by_time_isolates_splits_and_preserves_ordered_edge_multiplicity():
    pytest.importorskip("torch_geometric")
    from cryptoguard.data.elliptic_loader import EllipticData
    from cryptoguard.graph.build_graph import build_graph

    rng = np.random.default_rng(77)
    # Interleaved train/val/test rows with isolated nodes in every split and repeated directed edges
    tx_ids = np.array([901, 902, 903, 904, 905, 906, 907, 908, 909], dtype=np.int64)
    # idx:      0(tr) 1(te) 2(val) 3(tr) 4(tr,iso) 5(val) 6(te) 7(val,iso) 8(te,iso)
    time_steps = np.array([5, 40, 31, 5, 12, 31, 40, 34, 49], dtype=np.int64)
    y = np.array([1, 0, -1, -1, 0, 1, 1, 0, -1], dtype=np.int64)
    x = rng.normal(size=(len(tx_ids), NUM_TOTAL_FEATURES)).astype(np.float32)

    # Include repeated directed edges (3->0 twice, 2->5 twice) and interleaved order
    src = np.array([3, 2, 6, 3, 0, 2], dtype=np.int64)
    dst = np.array([0, 5, 1, 0, 3, 5], dtype=np.int64)
    ds = EllipticData(
        x=x,
        y=y,
        src=src,
        dst=dst,
        time_step=time_steps,
        tx_ids=tx_ids,
        tx_to_idx={int(t): i for i, t in enumerate(tx_ids)},
    )
    full_graph = build_graph(ds)
    parts = partition_graph_by_time(full_graph)

    assert parts.train.num_nodes == 3  # txIds 901, 904, 905 (905 isolated)
    assert parts.val.num_nodes == 3  # txIds 903, 906, 908 (908 isolated)
    assert parts.test.num_nodes == 3  # txIds 902, 907, 909 (909 isolated)
    assert (
        parts.train.num_nodes + parts.val.num_nodes + parts.test.num_nodes == full_graph.num_nodes
    )
    assert (
        parts.train.num_edges + parts.val.num_edges + parts.test.num_edges == full_graph.num_edges
    )

    # Exact ordered directed (txId1, txId2) sequences with multiplicity preserved
    train_edges = list(
        zip(
            parts.train.tx_id[parts.train.edge_index[0]].tolist(),
            parts.train.tx_id[parts.train.edge_index[1]].tolist(),
            strict=True,
        )
    )
    val_edges = list(
        zip(
            parts.val.tx_id[parts.val.edge_index[0]].tolist(),
            parts.val.tx_id[parts.val.edge_index[1]].tolist(),
            strict=True,
        )
    )
    test_edges = list(
        zip(
            parts.test.tx_id[parts.test.edge_index[0]].tolist(),
            parts.test.tx_id[parts.test.edge_index[1]].tolist(),
            strict=True,
        )
    )
    assert train_edges == [(904, 901), (904, 901), (901, 904)]
    assert val_edges == [(903, 906), (903, 906)]
    assert test_edges == [(907, 902)]

    # Isolated nodes preserved in their respective partitions
    assert 905 in parts.train.tx_id.tolist()
    assert 908 in parts.val.tx_id.tolist()
    assert 909 in parts.test.tx_id.tolist()

    # Memory isolation
    for part in (parts.train, parts.val, parts.test):
        assert not np.shares_memory(part.x.numpy(), full_graph.x.numpy())


def test_counterfactual_held_out_perturbation_before_partitioning_with_positive_control():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from cryptoguard.graph.build_graph import build_graph

    ds_base = _make_sample_elliptic_data()
    ds_perturbed = replace(ds_base, x=ds_base.x.copy())
    held_out_mask = ds_perturbed.time_step >= 30
    ds_perturbed.x[held_out_mask] = 1e4

    full_base = build_graph(ds_base)
    full_perturbed = build_graph(ds_perturbed)

    # Canonical partition-first pipeline (perturbations happen BEFORE partitioning)
    parts_base = partition_graph_by_time(full_base)
    parts_perturbed = partition_graph_by_time(full_perturbed)

    for feature_set in ("local_only", "local_plus_aggregated"):
        for fit_on in ("train_time", "train_labeled"):
            prep_base = preprocess_graph_partitions(
                parts_base, feature_set=feature_set, fit_on=fit_on
            )
            prep_pert = preprocess_graph_partitions(
                parts_perturbed, feature_set=feature_set, fit_on=fit_on
            )

            # Training features, masks, adjacency, scaler stats, and 2-layer MP outputs must match
            torch.testing.assert_close(prep_base.train.x, prep_pert.train.x, rtol=0.0, atol=0.0)
            assert torch.equal(prep_base.train.supervised_mask, prep_pert.train.supervised_mask)
            assert torch.equal(prep_base.train.unlabeled_mask, prep_pert.train.unlabeled_mask)
            assert torch.equal(prep_base.train.edge_index, prep_pert.train.edge_index)
            np.testing.assert_array_equal(prep_base.scaler.mean_, prep_pert.scaler.mean_)
            np.testing.assert_array_equal(prep_base.scaler.var_, prep_pert.scaler.var_)
            np.testing.assert_array_equal(prep_base.scaler.scale_, prep_pert.scaler.scale_)

            out_base = _fixed_weight_two_layer_mp(prep_base.train.x, prep_base.train.edge_index)
            out_pert = _fixed_weight_two_layer_mp(prep_pert.train.x, prep_pert.train.edge_index)
            torch.testing.assert_close(out_base, out_pert, rtol=0.0, atol=0.0)

    # Positive control: a graph-wide mean subtraction on the full graph DOES leak held-out info
    # into training node outputs under the identical fixed-weight two-layer message passing.
    train_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    full_centered_base = full_base.x - full_base.x.mean(dim=0, keepdim=True)
    full_centered_pert = full_perturbed.x - full_perturbed.x.mean(dim=0, keepdim=True)
    ctrl_base = _fixed_weight_two_layer_mp(full_centered_base, full_base.edge_index)[train_idx]
    ctrl_pert = _fixed_weight_two_layer_mp(full_centered_pert, full_perturbed.edge_index)[train_idx]
    max_leak = float((ctrl_base - ctrl_pert).abs().max().item())
    assert max_leak > 1.0
