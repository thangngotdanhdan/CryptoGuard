"""Tests for modularized cryptoguard.data architecture and backward compatibility."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

DATA_PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "cryptoguard" / "data"


def _imported_data_submodules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if any(alias.name == "*" for alias in node.names):
                raise AssertionError(f"Wildcard import found in {path.name}: {node.module}")
            if node.module.startswith("cryptoguard.data."):
                deps.add(node.module.removeprefix("cryptoguard.data."))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("cryptoguard.data."):
                    deps.add(alias.name.removeprefix("cryptoguard.data."))
    return deps


def test_acyclic_module_dependencies_and_no_wildcard_imports() -> None:
    """Lower-level data modules must stay acyclic and never import preprocessing."""
    expected_allowed_deps = {
        "validation.py": set(),
        "features.py": {"validation"},
        "scaling.py": {"validation"},
        "temporal_split.py": {"validation"},
        "partitioning.py": {"features", "temporal_split", "validation"},
        "preprocessing.py": {
            "features",
            "partitioning",
            "scaling",
            "temporal_split",
            "validation",
        },
    }

    for filename, allowed in expected_allowed_deps.items():
        actual = _imported_data_submodules(DATA_PKG_DIR / filename)
        assert actual <= allowed, (
            f"{filename} has unexpected cryptoguard.data dependencies: {actual - allowed}"
        )
        if filename != "preprocessing.py":
            assert "preprocessing" not in actual


def test_backward_compatible_symbol_identity() -> None:
    """Symbols imported via package, preprocessing, and canonical submodules must match."""
    import cryptoguard.data as data_pkg
    from cryptoguard.data import (
        features,
        partitioning,
        preprocessing,
        scaling,
        temporal_split,
        validation,
    )

    canonical_map = {
        features: [
            "FeatureSet",
            "FEATURE_SET_DIMS",
            "FEATURE_SET_NOTES",
            "select_feature_set",
        ],
        scaling: [
            "TrainOnlyStandardScaler",
        ],
        temporal_split: [
            "TemporalSplit",
            "LabeledTemporalMasks",
            "build_temporal_split",
            "build_labeled_temporal_masks",
            "summarize_split",
        ],
        partitioning: [
            "GraphTemporalPartitions",
            "count_cross_timestep_edges",
            "filter_edges_by_mask",
            "attach_masks_to_graph",
            "partition_graph_by_time",
        ],
        validation: [
            "NUM_LOCAL_FEATURES",
            "NUM_AGGREGATED_FEATURES",
            "NUM_TOTAL_FEATURES",
            "UNKNOWN_LABEL",
            "LICIT_LABEL",
            "ILLICIT_LABEL",
        ],
        preprocessing: [
            "FitScope",
            "PreprocessedFeatures",
            "PreprocessedGraphPartitions",
            "preprocess_features",
            "prepare_feature_sets",
            "preprocess_graph_partitions",
        ],
    }

    for canonical_mod, symbols in canonical_map.items():
        for name in symbols:
            canonical_obj = getattr(canonical_mod, name)
            assert getattr(preprocessing, name) is canonical_obj, (
                f"cryptoguard.data.preprocessing.{name} diverges from {canonical_mod.__name__}"
            )
            assert getattr(data_pkg, name) is canonical_obj, (
                f"cryptoguard.data.{name} diverges from {canonical_mod.__name__}"
            )


def test_lightweight_import_isolation() -> None:
    """Importing modular data utilities must not eagerly load optional ML libraries."""
    code = (
        "import sys; "
        "import cryptoguard.data, cryptoguard.data.validation, cryptoguard.data.features, "
        "cryptoguard.data.scaling, cryptoguard.data.temporal_split, "
        "cryptoguard.data.partitioning, cryptoguard.data.preprocessing; "
        "heavy = [m for m in ('pandas', 'sklearn', 'torch', 'torch_geometric') "
        "if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_milestone2_tabular_unscaled_and_scaled_workflows() -> None:
    """Both unscaled tree-baseline and scaled linear/MLP paths work cleanly."""
    from cryptoguard.data.features import select_feature_set
    from cryptoguard.data.preprocessing import prepare_feature_sets
    from cryptoguard.data.temporal_split import build_labeled_temporal_masks, summarize_split

    rng = np.random.default_rng(123)
    time_steps = np.array([1, 10, 29, 30, 34, 35, 49], dtype=np.int64)
    y = np.array([0, 1, -1, 0, 1, 0, -1], dtype=np.int64)
    x = rng.normal(size=(len(time_steps), 165)).astype(np.float32)

    masks = build_labeled_temporal_masks(time_steps, y)
    summary = summarize_split(y, masks)
    assert summary["train"]["total"] == 3
    assert summary["val"]["total"] == 2
    assert summary["test"]["total"] == 2

    # Unscaled path for Random Forest / XGBoost
    x_local_raw = select_feature_set(x, "local_only")
    x_full_raw = select_feature_set(x, "local_plus_aggregated")
    assert x_local_raw.shape == (7, 93)
    assert x_full_raw.shape == (7, 165)

    # Train-only scaled path for Logistic Regression / MLP
    scaled = prepare_feature_sets(x, masks, fit_on="train_time")
    assert scaled["local_only"].x.shape == (7, 93)
    assert scaled["local_plus_aggregated"].x.shape == (7, 165)


def test_milestone2_gnn_partition_and_scale_workflow() -> None:
    """Canonical partition-first GNN workflow integrates partitioning and preprocessing."""
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data

    from cryptoguard.data.partitioning import partition_graph_by_time
    from cryptoguard.data.preprocessing import preprocess_graph_partitions

    rng = np.random.default_rng(456)
    x = torch.from_numpy(rng.normal(size=(6, 165)).astype(np.float32))
    graph = Data(
        x=x,
        edge_index=torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.long),
        y=torch.tensor([0, 1, 0, -1, 1, 0], dtype=torch.long),
        time_step=torch.tensor([1, 1, 30, 30, 40, 40], dtype=torch.long),
        tx_id=torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        num_nodes=6,
    )

    partitions = partition_graph_by_time(graph)
    prepped = preprocess_graph_partitions(
        partitions,
        feature_set="local_only",
        fit_on="train_time",
    )
    assert prepped.train.x.shape == (2, 93)
    assert prepped.val.x.shape == (2, 93)
    assert prepped.test.x.shape == (2, 93)
    assert prepped.train.feature_set == "local_only"


def test_scaler_and_feature_selection_reject_nonfinite_and_preserve_dtypes() -> None:
    """Reject +/-inf values and preserve float64 fitted params with float32 outputs."""
    from cryptoguard.data.features import select_feature_set
    from cryptoguard.data.scaling import TrainOnlyStandardScaler

    rng = np.random.default_rng(99)
    x = rng.normal(loc=5.0, scale=2.0, size=(8, 165)).astype(np.float32)

    for bad_val in (np.inf, -np.inf, np.nan):
        x_bad = x.copy()
        x_bad[1, 3] = bad_val
        with pytest.raises(ValueError, match="NaN or infinite"):
            select_feature_set(x_bad, "local_only")
        with pytest.raises(ValueError, match="NaN or infinite"):
            TrainOnlyStandardScaler().fit(x_bad)

    fit_mask = np.array([True, True, True, True, False, False, False, False])
    x_mutated_held_out = x.copy()
    x_mutated_held_out[~fit_mask] = 1e6

    scaler_clean = TrainOnlyStandardScaler().fit(x, fit_mask)
    scaler_mut = TrainOnlyStandardScaler().fit(x_mutated_held_out, fit_mask)

    assert scaler_clean.mean_ is not None and scaler_clean.mean_.dtype == np.float64
    assert scaler_clean.var_ is not None and scaler_clean.var_.dtype == np.float64
    assert scaler_clean.scale_ is not None and scaler_clean.scale_.dtype == np.float64
    np.testing.assert_array_equal(scaler_clean.mean_, scaler_mut.mean_)
    np.testing.assert_array_equal(scaler_clean.var_, scaler_mut.var_)
    np.testing.assert_array_equal(scaler_clean.scale_, scaler_mut.scale_)

    scaled = scaler_clean.transform(x)
    assert scaled.dtype == np.float32
    assert np.isfinite(scaled).all()


def test_configurable_split_boundaries_and_empty_graph_partitions() -> None:
    """Custom chronological boundaries and empty val/test or zero-edge splits work cleanly."""
    from cryptoguard.data.temporal_split import build_labeled_temporal_masks, summarize_split

    steps = np.array([1, 10, 25, 30], dtype=np.int64)
    y = np.array([0, 1, -1, 1], dtype=np.int64)
    masks = build_labeled_temporal_masks(steps, y, train_end=10, val_end=20, test_end=30)
    summary = summarize_split(y, masks)
    assert summary["train"]["total"] == 2
    assert summary["val"]["total"] == 0
    assert summary["val"]["illicit_rate"] == 0.0
    assert summary["test"]["total"] == 2

    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data
    from cryptoguard.data.partitioning import partition_graph_by_time
    from cryptoguard.data.preprocessing import preprocess_graph_partitions

    rng = np.random.default_rng(777)
    graph = Data(
        x=torch.from_numpy(rng.normal(size=(4, 165)).astype(np.float32)),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        y=torch.from_numpy(y.copy()),
        time_step=torch.from_numpy(steps.copy()),
        tx_id=torch.tensor([100, 101, 102, 103], dtype=torch.long),
        num_nodes=4,
    )
    parts = partition_graph_by_time(graph, train_end=10, val_end=20, test_end=30)
    assert parts.train.num_nodes == 2 and parts.train.num_edges == 0
    assert parts.val.num_nodes == 0 and parts.val.num_edges == 0
    assert parts.test.num_nodes == 2 and parts.test.num_edges == 0

    prepped = preprocess_graph_partitions(parts, feature_set="local_only", fit_on="train_time")
    assert prepped.train.x.shape == (2, 93)
    assert prepped.val.x.shape == (0, 93)
    assert prepped.val.x.dtype == torch.float32
    assert prepped.test.x.shape == (2, 93)


def test_milestone2_tabular_and_gnn_supervised_tx_id_alignment() -> None:
    """Tabular masks and GNN partitions expose identical supervised tx_ids and features."""
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data
    from cryptoguard.data import (
        build_labeled_temporal_masks,
        partition_graph_by_time,
        preprocess_features,
        preprocess_graph_partitions,
        select_feature_set,
    )

    rng = np.random.default_rng(2026)
    tx_ids = np.array([501, 502, 503, 504, 505, 506, 507, 508, 509], dtype=np.int64)
    steps = np.array([2, 2, 15, 30, 30, 34, 35, 35, 49], dtype=np.int64)
    y = np.array([0, -1, 1, 1, -1, 0, -1, 1, 0], dtype=np.int64)
    x = rng.normal(loc=1.0, scale=2.0, size=(len(tx_ids), 165)).astype(np.float32)

    masks = build_labeled_temporal_masks(steps, y)
    graph = Data(
        x=torch.from_numpy(x.copy()),
        edge_index=torch.tensor([[0, 3, 6], [1, 4, 7]], dtype=torch.long),
        y=torch.from_numpy(y.copy()),
        time_step=torch.from_numpy(steps.copy()),
        tx_id=torch.from_numpy(tx_ids.copy()),
        num_nodes=len(tx_ids),
    )
    parts = partition_graph_by_time(graph, masks)

    for feature_set in ("local_only", "local_plus_aggregated"):
        raw_tab = select_feature_set(x, feature_set)
        scaled_tab = preprocess_features(x, masks, feature_set=feature_set, fit_on="train_time")
        scaled_gnn = preprocess_graph_partitions(
            parts, feature_set=feature_set, fit_on="train_time"
        )

        for split_name, mask_arr, raw_part, scaled_part in (
            ("train", masks.train_labeled, parts.train, scaled_gnn.train),
            ("val", masks.val_labeled, parts.val, scaled_gnn.val),
            ("test", masks.test_labeled, parts.test, scaled_gnn.test),
        ):
            sup = scaled_part.supervised_mask.numpy()
            np.testing.assert_array_equal(tx_ids[mask_arr], scaled_part.tx_id.numpy()[sup])
            np.testing.assert_array_equal(steps[mask_arr], scaled_part.time_step.numpy()[sup])
            np.testing.assert_array_equal(y[mask_arr], scaled_part.y.numpy()[sup])
            np.testing.assert_array_equal(
                raw_tab[mask_arr],
                raw_part.x.numpy()[sup, : raw_tab.shape[1]],
            )
            np.testing.assert_array_equal(
                scaled_tab.x[mask_arr],
                scaled_part.x.numpy()[sup],
                err_msg=f"Tabular vs GNN scaled mismatch on {split_name} ({feature_set})",
            )
