"""Unit tests for modular tabular baseline model builders and ownership separation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cryptoguard.models import (
    DEFAULT_SEED,
    IMPLEMENTED_TABULAR_MODELS,
    MODEL_REQUIRES_SCALING,
    RESERVED_TABULAR_MODELS,
    SUPPORTED_TABULAR_MODELS,
    build_dummy_model,
    build_logistic_regression_model,
    build_tabular_model,
    build_xgboost_model,
    compute_train_scale_pos_weight,
    extract_illicit_probabilities,
    get_default_hyperparams,
    is_tabular_model_implemented,
    load_tabular_model,
    requires_scaling,
    save_tabular_model,
)


def test_modular_package_structure_and_backward_compatible_imports() -> None:
    import cryptoguard.models.tabular as tab_pkg
    from cryptoguard.models.tabular import (
        dummy,
        logistic_regression,
        mlp,
        random_forest,
        xgboost,
    )

    assert tab_pkg.build_dummy_model is dummy.build_dummy_model is build_dummy_model
    assert (
        tab_pkg.build_logistic_regression_model
        is logistic_regression.build_logistic_regression_model
        is build_logistic_regression_model
    )
    assert tab_pkg.build_xgboost_model is xgboost.build_xgboost_model is build_xgboost_model
    assert random_forest is not None
    assert mlp is not None

    assert SUPPORTED_TABULAR_MODELS == (
        "dummy",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "mlp",
    )
    assert IMPLEMENTED_TABULAR_MODELS == ("dummy", "logistic_regression", "xgboost")
    assert RESERVED_TABULAR_MODELS == ("random_forest", "mlp")
    assert is_tabular_model_implemented("dummy") is True
    assert is_tabular_model_implemented("logistic_regression") is True
    assert is_tabular_model_implemented("xgboost") is True
    assert is_tabular_model_implemented("random_forest") is False
    assert is_tabular_model_implemented("mlp") is False


def test_reserved_models_raise_not_implemented_and_scaling_policy_preserved() -> None:
    assert requires_scaling("dummy") is False
    assert requires_scaling("logistic_regression") is True
    assert requires_scaling("random_forest") is False
    assert requires_scaling("xgboost") is False
    assert requires_scaling("mlp") is True
    assert set(MODEL_REQUIRES_SCALING) == set(SUPPORTED_TABULAR_MODELS)

    for reserved in RESERVED_TABULAR_MODELS:
        with pytest.raises(NotImplementedError, match=reserved):
            build_tabular_model(reserved)
        with pytest.raises(NotImplementedError, match=reserved):
            get_default_hyperparams(reserved)

    lr_defaults = get_default_hyperparams("logistic_regression")
    lr_defaults["C"] = 999.0
    assert get_default_hyperparams("logistic_regression")["C"] == 1.0

    with pytest.raises(ValueError, match="Unsupported tabular model"):
        requires_scaling("lightgbm")  # type: ignore[arg-type]


def test_compute_train_scale_pos_weight_validation() -> None:
    y = np.array([0, 0, 0, 0, 1, 0, 1, 0], dtype=np.int64)
    assert compute_train_scale_pos_weight(y) == pytest.approx(3.0)

    with pytest.raises(ValueError, match="unknown"):
        compute_train_scale_pos_weight(np.array([0, 1, -1], dtype=np.int64))
    with pytest.raises(ValueError, match="Both licit"):
        compute_train_scale_pos_weight(np.array([0, 0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="empty"):
        compute_train_scale_pos_weight(np.array([], dtype=np.int64))


def test_extract_illicit_probabilities_uses_classes_order() -> None:
    class _ReversedOrderModel:
        classes_ = np.array([1, 0], dtype=np.int64)

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            n = len(x)
            return np.column_stack([np.full(n, 0.8), np.full(n, 0.2)])

    probs = extract_illicit_probabilities(_ReversedOrderModel(), np.zeros((4, 3)))
    assert probs.dtype == np.float64
    np.testing.assert_allclose(probs, np.full(4, 0.8))

    class _MissingIllicitModel:
        classes_ = np.array([0], dtype=np.int64)

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.ones((len(x), 1))

    with pytest.raises(ValueError, match="Expected illicit label 1"):
        extract_illicit_probabilities(_MissingIllicitModel(), np.zeros((2, 3)))

    # Reject non-finite or materially out-of-range outputs; clamp only tiny rounding drift.
    class _FixedProbaModel:
        classes_ = np.array([0, 1], dtype=np.int64)

        def __init__(self, vals: list[float]) -> None:
            self._vals = np.array(vals, dtype=np.float64)

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            _ = x
            return np.column_stack([1.0 - self._vals, self._vals])

    for bad_vals, pattern in (
        ([0.2, np.nan], "non-finite"),
        ([0.2, np.inf], "non-finite"),
        ([-0.2, 0.5], "outside"),
        ([0.5, 1.05], "outside"),
        ([0.5, 1.0 + 1e-4], "outside"),
    ):
        with pytest.raises(ValueError, match=pattern):
            extract_illicit_probabilities(_FixedProbaModel(bad_vals), np.zeros((2, 3)))

    # Tiny float32->float64 boundary rounding within PROBABILITY_BOUNDARY_TOL (1e-6) is clamped.
    clamped = extract_illicit_probabilities(
        _FixedProbaModel([-1e-7, 1.0 + 1e-7]),
        np.zeros((2, 3)),
    )
    np.testing.assert_array_equal(clamped, np.array([0.0, 1.0]))


def test_implemented_models_deterministic_behavior() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 10)).astype(np.float32)
    y = np.array([0] * 30 + [1] * 10, dtype=np.int64)
    x[y == 1, :3] += 3.0

    for name, overrides in (
        ("dummy", {}),
        ("logistic_regression", {"max_iter": 200}),
    ):
        m1 = build_tabular_model(name, seed=DEFAULT_SEED, params=overrides)  # type: ignore[arg-type]
        m2 = build_tabular_model(name, seed=DEFAULT_SEED, params=overrides)  # type: ignore[arg-type]
        m1.fit(x, y)
        m2.fit(x, y)
        np.testing.assert_allclose(
            extract_illicit_probabilities(m1, x),
            extract_illicit_probabilities(m2, x),
            rtol=0.0,
            atol=1e-12,
        )


@pytest.mark.skip(
    reason="Pending teammate implementation of cryptoguard/models/tabular/random_forest.py"
)
def test_random_forest_deterministic_build() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 10)).astype(np.float32)
    y = np.array([0] * 30 + [1] * 10, dtype=np.int64)
    m1 = build_tabular_model("random_forest", seed=DEFAULT_SEED, params={"n_estimators": 10})
    m2 = build_tabular_model("random_forest", seed=DEFAULT_SEED, params={"n_estimators": 10})
    m1.fit(x, y)
    m2.fit(x, y)
    np.testing.assert_allclose(
        extract_illicit_probabilities(m1, x),
        extract_illicit_probabilities(m2, x),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.skip(reason="Pending teammate implementation of cryptoguard/models/tabular/mlp.py")
def test_mlp_deterministic_build_and_early_stopping_guard() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 10)).astype(np.float32)
    y = np.array([0] * 30 + [1] * 10, dtype=np.int64)
    x[y == 1, :3] += 3.0
    m1 = build_tabular_model(
        "mlp",
        seed=DEFAULT_SEED,
        params={"hidden_layer_sizes": [8, 4], "max_iter": 300, "learning_rate_init": 0.05},
    )
    m2 = build_tabular_model(
        "mlp",
        seed=DEFAULT_SEED,
        params={"hidden_layer_sizes": [8, 4], "max_iter": 300, "learning_rate_init": 0.05},
    )
    m1.fit(x, y)
    m2.fit(x, y)
    np.testing.assert_allclose(
        extract_illicit_probabilities(m1, x),
        extract_illicit_probabilities(m2, x),
        rtol=0.0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="early_stopping"):
        build_tabular_model("mlp", params={"early_stopping": True})


def test_xgboost_build_and_native_json_serialization(tmp_path: Path) -> None:
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(11)
    x = rng.normal(size=(50, 12)).astype(np.float32)
    y = np.array([0] * 40 + [1] * 10, dtype=np.int64)

    model = build_tabular_model(
        "xgboost",
        seed=DEFAULT_SEED,
        params={"n_estimators": 10, "max_depth": 3, "n_jobs": 1},
    )
    model.fit(x, y)
    orig = extract_illicit_probabilities(model, x)

    saved = save_tabular_model(model, "xgboost", tmp_path)
    assert saved.name == "model.json"
    reloaded = load_tabular_model(saved, "xgboost")
    reloaded_probs = extract_illicit_probabilities(reloaded, x)
    np.testing.assert_allclose(reloaded_probs, orig, rtol=0.0, atol=1e-6)

    # Incompatible non-probability XGBoost objectives must be rejected explicitly.
    for bad_obj in ("binary:logitraw", "reg:squarederror", "rank:pairwise"):
        with pytest.raises(ValueError, match="Unsupported XGBoost objective"):
            build_tabular_model("xgboost", params={"objective": bad_obj})


def test_tabular_model_imports_stay_lightweight() -> None:
    code = (
        "import sys; "
        "import cryptoguard.models.tabular, cryptoguard.training.tabular_trainer; "
        "heavy = [m for m in ('sklearn', 'xgboost', 'pandas', 'torch', 'torch_geometric', "
        "'matplotlib') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
