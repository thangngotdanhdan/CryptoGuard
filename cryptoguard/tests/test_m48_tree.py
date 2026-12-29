from __future__ import annotations

import hashlib
import json

import m48_tree
import numpy as np
import pytest
import xgboost as xgb


def _make_synthetic(
    n: int = 200,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    const = np.zeros(n, dtype=np.float64)
    logits = 2.2 * x0 - 1.6 * x1 + 0.9 * x0 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.int64)
    if not (np.any(y == 0) and np.any(y == 1)):
        y[0], y[1] = 0, 1
    X = np.column_stack([x0, x1, x2, noise, const])
    names = ["sig_strong", "sig_med", "sig_inter", "noise", "unused_const"]
    return X, y, names


class _FakeFrame:
    def __init__(self, arr: np.ndarray, columns: list[str]) -> None:
        self._arr = arr
        self.columns = columns

    def __array__(self, dtype: object = None, copy: bool | None = None) -> np.ndarray:
        if copy:
            return np.array(self._arr, dtype=dtype, copy=True)
        return np.asarray(self._arr, dtype=dtype)


def test_params_exact_spec() -> None:
    cfg = m48_tree.params(42)
    assert cfg == {
        "tree_method": "hist",
        "device": "cpu",
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 6,
        "eta": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 1.0,
        "colsample_bylevel": 1.0,
        "colsample_bynode": 1.0,
        "lambda": 1.0,
        "alpha": 0.0,
        "gamma": 0.0,
        "min_child_weight": 1.0,
        "scale_pos_weight": 1.0,
        "nthread": 1,
        "max_bin": 256,
        "seed": 42,
    }
    assert type(cfg["seed"]) is int
    assert m48_tree.params(0)["seed"] == 0
    assert m48_tree.params(np.int64(7))["seed"] == 7

    cfg["eta"] = 0.9
    assert m48_tree.params(42)["eta"] == 0.1


@pytest.mark.parametrize(
    "bad_seed",
    [-1, True, False, 1.5, float("nan"), float("inf"), "42", None],
)
def test_params_rejects_invalid_seed(bad_seed: object) -> None:
    with pytest.raises(ValueError):
        m48_tree.params(bad_seed)  # type: ignore[arg-type]


def test_params_validator_guards() -> None:
    base = m48_tree.params(10)
    assert m48_tree._validate_params(base, 10) == base

    for mut in (
        {**base, "eta": float("nan")},
        {**base, "eta": 0.2},
        {**base, "device": "cuda"},
        {**base, "tree_method": "exact"},
        {**base, "nthread": 2},
        {**base, "max_depth": True},
        {**base, "extra": 1},
        {k: v for k, v in base.items() if k != "gamma"},
    ):
        with pytest.raises(ValueError):
            m48_tree._validate_params(mut, 10)


def test_fit_default_rounds_and_ubj_payload() -> None:
    X_train, y_train, names = _make_synthetic(n=240, seed=101)
    X_test, y_test, _ = _make_synthetic(n=120, seed=202)

    payload = m48_tree.fit(X_train, y_train, names, seed=123)
    assert isinstance(payload, bytes)
    assert payload[:1] == b"{"
    assert payload[-1:] == b"}"

    bst = xgb.Booster()
    bst.load_model(bytearray(payload))
    assert bst.num_boosted_rounds() == 300
    assert bst.feature_names == names
    assert bst.num_features() == len(names)

    probs_train = m48_tree.predict(payload, X_train, names)
    probs_test = m48_tree.predict(payload, X_test, names)
    assert isinstance(probs_train, np.ndarray)
    assert probs_train.ndim == 1 and probs_train.shape == (len(y_train),)
    assert np.all(np.isfinite(probs_train))
    assert np.all((probs_train >= 0.0) & (probs_train <= 1.0))
    assert float(np.mean((probs_train >= 0.5) == y_train)) >= 0.90
    assert float(np.mean((probs_test >= 0.5) == y_test)) >= 0.70


def test_fit_determinism_and_seed_sensitivity() -> None:
    X, y, names = _make_synthetic(n=160, seed=5)
    p_a = m48_tree.fit(X, y, names, seed=77, rounds=20)
    p_b = m48_tree.fit(X, y, names, seed=77, rounds=20)
    p_c = m48_tree.fit(X, y, names, seed=78, rounds=20)

    assert p_a == p_b
    pred_a = m48_tree.predict(p_a, X, names)
    pred_b = m48_tree.predict(p_b, X, names)
    pred_c = m48_tree.predict(p_c, X, names)
    assert pred_a.tobytes() == pred_b.tobytes()
    assert not np.array_equal(pred_a, pred_c)


def test_predict_and_replay_verification() -> None:
    X_train, y_train, names = _make_synthetic(n=180, seed=11)
    X_test, _, _ = _make_synthetic(n=64, seed=12)
    payload = m48_tree.fit(X_train, y_train, names, seed=31, rounds=25)

    probs = m48_tree.predict(payload, X_test, names)
    rep = m48_tree.replay(payload, X_test, names)
    assert rep["bitwise_same"] is True
    assert rep["inplace_match"] is True
    assert rep["inplace_max_abs_diff"] <= 1e-6
    assert rep["feature_names"] == names
    assert np.array_equal(rep["predictions"], probs)
    assert rep["predictions"].tobytes() == probs.tobytes()

    # Single-row prediction and replay
    one_prob = m48_tree.predict(payload, X_test[:1], names)
    one_rep = m48_tree.replay(payload, X_test[:1], names)
    assert one_prob.shape == (1,)
    assert one_rep["predictions"].tobytes() == one_prob.tobytes()

    # Non-contiguous and read-only float32 inputs match bitwise
    X_nc = np.asfortranarray(X_test.astype(np.float32))
    X_ro = X_test.astype(np.float32).copy()
    X_ro.flags.writeable = False
    assert m48_tree.predict(payload, X_nc, names).tobytes() == probs.tobytes()
    assert m48_tree.predict(payload, X_ro, names).tobytes() == probs.tobytes()

    # Direct independent inplace_predict check
    bst = xgb.Booster()
    bst.load_model(bytearray(payload))
    bst.set_param({"nthread": 1, "device": "cpu"})
    p_direct = bst.inplace_predict(np.ascontiguousarray(X_test, dtype=np.float32))
    assert np.allclose(probs, p_direct, rtol=1e-6, atol=1e-6)


def test_replay_detects_inplace_divergence(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, names = _make_synthetic(n=120, seed=19)
    payload = m48_tree.fit(X, y, names, seed=19, rounds=15)
    orig = xgb.Booster.inplace_predict

    def perturbed(self: xgb.Booster, data: object, *args: object, **kwargs: object) -> np.ndarray:
        out = np.asarray(orig(self, data, *args, **kwargs))
        return np.clip(out + 0.05, 0.0, 1.0).astype(out.dtype)

    monkeypatch.setattr(xgb.Booster, "inplace_predict", perturbed)
    with pytest.raises(ValueError):
        m48_tree.replay(payload, X, names)


def test_replay_detects_native_bitwise_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, names = _make_synthetic(n=120, seed=23)
    payload = m48_tree.fit(X, y, names, seed=23, rounds=15)
    orig = xgb.Booster.predict
    calls = 0

    def drifting(
        self: xgb.Booster, data: xgb.DMatrix, *args: object, **kwargs: object
    ) -> np.ndarray:
        nonlocal calls
        calls += 1
        out = np.asarray(orig(self, data, *args, **kwargs)).copy()
        if calls == 2:
            out[0] = np.nextafter(out[0], np.float32(1.0))
        return out

    monkeypatch.setattr(xgb.Booster, "predict", drifting)
    with pytest.raises(ValueError):
        m48_tree.replay(payload, X, names)


def test_gain_feature_order_and_values() -> None:
    X, y, names = _make_synthetic(n=200, seed=33)
    payload = m48_tree.fit(X, y, names, seed=33, rounds=30)

    g = m48_tree.gain(payload, names)
    assert isinstance(g, np.ndarray)
    assert g.ndim == 1
    assert g.shape == (len(names),)
    assert np.all(np.isfinite(g))
    assert np.all(g >= 0.0)
    assert g[names.index("sig_strong")] > 0.0
    assert g[names.index("unused_const")] == 0.0

    bst = xgb.Booster()
    bst.load_model(bytearray(payload))
    score_map = bst.get_score(importance_type="total_gain")
    expected = np.array([float(score_map.get(name, 0.0)) for name in names], dtype=np.float64)
    assert np.array_equal(g, expected)


def test_strict_feature_schema_and_ordering_guards() -> None:
    X, y, names = _make_synthetic(n=120, seed=41)
    payload = m48_tree.fit(X, y, names, seed=41, rounds=12)

    reordered = list(reversed(names))
    renamed = ["wrong_name", *names[1:]]
    missing = names[:-1]
    extra = [*names, "extra_col"]

    for bad_names in (reordered, renamed, missing, extra):
        with pytest.raises(ValueError):
            m48_tree.predict(payload, X, bad_names)
        with pytest.raises(ValueError):
            m48_tree.replay(payload, X, bad_names)
        with pytest.raises(ValueError):
            m48_tree.gain(payload, bad_names)

    bad_frame = _FakeFrame(X, reordered)
    with pytest.raises(ValueError):
        m48_tree.predict(payload, bad_frame, names)
    with pytest.raises(ValueError):
        m48_tree.replay(payload, bad_frame, names)

    for invalid_names in (
        [],
        "abcde",
        ["a", "a", "b", "c", "d"],
        ["a", "", "b", "c", "d"],
        ["a", "   ", "b", "c", "d"],
        ["a[0]", "b", "c", "d", "e"],
        ["a<1", "b", "c", "d", "e"],
        ["a", 1, "b", "c", "d"],
    ):
        with pytest.raises(ValueError):
            m48_tree.fit(X, y, invalid_names, seed=1, rounds=5)  # type: ignore[arg-type]


def test_nonfinite_and_invalid_inputs_guards() -> None:
    X, y, names = _make_synthetic(n=100, seed=51)
    payload = m48_tree.fit(X, y, names, seed=51, rounds=10)

    X_nan = X.copy()
    X_nan[3, 1] = np.nan
    X_inf = X.copy()
    X_inf[2, 0] = np.inf
    X_ninf = X.copy()
    X_ninf[1, 2] = -np.inf
    X_overflow = X.copy()
    X_overflow[0, 0] = 1e100

    for bad_X in (
        X_nan,
        X_inf,
        X_ninf,
        X_overflow,
        X[:, 0],
        X[:, :, None],
        np.empty((0, len(names)), dtype=np.float64),
        X[:, :-1],
        np.ones((10, len(names)), dtype=bool),
        np.full((10, len(names)), "x"),
    ):
        with pytest.raises(ValueError):
            m48_tree.fit(bad_X, y, names, seed=1, rounds=5)
        with pytest.raises(ValueError):
            m48_tree.predict(payload, bad_X, names)
        with pytest.raises(ValueError):
            m48_tree.replay(payload, bad_X, names)

    y_nan = y.astype(np.float64)
    y_nan[0] = np.nan
    y_inf = y.astype(np.float64)
    y_inf[0] = np.inf
    y_bad_val = y.copy()
    y_bad_val[0] = 2
    y_neg = y.copy()
    y_neg[0] = -1
    y_frac = y.astype(np.float64)
    y_frac[0] = 0.5

    for bad_y in (
        y_nan,
        y_inf,
        y_bad_val,
        y_neg,
        y_frac,
        np.zeros_like(y),
        np.ones_like(y),
        y[:, None],
        y[:-1],
        y.astype(bool),
        np.full(len(y), "1"),
    ):
        with pytest.raises(ValueError):
            m48_tree.fit(X, bad_y, names, seed=1, rounds=5)

    for bad_rounds in (0, -3, 1.5, True, "10"):
        with pytest.raises(ValueError):
            m48_tree.fit(X, y, names, seed=1, rounds=bad_rounds)  # type: ignore[arg-type]


def test_corrupted_serialization_and_binding_guards() -> None:
    X, y, names = _make_synthetic(n=120, seed=61)
    payload = m48_tree.fit(X, y, names, seed=61, rounds=12)

    bst = xgb.Booster()
    bst.load_model(bytearray(payload))
    json_payload = bytes(bst.save_raw(raw_format="json"))

    corrupted_payloads: list[object] = [
        b"",
        b"not-a-model",
        b"{}",
        None,
        "string-payload",
        json_payload,
        payload[:-1],
        payload[: len(payload) // 2],
        payload + b"x",
        payload + b"junk}",
    ]
    for frac in (0.0, 0.25, 0.5, 0.75):
        mut = bytearray(payload)
        idx = min(int(len(mut) * frac), len(mut) - 1)
        mut[idx] ^= 0xFF
        corrupted_payloads.append(bytes(mut))

    for bad_payload in corrupted_payloads:
        with pytest.raises(ValueError):
            m48_tree.predict(bad_payload, X, names)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            m48_tree.replay(bad_payload, X, names)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            m48_tree.gain(bad_payload, names)  # type: ignore[arg-type]

    # Tampered params attribute (even if re-signed) must fail param validation
    tampered = xgb.Booster()
    tampered.load_model(bytearray(payload))
    bad_cfg = m48_tree.params(61)
    bad_cfg["eta"] = 0.5
    tampered.set_attr(m48_ubj_sha256=None)
    tampered.set_attr(m48_params=json.dumps(bad_cfg, sort_keys=True, separators=(",", ":")))
    unsigned = bytes(tampered.save_raw(raw_format="ubj"))
    tampered.set_attr(m48_ubj_sha256=hashlib.sha256(unsigned).hexdigest())
    tampered_bytes = bytes(tampered.save_raw(raw_format="ubj"))
    with pytest.raises(ValueError):
        m48_tree.predict(tampered_bytes, X, names)

    # External boosters: valid vs unbound/wrong-objective/wrong-booster
    dtr = xgb.DMatrix(
        X.astype(np.float32), label=y.astype(np.float32), feature_names=names, nthread=1
    )
    ext_valid = bytes(
        xgb.train(m48_tree.params(7), dtr, num_boost_round=8).save_raw(raw_format="ubj")
    )
    assert m48_tree.predict(ext_valid, X, names).shape == (len(X),)
    assert m48_tree.replay(ext_valid, X, names)["bitwise_same"] is True
    assert m48_tree.gain(ext_valid, names).shape == (len(names),)

    dtr_noname = xgb.DMatrix(X.astype(np.float32), label=y.astype(np.float32), nthread=1)
    ext_noname = bytes(
        xgb.train(m48_tree.params(7), dtr_noname, num_boost_round=5).save_raw(raw_format="ubj")
    )
    with pytest.raises(ValueError):
        m48_tree.predict(ext_noname, X, names)

    reg_cfg = {**m48_tree.params(7), "objective": "reg:squarederror", "eval_metric": "rmse"}
    ext_reg = bytes(xgb.train(reg_cfg, dtr, num_boost_round=5).save_raw(raw_format="ubj"))
    with pytest.raises(ValueError):
        m48_tree.predict(ext_reg, X, names)

    lin_cfg = {"booster": "gblinear", "objective": "binary:logistic", "nthread": 1, "seed": 7}
    ext_lin = bytes(xgb.train(lin_cfg, dtr, num_boost_round=5).save_raw(raw_format="ubj"))
    with pytest.raises(ValueError):
        m48_tree.predict(ext_lin, X, names)
