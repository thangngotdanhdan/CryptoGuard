from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import xgboost as xgb

_DIGEST_ATTR = "m48_ubj_sha256"
_PARAMS_ATTR = "m48_params"
_UBJ_OBJ_NEXT = (b"i", b"U", b"I", b"l", b"L", b"#", b"$")
_FORBIDDEN_NAME_CHARS = ("[", "]", "<")
_MAX_SEED = (1 << 63) - 1

_FIXED_PARAMS: dict[str, Any] = {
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
}


class SchemaError(ValueError):
    """Rejected input record, tensor or schema. Treat as an invalid fixture or artifact."""


def _validate_int(
    value: Any,
    label: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SchemaError(f"{label} must be an integer")
    ival = int(value)
    if ival < minimum or (maximum is not None and ival > maximum):
        raise SchemaError(f"{label} out of valid range")
    return ival


def _reject_nonfinite_json(token: str) -> Any:
    raise SchemaError(f"Non-finite JSON constant in booster serialization: {token}")


def _validate_params(cfg: Any, seed: Any) -> dict[str, Any]:
    seed_int = _validate_int(seed, "seed", minimum=0, maximum=_MAX_SEED)
    if not isinstance(cfg, dict):
        raise SchemaError("params must be a dict")
    expected = {**_FIXED_PARAMS, "seed": seed_int}
    if set(cfg.keys()) != set(expected.keys()):
        raise SchemaError("params keys do not match required specification")

    normalized: dict[str, Any] = {}
    for key, exp_val in expected.items():
        val = cfg[key]
        if isinstance(exp_val, str):
            if not isinstance(val, str) or val != exp_val:
                raise SchemaError(f"Invalid param {key}: expected {exp_val!r}")
            normalized[key] = val
        elif isinstance(exp_val, int):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, np.integer))
                or int(val) != exp_val
            ):
                raise SchemaError(f"Invalid param {key}: expected {exp_val!r}")
            normalized[key] = int(val)
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise SchemaError(f"Invalid param {key}: must be a finite number")
            fval = float(val)
            if not math.isfinite(fval) or fval != exp_val:
                raise SchemaError(f"Invalid param {key}: expected {exp_val!r}")
            normalized[key] = fval
    return normalized


def _validate_names(names: Sequence[str]) -> list[str]:
    if isinstance(names, (str, bytes, bytearray)):
        raise SchemaError("names must be a sequence of feature name strings")
    try:
        names_list = list(names)
    except TypeError as exc:
        raise SchemaError("names must be an iterable of feature name strings") from exc
    if not names_list:
        raise SchemaError("names must be non-empty")

    seen: set[str] = set()
    for name in names_list:
        if not isinstance(name, str) or not name or not name.strip():
            raise SchemaError("Each feature name must be a non-empty string")
        if any(ch in name for ch in _FORBIDDEN_NAME_CHARS):
            raise SchemaError(f"Feature name contains forbidden character: {name!r}")
        if name in seen:
            raise SchemaError(f"Duplicate feature name: {name!r}")
        seen.add(name)
    return names_list


def _validate_X(X: Any, names_list: list[str]) -> np.ndarray:
    if hasattr(X, "columns"):
        try:
            cols = list(X.columns)
        except Exception as exc:
            raise SchemaError("Unable to inspect X columns") from exc
        if cols != names_list:
            raise SchemaError("X columns do not strictly match names and ordering")
    try:
        arr = np.asarray(X)
    except Exception as exc:
        raise SchemaError("X could not be converted to a numeric array") from exc
    if arr.ndim != 2:
        raise SchemaError("X must be a 2D array")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise SchemaError("X must be non-empty")
    if arr.shape[1] != len(names_list):
        raise SchemaError(
            f"X column count ({arr.shape[1]}) does not match names length ({len(names_list)})"
        )
    if arr.dtype.kind not in ("i", "u", "f"):
        raise SchemaError("X must have a numeric (integer or floating) dtype")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise SchemaError("X contains non-finite values")

    arr64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr64)):
        raise SchemaError("X contains non-finite values")
    f32_max = float(np.finfo(np.float32).max)
    if np.any(np.abs(arr64) > f32_max):
        raise SchemaError("X contains values that overflow float32")

    X32 = np.array(arr64, dtype=np.float32, order="C", copy=True)
    if not np.all(np.isfinite(X32)):
        raise SchemaError("X contains non-finite float32 values")
    return X32


def _validate_y(y: Any, n_samples: int) -> np.ndarray:
    try:
        arr = np.asarray(y)
    except Exception as exc:
        raise SchemaError("y could not be converted to a numeric array") from exc
    if arr.ndim != 1:
        raise SchemaError("y must be a 1D array")
    if arr.shape[0] != n_samples:
        raise SchemaError(f"y length ({arr.shape[0]}) does not match X rows ({n_samples})")
    if arr.dtype.kind not in ("i", "u", "f"):
        raise SchemaError("y must have a numeric dtype")

    y64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(y64)):
        raise SchemaError("y contains non-finite values")
    if not np.all((y64 == 0.0) | (y64 == 1.0)):
        raise SchemaError("y must contain only binary labels 0 and 1")
    if not (np.any(y64 == 0.0) and np.any(y64 == 1.0)):
        raise SchemaError("y must contain both binary classes 0 and 1")
    return np.array(y64, dtype=np.float32, order="C", copy=True)


def _validate_booster_model(booster: xgb.Booster, names_list: list[str]) -> None:
    fnames = booster.feature_names
    if fnames is None or list(fnames) != names_list:
        raise SchemaError("Booster feature schema or ordering does not match names")
    if booster.num_features() != len(names_list):
        raise SchemaError("Booster feature count does not match names")
    n_rounds = booster.num_boosted_rounds()
    if n_rounds < 1:
        raise SchemaError("Booster must contain at least one trained tree")

    try:
        cfg = json.loads(booster.save_config(), parse_constant=_reject_nonfinite_json)
    except ValueError:
        raise
    except Exception as exc:
        raise SchemaError(f"Invalid booster configuration: {exc}") from exc

    learner = cfg.get("learner")
    if not isinstance(learner, dict):
        raise SchemaError("Missing learner configuration in booster")
    if learner.get("objective", {}).get("name") != "binary:logistic":
        raise SchemaError("Booster objective must be binary:logistic")
    if learner.get("gradient_booster", {}).get("name") != "gbtree":
        raise SchemaError("Booster gradient_booster must be gbtree")

    lmp = learner.get("learner_model_param", {})
    try:
        if int(lmp["num_feature"]) != len(names_list):
            raise SchemaError("Booster num_feature mismatch")
        if int(lmp.get("num_class", 0)) != 0:
            raise SchemaError("Booster num_class must be 0 for binary:logistic")
        if int(lmp.get("num_target", 1)) != 1:
            raise SchemaError("Booster num_target must be 1 for binary:logistic")
        raw_base = lmp["base_score"]
        if isinstance(raw_base, str) and raw_base.startswith("["):
            base_vals = json.loads(raw_base, parse_constant=_reject_nonfinite_json)
            if not isinstance(base_vals, list) or len(base_vals) != 1:
                raise SchemaError("Invalid base_score vector in booster")
            base_score = float(base_vals[0])
        else:
            base_score = float(raw_base)
        if not math.isfinite(base_score):
            raise SchemaError("Non-finite base_score in booster")
    except ValueError:
        raise
    except Exception as exc:
        raise SchemaError(f"Invalid learner_model_param: {exc}") from exc

    try:
        model_json = json.loads(
            bytes(booster.save_raw(raw_format="json")).decode("utf-8"),
            parse_constant=_reject_nonfinite_json,
        )
        trees = model_json["learner"]["gradient_booster"]["model"]["trees"]
    except ValueError:
        raise
    except Exception as exc:
        raise SchemaError(f"Corrupted booster tree model: {exc}") from exc

    if not isinstance(trees, list) or len(trees) != n_rounds:
        raise SchemaError("Booster tree count mismatch")

    n_features = len(names_list)
    for tree in trees:
        if not isinstance(tree, dict):
            raise SchemaError("Corrupted tree entry in booster")
        try:
            n_nodes = int(tree["tree_param"]["num_nodes"])
        except Exception as exc:
            raise SchemaError("Missing tree num_nodes") from exc
        if n_nodes < 1:
            raise SchemaError("Invalid tree num_nodes")

        for key in ("base_weights", "split_conditions", "loss_changes", "sum_hessian"):
            vals = tree.get(key)
            if not isinstance(vals, list) or len(vals) != n_nodes:
                raise SchemaError(f"Corrupted tree array: {key}")
            for val in vals:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                ):
                    raise SchemaError(f"Non-finite value in tree array: {key}")
                if key in ("loss_changes", "sum_hessian") and val < 0.0:
                    raise SchemaError(f"Negative value in tree array: {key}")

        split_indices = tree.get("split_indices")
        left_children = tree.get("left_children")
        right_children = tree.get("right_children")
        if (
            not isinstance(split_indices, list)
            or not isinstance(left_children, list)
            or not isinstance(right_children, list)
            or len(split_indices) != n_nodes
            or len(left_children) != n_nodes
            or len(right_children) != n_nodes
        ):
            raise SchemaError("Corrupted tree topology arrays")
        for idx in split_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < n_features):
                raise SchemaError("Out-of-range split index in tree")
        for child in left_children:
            if isinstance(child, bool) or not isinstance(child, int) or not (-1 <= child < n_nodes):
                raise SchemaError("Out-of-range left child index in tree")
        for child in right_children:
            if isinstance(child, bool) or not isinstance(child, int) or not (-1 <= child < n_nodes):
                raise SchemaError("Out-of-range right child index in tree")


def _load_and_validate_booster(payload: Any, names_list: list[str]) -> xgb.Booster:
    if not isinstance(payload, (bytes, bytearray)):
        raise SchemaError("payload must be bytes")
    raw = bytes(payload)
    if len(raw) < 4 or raw[0:1] != b"{" or raw[-1:] != b"}" or raw[1:2] not in _UBJ_OBJ_NEXT:
        raise SchemaError("payload is not valid UBJ serialization")

    booster = xgb.Booster()
    try:
        booster.load_model(bytearray(raw))
    except Exception as exc:
        raise SchemaError(f"Corrupted UBJ serialization: {exc}") from exc

    try:
        reserialized = bytes(booster.save_raw(raw_format="ubj"))
    except Exception as exc:
        raise SchemaError(f"Failed to re-serialize booster: {exc}") from exc
    if reserialized != raw:
        raise SchemaError("Corrupted UBJ serialization: canonical round-trip mismatch")

    attrs = booster.attributes()
    expected_digest = attrs.get(_DIGEST_ATTR)
    if expected_digest is None and any(k.startswith("m48_") for k in attrs):
        raise SchemaError("Corrupted UBJ serialization: missing integrity digest")
    if expected_digest is not None:
        if len(expected_digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in expected_digest
        ):
            raise SchemaError("Corrupted UBJ serialization: invalid digest format")
        booster.set_attr(**{_DIGEST_ATTR: None})
        actual_unsigned = bytes(booster.save_raw(raw_format="ubj"))
        actual_digest = hashlib.sha256(actual_unsigned).hexdigest()
        if actual_digest != expected_digest:
            raise SchemaError("Corrupted UBJ serialization: integrity digest mismatch")

    params_raw = attrs.get(_PARAMS_ATTR)
    if params_raw is not None:
        try:
            loaded_cfg = json.loads(params_raw, parse_constant=_reject_nonfinite_json)
        except ValueError:
            raise
        except Exception as exc:
            raise SchemaError(f"Corrupted params binding: {exc}") from exc
        if not isinstance(loaded_cfg, dict) or "seed" not in loaded_cfg:
            raise SchemaError("Corrupted params binding")
        _validate_params(loaded_cfg, loaded_cfg["seed"])

    _validate_booster_model(booster, names_list)
    booster.set_param({"nthread": 1, "device": "cpu"})
    return booster


def params(seed: int) -> dict[str, Any]:
    seed_int = _validate_int(seed, "seed", minimum=0, maximum=_MAX_SEED)
    cfg = {**_FIXED_PARAMS, "seed": seed_int}
    return _validate_params(cfg, seed_int)


def fit(
    X: Any,
    y: Any,
    names: Sequence[str],
    seed: int,
    rounds: int = 300,
) -> bytes:
    names_list = _validate_names(names)
    X32 = _validate_X(X, names_list)
    y32 = _validate_y(y, X32.shape[0])
    rounds_int = _validate_int(rounds, "rounds", minimum=1)
    cfg = _validate_params(params(seed), seed)

    dtrain = xgb.DMatrix(X32, label=y32, feature_names=names_list, nthread=1)
    booster = xgb.train(cfg, dtrain, num_boost_round=rounds_int)

    if booster.feature_names != names_list or booster.num_features() != len(names_list):
        raise SchemaError("Booster feature binding mismatch after training")
    if booster.num_boosted_rounds() != rounds_int:
        raise SchemaError("Booster round count mismatch after training")

    saved_cfg = json.loads(booster.save_config(), parse_constant=_reject_nonfinite_json)
    gp = saved_cfg.get("learner", {}).get("generic_param", {})
    if "nthread" in gp and int(gp["nthread"]) != 1:
        raise SchemaError("Booster nthread binding mismatch")
    if "device" in gp and gp["device"] != "cpu":
        raise SchemaError("Booster device binding mismatch")

    _validate_booster_model(booster, names_list)

    booster.set_attr(**{_PARAMS_ATTR: json.dumps(cfg, sort_keys=True, separators=(",", ":"))})
    raw0 = bytes(booster.save_raw(raw_format="ubj"))

    canon = xgb.Booster()
    canon.load_model(bytearray(raw0))
    raw_unsigned = bytes(canon.save_raw(raw_format="ubj"))
    digest = hashlib.sha256(raw_unsigned).hexdigest()
    canon.set_attr(**{_DIGEST_ATTR: digest})
    return bytes(canon.save_raw(raw_format="ubj"))


def predict(payload: bytes, X: Any, names: Sequence[str]) -> np.ndarray:
    names_list = _validate_names(names)
    X32 = _validate_X(X, names_list)
    booster = _load_and_validate_booster(payload, names_list)
    dmat = xgb.DMatrix(X32, feature_names=names_list, nthread=1)
    probs = np.asarray(booster.predict(dmat, validate_features=True))
    if probs.ndim != 1 or probs.shape != (X32.shape[0],):
        raise SchemaError("Unexpected prediction output shape")
    if not np.all(np.isfinite(probs)):
        raise SchemaError("Non-finite prediction output")
    if not np.all((probs >= 0.0) & (probs <= 1.0)):
        raise SchemaError("Predicted probabilities outside [0, 1]")
    return probs


def replay(payload: bytes, X: Any, names: Sequence[str]) -> dict[str, Any]:
    names_list = _validate_names(names)
    X32 = _validate_X(X, names_list)

    p1 = predict(payload, X, names_list)

    b_native = _load_and_validate_booster(payload, names_list)
    dmat_native = xgb.DMatrix(X32, feature_names=names_list, nthread=1)
    p2 = np.asarray(b_native.predict(dmat_native, validate_features=True))
    if p2.ndim != 1 or p2.shape != p1.shape or p2.dtype != p1.dtype:
        raise SchemaError("Native replay shape or dtype mismatch")
    if not np.all(np.isfinite(p2)) or p1.tobytes() != p2.tobytes() or not np.array_equal(p1, p2):
        raise SchemaError("Native replay predictions are not bitwise identical")

    b_inplace = _load_and_validate_booster(payload, names_list)
    p_inplace = np.asarray(b_inplace.inplace_predict(X32, validate_features=True))
    if p_inplace.ndim != 1 or p_inplace.shape != p1.shape:
        raise SchemaError("inplace_predict output shape mismatch")
    if not np.all(np.isfinite(p_inplace)):
        raise SchemaError("inplace_predict produced non-finite values")
    if not np.all((p_inplace >= 0.0) & (p_inplace <= 1.0)):
        raise SchemaError("inplace_predict probabilities outside [0, 1]")

    max_abs_diff = float(np.max(np.abs(p1.astype(np.float64) - p_inplace.astype(np.float64))))
    if not np.allclose(p1, p_inplace, rtol=1e-6, atol=1e-6):
        raise SchemaError(
            f"inplace_predict diverges from native predict (max_abs_diff={max_abs_diff})"
        )

    inplace_bitwise = p1.dtype == p_inplace.dtype and p1.tobytes() == p_inplace.tobytes()
    return {
        "bitwise_same": True,
        "inplace_match": True,
        "inplace_bitwise_same": inplace_bitwise,
        "inplace_max_abs_diff": max_abs_diff,
        "feature_names": list(names_list),
        "predictions": p1,
    }


def gain(payload: bytes, names: Sequence[str]) -> np.ndarray:
    names_list = _validate_names(names)
    booster = _load_and_validate_booster(payload, names_list)
    raw_scores = booster.get_score(importance_type="total_gain")
    if not isinstance(raw_scores, dict):
        raise SchemaError("Unexpected total_gain score structure from booster")
    unknown = set(raw_scores.keys()) - set(names_list)
    if unknown:
        raise SchemaError(f"Booster total_gain contains unknown features: {sorted(unknown)}")

    gains = np.empty(len(names_list), dtype=np.float64)
    for idx, name in enumerate(names_list):
        val = raw_scores.get(name, 0.0)
        if isinstance(val, list) and len(val) == 1:
            val = val[0]
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise SchemaError(f"Invalid total_gain value for feature {name!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise SchemaError(f"Non-finite or negative total_gain for feature {name!r}")
        gains[idx] = fval
    return gains
