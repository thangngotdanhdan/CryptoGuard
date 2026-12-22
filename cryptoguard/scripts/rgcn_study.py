"""Production plan builder and paired AP statistical utility for RGCN study."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

SEEDS: tuple[int, ...] = (42, 123, 2024)
SEED_SET: frozenset[int] = frozenset(SEEDS)

VARIANT_CODES: tuple[str, ...] = ("T0", "T1", "T2", "T2c", "A0", "A1", "A2", "A1c")

TASK_BY_CODE: dict[str, str] = {
    "T0": "transaction",
    "T1": "transaction",
    "T2": "transaction",
    "T2c": "transaction",
    "A0": "address",
    "A1": "address",
    "A2": "address",
    "A1c": "address",
}

AUX_MODE_BY_CODE: dict[str, str] = {
    "T0": "none",
    "A0": "none",
    "T1": "real",
    "A1": "real",
    "T2": "real",
    "A2": "real",
    "T2c": "constant_ones",
    "A1c": "constant_ones",
}

SPENDS_PAIR: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("transaction", "spends_to", "transaction"),
        ("transaction", "rev_spends_to", "transaction"),
    }
)

PROJECTED_PAIR: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("address", "proj_interacts_to", "address"),
        ("address", "rev_proj_interacts_to", "address"),
    }
)

BIPARTITE_PAIRS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("address", "input_to", "transaction"),
        ("transaction", "rev_input_to", "address"),
        ("transaction", "output_to", "address"),
        ("address", "rev_output_to", "transaction"),
    }
)

EXPECTED_RELATIONS_BY_CODE: dict[str, frozenset[tuple[str, str, str]]] = {
    "T0": SPENDS_PAIR,
    "A0": PROJECTED_PAIR,
    "T1": BIPARTITE_PAIRS,
    "A1": BIPARTITE_PAIRS,
    "A1c": BIPARTITE_PAIRS,
    "T2": SPENDS_PAIR | BIPARTITE_PAIRS,
    "T2c": SPENDS_PAIR | BIPARTITE_PAIRS,
    "A2": SPENDS_PAIR | BIPARTITE_PAIRS,
}

PLANNED_CONFIGS: tuple[tuple[str, str], ...] = (
    ("T0", "independent"),
    ("T1", "independent"),
    ("T2", "independent"),
    ("T2c", "independent"),
    ("A0", "independent"),
    ("A1", "independent"),
    ("A2", "independent"),
    ("A1c", "independent"),
    ("T2", "tied"),
    ("T2", "basis"),
    ("A2", "tied"),
    ("A2", "basis"),
)

PLANNED_PAIRS: tuple[tuple[str, str], ...] = (
    ("T0_independent", "T0_frozen"),
    ("T1_independent", "T1_frozen"),
    ("T2_independent", "T2_frozen"),
    ("T2c_independent", "T2c_frozen"),
    ("A0_independent", "A0_frozen"),
    ("A1_independent", "A1_frozen"),
    ("A2_independent", "A2_frozen"),
    ("A1c_independent", "A1c_frozen"),
    ("T2_independent", "T1_independent"),
    ("A2_independent", "A1_independent"),
    ("T2_independent", "T2c_independent"),
    ("A1_independent", "A1c_independent"),
    ("T2_independent", "T2_tied"),
    ("A2_independent", "A2_tied"),
    ("T2_basis", "T2_independent"),
    ("A2_basis", "A2_independent"),
)


def _is_absolute_path(path_str: str) -> bool:
    return PurePosixPath(path_str).is_absolute() or PureWindowsPath(path_str).is_absolute()


def _is_valid_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in value)


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_variants(variants: Any) -> None:
    if not isinstance(variants, dict):
        raise TypeError("variants must be a dict")
    if set(variants.keys()) != set(VARIANT_CODES):
        raise ValueError("variants must contain exact 8 variant codes")
    for code, spec in variants.items():
        if not isinstance(spec, dict):
            raise TypeError(f"variant {code} must be a dict")
        if spec.get("task") != TASK_BY_CODE[code]:
            raise ValueError(f"invalid task for {code}")
        if spec.get("auxiliary_feature_mode") != AUX_MODE_BY_CODE[code]:
            raise ValueError(f"invalid auxiliary_feature_mode for {code}")
        relations = spec.get("relations")
        if not isinstance(relations, list):
            raise TypeError(f"relations for {code} must be a list")
        triples: list[tuple[str, str, str]] = []
        for rel in relations:
            if not isinstance(rel, (list, tuple)) or len(rel) != 3:
                raise ValueError(f"invalid relation triple in {code}")
            if not all(isinstance(part, str) and part for part in rel):
                raise ValueError(f"invalid relation parts in {code}")
            triples.append((rel[0], rel[1], rel[2]))
        if len(triples) != len(set(triples)):
            raise ValueError(f"duplicate relations in {code}")
        if set(triples) != EXPECTED_RELATIONS_BY_CODE[code]:
            raise ValueError(f"invalid relation set for {code}")


def _validate_preflight(preflight: Any) -> None:
    if not isinstance(preflight, dict):
        raise TypeError("preflight must be a dict")
    rows = preflight.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("preflight.rows must be a non-empty list")
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("each preflight row must be a dict")
        if "code" not in row or "mode" not in row or "parameters" not in row:
            raise ValueError("preflight row missing required keys")
        params = row["parameters"]
        if isinstance(params, bool) or not isinstance(params, (int, float)):
            raise TypeError("preflight parameters must be numeric")
        if not math.isfinite(params) or params <= 0:
            raise ValueError("preflight parameters must be positive")
        key = (row["code"], row["mode"])
        if key in seen:
            raise ValueError(f"duplicate preflight row for {key}")
        seen.add(key)
    extra = seen - set(PLANNED_CONFIGS)
    if extra:
        raise ValueError(f"unexpected preflight configs: {sorted(extra)}")
    missing = set(PLANNED_CONFIGS) - seen
    if missing:
        raise ValueError(f"missing preflight configs: {sorted(missing)}")


def _validate_sources(sources: Any) -> None:
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources must be a non-empty dict")
    for path_str, digest in sources.items():
        if not isinstance(path_str, str) or not path_str:
            raise ValueError("source path must be a non-empty string")
        if _is_absolute_path(path_str):
            raise ValueError(f"absolute path not allowed in sources: {path_str}")
        if not _is_valid_sha256(digest):
            raise ValueError(f"invalid SHA256 for source {path_str}")


def build_plan(
    design: dict[str, Any],
    preflight: dict[str, Any],
    variants: dict[str, Any],
    sources: dict[str, str],
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Build a deterministic, JSON-ready RGCN execution plan."""
    if not isinstance(design, dict):
        raise TypeError("design must be a dict")
    if not isinstance(environment, dict):
        raise TypeError("environment must be a dict")

    _validate_variants(variants)
    _validate_preflight(preflight)
    _validate_sources(sources)

    runs: list[dict[str, Any]] = []
    destinations: set[str] = set()
    for code, mode in PLANNED_CONFIGS:
        for seed in SEEDS:
            destination = f"cryptoguard/experiments/elliptic_pp/gnn/rgcn/{code}/{mode}/seed_{seed}"
            if destination in destinations:
                raise ValueError(f"duplicate destination: {destination}")
            destinations.add(destination)
            config = {
                "code": code,
                "mode": mode,
                "seed": seed,
                "hidden_dim": 64,
                "num_bases": 1,
                "train_end": 29,
                "val_end": 34,
                "fanouts": [15, 10],
                "dropout": 0.3,
            }
            entry_body = {
                "run_id": f"{code}_{mode}_s{seed}",
                "destination": destination,
                "config": config,
            }
            entry = {
                **entry_body,
                "sha256": _canonical_sha256(entry_body),
            }
            runs.append(entry)

    return {
        "status": "awaiting_authorization",
        "training_authorized": False,
        "protocol": copy.deepcopy(design),
        "preflight": copy.deepcopy(preflight),
        "variants": copy.deepcopy(variants),
        "sources": copy.deepcopy(sources),
        "environment": copy.deepcopy(environment),
        "runs": runs,
        "pairs": [[lhs, rhs] for lhs, rhs in PLANNED_PAIRS],
    }


def _validate_ap(value: Any, condition: str, seed: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"non-numeric AP for {condition} seed {seed}")
    ap = float(value)
    if not math.isfinite(ap) or ap < 0.0 or ap > 1.0:
        raise ValueError(f"AP out of [0, 1] or non-finite for {condition} seed {seed}")
    return ap


def paired_ap(
    scores: dict[str, dict[int, float]],
    pairs: list[tuple[str, str]] | list[list[str]],
) -> list[dict[str, Any]]:
    """Compute paired AP deltas, mean, sample SD, and wins across matched seeds."""
    results: list[dict[str, Any]] = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("each pair must have exactly 2 conditions")
        lhs, rhs = pair[0], pair[1]
        if lhs not in scores or rhs not in scores:
            raise ValueError(f"missing condition in scores: {lhs}, {rhs}")
        lhs_seeds = scores[lhs]
        rhs_seeds = scores[rhs]
        if set(lhs_seeds.keys()) != SEED_SET or set(rhs_seeds.keys()) != SEED_SET:
            raise ValueError(f"exact seed keys {SEEDS} required for {lhs} and {rhs}")

        deltas: list[float] = []
        for seed in SEEDS:
            lhs_val = _validate_ap(lhs_seeds[seed], lhs, seed)
            rhs_val = _validate_ap(rhs_seeds[seed], rhs, seed)
            deltas.append(lhs_val - rhs_val)

        mean = sum(deltas) / len(deltas)
        variance = sum((d - mean) ** 2 for d in deltas) / (len(deltas) - 1)
        sd = math.sqrt(variance)
        wins = sum(1 for d in deltas if d > 0.0)
        results.append(
            {
                "lhs": lhs,
                "rhs": rhs,
                "deltas": deltas,
                "mean": mean,
                "sd": sd,
                "wins": wins,
            }
        )
    return results
