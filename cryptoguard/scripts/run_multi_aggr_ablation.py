"""Hardened Multi-Aggregator [SUM, MEAN, MAX] GraphSAGE Confirmation & Ablation Runner (T4 & A2).

Saves seed-isolated, configuration-verified confirmation runs under:
    ``experiments/elliptic_pp/gnn/multi_aggr_confirmation/<task>/<variant_id>/seed_<seed>/``

Reproducibility & Safety Guarantees (F01/F05/F06 + R01–R06):
- R01: Production CLI uses ``loader.data_dir`` and ``ds.source_files`` across all tasks
  (``address``, ``transaction``, ``all``) and supports ``--preflight-only`` dry validation.
- R02: Strict cross-validation of requested config, saved ``config.json``, ``summary.json``,
  ``artifact_manifest.json``, and payload SHA-256 hashes, with an explicit execution-environment
  compatibility policy. Self-generated hashes establish internal artifact consistency, not
  independently authenticated external provenance.
- R03: Deterministic runtime source-code fingerprint covering the complete production
  dependency closure (``src/cryptoguard/`` data/models/training/evaluation/graph modules,
  runner script, GNN YAML configs, and ``pyproject.toml``) plus preprocessed feature-matrix
  fingerprints (shape, dtype, ordering, fit mask, and array SHA-256).
- R04: Exclusive sibling lockfile (``os.O_CREAT | os.O_EXCL``) + validated sibling staging
  directory promoted via same-volume ``os.replace``. Authoritative completion marker is the
  validated ``artifact_manifest.json`` inside ``seed_<seed>/``. Distinguishes completed,
  failed, and interrupted runs without overwriting valid completed runs.
- R05: Rejects output roots and resolved run directories equal to or descending from protected
  legacy/baseline experiment namespaces (including relative paths, traversal, and symlinks/
  junctions, normalized case-insensitively on Windows).
- R06: Hashes actual resolved loader source paths (flat or nested layout), separates required
  task inputs from unconsumed release files, and refuses to execute if required inputs are
  missing or empty.

Usage:
  python scripts/run_multi_aggr_ablation.py --task address --seed 42 \\
      --variants V1_mean,V2_sum_raw,V2s_sum_logdeg,C1_mean_param_matched,C2_sum_mean_max_logdeg \\
      --permission-basis-doc docs/permissions/elliptic_pp_permission.md
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
import uuid
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime

warnings.filterwarnings("ignore", message=".*torch-scatter.*")
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
from sklearn.metrics import average_precision_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.data.elliptic_pp import (
    ADDR_ADDR_EDGELIST_FILE,
    ADDR_TX_EDGELIST_FILE,
    TX_ADDR_EDGELIST_FILE,
    TX_CLASSES_FILE,
    TX_EDGELIST_FILE,
    TX_FEATURES_FILE,
    WALLETS_CLASSES_FILE,
    WALLETS_COMBINED_FILE,
    WALLETS_FEATURES_FILE,
    EllipticPlusPlusLoader,
    build_address_split,
    build_transaction_split,
    build_tx_homogeneous_graphs,
    extract_first_appearance_topology_features,
    preprocess_node_features,
    project_timestamped_addr_edges,
    sample_k_hop_temporal_subgraph,
    select_transaction_feature_set,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.models.gnn import (
    build_gnn_optimizer_param_groups,
    build_multi_aggr_graphsage_model,
    extract_multi_aggr_contribution_norms,
)
from cryptoguard.models.gnn.multi_aggr_graphsage import (
    AggregatorName,
    MultiAggrDirectionMode,
    SumScalingMode,
)

SCHEMA_VERSION = "2.0"

LEGACY_EXPLORATORY_ROOT = ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_ablation"
DEFAULT_CONFIRMATION_ROOT = ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_confirmation"

PROTECTED_EXPERIMENT_ROOTS: tuple[Path, ...] = (
    LEGACY_EXPLORATORY_ROOT,
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "transaction",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "address",
    ROOT / "experiments" / "elliptic_pp" / "tabular",
    ROOT / "experiments" / "gnn",
    ROOT / "experiments" / "tabular",
)

REQUIRED_RUN_ARTIFACTS: tuple[str, ...] = (
    "config.json",
    "summary.json",
    "artifact_manifest.json",
    "model.pt",
    "training_history.csv",
    "validation_predictions.csv",
)

A2_CONFIRMATION_VARIANT_IDS: tuple[str, ...] = (
    "V1_mean",
    "V2_sum_raw",
    "V2s_sum_logdeg",
    "C1_mean_param_matched",
    "C2_sum_mean_max_logdeg",
)

PROVENANCE_DISCLAIMER = (
    "Self-generated SHA-256 hashes establish internal artifact integrity and consistency "
    "across config, summary, manifest, and payload files; they do not constitute "
    "independently authenticated external provenance."
)

PUBLICATION_SEMANTICS_NOTE = (
    "Staged in a sibling temporary directory under an exclusive sibling lockfile "
    "(O_CREAT | O_EXCL), validated before promotion, and finalized via same-volume "
    "os.replace. Prevents concurrent writers and partial-file publication inside the "
    "target directory on local NTFS/POSIX filesystems, without claiming crash-proof "
    "distributed or cross-volume transactional atomicity."
)


class RunArtifactValidationError(ValueError):
    """Raised when an existing seed directory contains incomplete or incompatible artifacts."""


class ConcurrentRunError(RunArtifactValidationError):
    """Raised when another writer currently holds the exclusive lock for (task, variant, seed)."""


class ProtectedPathError(ValueError):
    """Raised when an output root or run directory targets a protected experiment namespace."""


@dataclass(frozen=True)
class AblationVariant:
    variant_id: str
    label: str
    aggregators: tuple[AggregatorName, ...]
    sum_scaling: SumScalingMode
    hidden_dim: int
    direction_mode: MultiAggrDirectionMode
    group: str


TX_VARIANTS: tuple[AblationVariant, ...] = (
    AblationVariant("V1_mean", "MEAN (h=64)", ("mean",), "none", 64, "incoming", "single"),
    AblationVariant("V2_sum_raw", "SUM (raw)", ("sum",), "none", 64, "incoming", "single"),
    AblationVariant(
        "V2s_sum_logdeg", "SUM (log-deg)", ("sum",), "log_deg", 64, "incoming", "single"
    ),
    AblationVariant("V3_max", "MAX", ("max",), "none", 64, "incoming", "single"),
    AblationVariant("V4_mean_max", "MEAN + MAX", ("mean", "max"), "none", 64, "incoming", "pair"),
    AblationVariant(
        "V5_sum_mean_raw", "SUM + MEAN (raw)", ("sum", "mean"), "none", 64, "incoming", "pair"
    ),
    AblationVariant(
        "V6_sum_max_raw", "SUM + MAX (raw)", ("sum", "max"), "none", 64, "incoming", "pair"
    ),
    AblationVariant(
        "V7_sum_mean_max_raw",
        "SUM + MEAN + MAX (raw)",
        ("sum", "mean", "max"),
        "none",
        64,
        "incoming",
        "triple",
    ),
    AblationVariant(
        "C1_mean_param_matched",
        "MEAN (param-matched h=94)",
        ("mean",),
        "none",
        94,
        "incoming",
        "control",
    ),
    AblationVariant(
        "C2_sum_mean_max_logdeg",
        "SUM(log) + MEAN + MAX",
        ("sum", "mean", "max"),
        "log_deg",
        64,
        "incoming",
        "control",
    ),
    AblationVariant(
        "C3_dir_sum_mean_max_logdeg",
        "Dir: SUM(log) + MEAN + MAX",
        ("sum", "mean", "max"),
        "log_deg",
        64,
        "separate",
        "control",
    ),
)

ADDR_VARIANTS: tuple[AblationVariant, ...] = (
    AblationVariant("V1_mean", "MEAN (h=64)", ("mean",), "none", 64, "incoming", "single"),
    AblationVariant("V2_sum_raw", "SUM (raw)", ("sum",), "none", 64, "incoming", "single"),
    AblationVariant(
        "V2s_sum_logdeg", "SUM (log-deg)", ("sum",), "log_deg", 64, "incoming", "single"
    ),
    AblationVariant("V3_max", "MAX", ("max",), "none", 64, "incoming", "single"),
    AblationVariant("V4_mean_max", "MEAN + MAX", ("mean", "max"), "none", 64, "incoming", "pair"),
    AblationVariant(
        "V5_sum_mean_logdeg", "SUM(log) + MEAN", ("sum", "mean"), "log_deg", 64, "incoming", "pair"
    ),
    AblationVariant(
        "V6_sum_max_logdeg", "SUM(log) + MAX", ("sum", "max"), "log_deg", 64, "incoming", "pair"
    ),
    AblationVariant(
        "V7_sum_mean_max_raw",
        "SUM + MEAN + MAX (raw)",
        ("sum", "mean", "max"),
        "none",
        64,
        "incoming",
        "triple",
    ),
    AblationVariant(
        "C2_sum_mean_max_logdeg",
        "SUM(log) + MEAN + MAX",
        ("sum", "mean", "max"),
        "log_deg",
        64,
        "incoming",
        "triple_stabilized",
    ),
    AblationVariant(
        "C1_mean_param_matched",
        "MEAN (param-matched h=94)",
        ("mean",),
        "none",
        94,
        "incoming",
        "control",
    ),
)


# ---------------------------------------------------------------------------
# Hashing, Dependency Closure (R03), Dataset Provenance (R06), & Path Guard (R05)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def compute_cohort_sha256(
    entity_ids: np.ndarray,
    cutoff_steps: np.ndarray,
    labels: np.ndarray,
) -> str:
    """Deterministic SHA-256 hash over ordered ``(entity_id, cutoff_step, label)`` tuples."""
    h = hashlib.sha256()
    for eid, step, y in zip(entity_ids, cutoff_steps, labels, strict=True):
        h.update(f"{eid}|{int(step)}|{int(y)}\n".encode())
    return h.hexdigest()


def compute_preprocessed_feature_fingerprint(
    x_matrix: np.ndarray,
    *,
    feature_names: list[str] | tuple[str, ...],
    row_indices: np.ndarray,
    entity_ids: np.ndarray,
    fit_mask: np.ndarray,
) -> dict[str, Any]:
    """Deterministic fingerprint of preprocessed node features, ordering, and fit mask (R03)."""
    idx = np.asarray(row_indices, dtype=np.int64)
    sub_x = np.ascontiguousarray(x_matrix[idx], dtype=np.float32)
    h_vals = hashlib.sha256()
    h_vals.update(sub_x.tobytes())

    h_ord = hashlib.sha256()
    for eid in entity_ids[idx]:
        h_ord.update(f"{eid}\n".encode())

    fit_arr = np.ascontiguousarray(np.asarray(fit_mask, dtype=np.bool_))
    h_fit = hashlib.sha256()
    h_fit.update(fit_arr.tobytes())

    fnames = [str(n) for n in feature_names]
    return {
        "shape": [int(sub_x.shape[0]), int(sub_x.shape[1])],
        "dtype": str(sub_x.dtype),
        "values_sha256": h_vals.hexdigest(),
        "row_ordering_sha256": h_ord.hexdigest(),
        "feature_names_sha256": _sha256_json({"feature_names": fnames}),
        "fit_mask_sha256": h_fit.hexdigest(),
        "fit_row_count": int(np.sum(fit_arr)),
        "num_nonfinite": int(np.sum(~np.isfinite(sub_x))),
    }


def collect_software_versions() -> dict[str, Any]:
    py_ver = platform.python_version()
    py_parts = py_ver.split(".")
    return {
        "python": py_ver,
        "python_major_minor": ".".join(py_parts[:2]),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torch_geometric": str(torch_geometric.__version__),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scikit_learn": str(sklearn.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
    }


def build_environment_compatibility_signature(
    software_versions: dict[str, Any],
    device: torch.device | str,
) -> dict[str, Any]:
    """Explicit environment compatibility policy (R02).

    Runs executed under different Python minor versions, core ML library versions, or
    accelerator types/CUDA toolkits are treated as incompatible execution environments and
    will NOT be silently resumed as identical.
    """
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    return {
        "policy": "strict_core_runtime_and_device_match",
        "python_major_minor": str(software_versions["python_major_minor"]),
        "torch": str(software_versions["torch"]),
        "torch_geometric": str(software_versions["torch_geometric"]),
        "numpy": str(software_versions["numpy"]),
        "pandas": str(software_versions["pandas"]),
        "scikit_learn": str(software_versions["scikit_learn"]),
        "device_type": str(dev_type),
        "cuda_version": software_versions.get("cuda_version") if dev_type == "cuda" else None,
    }


def collect_source_code_fingerprint(root: Path = ROOT) -> dict[str, Any]:
    """Deterministic SHA-256 fingerprint over the complete production dependency closure (R03).

    Covers:
      - ``src/cryptoguard/__init__.py``
      - All ``.py`` files under ``src/cryptoguard/data/`` (including ``elliptic_pp/``)
      - ``src/cryptoguard/models/__init__.py`` and all ``.py`` files under ``src/cryptoguard/models/gnn/``
      - All ``.py`` files under ``src/cryptoguard/training/``
      - All ``.py`` files under ``src/cryptoguard/evaluation/``
      - All ``.py`` files under ``src/cryptoguard/graph/``
      - ``scripts/run_multi_aggr_ablation.py``
      - ``configs/gnn/*.yaml`` and ``pyproject.toml``

    Explicitly excludes datasets, checkpoints, caches (``__pycache__``), notebooks, tests,
    and generated experimental artifacts.
    """
    base = Path(root).resolve()
    candidates: list[Path] = []

    py_trees = (
        base / "src" / "cryptoguard" / "data",
        base / "src" / "cryptoguard" / "models" / "gnn",
        base / "src" / "cryptoguard" / "training",
        base / "src" / "cryptoguard" / "evaluation",
        base / "src" / "cryptoguard" / "graph",
    )
    single_files = (
        base / "src" / "cryptoguard" / "__init__.py",
        base / "src" / "cryptoguard" / "models" / "__init__.py",
        base / "scripts" / "run_multi_aggr_ablation.py",
        base / "pyproject.toml",
    )
    for fp in single_files:
        if fp.is_file():
            candidates.append(fp)

    for tree in py_trees:
        if tree.is_dir():
            for fp in tree.rglob("*.py"):
                if "__pycache__" not in fp.parts and fp.is_file():
                    candidates.append(fp)

    gnn_cfg_dir = base / "configs" / "gnn"
    if gnn_cfg_dir.is_dir():
        for fp in gnn_cfg_dir.rglob("*.yaml"):
            if fp.is_file():
                candidates.append(fp)

    unique_sorted = sorted(
        {p.resolve() for p in candidates}, key=lambda p: p.relative_to(base).as_posix()
    )
    if not unique_sorted:
        raise RunArtifactValidationError(
            f"Source dependency closure is empty under root {base}; cannot establish code fingerprint."
        )

    files: dict[str, str] = {}
    for fp in unique_sorted:
        rel = fp.relative_to(base).as_posix()
        files[rel] = _sha256_file(fp)

    return {
        "closure_policy": "production_data_models_training_evaluation_graph_runner_and_gnn_configs",
        "file_count": len(files),
        "combined_sha256": _sha256_json(files),
        "files": files,
    }


def _normalize_realpath_for_compare(path: Path) -> Path:
    """Resolve symlinks/junctions and normalize case on Windows without creating paths."""
    raw = os.path.abspath(str(path))
    real = os.path.realpath(raw)
    return Path(os.path.normcase(real))


def assert_not_protected_path(
    candidate: Path,
    *,
    protected_roots: tuple[Path, ...] = PROTECTED_EXPERIMENT_ROOTS,
) -> Path:
    """Reject paths equal to or nested inside any protected experiment directory (R05).

    Handles relative paths, ``..`` traversal, symlinks, Windows junctions, and Windows
    case-insensitivity without creating or modifying any directory on disk.
    """
    cand_norm = _normalize_realpath_for_compare(candidate)
    # Also inspect normalized realpath of every existing ancestor to guard symlinks/junctions
    # when deep children do not yet exist.
    ancestor_norms: list[Path] = [cand_norm]
    cur = Path(os.path.abspath(str(candidate)))
    while True:
        if cur.exists() or cur.is_symlink():
            ancestor_norms.append(_normalize_realpath_for_compare(cur))
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    for prot in protected_roots:
        prot_norm = _normalize_realpath_for_compare(prot)
        if cand_norm == prot_norm or cand_norm.is_relative_to(prot_norm):
            raise ProtectedPathError(
                f"Refusing to write to protected experiment path {candidate} "
                f"(resolves inside protected root {prot})."
            )
        # Check whether an existing symlink/junction ancestor itself points inside prot_norm
        for anc in ancestor_norms[1:]:
            if anc == prot_norm or anc.is_relative_to(prot_norm):
                raise ProtectedPathError(
                    f"Refusing to write to path {candidate} whose resolved ancestor {anc} "
                    f"lies inside protected root {prot}."
                )

    return Path(os.path.realpath(os.path.abspath(str(candidate))))


def build_seed_run_dir(
    out_root: Path,
    task_dir: str,
    variant_id: str,
    seed: int,
    *,
    protected_roots: tuple[Path, ...] = PROTECTED_EXPERIMENT_ROOTS,
) -> Path:
    """Return validated seed-specific run directory ``<out_root>/<task_dir>/<variant_id>/seed_<seed>``."""
    safe_root = assert_not_protected_path(out_root, protected_roots=protected_roots)
    run_dir = safe_root / task_dir / variant_id / f"seed_{int(seed)}"
    assert_not_protected_path(run_dir, protected_roots=protected_roots)
    return run_dir


def collect_dataset_provenance(
    ds: Any | None,
    *,
    task: str,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify and hash all actual resolved dataset source files consumed by ``task`` (R06).

    Supports both flat and nested (``Transactions Dataset/``, ``Actors Dataset/``) Elliptic++
    layouts. Never silently omits required files or returns an empty hash map.
    """
    if task not in {"transaction", "address"}:
        raise ValueError(f"Unsupported task {task!r}; expected 'transaction' or 'address'.")

    base_dir: Path | None = None
    if ds is not None and getattr(ds, "data_dir", None) is not None:
        base_dir = Path(ds.data_dir)
    elif data_dir is not None:
        base_dir = Path(data_dir)

    if base_dir is None or not base_dir.is_dir():
        raise FileNotFoundError(
            f"Resolved dataset directory does not exist or was not provided: {base_dir!r}"
        )
    base_resolved = base_dir.resolve()

    loaded_sources: dict[str, Path] = {}
    if ds is not None and isinstance(getattr(ds, "source_files", None), dict):
        for k, v in ds.source_files.items():
            loaded_sources[str(k)] = Path(v)

    loader_probe = EllipticPlusPlusLoader(data_dir=base_resolved)

    def _resolve_logical(key: str, filename: str, subdir_hint: str) -> Path:
        if key in loaded_sources:
            return loaded_sources[key]
        return loader_probe._resolve_file(filename, subdir_hint=subdir_hint)

    # All known logical Elliptic++ files with their official nested subdir hints
    all_specs: dict[str, tuple[str, str]] = {
        "tx_features": (TX_FEATURES_FILE, "Transactions Dataset"),
        "tx_classes": (TX_CLASSES_FILE, "Transactions Dataset"),
        "tx_edgelist": (TX_EDGELIST_FILE, "Transactions Dataset"),
        "wallets_features": (WALLETS_FEATURES_FILE, "Actors Dataset"),
        "wallets_classes": (WALLETS_CLASSES_FILE, "Actors Dataset"),
        "wallets_combined": (WALLETS_COMBINED_FILE, "Actors Dataset"),
        "addr_tx_edgelist": (ADDR_TX_EDGELIST_FILE, "Actors Dataset"),
        "tx_addr_edgelist": (TX_ADDR_EDGELIST_FILE, "Actors Dataset"),
        "addr_addr_edgelist": (ADDR_ADDR_EDGELIST_FILE, "Actors Dataset"),
    }

    # Resolve which wallet representation is present (required by shared EllipticPlusPlusLoader.load)
    wf = _resolve_logical("wallets_features", *all_specs["wallets_features"])
    wc = _resolve_logical("wallets_classes", *all_specs["wallets_classes"])
    wcomb = _resolve_logical("wallets_combined", *all_specs["wallets_combined"])
    if wf.is_file() and wc.is_file():
        wallet_keys = ["wallets_classes", "wallets_features"]
    elif wcomb.is_file():
        wallet_keys = ["wallets_combined"]
    else:
        raise FileNotFoundError(
            f"Missing required address label/feature files under {base_resolved}: "
            f"expected ({WALLETS_FEATURES_FILE} + {WALLETS_CLASSES_FILE}) or {WALLETS_COMBINED_FILE}."
        )

    # Clearly distinguish task-specific scientific inputs vs additional files required by shared loader
    # (EllipticPlusPlusLoader.load(load_addr_addr=False) always loads transactions, addresses, and
    # tx_edgelist, addr_tx_edgelist, tx_addr_edgelist).
    shared_loader_keys = sorted(
        [
            "tx_features",
            "tx_classes",
            "tx_edgelist",
            "addr_tx_edgelist",
            "tx_addr_edgelist",
            *wallet_keys,
        ]
    )
    # Resolve which wallet representation is present (required by shared EllipticPlusPlusLoader.load)
    wf = _resolve_logical("wallets_features", *all_specs["wallets_features"])
    wc = _resolve_logical("wallets_classes", *all_specs["wallets_classes"])
    wcomb = _resolve_logical("wallets_combined", *all_specs["wallets_combined"])
    if wf.is_file() and wc.is_file():
        wallet_keys = ["wallets_classes", "wallets_features"]
    elif wcomb.is_file():
        wallet_keys = ["wallets_combined"]
    else:
        raise FileNotFoundError(
            f"Missing required address label/feature files under {base_resolved}: "
            f"expected ({WALLETS_FEATURES_FILE} + {WALLETS_CLASSES_FILE}) or {WALLETS_COMBINED_FILE}."
        )

    # Clearly distinguish task-specific scientific inputs vs additional files required by shared loader
    # (EllipticPlusPlusLoader.load(load_addr_addr=False) always loads transactions, addresses, and
    # tx_edgelist, addr_tx_edgelist, tx_addr_edgelist).
    shared_loader_keys = sorted(
        [
            "tx_features",
            "tx_classes",
            "tx_edgelist",
            "addr_tx_edgelist",
            "tx_addr_edgelist",
            *wallet_keys,
        ]
    )
    if task == "transaction":
        task_scientific_keys = ["tx_classes", "tx_edgelist", "tx_features"]
    else:
        task_scientific_keys = sorted(
            ["addr_tx_edgelist", "tx_addr_edgelist", "tx_features", *wallet_keys]
        )
    shared_loader_additional_keys = sorted(set(shared_loader_keys) - set(task_scientific_keys))

    required_files: dict[str, dict[str, Any]] = {}
    missing_required: list[str] = []
    layout_modes: set[str] = set()

    for key in shared_loader_keys:
        fname, hint = all_specs[key]
        resolved_path = _resolve_logical(key, fname, hint)
        if not resolved_path.is_file():
            missing_required.append(f"{key} ({resolved_path})")
            continue
        rp = resolved_path.resolve()
        try:
            rel_posix = rp.relative_to(base_resolved).as_posix()
        except ValueError:
            rel_posix = rp.name
        layout_modes.add("nested" if "/" in rel_posix else "flat")
        required_files[key] = {
            "filename": rp.name,
            "relative_path": rel_posix,
            "size_bytes": int(rp.stat().st_size),
            "sha256": _sha256_file(rp),
            "role": "task_scientific" if key in task_scientific_keys else "shared_loader_required",
        }

    if missing_required:
        raise FileNotFoundError(
            f"Cannot authorize {task!r} run: missing required dataset source file(s): {missing_required}."
        )
    if not required_files:
        raise RunArtifactValidationError(
            "Dataset provenance cannot be empty for a confirmation run."
        )

    unconsumed_present: dict[str, str] = {}
    for key, (fname, hint) in sorted(all_specs.items()):
        if key in required_files:
            continue
        cand = _resolve_logical(key, fname, hint)
        if cand.is_file():
            try:
                rel_p = cand.resolve().relative_to(base_resolved).as_posix()
            except ValueError:
                rel_p = cand.name
            unconsumed_present[key] = rel_p

    layout = next(iter(layout_modes)) if len(layout_modes) == 1 else "mixed"

    raw_hash_summary = {k: v["sha256"] for k, v in sorted(required_files.items())}
    task_hash_summary = {
        k: required_files[k]["sha256"] for k in sorted(task_scientific_keys) if k in required_files
    }
    return {
        "dataset_name": "elliptic_pp",
        "layout": layout,
        "task_scientific_keys": sorted(task_scientific_keys),
        "shared_loader_additional_keys": shared_loader_additional_keys,
        "required_keys": sorted(required_files.keys()),
        "required_files": required_files,
        "unconsumed_release_files_present": unconsumed_present,
        "combined_task_scientific_sha256": _sha256_json(task_hash_summary),
        "combined_required_sha256": _sha256_json(raw_hash_summary),
    }


# ---------------------------------------------------------------------------
# Strict Manifest Identity Validation (R02) & Safe Publication (R04)
# ---------------------------------------------------------------------------


def _comparable_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip benign non-scientific runtime metadata while preserving all scientific,
    dataset, feature, source-code, and environment-compatibility fields.
    """
    ignored_keys = {"created_at_utc", "software_versions"}
    return {k: v for k, v in cfg.items() if k not in ignored_keys}


def _lock_path_for(run_dir: Path) -> Path:
    return run_dir.parent / f".{run_dir.name}.lock"


def _failed_marker_path_for(run_dir: Path) -> Path:
    return run_dir.parent / f".{run_dir.name}.failed.json"


def _find_stray_staging_dirs(run_dir: Path) -> list[Path]:
    if not run_dir.parent.is_dir():
        return []
    prefix = f".{run_dir.name}.staging."
    return sorted(p for p in run_dir.parent.iterdir() if p.name.startswith(prefix))


@contextlib.contextmanager
def _acquire_run_lock(run_dir: Path) -> Iterator[Path]:
    """Acquire an exclusive sibling lockfile atomically via ``O_CREAT | O_EXCL`` (R04)."""
    assert_not_protected_path(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path_for(run_dir)
    assert_not_protected_path(lock_path)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ConcurrentRunError(
            f"Concurrent writer detected for {run_dir}: exclusive lockfile {lock_path} already exists. "
            "Wait for the active writer to finish or remove a stale lock manually after verifying no process is running."
        ) from exc

    try:
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "acquired_at_utc": datetime.now(UTC).isoformat(),
                "target_run_dir": str(run_dir),
            },
            indent=2,
        ).encode("utf-8")
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)

    try:
        yield lock_path
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock_path.unlink()


def validate_completed_run_dir(
    run_dir: Path,
    expected_config: dict[str, Any],
) -> dict[str, Any]:
    """Verify full cross-artifact identity, environment compatibility, and payload SHA-256s (R02).

    Returns loaded ``summary.json`` if and only if EVERY check passes; otherwise raises
    ``RunArtifactValidationError``.
    """
    missing = [name for name in REQUIRED_RUN_ARTIFACTS if not (run_dir / name).is_file()]
    if missing:
        raise RunArtifactValidationError(
            f"Incomplete artifact directory {run_dir}: missing required file(s) {missing}."
        )

    try:
        saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        saved_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        saved_manifest = json.loads(
            (run_dir / "artifact_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise RunArtifactValidationError(f"Corrupted JSON artifact in {run_dir}: {exc}") from exc

    # 1. Schema version across config, summary, manifest, and expected
    exp_schema = expected_config["schema_version"]
    for label, obj in (
        ("config.json", saved_cfg),
        ("summary.json", saved_summary),
        ("artifact_manifest.json", saved_manifest),
    ):
        if obj.get("schema_version") != exp_schema:
            raise RunArtifactValidationError(
                f"Schema version mismatch in {run_dir / label}: "
                f"expected {exp_schema!r}, found {obj.get('schema_version')!r}."
            )

    # 2. Completion status & held-out evaluation status
    if saved_summary.get("execution_status") != "completed":
        raise RunArtifactValidationError(
            f"Summary execution_status in {run_dir} is {saved_summary.get('execution_status')!r}, expected 'completed'."
        )
    if saved_manifest.get("execution_status") != "completed":
        raise RunArtifactValidationError(
            f"Manifest execution_status in {run_dir} is {saved_manifest.get('execution_status')!r}, expected 'completed'."
        )
    if saved_summary.get("test_set_evaluated") is not False:
        raise RunArtifactValidationError(
            f"Invalid test_set_evaluated={saved_summary.get('test_set_evaluated')!r} in {run_dir / 'summary.json'} (must be False)."
        )
    if saved_manifest.get("test_set_evaluated") is not False:
        raise RunArtifactValidationError(
            f"Invalid test_set_evaluated={saved_manifest.get('test_set_evaluated')!r} in {run_dir / 'artifact_manifest.json'} (must be False)."
        )

    # 3. Seed, task, and variant identity consistency across all three JSON files + expected
    for key in ("seed", "task", "variant_id"):
        exp_val = expected_config[key]
        for label, obj in (
            ("config.json", saved_cfg),
            ("summary.json", saved_summary),
            ("artifact_manifest.json", saved_manifest),
        ):
            if obj.get(key) != exp_val:
                raise RunArtifactValidationError(
                    f"Identity mismatch for {key!r} in {run_dir / label}: "
                    f"expected {exp_val!r}, found {obj.get(key)!r}."
                )

    # 4. Environment compatibility check (R02 explicit policy)
    exp_env = expected_config["environment_compatibility"]
    if saved_cfg.get("environment_compatibility") != exp_env:
        raise RunArtifactValidationError(
            f"Incompatible execution environment in {run_dir / 'config.json'}: "
            f"expected {exp_env}, found {saved_cfg.get('environment_compatibility')}."
        )
    if saved_manifest.get("environment_compatibility") != exp_env:
        raise RunArtifactValidationError(
            f"Incompatible execution environment in {run_dir / 'artifact_manifest.json'}: "
            f"expected {exp_env}, found {saved_manifest.get('environment_compatibility')}."
        )

    # 5. Full canonical resolved config comparison + canonical SHA-256 check
    exp_comp = _comparable_config(expected_config)
    saved_comp = _comparable_config(saved_cfg)
    if saved_comp != exp_comp:
        diff_keys = sorted(
            k for k in set(saved_comp) | set(exp_comp) if saved_comp.get(k) != exp_comp.get(k)
        )
        raise RunArtifactValidationError(
            f"Resolved configuration mismatch in {run_dir} for key(s): {diff_keys}."
        )
    exp_canon_sha = _sha256_json(exp_comp)
    if saved_manifest.get("config_canonical_sha256") != exp_canon_sha:
        raise RunArtifactValidationError(
            f"Canonical config SHA-256 mismatch in {run_dir / 'artifact_manifest.json'}: "
            f"expected {exp_canon_sha}, found {saved_manifest.get('config_canonical_sha256')!r}."
        )

    # 6. Training & validation cohort hashes, preprocessed feature fingerprint, source fingerprint, dataset identity
    for cohort_key in ("train_cohort_sha256", "val_cohort_sha256"):
        exp_c = expected_config[cohort_key]
        for label, obj in (
            ("config.json", saved_cfg),
            ("summary.json", saved_summary),
            ("artifact_manifest.json", saved_manifest),
        ):
            if obj.get(cohort_key) != exp_c:
                raise RunArtifactValidationError(
                    f"Cohort identity mismatch for {cohort_key!r} in {run_dir / label}."
                )

    exp_src_sha = expected_config["source_code_fingerprint"]["combined_sha256"]
    if saved_summary.get("source_code_fingerprint") != exp_src_sha:
        raise RunArtifactValidationError(
            f"Source-code fingerprint mismatch in {run_dir / 'summary.json'}."
        )
    if saved_manifest.get("source_code_fingerprint") != exp_src_sha:
        raise RunArtifactValidationError(
            f"Source-code fingerprint mismatch in {run_dir / 'artifact_manifest.json'}."
        )

    exp_ds_sha = expected_config["dataset_identity"]["combined_required_sha256"]
    if saved_summary.get("dataset_fingerprint_sha256") != exp_ds_sha:
        raise RunArtifactValidationError(
            f"Dataset identity mismatch in {run_dir / 'summary.json'}."
        )
    if saved_manifest.get("dataset_fingerprint_sha256") != exp_ds_sha:
        raise RunArtifactValidationError(
            f"Dataset identity mismatch in {run_dir / 'artifact_manifest.json'}."
        )

    exp_feat_fp = expected_config["preprocessed_features_fingerprint"]
    if saved_manifest.get("preprocessed_features_fingerprint") != exp_feat_fp:
        raise RunArtifactValidationError(
            f"Preprocessed feature fingerprint mismatch in {run_dir / 'artifact_manifest.json'}."
        )

    # 7. File-level SHA-256 verification against actual on-disk payload files
    manifest_files = saved_manifest.get("files")
    if not isinstance(manifest_files, dict):
        raise RunArtifactValidationError(
            f"Invalid artifact_manifest.json in {run_dir}: missing 'files' map."
        )

    checked_files = (
        "config.json",
        "model.pt",
        "training_history.csv",
        "validation_predictions.csv",
        "summary.json",
    )
    actual_hashes: dict[str, str] = {}
    for rel_name in checked_files:
        recorded = manifest_files.get(rel_name)
        if not isinstance(recorded, str) or len(recorded) != 64:
            raise RunArtifactValidationError(
                f"Missing or invalid SHA-256 entry for {rel_name!r} in {run_dir / 'artifact_manifest.json'}."
            )
        actual = _sha256_file(run_dir / rel_name)
        if actual != recorded:
            raise RunArtifactValidationError(
                f"SHA-256 hash mismatch for {run_dir / rel_name}: manifest={recorded}, actual={actual}."
            )
        actual_hashes[rel_name] = actual

    if saved_summary.get("config_sha256") != actual_hashes["config.json"]:
        raise RunArtifactValidationError(
            f"Config file SHA-256 mismatch between summary.json and config.json in {run_dir}."
        )
    if (
        saved_manifest.get("checkpoint_sha256") != actual_hashes["model.pt"]
        or saved_summary.get("checkpoint_sha256") != actual_hashes["model.pt"]
    ):
        raise RunArtifactValidationError(
            f"Checkpoint SHA-256 mismatch across manifest/summary/model.pt in {run_dir}."
        )
    if (
        saved_manifest.get("predictions_sha256") != actual_hashes["validation_predictions.csv"]
        or saved_summary.get("predictions_sha256") != actual_hashes["validation_predictions.csv"]
    ):
        raise RunArtifactValidationError(
            f"Prediction SHA-256 mismatch across manifest/summary/validation_predictions.csv in {run_dir}."
        )

    return saved_summary


def inspect_run_dir_state(
    run_dir: Path,
    expected_config: dict[str, Any],
    *,
    allow_incomplete_recovery: bool = False,
) -> str:
    """Strictly read-only configuration-aware inspection of ``run_dir`` (B01 + B02).

    Never creates, modifies, or deletes any file or directory.

    Returns:
      - ``"skip"`` ONLY when ``validate_completed_run_dir`` passes completely and no stale
        failed/staging markers exist.
      - ``"recover_and_run"`` when no completed run exists, failed/staging markers exist,
        and ``allow_incomplete_recovery=True`` (actual cleanup happens ONLY after acquiring
        the exclusive run lock!).
      - ``"run"`` when no completed run or incomplete markers exist.

    Raises:
      - ``RunArtifactValidationError`` on incomplete/failed/interrupted runs (when recovery is
        not authorized) or any identity/configuration/hash mismatch.
    """
    assert_not_protected_path(run_dir)
    failed_marker = _failed_marker_path_for(run_dir)
    stray_stages = _find_stray_staging_dirs(run_dir)

    if run_dir.exists() and any(run_dir.iterdir()):
        validate_completed_run_dir(run_dir, expected_config)
        if failed_marker.exists() or stray_stages:
            raise RunArtifactValidationError(
                f"Ambiguous state for completed run {run_dir}: stale failed/staging markers exist "
                f"(failed_marker={failed_marker.exists()}, staging={len(stray_stages)})."
            )
        return "skip"

    if failed_marker.exists() or stray_stages:
        if not allow_incomplete_recovery:
            raise RunArtifactValidationError(
                f"Prior failed or interrupted run artifacts detected for {run_dir} "
                f"(failed_marker={failed_marker.exists()}, staging_dirs={[p.name for p in stray_stages]}). "
                "Inspect and remove them or re-run with --recover-incomplete to clean failed/interrupted markers safely."
            )
        return "recover_and_run"

    return "run"


def _cleanup_incomplete_markers(run_dir: Path) -> None:
    """Delete failed/staging markers ONLY while caller holds ``_acquire_run_lock(run_dir)`` (B01)."""
    assert_not_protected_path(run_dir)
    failed_marker = _failed_marker_path_for(run_dir)
    stray_stages = _find_stray_staging_dirs(run_dir)
    with contextlib.suppress(FileNotFoundError):
        failed_marker.unlink()
    for st_dir in stray_stages:
        assert_not_protected_path(st_dir)
        shutil.rmtree(st_dir, ignore_errors=False)


def validate_or_prepare_run_dir(
    run_dir: Path,
    expected_config: dict[str, Any],
    *,
    allow_incomplete_recovery: bool = False,
    perform_cleanup: bool = False,
) -> str:
    """Safe configuration-aware resumption gate (read-only unless ``perform_cleanup=True`` under lock)."""
    state = inspect_run_dir_state(
        run_dir, expected_config, allow_incomplete_recovery=allow_incomplete_recovery
    )
    if state == "recover_and_run":
        if perform_cleanup:
            _cleanup_incomplete_markers(run_dir)
            return "run"
        return "recover_and_run"
    return state


def _write_text_fsync(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def _publish_run_artifacts(
    *,
    run_dir: Path,
    resolved_config: dict[str, Any],
    best_state: dict[str, torch.Tensor],
    hist_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    summary_base: dict[str, Any],
) -> dict[str, Any]:
    """Stage, validate, and publish run artifacts via same-volume sibling rename (R04).

    Never overwrites an existing valid completed run and never publishes an incomplete run.
    """
    assert_not_protected_path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RunArtifactValidationError(
            f"Refusing to overwrite existing non-empty run directory {run_dir}."
        )

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = run_dir.parent / f".{run_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    assert_not_protected_path(stage_dir)
    stage_dir.mkdir(parents=False, exist_ok=False)

    config_path = stage_dir / "config.json"
    model_path = stage_dir / "model.pt"
    hist_path = stage_dir / "training_history.csv"
    pred_path = stage_dir / "validation_predictions.csv"
    summary_path = stage_dir / "summary.json"
    manifest_path = stage_dir / "artifact_manifest.json"

    _write_text_fsync(config_path, json.dumps(resolved_config, indent=2))
    torch.save(best_state, model_path)
    hist_df.to_csv(hist_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    ckpt_sha = _sha256_file(model_path)
    pred_sha = _sha256_file(pred_path)
    hist_sha = _sha256_file(hist_path)
    cfg_sha = _sha256_file(config_path)

    summary = {
        **summary_base,
        "schema_version": resolved_config["schema_version"],
        "seed": int(resolved_config["seed"]),
        "execution_status": "completed",
        "config_sha256": cfg_sha,
        "checkpoint_sha256": ckpt_sha,
        "predictions_sha256": pred_sha,
        "train_cohort_sha256": resolved_config["train_cohort_sha256"],
        "val_cohort_sha256": resolved_config["val_cohort_sha256"],
        "dataset_fingerprint_sha256": resolved_config["dataset_identity"][
            "combined_required_sha256"
        ],
        "source_code_fingerprint": resolved_config["source_code_fingerprint"]["combined_sha256"],
        "software_versions": resolved_config["software_versions"],
        "degree_semantics": resolved_config["sampling_and_degree_semantics"]["degree_semantics"],
        "test_set_evaluated": False,
    }
    _write_text_fsync(summary_path, json.dumps(summary, indent=2))
    summary_sha = _sha256_file(summary_path)

    manifest = {
        "schema_version": resolved_config["schema_version"],
        "execution_status": "completed",
        "test_set_evaluated": False,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "seed": int(resolved_config["seed"]),
        "task": resolved_config["task"],
        "variant_id": resolved_config["variant_id"],
        "config_canonical_sha256": _sha256_json(_comparable_config(resolved_config)),
        "train_cohort_sha256": resolved_config["train_cohort_sha256"],
        "val_cohort_sha256": resolved_config["val_cohort_sha256"],
        "dataset_fingerprint_sha256": resolved_config["dataset_identity"][
            "combined_required_sha256"
        ],
        "source_code_fingerprint": resolved_config["source_code_fingerprint"]["combined_sha256"],
        "preprocessed_features_fingerprint": resolved_config["preprocessed_features_fingerprint"],
        "environment_compatibility": resolved_config["environment_compatibility"],
        "checkpoint_sha256": ckpt_sha,
        "predictions_sha256": pred_sha,
        "provenance_disclaimer": PROVENANCE_DISCLAIMER,
        "publication_semantics": PUBLICATION_SEMANTICS_NOTE,
        "files": {
            "config.json": cfg_sha,
            "model.pt": ckpt_sha,
            "training_history.csv": hist_sha,
            "validation_predictions.csv": pred_sha,
            "summary.json": summary_sha,
        },
    }
    _write_text_fsync(manifest_path, json.dumps(manifest, indent=2))

    # Validate complete staged directory BEFORE promoting it to the final run_dir!
    validate_completed_run_dir(stage_dir, resolved_config)

    # Remove an empty placeholder directory if one exists so os.replace succeeds cleanly on Windows
    if run_dir.exists() and not any(run_dir.iterdir()):
        run_dir.rmdir()
    if run_dir.exists():
        raise RunArtifactValidationError(
            f"Target directory {run_dir} appeared concurrently before promotion."
        )

    os.replace(stage_dir, run_dir)
    # Post-promotion verification confirms authoritative manifest is intact at final path
    validate_completed_run_dir(run_dir, resolved_config)
    return summary


def _record_failed_run_marker(run_dir: Path, exc: BaseException) -> None:
    """Write explicit failed-run sibling marker without publishing partial target artifacts."""
    marker = _failed_marker_path_for(run_dir)
    assert_not_protected_path(marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "execution_status": "failed",
        "failed_at_utc": datetime.now(UTC).isoformat(),
        "target_run_dir": str(run_dir),
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }
    _write_text_fsync(marker, json.dumps(payload, indent=2))


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _degree_bucket(deg: int) -> str:
    if deg == 0:
        return "deg_0"
    if deg == 1:
        return "deg_1"
    if deg <= 5:
        return "deg_2_5"
    if deg <= 20:
        return "deg_6_20"
    return "deg_gt_20"


def _compute_degree_stratified(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    degrees: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    buckets = np.array([_degree_bucket(int(d)) for d in degrees])
    for b in ["deg_0", "deg_1", "deg_2_5", "deg_6_20", "deg_gt_20"]:
        m = buckets == b
        n = int(np.sum(m))
        pos = int(np.sum(y_true[m] == 1)) if n > 0 else 0
        ap = (
            float(average_precision_score(y_true[m], y_prob[m]))
            if (n > 0 and 0 < pos < n)
            else None
        )
        rows.append(
            {
                "degree_bucket": b,
                "n_val": n,
                "n_pos": pos,
                "positive_prevalence": float(pos / n) if n > 0 else 0.0,
                "val_ap": ap,
            }
        )
    return rows


def _filter_variants(
    all_variants: tuple[AblationVariant, ...],
    variant_ids: tuple[str, ...] | list[str] | None,
) -> tuple[AblationVariant, ...]:
    if not variant_ids:
        return all_variants
    by_id = {v.variant_id: v for v in all_variants}
    unknown = [vid for vid in variant_ids if vid not in by_id]
    if unknown:
        raise ValueError(f"Unknown variant_id(s): {unknown}. Valid: {list(by_id.keys())}")
    return tuple(by_id[vid] for vid in variant_ids)


# ---------------------------------------------------------------------------
# Task Execution Functions (T4 & A2)
# ---------------------------------------------------------------------------


def run_t4_ablation(
    ds: Any,
    out_root: Path,
    *,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = 200,
    patience: int = 20,
    train_end: int = 29,
    val_end: int = 34,
    variant_ids: tuple[str, ...] | list[str] | None = None,
    data_dir: Path | None = None,
    allow_incomplete_recovery: bool = False,
    preflight_only: bool = False,
) -> dict[str, str]:
    """Execute, preflight, or resume seed-isolated Transaction T4 multi-aggregator runs.

    Returns mapping ``{variant_id: "executed" | "skipped" | "preflight_ok"}``.
    """
    assert_not_protected_path(out_root)
    dataset_prov = collect_dataset_provenance(ds, task="transaction", data_dir=data_dir)
    tx_g = build_tx_homogeneous_graphs(ds, train_end=train_end, val_end=val_end)
    tx_split = build_transaction_split(ds.transactions, train_end=train_end, val_end=val_end)
    sel = select_transaction_feature_set(ds.transactions, "tx_provenance_restricted_18")
    y_all = ds.transactions.y.astype(np.int64, copy=False)
    entity_ids = ds.transactions.tx_ids
    steps = ds.transactions.time_step.astype(np.int64, copy=False)

    perm_idx = np.flatnonzero(steps <= val_end)
    fit_mask_perm = tx_split.train_time[perm_idx]
    prep = preprocess_node_features(
        sel.x[perm_idx],
        feature_names=sel.feature_names,
        fit_mask=fit_mask_perm,
        node_type="transaction",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled = np.zeros_like(sel.x, dtype=np.float32)
    x_scaled[perm_idx] = prep.x
    preprocessed_fp = compute_preprocessed_feature_fingerprint(
        x_scaled,
        feature_names=sel.feature_names,
        row_indices=perm_idx,
        entity_ids=entity_ids,
        fit_mask=fit_mask_perm,
    )

    tr_idx = tx_g.train_node_indices
    va_idx = tx_g.val_node_indices
    m_tr_np = tx_split.train_labeled[tr_idx]
    m_va_np = tx_split.val_labeled[va_idx]
    y_va_np = y_all[va_idx][m_va_np]
    va_entity_ids = entity_ids[va_idx[m_va_np]]
    va_steps = steps[va_idx[m_va_np]]
    va_in_deg = np.bincount(tx_g.val_edge_index_in[1], minlength=len(va_idx))[m_va_np]

    if not preflight_only:
        x_tr = torch.from_numpy(x_scaled[tr_idx]).to(device)
        y_tr = torch.from_numpy(y_all[tr_idx].astype(np.float32)).to(device)
        m_tr = torch.from_numpy(m_tr_np).to(device)
        ei_tr_in = torch.from_numpy(tx_g.train_edge_index_in).to(device)
        ei_tr_out = torch.from_numpy(tx_g.train_edge_index_out).to(device)

        x_va = torch.from_numpy(x_scaled[va_idx]).to(device)
        m_va_t = torch.from_numpy(m_va_np).to(device)
        ei_va_in = torch.from_numpy(tx_g.val_edge_index_in).to(device)
        ei_va_out = torch.from_numpy(tx_g.val_edge_index_out).to(device)

    train_cohort_hash = compute_cohort_sha256(
        entity_ids[tr_idx[m_tr_np]], steps[tr_idx[m_tr_np]], y_all[tr_idx[m_tr_np]]
    )
    val_cohort_hash = compute_cohort_sha256(va_entity_ids, va_steps, y_va_np)
    sw_versions = collect_software_versions()
    env_compat = build_environment_compatibility_signature(sw_versions, device)
    src_fp = collect_source_code_fingerprint()

    selected_variants = _filter_variants(TX_VARIANTS, variant_ids)
    statuses: dict[str, str] = {}

    for v in selected_variants:
        run_dir = build_seed_run_dir(out_root, "transaction_t4", v.variant_id, seed)
        probe_model = build_multi_aggr_graphsage_model(
            sel.x.shape[1],
            aggregators=v.aggregators,
            hidden_dim=v.hidden_dim,
            num_layers=2,
            dropout=0.3,
            activation="relu",
            sum_scaling=v.sum_scaling,
            direction_mode=v.direction_mode,
        )
        n_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)
        del probe_model

        resolved_config = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "seed": int(seed),
            "task": "transaction",
            "variant_id": v.variant_id,
            "label": v.label,
            "group": v.group,
            "direction_mode": v.direction_mode,
            "parameter_count": int(n_params),
            "model_config": {
                "model_implementation": "MultiAggrGraphSAGE",
                "in_channels": int(sel.x.shape[1]),
                "aggregators": list(v.aggregators),
                "sum_scaling": v.sum_scaling,
                "hidden_dim": int(v.hidden_dim),
                "num_layers": 2,
                "dropout": 0.3,
                "activation": "relu",
                "direction_mode": v.direction_mode,
                "bias_init": "zeros",
            },
            "training_config": {
                "optimizer": "Adam",
                "lr": 1e-3,
                "weight_decay": 5e-4,
                "loss": "BCEWithLogitsLoss",
                "grad_clip_max_norm": None,
                "grad_norm_measured_only": True,
                "max_epochs": int(max_epochs),
                "patience": int(patience),
                "checkpoint_selection": "val_ap",
                "threshold_selection": "val_f1",
                "train_window": [1, int(train_end)],
                "val_window": [int(train_end) + 1, int(val_end)],
            },
            "feature_set": {
                "name": "tx_provenance_restricted_18",
                "num_features": int(sel.x.shape[1]),
                "feature_names": list(sel.feature_names),
                "provenance_qualification": "provenance_restricted_NOT_leakage_free_F3_F6",
                "preprocessing": "train_median_imputation_and_train_standard_scaler",
            },
            "preprocessed_features_fingerprint": preprocessed_fp,
            "graph_construction": {
                "graph_policy": "transaction_step_close",
                "train_graph_fingerprint_sha256": tx_g.manifest.get("train_edge_sha256"),
                "val_graph_fingerprint_sha256": tx_g.manifest.get("val_edge_sha256"),
                "cross_step_edges": int(tx_g.manifest.get("cross_step_edges", 0)),
            },
            "prediction_cutoff_policy": "step_close_isolated_partitions",
            "sampling_and_degree_semantics": {
                "train_sampling": "full_batch",
                "val_inference": "exact_full_partition",
                "degree_semantics": "supplied_edge_index_full_partition_degree",
                "sum_scaling_semantics": (
                    "degree_dependent_attenuation_heuristic_ln_deg_plus_2"
                    if v.sum_scaling == "log_deg"
                    else "unscaled_sum_or_non_sum"
                ),
            },
            "train_cohort_sha256": train_cohort_hash,
            "val_cohort_sha256": val_cohort_hash,
            "dataset_identity": dataset_prov,
            "source_code_fingerprint": src_fp,
            "environment_compatibility": env_compat,
            "software_versions": sw_versions,
            "device_requested": str(device),
        }

        # 1. Strictly read-only preliminary inspection (B01 + B02)
        action = inspect_run_dir_state(
            run_dir, resolved_config, allow_incomplete_recovery=allow_incomplete_recovery
        )
        cfg_canon_sha = _sha256_json(_comparable_config(resolved_config))
        if preflight_only:
            print(
                f"CLI_PREFLIGHT_OK task=transaction variant={v.variant_id} seed={seed} "
                f"action={action} params={n_params} layout={dataset_prov['layout']} "
                f"required_files={len(dataset_prov['required_files'])} "
                f"ds_sha={dataset_prov['combined_required_sha256'][:12]} "
                f"feat_sha={preprocessed_fp['values_sha256'][:12]} "
                f"cfg_sha={cfg_canon_sha} "
                f"src_files={src_fp['file_count']} src_sha={src_fp['combined_sha256'][:12]} "
                f"device={env_compat['device_type']} run_dir={run_dir}",
                flush=True,
            )
            statuses[v.variant_id] = "preflight_ok"
            continue

        if action == "skip":
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            print(
                f"SKIP T4/{v.variant_id}/seed_{seed} (verified config+hashes): "
                f"val_ap={s['val_ap']:.6f}",
                flush=True,
            )
            statuses[v.variant_id] = "skipped"
            continue

        # 2. Acquire exclusive lock BEFORE any recovery cleanup or training (B01)
        with _acquire_run_lock(run_dir):
            # 3. Recheck run state while holding the lock
            locked_action = inspect_run_dir_state(
                run_dir, resolved_config, allow_incomplete_recovery=allow_incomplete_recovery
            )
            if locked_action == "skip":
                statuses[v.variant_id] = "skipped"
                continue
            # 4. Perform authorized recovery cleanup ONLY under lock ownership
            if locked_action == "recover_and_run":
                _cleanup_incomplete_markers(run_dir)
            try:
                _seed_all(seed)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                model = build_multi_aggr_graphsage_model(
                    sel.x.shape[1],
                    aggregators=v.aggregators,
                    hidden_dim=v.hidden_dim,
                    num_layers=2,
                    dropout=0.3,
                    activation="relu",
                    sum_scaling=v.sum_scaling,
                    direction_mode=v.direction_mode,
                ).to(device)
                opt = torch.optim.Adam(
                    build_gnn_optimizer_param_groups(model, weight_decay=5e-4), lr=1e-3
                )
                crit = nn.BCEWithLogitsLoss()

                best_ap = -1.0
                best_ep = 0
                best_state = None
                no_imp = 0
                hist = []
                t0 = time.perf_counter()

                for ep in range(1, max_epochs + 1):
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    logits_tr = (
                        model(x_tr, ei_tr_in, edge_index_out=ei_tr_out)
                        if v.direction_mode == "separate"
                        else model(x_tr, ei_tr_in)
                    )
                    loss = crit(logits_tr[m_tr], y_tr[m_tr])
                    loss.backward()
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=float("inf")
                        ).item()
                    )
                    opt.step()

                    model.eval()
                    with torch.inference_mode():
                        logits_va = (
                            model(x_va, ei_va_in, edge_index_out=ei_va_out)
                            if v.direction_mode == "separate"
                            else model(x_va, ei_va_in)
                        )
                        va_probs = (
                            torch.sigmoid(logits_va[m_va_t])
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                    val_ap = float(average_precision_score(y_va_np, va_probs))
                    hist.append(
                        {
                            "epoch": ep,
                            "train_loss": float(loss.item()),
                            "val_ap": val_ap,
                            "grad_norm": grad_norm,
                        }
                    )
                    if val_ap > best_ap:
                        best_ap = val_ap
                        best_ep = ep
                        best_state = {
                            k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                        }
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break

                dur = float(time.perf_counter() - t0)
                peak_cuda = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                    if device.type == "cuda"
                    else 0.0
                )
                assert best_state is not None
                model.load_state_dict(best_state)
                model.eval()
                with torch.inference_mode():
                    best_logits = (
                        model(x_va, ei_va_in, edge_index_out=ei_va_out)
                        if v.direction_mode == "separate"
                        else model(x_va, ei_va_in)
                    )
                    best_probs = (
                        torch.sigmoid(best_logits[m_va_t]).detach().cpu().numpy().astype(np.float64)
                    )

                norms = extract_multi_aggr_contribution_norms(
                    model,
                    x_va,
                    ei_va_in,
                    edge_index_out=ei_va_out if v.direction_mode == "separate" else None,
                    node_mask=m_va_np,
                )
                ref = compute_metrics(y_va_np, best_probs, threshold=0.5, include_ranking=False)[
                    "metrics"
                ]
                sel_thr = select_threshold(y_va_np, best_probs, objective="f1")
                opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
                opt_m = compute_metrics(
                    y_va_np, best_probs, threshold=opt_thr, include_ranking=False
                )["metrics"]
                deg_strat = _compute_degree_stratified(y_va_np, best_probs, va_in_deg)

                pred_df = pd.DataFrame(
                    {
                        "entity_id": va_entity_ids,
                        "cutoff_step": va_steps,
                        "y_true": y_va_np,
                        "y_prob": best_probs,
                        "in_degree": va_in_deg,
                    }
                )
                summary_base = {
                    "task": "transaction",
                    "feature_set": "tx_provenance_restricted_18",
                    "variant_id": v.variant_id,
                    "label": v.label,
                    "group": v.group,
                    "aggregators": list(v.aggregators),
                    "sum_scaling": v.sum_scaling,
                    "hidden_dim": v.hidden_dim,
                    "direction_mode": v.direction_mode,
                    "parameter_count": n_params,
                    "val_ap": float(ref["average_precision"]),
                    "val_roc_auc": float(ref["roc_auc"]),
                    "val_f1_05": float(ref["f1"]),
                    "val_threshold_opt": opt_thr,
                    "val_f1_opt": float(opt_m["f1"]),
                    "val_precision_opt": float(opt_m["precision"])
                    if opt_m["precision"] is not None
                    else None,
                    "val_recall_opt": float(opt_m["recall"])
                    if opt_m["recall"] is not None
                    else None,
                    "val_mcc_opt": float(opt_m["mcc"]) if opt_m["mcc"] is not None else None,
                    "best_epoch": best_ep,
                    "total_epochs": len(hist),
                    "train_duration_sec": dur,
                    "peak_cuda_mb": peak_cuda,
                    "max_grad_norm": max(h["grad_norm"] for h in hist),
                    "branch_norms": norms,
                    "degree_stratified": deg_strat,
                }
                summary = _publish_run_artifacts(
                    run_dir=run_dir,
                    resolved_config=resolved_config,
                    best_state=best_state,
                    hist_df=pd.DataFrame(hist),
                    pred_df=pred_df,
                    summary_base=summary_base,
                )
                statuses[v.variant_id] = "executed"
                print(
                    f"DONE T4/{v.variant_id}/seed_{seed}: params={n_params}, val_ap={summary['val_ap']:.6f}, "
                    f"auc={summary['val_roc_auc']:.4f}, f1_opt={summary['val_f1_opt']:.4f}, "
                    f"best_ep={best_ep}/{len(hist)}, dur={dur:.1f}s",
                    flush=True,
                )
                del model, opt
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                _record_failed_run_marker(run_dir, exc)
                raise

    return statuses


def _eval_a2_exact(
    model: nn.Module,
    x_scaled: np.ndarray,
    node_first_step: np.ndarray,
    val_labeled_mask: np.ndarray,
    proj: Any,
    device: torch.device,
    *,
    return_diagnostics: bool = False,
    train_end: int = 29,
    val_end: int = 34,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]] | None]:
    """Exact per-cutoff validation forward pass for A2 ``MultiAggrGraphSAGE`` models.

    For every validation cutoff ``c in [train_end + 1, val_end]``, materializes strictly
    ``node_first_step <= c`` and ``edge_first_step <= c`` with zero future nodes or edges
    across all layers.
    """
    model.eval()
    val_global_idx = np.flatnonzero(val_labeled_mask)
    val_probs = np.empty(len(val_global_idx), dtype=np.float64)
    val_in_degs = np.empty(len(val_global_idx), dtype=np.int64)
    g2pos = np.full(len(x_scaled), -1, dtype=np.int32)
    g2pos[val_global_idx] = np.arange(len(val_global_idx), dtype=np.int32)

    num_layers = int(getattr(model, "num_layers", 2))
    requires_dir = bool(getattr(model, "requires_directional_edges", False))
    norm_acc: list[list[tuple[int, dict[str, float]]]] = [[] for _ in range(num_layers)]

    with torch.inference_mode():
        for cutoff in range(int(train_end) + 1, int(val_end) + 1):
            step_val = np.flatnonzero(val_labeled_mask & (node_first_step == cutoff))
            if len(step_val) == 0:
                continue
            active = np.flatnonzero(node_first_step <= cutoff).astype(np.int32)
            g2l = np.full(len(x_scaled), -1, dtype=np.int32)
            g2l[active] = np.arange(len(active), dtype=np.int32)

            e_mask = (
                (proj.edge_first_step <= cutoff)
                & (node_first_step[proj.edge_src] <= cutoff)
                & (node_first_step[proj.edge_dst] <= cutoff)
            )
            ls = g2l[proj.edge_src[e_mask]].astype(np.int64)
            ld = g2l[proj.edge_dst[e_mask]].astype(np.int64)
            ei_in = torch.from_numpy(np.vstack([ls, ld])).to(device)
            ei_out = torch.from_numpy(np.vstack([ld, ls])).to(device) if requires_dir else None
            x_t = torch.from_numpy(x_scaled[active]).to(device)

            logits = model(x_t, ei_in, edge_index_out=ei_out) if requires_dir else model(x_t, ei_in)
            loc_targets = g2l[step_val].astype(np.int64)
            probs = (
                torch.sigmoid(logits[torch.from_numpy(loc_targets).to(device)])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            pos = g2pos[step_val]
            val_probs[pos] = probs
            degs_step = np.bincount(ld, minlength=len(active))[loc_targets]
            val_in_degs[pos] = degs_step

            if return_diagnostics:
                target_mask = np.zeros(len(active), dtype=bool)
                target_mask[loc_targets] = True
                step_norms = extract_multi_aggr_contribution_norms(
                    model, x_t, ei_in, edge_index_out=ei_out, node_mask=target_mask
                )
                for l_i, rec in enumerate(step_norms):
                    norm_acc[l_i].append((len(step_val), rec))

            del x_t, ei_in, ei_out, logits

    agg_norms: list[dict[str, float]] | None = None
    if return_diagnostics and norm_acc and norm_acc[0]:
        agg_norms = []
        for l_i in range(num_layers):
            tot_w = sum(w for w, _ in norm_acc[l_i])
            keys = list(norm_acc[l_i][0][1].keys())
            merged = {"layer": float(l_i)}
            for k in keys:
                if k == "layer":
                    continue
                merged[k] = float(sum(w * r[k] for w, r in norm_acc[l_i]) / max(tot_w, 1))
            agg_norms.append(merged)

    return val_global_idx, val_probs, val_in_degs, agg_norms


def run_a2_ablation(
    ds: Any,
    out_root: Path,
    *,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    train_end: int = 29,
    val_end: int = 34,
    variant_ids: tuple[str, ...] | list[str] | None = None,
    data_dir: Path | None = None,
    allow_incomplete_recovery: bool = False,
    preflight_only: bool = False,
) -> dict[str, str]:
    """Execute, preflight, or resume seed-isolated Address A2 multi-aggregator runs.

    Returns mapping ``{variant_id: "executed" | "skipped" | "preflight_ok"}``.
    """
    assert_not_protected_path(out_root)
    dataset_prov = collect_dataset_provenance(ds, task="address", data_dir=data_dir)
    proj = project_timestamped_addr_edges(
        ds, max_time_step=val_end, max_edges_per_tx=None, seed=seed
    )
    addr_split = build_address_split(
        ds.addresses,
        ds.address_time,
        protocol="first_appearance_cohort",
        train_end=train_end,
        val_end=val_end,
    )
    topo = extract_first_appearance_topology_features(ds)
    y_all = ds.addresses.y.astype(np.int64, copy=False)
    y_float = y_all.astype(np.float32)
    node_first = ds.addresses.first_seen_step
    entity_ids = ds.addresses.addresses

    perm_idx = np.flatnonzero(node_first <= val_end)
    fit_mask_perm = addr_split.masks.train_time[perm_idx]
    prep = preprocess_node_features(
        topo.x[perm_idx],
        feature_names=topo.feature_names,
        fit_mask=fit_mask_perm,
        node_type="address",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled = np.zeros_like(topo.x, dtype=np.float32)
    x_scaled[perm_idx] = prep.x
    preprocessed_fp = compute_preprocessed_feature_fingerprint(
        x_scaled,
        feature_names=topo.feature_names,
        row_indices=perm_idx,
        entity_ids=entity_ids,
        fit_mask=fit_mask_perm,
    )

    cutoff_groups = []
    for c in range(1, int(train_end) + 1):
        c_nodes = np.flatnonzero(addr_split.masks.train_labeled & (node_first == c)).astype(
            np.int32
        )
        if len(c_nodes) > 0:
            cutoff_groups.append((c, c_nodes))
    train_global_ref = np.flatnonzero(addr_split.masks.train_labeled)
    val_mask = addr_split.masks.val_labeled
    val_global_ref = np.flatnonzero(val_mask)
    y_va_np = y_all[val_global_ref]

    train_cohort_hash = compute_cohort_sha256(
        entity_ids[train_global_ref], node_first[train_global_ref], y_all[train_global_ref]
    )
    val_cohort_hash = compute_cohort_sha256(
        entity_ids[val_global_ref], node_first[val_global_ref], y_va_np
    )
    sw_versions = collect_software_versions()
    env_compat = build_environment_compatibility_signature(sw_versions, device)
    src_fp = collect_source_code_fingerprint()

    selected_variants = _filter_variants(ADDR_VARIANTS, variant_ids)
    statuses: dict[str, str] = {}

    for v in selected_variants:
        run_dir = build_seed_run_dir(out_root, "address_a2", v.variant_id, seed)
        probe_model = build_multi_aggr_graphsage_model(
            topo.x.shape[1],
            aggregators=v.aggregators,
            hidden_dim=v.hidden_dim,
            num_layers=2,
            dropout=0.3,
            activation="relu",
            sum_scaling=v.sum_scaling,
            direction_mode=v.direction_mode,
        )
        n_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)
        del probe_model

        resolved_config = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "seed": int(seed),
            "task": "address",
            "variant_id": v.variant_id,
            "label": v.label,
            "group": v.group,
            "direction_mode": v.direction_mode,
            "parameter_count": int(n_params),
            "model_config": {
                "model_implementation": "MultiAggrGraphSAGE",
                "in_channels": int(topo.x.shape[1]),
                "aggregators": list(v.aggregators),
                "sum_scaling": v.sum_scaling,
                "hidden_dim": int(v.hidden_dim),
                "num_layers": 2,
                "dropout": 0.3,
                "activation": "relu",
                "direction_mode": v.direction_mode,
                "bias_init": "zeros",
            },
            "training_config": {
                "optimizer": "Adam",
                "lr": 1e-3,
                "weight_decay": 5e-4,
                "loss": "BCEWithLogitsLoss",
                "grad_clip_max_norm": None,
                "grad_norm_measured_only": True,
                "max_epochs": int(max_epochs),
                "patience": int(patience),
                "checkpoint_selection": "val_ap",
                "threshold_selection": "val_f1",
                "train_window": [1, int(train_end)],
                "val_window": [int(train_end) + 1, int(val_end)],
            },
            "feature_set": {
                "name": "address_historical_topology",
                "num_features": int(topo.x.shape[1]),
                "feature_names": list(topo.feature_names),
                "provenance_qualification": (
                    "cutoff_consistent_first_appearance_topology_archival_not_fully_leakage_free"
                ),
                "preprocessing": "train_window_1_to_train_end_median_and_standard_scaler",
            },
            "preprocessed_features_fingerprint": preprocessed_fp,
            "graph_construction": {
                "graph_policy": "timestamped_addr_projection",
                "max_time_step": int(val_end),
                "max_edges_per_tx": None,
                "graph_fingerprint_sha256": proj.manifest["edge_sha256"],
                "effective_unique_directed_edges": int(
                    proj.manifest["effective_unique_directed_edges"]
                ),
            },
            "prediction_cutoff_policy": "first_appearance_cohort_step_close_per_cutoff",
            "sampling_and_degree_semantics": {
                "train_sampling": "k_hop_temporal_csr_cutoff_grouped",
                "batch_size": int(batch_size),
                "fanouts": [int(f) for f in fanouts],
                "val_inference": "exact_full_historical_per_cutoff",
                "degree_semantics": (
                    "supplied_edge_index_degree_sampled_in_train_full_historical_in_val"
                ),
                "sum_scaling_semantics": (
                    "degree_dependent_attenuation_heuristic_ln_deg_plus_2_not_unbiased_sampling_correction"
                    if v.sum_scaling == "log_deg"
                    else "unscaled_sum_or_non_sum"
                ),
            },
            "train_cohort_sha256": train_cohort_hash,
            "val_cohort_sha256": val_cohort_hash,
            "dataset_identity": dataset_prov,
            "source_code_fingerprint": src_fp,
            "environment_compatibility": env_compat,
            "software_versions": sw_versions,
            "device_requested": str(device),
        }

        # 1. Strictly read-only preliminary inspection (B01 + B02)
        action = inspect_run_dir_state(
            run_dir, resolved_config, allow_incomplete_recovery=allow_incomplete_recovery
        )
        cfg_canon_sha = _sha256_json(_comparable_config(resolved_config))
        if preflight_only:
            print(
                f"CLI_PREFLIGHT_OK task=address variant={v.variant_id} seed={seed} "
                f"action={action} params={n_params} layout={dataset_prov['layout']} "
                f"required_files={len(dataset_prov['required_files'])} "
                f"ds_sha={dataset_prov['combined_required_sha256'][:12]} "
                f"feat_sha={preprocessed_fp['values_sha256'][:12]} "
                f"cfg_sha={cfg_canon_sha} "
                f"src_files={src_fp['file_count']} src_sha={src_fp['combined_sha256'][:12]} "
                f"device={env_compat['device_type']} run_dir={run_dir}",
                flush=True,
            )
            statuses[v.variant_id] = "preflight_ok"
            continue

        if action == "skip":
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            print(
                f"SKIP A2/{v.variant_id}/seed_{seed} (verified config+hashes): "
                f"val_ap={s['val_ap']:.6f}",
                flush=True,
            )
            statuses[v.variant_id] = "skipped"
            continue

        # 2. Acquire exclusive lock BEFORE any recovery cleanup or training (B01)
        with _acquire_run_lock(run_dir):
            # 3. Recheck run state while holding the lock
            locked_action = inspect_run_dir_state(
                run_dir, resolved_config, allow_incomplete_recovery=allow_incomplete_recovery
            )
            if locked_action == "skip":
                statuses[v.variant_id] = "skipped"
                continue
            # 4. Perform authorized recovery cleanup ONLY under lock ownership
            if locked_action == "recover_and_run":
                _cleanup_incomplete_markers(run_dir)
            try:
                _seed_all(seed)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                model = build_multi_aggr_graphsage_model(
                    topo.x.shape[1],
                    aggregators=v.aggregators,
                    hidden_dim=v.hidden_dim,
                    num_layers=2,
                    dropout=0.3,
                    activation="relu",
                    sum_scaling=v.sum_scaling,
                    direction_mode=v.direction_mode,
                ).to(device)
                opt = torch.optim.Adam(
                    build_gnn_optimizer_param_groups(model, weight_decay=5e-4), lr=1e-3
                )
                crit = nn.BCEWithLogitsLoss()

                best_ap = -1.0
                best_ep = 0
                best_state = None
                no_imp = 0
                hist = []
                t0 = time.perf_counter()

                for ep in range(1, max_epochs + 1):
                    model.train()
                    rng_ep = np.random.default_rng(seed * 10007 + ep)
                    batches = []
                    for c, c_nodes in cutoff_groups:
                        perm_c = c_nodes[rng_ep.permutation(len(c_nodes))]
                        for s_i in range(0, len(perm_c), batch_size):
                            batches.append((c, perm_c[s_i : s_i + batch_size]))
                    b_ord = rng_ep.permutation(len(batches))

                    ep_loss_sum = 0.0
                    ep_cnt = 0
                    ep_max_gnorm = 0.0
                    for b_i in b_ord.tolist():
                        c, b_seeds = batches[b_i]
                        sub = sample_k_hop_temporal_subgraph(
                            seed_targets=b_seeds,
                            cutoff=c,
                            csr_in=proj.csr_in,
                            csr_out=proj.csr_out if v.direction_mode == "separate" else None,
                            fanouts=fanouts,
                            seed=seed,
                            epoch=ep,
                        )
                        x_b = torch.from_numpy(x_scaled[sub.global_node_ids]).to(device)
                        y_b = torch.from_numpy(y_float[b_seeds]).to(device)
                        ei_b = torch.from_numpy(sub.edge_index_in).to(device)
                        ei_b_out = (
                            torch.from_numpy(sub.edge_index_out).to(device)
                            if (v.direction_mode == "separate" and sub.edge_index_out is not None)
                            else None
                        )

                        opt.zero_grad(set_to_none=True)
                        logits_b = (
                            model(x_b, ei_b, edge_index_out=ei_b_out)
                            if v.direction_mode == "separate"
                            else model(x_b, ei_b)
                        )
                        loss = crit(logits_b[: sub.num_seed_targets], y_b)
                        loss.backward()
                        gn = float(
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), max_norm=float("inf")
                            ).item()
                        )
                        ep_max_gnorm = max(ep_max_gnorm, gn)
                        opt.step()
                        ep_loss_sum += float(loss.item()) * sub.num_seed_targets
                        ep_cnt += sub.num_seed_targets

                    _, va_probs, _, _ = _eval_a2_exact(
                        model,
                        x_scaled,
                        node_first,
                        val_mask,
                        proj,
                        device,
                        return_diagnostics=False,
                        train_end=train_end,
                        val_end=val_end,
                    )
                    val_ap = float(average_precision_score(y_va_np, va_probs))
                    hist.append(
                        {
                            "epoch": ep,
                            "train_loss": ep_loss_sum / max(ep_cnt, 1),
                            "val_ap": val_ap,
                            "max_grad_norm": ep_max_gnorm,
                        }
                    )
                    if val_ap > best_ap:
                        best_ap = val_ap
                        best_ep = ep
                        best_state = {
                            k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                        }
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break

                dur = float(time.perf_counter() - t0)
                peak_cuda = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                    if device.type == "cuda"
                    else 0.0
                )
                assert best_state is not None
                model.load_state_dict(best_state)
                val_gidx, best_probs, va_degs, norms = _eval_a2_exact(
                    model,
                    x_scaled,
                    node_first,
                    val_mask,
                    proj,
                    device,
                    return_diagnostics=True,
                    train_end=train_end,
                    val_end=val_end,
                )

                ref = compute_metrics(y_va_np, best_probs, threshold=0.5, include_ranking=False)[
                    "metrics"
                ]
                sel_thr = select_threshold(y_va_np, best_probs, objective="f1")
                opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
                opt_m = compute_metrics(
                    y_va_np, best_probs, threshold=opt_thr, include_ranking=False
                )["metrics"]
                deg_strat = _compute_degree_stratified(y_va_np, best_probs, va_degs)

                pred_df = pd.DataFrame(
                    {
                        "entity_id": entity_ids[val_gidx],
                        "cutoff_step": node_first[val_gidx],
                        "y_true": y_va_np,
                        "y_prob": best_probs,
                        "in_degree": va_degs,
                    }
                )
                summary_base = {
                    "task": "address",
                    "feature_set": "address_historical_topology",
                    "variant_id": v.variant_id,
                    "label": v.label,
                    "group": v.group,
                    "aggregators": list(v.aggregators),
                    "sum_scaling": v.sum_scaling,
                    "hidden_dim": v.hidden_dim,
                    "direction_mode": v.direction_mode,
                    "parameter_count": n_params,
                    "val_ap": float(ref["average_precision"]),
                    "val_roc_auc": float(ref["roc_auc"]),
                    "val_f1_05": float(ref["f1"]),
                    "val_threshold_opt": opt_thr,
                    "val_f1_opt": float(opt_m["f1"]),
                    "val_precision_opt": float(opt_m["precision"])
                    if opt_m["precision"] is not None
                    else None,
                    "val_recall_opt": float(opt_m["recall"])
                    if opt_m["recall"] is not None
                    else None,
                    "val_mcc_opt": float(opt_m["mcc"]) if opt_m["mcc"] is not None else None,
                    "best_epoch": best_ep,
                    "total_epochs": len(hist),
                    "train_duration_sec": dur,
                    "peak_cuda_mb": peak_cuda,
                    "max_grad_norm": max(h["max_grad_norm"] for h in hist),
                    "branch_norms": norms,
                    "degree_stratified": deg_strat,
                }
                summary = _publish_run_artifacts(
                    run_dir=run_dir,
                    resolved_config=resolved_config,
                    best_state=best_state,
                    hist_df=pd.DataFrame(hist),
                    pred_df=pred_df,
                    summary_base=summary_base,
                )
                statuses[v.variant_id] = "executed"
                print(
                    f"DONE A2/{v.variant_id}/seed_{seed}: params={n_params}, val_ap={summary['val_ap']:.6f}, "
                    f"auc={summary['val_roc_auc']:.4f}, f1_opt={summary['val_f1_opt']:.4f}, "
                    f"best_ep={best_ep}/{len(hist)}, dur={dur:.1f}s, cuda={peak_cuda:.1f}MB",
                    flush=True,
                )
                del model, opt
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                _record_failed_run_marker(run_dir, exc)
                raise

    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hardened Seed-Isolated Multi-Aggregator [SUM, MEAN, MAX] Runner CLI"
    )
    parser.add_argument("--task", choices=["transaction", "address", "all"], required=True)
    parser.add_argument("--permission-basis-doc", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        type=str,
        default=None,
        help="Optional comma-separated subset of variant IDs to run.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_CONFIRMATION_ROOT,
        help=(
            "Output root for seed-isolated runs (default: "
            "experiments/elliptic_pp/gnn/multi_aggr_confirmation; protected namespaces are rejected)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override path to Elliptic++ raw CSV directory (supports flat or nested layout).",
    )
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--train-end", type=int, default=29)
    parser.add_argument("--val-end", type=int, default=34)
    parser.add_argument(
        "--recover-incomplete",
        action="store_true",
        help="Safely remove prior .failed.json / .staging.* markers before retrying an incomplete run.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Validate permissions, output path protection, dataset source hashes, source dependency "
            "closure, and run-directory state without launching training or writing artifacts."
        ),
    )
    args = parser.parse_args(argv)

    if not args.permission_basis_doc.is_file():
        print("BLOCKED: Valid --permission-basis-doc is required.", file=sys.stderr)
        return 2

    try:
        assert_not_protected_path(args.output_root)
    except ProtectedPathError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    variant_ids = (
        [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None
    )
    device = torch.device(args.device)
    loader = EllipticPlusPlusLoader(data_dir=args.data_dir)
    if not loader.data_dir.is_dir():
        print(f"BLOCKED: Dataset directory does not exist: {loader.data_dir}", file=sys.stderr)
        return 2

    # Unified preflight & execution path (B02): both load the exact shared dataset,
    # resolve full configurations/fingerprints, and run completed-run compatibility checks.
    ds = loader.load(load_addr_addr=False)

    if args.task in {"transaction", "all"}:
        run_t4_ablation(
            ds,
            args.output_root,
            device=device,
            seed=args.seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            train_end=args.train_end,
            val_end=args.val_end,
            variant_ids=variant_ids,
            data_dir=loader.data_dir,
            allow_incomplete_recovery=args.recover_incomplete,
            preflight_only=args.preflight_only,
        )
    if args.task in {"address", "all"}:
        run_a2_ablation(
            ds,
            args.output_root,
            device=device,
            seed=args.seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            train_end=args.train_end,
            val_end=args.val_end,
            variant_ids=variant_ids,
            data_dir=loader.data_dir,
            allow_incomplete_recovery=args.recover_incomplete,
            preflight_only=args.preflight_only,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
