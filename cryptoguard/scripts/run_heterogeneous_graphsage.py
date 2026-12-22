"""Milestone 4.4.1 — Heterogeneous GraphSAGE Audit, CUDA Preflight, and Resumable Runner.

Supports:
- ``--task {transaction,address,all}``
- ``--mode {audit,preflight,run}``
- ``--config`` (default ``configs/gnn/hetero_graphsage.yaml``)
- ``--seed``, ``--device``, ``--hidden-dim``, ``--num-layers``, ``--max-epochs``,
  ``--patience``, ``--batch-size``, ``--fanouts``, ``--fanout-policy``, ``--temporal-mode``

Guarantees:
- Archival Track B development benchmark with explicit temporal cutoff controls.
- Held-out ``steps 35..49`` are strictly excluded from all experimental graph construction,
  preprocessing, sampling, training, checkpoint selection, and validation evaluation
  (explicitly distinguishing physical CSV loading by the shared ``EllipticPlusPlusLoader``).
- Excludes untimestamped ``AddrAddr_edgelist.csv`` unconditionally from temporal graphs.
- ``--mode preflight`` performs ZERO optimizer updates, verifies weights remain byte-for-byte
  unmodified, and NEVER writes inside ``--output-root``.
- ``--mode run`` enforces protected-path guards, exclusive sibling locking (``O_CREAT|O_EXCL``),
  lock-first incomplete-run recovery, atomic staging/publication, full SHA-256 provenance,
  and strict configuration-aware resumability.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.data.elliptic_pp.feature_sets import (
    UNRESOLVED_LOCAL_TX_INDICES_1BASED,
    select_transaction_feature_set,
)
from cryptoguard.data.elliptic_pp.heterogeneous_graphs import (
    ALL_HETERO_RELATIONS,
    PROJECTED_ADDR_RELATIONS,
    SUPPORTED_FANOUT_POLICIES,
    SUPPORTED_TEMPORAL_MODES,
    FanoutPolicy,
    HeteroTemporalGraphStore,
    SampledHeteroSubgraph,
    TemporalMode,
    build_hetero_temporal_graph_store,
    prebuild_exact_hetero_val_subgraphs,
    sample_k_hop_hetero_subgraph,
)
from cryptoguard.data.elliptic_pp.historical_topology import (
    extract_historical_topology_features,
)
from cryptoguard.data.elliptic_pp.loader import EllipticPlusPlusDataset, EllipticPlusPlusLoader
from cryptoguard.data.elliptic_pp.schema import (
    ADDR_ADDR_EDGELIST_FILE,
    ADDR_TX_EDGELIST_FILE,
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    TX_ADDR_EDGELIST_FILE,
    TX_CLASSES_FILE,
    TX_EDGELIST_FILE,
    TX_FEATURES_FILE,
    WALLETS_CLASSES_FILE,
    WALLETS_COMBINED_FILE,
    WALLETS_FEATURES_FILE,
    EdgeType,
    NodeType,
)
from cryptoguard.data.elliptic_pp.splits import (
    build_address_split,
    build_transaction_split,
    preprocess_node_features,
)
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.models.gnn.hetero_graphsage import (
    BIPARTITE_RELATIONS,
    REL_ADDR_REV_OUTPUT_TO_TX,
    REL_TX_REV_INPUT_TO_ADDR,
    TX_ONLY_RELATIONS,
    HeteroGraphSAGENodeClassifier,
    build_hetero_graphsage_model,
    measure_loss_connected_parameters,
)

SCHEMA_VERSION = "4.4.1-hetero-graphsage-1.0"
DEFAULT_CONFIG_PATH = ROOT / "configs" / "gnn" / "hetero_graphsage.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments" / "elliptic_pp" / "gnn" / "hetero_graphsage"
DEFAULT_REPORT_DIR = ROOT / "reports" / "milestone_4_4_1"
DEFAULT_PERMISSION_DOC = ROOT / "docs" / "permissions" / "elliptic_pp_permission.md"

T4_LOCAL_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"Local_feature_{i}" for i in range(1, 22) if i not in UNRESOLVED_LOCAL_TX_INDICES_1BASED
)

PROTECTED_ROOTS: tuple[Path, ...] = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_encoding",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_confirmation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_ablation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_confirmation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "transaction",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "address",
    ROOT / "experiments" / "elliptic_pp" / "tabular",
    ROOT / "experiments" / "gnn",
    ROOT / "experiments" / "tabular",
)

SOURCE_CLOSURE_FILES: tuple[str, ...] = (
    "configs/gnn/hetero_graphsage.yaml",
    "scripts/run_heterogeneous_graphsage.py",
    "src/cryptoguard/data/elliptic_pp/feature_sets.py",
    "src/cryptoguard/data/elliptic_pp/heterogeneous_graphs.py",
    "src/cryptoguard/data/elliptic_pp/historical_topology.py",
    "src/cryptoguard/data/elliptic_pp/homogeneous_graphs.py",
    "src/cryptoguard/data/elliptic_pp/indexing.py",
    "src/cryptoguard/data/elliptic_pp/loader.py",
    "src/cryptoguard/data/elliptic_pp/schema.py",
    "src/cryptoguard/data/elliptic_pp/splits.py",
    "src/cryptoguard/data/elliptic_pp/validation.py",
    "src/cryptoguard/data/scaling.py",
    "src/cryptoguard/evaluation/metrics.py",
    "src/cryptoguard/evaluation/thresholding.py",
    "src/cryptoguard/models/gnn/hetero_graphsage.py",
)

AuxFeatureMode = Literal["none", "real", "constant_ones"]
TaskName = Literal["transaction", "address"]

REQUIRED_RUN_ARTIFACTS: tuple[str, ...] = (
    "config.json",
    "summary.json",
    "model_best.pt",
    "validation_predictions.csv",
    "training_history.csv",
    "artifact_manifest.json",
)


class RunArtifactValidationError(ValueError):
    """Raised when an existing seed directory contains incomplete or incompatible artifacts."""


class ConcurrentRunError(RunArtifactValidationError):
    """Raised when another writer currently holds the exclusive lock for a run."""


class ProtectedPathError(ValueError):
    """Raised when an output path targets a protected historical experiment namespace."""


@dataclass(frozen=True)
class HeteroVariantSpec:
    """Explicit Milestone 4.4.1 experiment variant specification."""

    variant_id: str
    short_code: str
    task: TaskName
    label: str
    relations: tuple[EdgeType, ...]
    auxiliary_feature_mode: AuxFeatureMode
    pilot_recommended: bool
    control_role: str

    @property
    def uses_projected_control(self) -> bool:
        return any(r in PROJECTED_ADDR_RELATIONS for r in self.relations)


DEFAULT_VARIANTS: tuple[HeteroVariantSpec, ...] = (
    HeteroVariantSpec(
        variant_id="HTX_T0_tx_only",
        short_code="T0",
        task="transaction",
        label="HTX-T0: Tx-Only Directional GraphSAGE Control",
        relations=TX_ONLY_RELATIONS,
        auxiliary_feature_mode="none",
        pilot_recommended=True,
        control_role="Transaction-only directional baseline under unified hetero architecture & protocol",
    ),
    HeteroVariantSpec(
        variant_id="HTX_T1_bipartite",
        short_code="T1",
        task="transaction",
        label="HTX-T1: Bipartite Tx-Addr GraphSAGE (no tx-tx)",
        relations=BIPARTITE_RELATIONS,
        auxiliary_feature_mode="real",
        pilot_recommended=True,
        control_role="Tests bipartite tx-address message passing without direct tx-tx edges (RQ1, RQ3)",
    ),
    HeteroVariantSpec(
        variant_id="HTX_T1c_bipartite_const_addr",
        short_code="T1c",
        task="transaction",
        label="HTX-T1c: Bipartite Tx-Addr (constant 19d addr features)",
        relations=BIPARTITE_RELATIONS,
        auxiliary_feature_mode="constant_ones",
        pilot_recommended=False,
        control_role="Separates bipartite structural connectivity from A2 address attribute signal (RQ1)",
    ),
    HeteroVariantSpec(
        variant_id="HTX_T2_full_hetero",
        short_code="T2",
        task="transaction",
        label="HTX-T2: Full 6-Relation Heterogeneous GraphSAGE",
        relations=ALL_HETERO_RELATIONS,
        auxiliary_feature_mode="real",
        pilot_recommended=True,
        control_role="Tests combining direct tx-tx spend edges with bipartite tx-address structure (RQ1, RQ4)",
    ),
    HeteroVariantSpec(
        variant_id="HTX_T2c_full_const_addr",
        short_code="T2c",
        task="transaction",
        label="HTX-T2c: Full 6-Relation Hetero (constant 19d addr features)",
        relations=ALL_HETERO_RELATIONS,
        auxiliary_feature_mode="constant_ones",
        pilot_recommended=True,
        control_role="Separates full hetero graph topology from A2 address feature contribution (RQ1)",
    ),
    HeteroVariantSpec(
        variant_id="HADDR_A0_proj_only",
        short_code="A0",
        task="address",
        label="HADDR-A0: Projected Addr-Addr Directional Control",
        relations=PROJECTED_ADDR_RELATIONS,
        auxiliary_feature_mode="none",
        pilot_recommended=True,
        control_role="Timestamped projected address-address directional baseline under compatible hetero protocol (RQ2, RQ3)",
    ),
    HeteroVariantSpec(
        variant_id="HADDR_A1_bipartite",
        short_code="A1",
        task="address",
        label="HADDR-A1: Bipartite Tx-Addr GraphSAGE (A2 + T4)",
        relations=BIPARTITE_RELATIONS,
        auxiliary_feature_mode="real",
        pilot_recommended=True,
        control_role="Tests original bipartite tx-address message passing with T4 tx features (RQ2, RQ3)",
    ),
    HeteroVariantSpec(
        variant_id="HADDR_A1c_bipartite_const_tx",
        short_code="A1c",
        task="address",
        label="HADDR-A1c: Topology-Only Bipartite (constant 18d tx features)",
        relations=BIPARTITE_RELATIONS,
        auxiliary_feature_mode="constant_ones",
        pilot_recommended=True,
        control_role="Isolates bipartite graph structure without introducing T4 transaction provenance into A2 (RQ2, RQ3)",
    ),
    HeteroVariantSpec(
        variant_id="HADDR_A2_full_hetero",
        short_code="A2",
        task="address",
        label="HADDR-A2: Full 6-Relation Heterogeneous GraphSAGE (A2 + T4)",
        relations=ALL_HETERO_RELATIONS,
        auxiliary_feature_mode="real",
        pilot_recommended=True,
        control_role="Tests adding direct tx-tx context in Layer 0 to bipartite address classification (RQ2, RQ4)",
    ),
    HeteroVariantSpec(
        variant_id="HADDR_A2c_full_const_tx",
        short_code="A2c",
        task="address",
        label="HADDR-A2c: Full 6-Relation Hetero (constant 18d tx features)",
        relations=ALL_HETERO_RELATIONS,
        auxiliary_feature_mode="constant_ones",
        pilot_recommended=False,
        control_role="Isolates full 6-relation topology without introducing T4 transaction attributes into A2 (RQ2)",
    ),
)

VARIANT_BY_ID: dict[str, HeteroVariantSpec] = {v.variant_id: v for v in DEFAULT_VARIANTS}


# ---------------------------------------------------------------------------
# Hashing, Provenance, Locking, and Path Guards
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode("utf-8"))
    h.update(str(c.dtype).encode("utf-8"))
    h.update(c.tobytes())
    return h.hexdigest()


def _compute_cohort_id_sha256(entity_ids: np.ndarray, y: np.ndarray) -> str:
    """Matches Milestone 4.3.2 cohort SHA-256 formula for exact cross-milestone verification."""
    return _canonical_json_sha256(
        {
            "n": len(entity_ids),
            "ids_sha": _array_sha256(np.asarray([str(x) for x in entity_ids], dtype="U64")),
            "y_sha": _array_sha256(np.asarray(y, dtype=np.int8)),
        }
    )


def _compute_tuple_cohort_sha256(
    entity_ids: np.ndarray,
    steps: np.ndarray,
    labels: np.ndarray,
) -> str:
    """Matches Milestone 4.3.1 ordered ``(entity_id, step, y)`` SHA-256."""
    h = hashlib.sha256()
    for eid, st, lbl in zip(entity_ids, steps, labels, strict=True):
        h.update(f"{eid}|{int(st)}|{int(lbl)}\n".encode())
    return h.hexdigest()


def _model_weights_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def _peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _current_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_not_protected(path: Path) -> None:
    """Reject any target path equal to or descending from a protected experiment namespace."""
    norm_target = os.path.normcase(str(path.resolve()))
    for prot in PROTECTED_ROOTS:
        norm_prot = os.path.normcase(str(prot.resolve()))
        if norm_target == norm_prot or norm_target.startswith(norm_prot + os.sep):
            raise ProtectedPathError(
                f"Refusing to write inside protected experiment namespace: {path} (matches {prot})."
            )


def collect_source_fingerprint() -> dict[str, Any]:
    """Deterministic SHA-256 fingerprint of the complete Milestone 4.4.1 production closure."""
    file_hashes: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(SOURCE_CLOSURE_FILES):
        fp = ROOT / rel
        if fp.is_file():
            fh = _sha256_file(fp)
            file_hashes[rel] = fh
            h.update(f"{rel}:{fh}\n".encode())
    return {
        "file_count": len(file_hashes),
        "combined_sha256": h.hexdigest(),
        "files": file_hashes,
    }


def collect_software_and_hardware_info(device: torch.device) -> dict[str, Any]:
    """Record software versions and CPU/GPU hardware metadata."""
    hw: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "requested_device": str(device),
    }
    try:
        import psutil  # type: ignore[import-not-found]

        hw["total_ram_gb"] = round(float(psutil.virtual_memory().total / (1024**3)), 2)
    except (ImportError, OSError):
        hw["total_ram_gb"] = None

    if torch.cuda.is_available():
        idx = device.index if device.type == "cuda" and device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        hw["cuda_device_name"] = props.name
        hw["cuda_total_vram_gb"] = round(float(props.total_memory / (1024**3)), 2)
        hw["cuda_version"] = torch.version.cuda

    return {
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "hardware": hw,
    }


def verify_permission_basis(permission_doc: Path) -> dict[str, Any]:
    """Verify academic research permission documentation exists before real-data execution."""
    if not permission_doc.is_file() or permission_doc.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing or empty Elliptic++ permission documentation: {permission_doc}. "
            "Confirm documented academic research permission before executing real-data work."
        )
    return {
        "permission_doc": str(permission_doc.relative_to(ROOT))
        if permission_doc.is_relative_to(ROOT)
        else str(permission_doc),
        "permission_doc_sha256": _sha256_file(permission_doc),
        "verified": True,
    }


class ExclusiveRunLock:
    """Exclusive sibling lockfile using atomic ``O_CREAT | O_EXCL`` creation."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.lock_path = run_dir.parent / f".{run_dir.name}.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            payload = json.dumps(
                {
                    "pid": os.getpid(),
                    "acquired_utc": datetime.now(UTC).isoformat(),
                    "run_dir": self.run_dir.name,
                }
            ).encode("utf-8")
            os.write(self._fd, payload)
        except FileExistsError as exc:
            raise ConcurrentRunError(
                f"Active exclusive lock exists at {self.lock_path}; refusing concurrent write."
            ) from exc

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        if self.lock_path.exists():
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping in YAML config {config_path}, got {type(raw)}.")
    return raw


def parse_variants_from_config(cfg: dict[str, Any]) -> dict[str, HeteroVariantSpec]:
    """Parse variant registry from YAML (falling back to ``DEFAULT_VARIANTS``)."""
    v_section = cfg.get("variants")
    if not isinstance(v_section, dict):
        return dict(VARIANT_BY_ID)
    out: dict[str, HeteroVariantSpec] = {}
    for task_key in ("transaction", "address"):
        task_typed: TaskName = task_key  # type: ignore[assignment]
        for item in v_section.get(task_key, []):
            rels = tuple((str(r[0]), str(r[1]), str(r[2])) for r in item["relations"])
            spec = HeteroVariantSpec(
                variant_id=str(item["variant_id"]),
                short_code=str(item["short_code"]),
                task=task_typed,
                label=str(item["label"]),
                relations=rels,  # type: ignore[arg-type]
                auxiliary_feature_mode=item["auxiliary_feature_mode"],
                pilot_recommended=bool(item.get("pilot_recommended", False)),
                control_role=str(item.get("control_role", "")),
            )
            out[spec.variant_id] = spec
    return out


# ---------------------------------------------------------------------------
# Lightweight Real / Synthetic Data Preparation
# ---------------------------------------------------------------------------


def collect_dataset_raw_fingerprints(data_dir: Path) -> dict[str, Any]:
    """Fingerprint Elliptic++ CSV files on disk without loading excluded ``AddrAddr`` into RAM."""
    loader = EllipticPlusPlusLoader(data_dir=data_dir)
    specs = [
        ("tx_features", TX_FEATURES_FILE, "Transactions Dataset", True),
        ("tx_classes", TX_CLASSES_FILE, "Transactions Dataset", True),
        ("tx_edgelist", TX_EDGELIST_FILE, "Transactions Dataset", True),
        ("wallets_features", WALLETS_FEATURES_FILE, "Actors Dataset", True),
        ("wallets_classes", WALLETS_CLASSES_FILE, "Actors Dataset", True),
        ("wallets_combined", WALLETS_COMBINED_FILE, "Actors Dataset", False),
        ("addr_tx_edgelist", ADDR_TX_EDGELIST_FILE, "Actors Dataset", True),
        ("tx_addr_edgelist", TX_ADDR_EDGELIST_FILE, "Actors Dataset", True),
        ("addr_addr_edgelist_excluded", ADDR_ADDR_EDGELIST_FILE, "Actors Dataset", False),
    ]
    files_meta: dict[str, Any] = {}
    h_all = hashlib.sha256()
    for key, fname, subdir, used_in_load in specs:
        p = loader._resolve_file(fname, subdir_hint=subdir)
        if p.is_file():
            sha = _sha256_file(p)
            files_meta[key] = {
                "filename": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha,
                "loaded_by_hetero_pipeline": used_in_load,
                "excluded_from_temporal_graph": key == "addr_addr_edgelist_excluded",
            }
            if used_in_load:
                h_all.update(f"{key}:{sha}\n".encode())
    return {
        "required_file_count": sum(
            1 for v in files_meta.values() if v["loaded_by_hetero_pipeline"]
        ),
        "combined_required_sha256": h_all.hexdigest(),
        "files": files_meta,
    }


def load_lightweight_elliptic_pp(
    data_dir: Path | None = None,
) -> tuple[EllipticPlusPlusDataset, dict[str, Any], float]:
    """Load Elliptic++ with ONLY the 18 T4 tx columns and 0 static wallet columns (skipping AddrAddr)."""
    t0 = time.perf_counter()
    loader = EllipticPlusPlusLoader(data_dir=data_dir)
    feat_path = loader._resolve_file(TX_FEATURES_FILE, subdir_hint="Transactions Dataset")
    header_cols = pd.read_csv(feat_path, nrows=0).columns.tolist()
    tx_cols: list[str] | None = (
        list(T4_LOCAL_FEATURE_COLUMNS)
        if all(c in header_cols for c in T4_LOCAL_FEATURE_COLUMNS)
        else None
    )
    ds = loader.load(
        load_addr_addr=False,
        strict_endpoints=False,
        tx_feature_columns=tx_cols,
        addr_feature_columns=[],
    )
    load_sec = float(time.perf_counter() - t0)
    raw_fps = collect_dataset_raw_fingerprints(loader.data_dir)
    return ds, raw_fps, load_sec


@dataclass
class PreparedHeteroContext:
    """Compact prepared tensors, splits, preprocessing metadata, and sparse temporal graph store."""

    store: HeteroTemporalGraphStore
    tx_ids: np.ndarray
    addr_ids: np.ndarray
    tx_steps: np.ndarray
    addr_first_step: np.ndarray
    y_tx: np.ndarray
    y_addr: np.ndarray
    tx_train_labeled: np.ndarray
    tx_val_labeled: np.ndarray
    tx_test_labeled_count: int  # inventory count ONLY; never accessed in experiments
    addr_train_labeled: np.ndarray
    addr_val_labeled: np.ndarray
    addr_test_labeled_count: int  # inventory count ONLY; never accessed in experiments
    tx_permitted_mask: np.ndarray
    addr_permitted_mask: np.ndarray
    x_tx_scaled: np.ndarray  # float32 (N_tx, 18), 0.0 on held-out
    x_addr_scaled: np.ndarray  # float32 (N_addr, 19), 0.0 on held-out
    x_tx_const_ones: np.ndarray  # float32 (N_tx, 18), 1.0 on permitted, 0.0 on held-out
    x_addr_const_ones: np.ndarray  # float32 (N_addr, 19), 1.0 on permitted, 0.0 on held-out
    tx_feature_names: tuple[str, ...]
    addr_feature_names: tuple[str, ...]
    tx_scaler: TrainOnlyStandardScaler
    addr_scaler: TrainOnlyStandardScaler
    tx_prep_meta: dict[str, Any]
    addr_prep_meta: dict[str, Any]
    cohorts: dict[str, Any]
    dataset_fingerprints: dict[str, Any]
    load_duration_sec: float
    prep_duration_sec: float
    train_end: int
    val_end: int
    test_end: int
    raw_tx_total: int
    raw_addr_total: int

    def x_dict_for_variant(self, spec: HeteroVariantSpec) -> dict[NodeType, np.ndarray]:
        """Return node feature matrices for ``spec`` respecting constant-auxiliary controls."""
        x_tx = self.x_tx_scaled
        x_addr = self.x_addr_scaled
        if spec.auxiliary_feature_mode == "constant_ones":
            if spec.task == "transaction":
                x_addr = self.x_addr_const_ones
            else:
                x_tx = self.x_tx_const_ones
        return {"transaction": x_tx, "address": x_addr}

    def in_channels_by_type(self) -> dict[NodeType, int]:
        return {
            "transaction": int(self.x_tx_scaled.shape[1]),
            "address": int(self.x_addr_scaled.shape[1]),
        }


def prepare_hetero_context(
    *,
    dataset_override: EllipticPlusPlusDataset | None = None,
    data_dir: Path | None = None,
    train_end: int = 29,
    val_end: int = 34,
    test_end: int = 49,
    include_projected_addr_control: bool = True,
    projection_seed: int = 42,
) -> PreparedHeteroContext:
    """Build compact train-only preprocessed features and single-copy temporal hetero CSR store."""
    if dataset_override is not None:
        ds = dataset_override
        raw_fps = {
            "required_file_count": 0,
            "combined_required_sha256": "synthetic_in_memory_dataset",
            "files": {},
        }
        load_sec = 0.0
    else:
        ds, raw_fps, load_sec = load_lightweight_elliptic_pp(data_dir=data_dir)

    t_prep0 = time.perf_counter()
    tx = ds.transactions
    addr = ds.addresses
    eff_test_end = max(test_end, val_end + 1)

    tx_split = build_transaction_split(
        tx, train_end=train_end, val_end=val_end, test_end=eff_test_end
    )
    addr_split = build_address_split(
        addr,
        ds.address_time,
        protocol="first_appearance_cohort",
        train_end=train_end,
        val_end=val_end,
        test_end=eff_test_end,
    )

    tx_steps = tx.time_step.astype(np.int16, copy=True)
    addr_first = addr.first_seen_step.astype(np.int16, copy=True)
    tx_permitted = (tx_steps >= 1) & (tx_steps <= val_end)
    addr_permitted = (addr_first >= 1) & (addr_first <= val_end)
    tx_perm_idx = np.flatnonzero(tx_permitted).astype(np.int32)
    addr_perm_idx = np.flatnonzero(addr_permitted).astype(np.int32)

    # 1. T4 Transaction features (18d), fit strictly on train steps 1..train_end
    tx_sel = select_transaction_feature_set(tx, "tx_provenance_restricted_18")
    tx_prep = preprocess_node_features(
        tx_sel.x[tx_perm_idx],
        feature_names=tx_sel.feature_names,
        fit_mask=tx_split.train_time[tx_perm_idx],
        node_type="transaction",
        scale=True,
        missing_strategy="train_median",
    )
    assert tx_prep.scaler is not None
    x_tx_scaled = np.zeros((tx.num_nodes, len(tx_sel.feature_names)), dtype=np.float32)
    x_tx_scaled[tx_perm_idx] = tx_prep.x
    x_tx_const = np.zeros((tx.num_nodes, len(tx_sel.feature_names)), dtype=np.float32)
    x_tx_const[tx_perm_idx] = 1.0

    tx_scaler_sha = hashlib.sha256(
        np.ascontiguousarray(tx_prep.scaler.mean_, dtype=np.float64).tobytes()
        + np.ascontiguousarray(tx_prep.scaler.scale_, dtype=np.float64).tobytes()
    ).hexdigest()
    tx_prep_meta = {
        "feature_set": tx_sel.feature_set_name,
        "provenance_status": tx_sel.provenance_status,
        "feature_names": list(tx_sel.feature_names),
        "dim": len(tx_sel.feature_names),
        "fit_sample_count": int(tx_prep.fit_sample_count),
        "scaled": bool(tx_prep.scaled),
        "missing_strategy": tx_prep.missing_strategy,
        "imputed_columns": dict(tx_prep.imputed_columns),
        "constant_columns_in_fit": list(tx_prep.constant_columns_in_fit),
        "scaler_sha256": tx_scaler_sha,
        "preprocessed_permitted_sha256": _array_sha256(tx_prep.x),
    }

    # 2. A2 Address historical topology features (19d), strictly <= first_seen_step for <= val_end ONLY
    topo = extract_historical_topology_features(
        addr_tx=ds.relations[REL_ADDR_INPUT_TO_TX],
        tx_addr=ds.relations[REL_TX_OUTPUT_TO_ADDR],
        num_addresses=addr.num_nodes,
        target_addr_indices=addr_perm_idx,
        target_cutoffs=addr_first[addr_perm_idx],
        cutoff_policy="first_appearance_step_close",
    )
    addr_prep = preprocess_node_features(
        topo.x,
        feature_names=topo.feature_names,
        fit_mask=addr_split.masks.train_time[addr_perm_idx],
        node_type="address",
        scale=True,
        missing_strategy="train_median",
    )
    assert addr_prep.scaler is not None
    x_addr_scaled = np.zeros((addr.num_nodes, len(topo.feature_names)), dtype=np.float32)
    x_addr_scaled[addr_perm_idx] = addr_prep.x
    x_addr_const = np.zeros((addr.num_nodes, len(topo.feature_names)), dtype=np.float32)
    x_addr_const[addr_perm_idx] = 1.0

    addr_scaler_sha = hashlib.sha256(
        np.ascontiguousarray(addr_prep.scaler.mean_, dtype=np.float64).tobytes()
        + np.ascontiguousarray(addr_prep.scaler.scale_, dtype=np.float64).tobytes()
    ).hexdigest()
    addr_prep_meta = {
        "feature_set": "address_historical_topology",
        "cutoff_policy": topo.cutoff_policy,
        "provenance_status": "step_close_cutoff_topology_only_from_AddrTx_TxAddr",
        "feature_names": list(topo.feature_names),
        "dim": len(topo.feature_names),
        "fit_sample_count": int(addr_prep.fit_sample_count),
        "scaled": bool(addr_prep.scaled),
        "missing_strategy": addr_prep.missing_strategy,
        "imputed_columns": dict(addr_prep.imputed_columns),
        "constant_columns_in_fit": list(addr_prep.constant_columns_in_fit),
        "scaler_sha256": addr_scaler_sha,
        "preprocessed_permitted_sha256": _array_sha256(addr_prep.x),
    }

    # 3. Single-copy typed temporal CSR graph strictly for steps 1..val_end
    store = build_hetero_temporal_graph_store(
        ds,
        max_time_step=val_end,
        include_projected_addr_control=include_projected_addr_control,
        projection_seed=projection_seed,
    )

    # 4. Exact target cohorts and cryptographic fingerprints (Train 1..29 & Val 30..34 ONLY)
    tx_tr_idx = np.flatnonzero(tx_split.train_labeled)
    tx_va_idx = np.flatnonzero(tx_split.val_labeled)
    ad_tr_idx = np.flatnonzero(addr_split.masks.train_labeled)
    ad_va_idx = np.flatnonzero(addr_split.masks.val_labeled)

    cohorts = {
        "transaction": {
            "n_train_all": int(np.sum(tx_split.train_time)),
            "n_val_all": int(np.sum(tx_split.val_time)),
            "n_train_labeled": len(tx_tr_idx),
            "n_train_positives": int(np.sum(tx.y[tx_tr_idx] == 1)),
            "n_val_labeled": len(tx_va_idx),
            "n_val_positives": int(np.sum(tx.y[tx_va_idx] == 1)),
            "train_cohort_sha256": _compute_cohort_id_sha256(tx.tx_ids[tx_tr_idx], tx.y[tx_tr_idx]),
            "val_cohort_sha256": _compute_cohort_id_sha256(tx.tx_ids[tx_va_idx], tx.y[tx_va_idx]),
            "val_tuple_cohort_sha256": _compute_tuple_cohort_sha256(
                tx.tx_ids[tx_va_idx], tx_steps[tx_va_idx], tx.y[tx_va_idx]
            ),
        },
        "address": {
            "n_train_all": int(np.sum(addr_split.masks.train_time)),
            "n_val_all": int(np.sum(addr_split.masks.val_time)),
            "n_train_labeled": len(ad_tr_idx),
            "n_train_positives": int(np.sum(addr.y[ad_tr_idx] == 1)),
            "n_val_labeled": len(ad_va_idx),
            "n_val_positives": int(np.sum(addr.y[ad_va_idx] == 1)),
            "recurring_train_val_addresses": int(addr_split.recurring_train_val_addresses),
            "train_cohort_sha256": _compute_cohort_id_sha256(
                addr.addresses[ad_tr_idx], addr.y[ad_tr_idx]
            ),
            "val_cohort_sha256": _compute_cohort_id_sha256(
                addr.addresses[ad_va_idx], addr.y[ad_va_idx]
            ),
            "val_tuple_cohort_sha256": _compute_tuple_cohort_sha256(
                addr.addresses[ad_va_idx], addr_first[ad_va_idx], addr.y[ad_va_idx]
            ),
        },
    }

    ctx = PreparedHeteroContext(
        store=store,
        tx_ids=tx.tx_ids.copy(),
        addr_ids=addr.addresses.copy(),
        tx_steps=tx_steps,
        addr_first_step=addr_first,
        y_tx=tx.y.astype(np.int64, copy=True),
        y_addr=addr.y.astype(np.int64, copy=True),
        tx_train_labeled=tx_split.train_labeled.copy(),
        tx_val_labeled=tx_split.val_labeled.copy(),
        tx_test_labeled_count=int(np.sum(tx_split.test_labeled)),
        addr_train_labeled=addr_split.masks.train_labeled.copy(),
        addr_val_labeled=addr_split.masks.val_labeled.copy(),
        addr_test_labeled_count=int(np.sum(addr_split.masks.test_labeled)),
        tx_permitted_mask=tx_permitted,
        addr_permitted_mask=addr_permitted,
        x_tx_scaled=x_tx_scaled,
        x_addr_scaled=x_addr_scaled,
        x_tx_const_ones=x_tx_const,
        x_addr_const_ones=x_addr_const,
        tx_feature_names=tx_sel.feature_names,
        addr_feature_names=topo.feature_names,
        tx_scaler=tx_prep.scaler,
        addr_scaler=addr_prep.scaler,
        tx_prep_meta=tx_prep_meta,
        addr_prep_meta=addr_prep_meta,
        cohorts=cohorts,
        dataset_fingerprints=raw_fps,
        load_duration_sec=load_sec,
        prep_duration_sec=float(time.perf_counter() - t_prep0),
        train_end=train_end,
        val_end=val_end,
        test_end=eff_test_end,
        raw_tx_total=tx.num_nodes,
        raw_addr_total=addr.num_nodes,
    )
    if dataset_override is None:
        del ds, tx, addr, tx_sel, topo, tx_prep, addr_prep
        gc.collect()
    return ctx


# ---------------------------------------------------------------------------
# Subgraph Batching, Exact 2-Hop Validation, and Model Factory Helpers
# ---------------------------------------------------------------------------


def _subgraph_to_device_tensors(
    sub: SampledHeteroSubgraph,
    x_by_type: dict[NodeType, np.ndarray],
    device: torch.device,
) -> tuple[dict[NodeType, torch.Tensor], dict[EdgeType, torch.Tensor]]:
    x_t: dict[NodeType, torch.Tensor] = {}
    for nt in ("transaction", "address"):
        nt_typed: NodeType = nt  # type: ignore[assignment]
        gids = sub.global_node_ids_by_type[nt_typed]
        if len(gids) == 0:
            dim = int(x_by_type[nt_typed].shape[1])
            x_t[nt_typed] = torch.empty((0, dim), dtype=torch.float32, device=device)
        else:
            x_t[nt_typed] = torch.from_numpy(
                np.ascontiguousarray(x_by_type[nt_typed][gids], dtype=np.float32)
            ).to(device, non_blocking=False)
    ei_t: dict[EdgeType, torch.Tensor] = {
        et: torch.from_numpy(ei).to(device, non_blocking=False)
        for et, ei in sub.edge_index_dict.items()
    }
    return x_t, ei_t


def eval_exact_hetero_cutoffs(
    *,
    model: HeteroGraphSAGENodeClassifier,
    ctx: PreparedHeteroContext,
    spec: HeteroVariantSpec,
    device: torch.device,
    temporal_mode: TemporalMode = "cumulative_prefix",
    precomputed_val_subgraphs: dict[int, tuple[np.ndarray, SampledHeteroSubgraph]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, Any]]]:
    """Run exact untruncated 2-hop validation inference across cutoffs ``train_end+1..val_end``."""
    model.eval()
    target_nt: NodeType = spec.task
    val_mask = ctx.tx_val_labeled if target_nt == "transaction" else ctx.addr_val_labeled
    num_total = ctx.raw_tx_total if target_nt == "transaction" else ctx.raw_addr_total
    val_global_idx = np.flatnonzero(val_mask)
    val_probs = np.empty(len(val_global_idx), dtype=np.float64)
    g2pos = np.full(num_total, -1, dtype=np.int32)
    g2pos[val_global_idx] = np.arange(len(val_global_idx), dtype=np.int32)

    sub_map = (
        precomputed_val_subgraphs
        if precomputed_val_subgraphs is not None
        else prebuild_exact_hetero_val_subgraphs(
            store=ctx.store,
            target_node_type=target_nt,
            val_labeled_mask=val_mask,
            edge_types=spec.relations,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
            temporal_mode=temporal_mode,
        )
    )
    x_by_type = ctx.x_dict_for_variant(spec)
    cutoff_stats: dict[int, dict[str, Any]] = {}

    with torch.inference_mode():
        for cutoff, (step_targets, sub) in sorted(sub_map.items()):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            x_t, ei_t = _subgraph_to_device_tensors(sub, x_by_type, device)
            logits = model(x_t, ei_t)
            probs = (
                torch.sigmoid(logits[: sub.num_seed_targets])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = float((time.perf_counter() - t0) * 1000.0)
            val_probs[g2pos[step_targets]] = probs
            cutoff_stats[cutoff] = {
                "n_val_targets": len(step_targets),
                "sub_tx_nodes": len(sub.global_node_ids_by_type["transaction"]),
                "sub_addr_nodes": len(sub.global_node_ids_by_type["address"]),
                "sub_total_edges": sum(sub.per_relation_sampled_counts.values()),
                "per_relation_edges": {
                    f"{k[0]}:{k[1]}:{k[2]}": int(v)
                    for k, v in sub.per_relation_sampled_counts.items()
                },
                "inference_ms": dt_ms,
            }
            del x_t, ei_t, logits

    return val_global_idx, val_probs, cutoff_stats


def resolve_effective_config(
    *,
    spec: HeteroVariantSpec,
    ctx: PreparedHeteroContext,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    activation: Literal["relu"],
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    fanouts: tuple[int, ...],
    fanout_policy: FanoutPolicy,
    temporal_mode: TemporalMode,
    seed: int,
    device_str: str,
    source_fp: dict[str, Any],
    permission_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic canonical configuration dictionary for hashing and resumability."""
    target_cohort = ctx.cohorts[spec.task]
    return {
        "schema_version": SCHEMA_VERSION,
        "task": spec.task,
        "variant_id": spec.variant_id,
        "short_code": spec.short_code,
        "label": spec.label,
        "control_role": spec.control_role,
        "seed": int(seed),
        "device_requested": str(device_str),
        "split": {
            "train_end": ctx.train_end,
            "val_end": ctx.val_end,
            "test_end": ctx.test_end,
            "address_protocol": "first_appearance_cohort",
            "held_out_excluded_from_experiments": True,
        },
        "graph": {
            "relations": [list(r) for r in sorted(set(spec.relations))],
            "temporal_mode": temporal_mode,
            "separate_reverse_relations": True,
            "exclude_untimestamped_addr_addr": True,
            "duplicate_edge_policy": "collapse_to_earliest_step",
            "relation_fingerprints": ctx.store.relation_fingerprints(spec.relations),
            "combined_graph_sha256": ctx.store.combined_graph_sha256(spec.relations),
        },
        "features": {
            "transaction_feature_set": ctx.tx_prep_meta["feature_set"],
            "transaction_dim": ctx.tx_prep_meta["dim"],
            "transaction_scaler_sha256": ctx.tx_prep_meta["scaler_sha256"],
            "transaction_preprocessed_sha256": ctx.tx_prep_meta["preprocessed_permitted_sha256"],
            "address_feature_set": ctx.addr_prep_meta["feature_set"],
            "address_dim": ctx.addr_prep_meta["dim"],
            "address_scaler_sha256": ctx.addr_prep_meta["scaler_sha256"],
            "address_preprocessed_sha256": ctx.addr_prep_meta["preprocessed_permitted_sha256"],
            "auxiliary_feature_mode": spec.auxiliary_feature_mode,
            "constant_auxiliary_policy": (
                "constant_ones_no_scaling"
                if spec.auxiliary_feature_mode == "constant_ones"
                else "n/a"
            ),
        },
        "model": {
            "name": "hetero_graphsage",
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "activation": activation,
            "dropout": float(dropout),
            "aggregation": "mean",
            "relation_aggregation": "nonempty_mean",
            "self_loops": False,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": float(lr),
            "weight_decay": float(weight_decay),
            "loss": "BCEWithLogitsLoss",
            "pos_weight": "none",
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "fanouts": [int(f) for f in fanouts],
            "fanout_policy": fanout_policy,
            "val_inference_mode": "exact_2hop_per_cutoff",
            "checkpoint_selection_metric": "val_ap",
            "threshold_selection_metric": "val_f1_in_sample",
        },
        "cohorts": {
            "train_cohort_sha256": target_cohort["train_cohort_sha256"],
            "val_cohort_sha256": target_cohort["val_cohort_sha256"],
            "val_tuple_cohort_sha256": target_cohort["val_tuple_cohort_sha256"],
            "n_train_labeled": target_cohort["n_train_labeled"],
            "n_val_labeled": target_cohort["n_val_labeled"],
        },
        "provenance": {
            "source_fingerprint_sha256": source_fp["combined_sha256"],
            "source_file_count": source_fp["file_count"],
            "dataset_required_sha256": ctx.dataset_fingerprints["combined_required_sha256"],
            "permission_basis": permission_meta,
        },
    }


def validate_completed_run(
    run_dir: Path,
    expected_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Verify completed run directory matches ``expected_cfg`` and all artifact SHA-256 hashes."""
    expected_cfg_sha = _canonical_json_sha256(expected_cfg)
    for fname in REQUIRED_RUN_ARTIFACTS:
        p = run_dir / fname
        if not p.is_file() or p.stat().st_size == 0:
            raise RunArtifactValidationError(f"Missing or empty required artifact: {p}")

    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "artifact_manifest.json").read_text(encoding="utf-8"))

    if saved_cfg.get("schema_version") != SCHEMA_VERSION:
        raise RunArtifactValidationError(
            f"Schema version mismatch in {run_dir}: {saved_cfg.get('schema_version')!r}"
        )
    if summary.get("execution_status") != "completed":
        raise RunArtifactValidationError(
            f"Run status in {run_dir} is {summary.get('execution_status')!r}, expected 'completed'."
        )
    if summary.get("held_out_evaluated") is not False:
        raise RunArtifactValidationError(f"Unexpected held_out_evaluated in {run_dir}.")

    saved_cfg_sha = _canonical_json_sha256(saved_cfg)
    if saved_cfg_sha != expected_cfg_sha:
        raise RunArtifactValidationError(
            f"Configuration mismatch in {run_dir}: saved {saved_cfg_sha[:12]} != requested {expected_cfg_sha[:12]}."
        )
    if manifest.get("canonical_config_sha256") != expected_cfg_sha:
        raise RunArtifactValidationError(f"Manifest canonical_config_sha256 mismatch in {run_dir}.")
    if summary.get("canonical_config_sha256") != expected_cfg_sha:
        raise RunArtifactValidationError(f"Summary canonical_config_sha256 mismatch in {run_dir}.")

    expected_hashes: dict[str, str] = manifest.get("artifact_sha256", {})
    for fname in REQUIRED_RUN_ARTIFACTS:
        if fname == "artifact_manifest.json":
            continue
        actual_sha = _sha256_file(run_dir / fname)
        if expected_hashes.get(fname) != actual_sha:
            raise RunArtifactValidationError(
                f"Artifact hash mismatch for {run_dir / fname}: "
                f"manifest {expected_hashes.get(fname)} != disk {actual_sha}."
            )
    return summary


# ---------------------------------------------------------------------------
# Mode 1: Real-Data & Schema Audit (--mode audit)
# ---------------------------------------------------------------------------


def _verify_historical_m432_cohorts(ctx: PreparedHeteroContext) -> dict[str, Any]:
    """Verify exact target identity and label alignment against frozen M4.3.2 predictions."""
    checks: dict[str, Any] = {}
    t4_csv = (
        ROOT
        / "experiments"
        / "elliptic_pp"
        / "gnn"
        / "structural_positional_confirmation"
        / "transaction_t4"
        / "C0_dir_baseline"
        / "seed_42"
        / "validation_predictions.csv"
    )
    if t4_csv.is_file():
        df_t4 = pd.read_csv(t4_csv)
        id_col = "tx_id" if "tx_id" in df_t4.columns else "entity_id"
        step_col = "time_step" if "time_step" in df_t4.columns else "cutoff_step"
        y_col = "y_true"
        cur_idx = np.flatnonzero(ctx.tx_val_labeled)
        cur_ids = ctx.tx_ids[cur_idx].astype(np.int64)
        cur_steps = ctx.tx_steps[cur_idx].astype(np.int64)
        cur_y = ctx.y_tx[cur_idx].astype(np.int64)
        hist_ids = df_t4[id_col].to_numpy(dtype=np.int64)
        hist_steps = df_t4[step_col].to_numpy(dtype=np.int64)
        hist_y = df_t4[y_col].to_numpy(dtype=np.int64)
        checks["transaction_t4_m432"] = {
            "reference_file": str(t4_csv.relative_to(ROOT)),
            "count_match": len(cur_ids) == len(hist_ids) == 3513,
            "positives_match": int(np.sum(cur_y == 1)) == int(np.sum(hist_y == 1)) == 591,
            "exact_ordered_id_match": bool(np.array_equal(cur_ids, hist_ids)),
            "exact_ordered_step_match": bool(np.array_equal(cur_steps, hist_steps)),
            "exact_ordered_label_match": bool(np.array_equal(cur_y, hist_y)),
        }
    else:
        checks["transaction_t4_m432"] = {"reference_file_found": False}

    a2_csv = (
        ROOT
        / "experiments"
        / "elliptic_pp"
        / "gnn"
        / "structural_positional_confirmation"
        / "address_a2"
        / "A2_C0_dir_baseline"
        / "seed_42"
        / "validation_predictions.csv"
    )
    if a2_csv.is_file():
        df_a2 = pd.read_csv(a2_csv)
        id_col = "entity_id" if "entity_id" in df_a2.columns else "address"
        step_col = "cutoff_step" if "cutoff_step" in df_a2.columns else "time_step"
        y_col = "y_true"
        cur_idx = np.flatnonzero(ctx.addr_val_labeled)
        cur_ids = np.asarray([str(x) for x in ctx.addr_ids[cur_idx]], dtype=object)
        cur_steps = ctx.addr_first_step[cur_idx].astype(np.int64)
        cur_y = ctx.y_addr[cur_idx].astype(np.int64)
        hist_ids = df_a2[id_col].astype(str).to_numpy(dtype=object)
        hist_steps = df_a2[step_col].to_numpy(dtype=np.int64)
        hist_y = df_a2[y_col].to_numpy(dtype=np.int64)
        hist_sha = _compute_cohort_id_sha256(hist_ids, hist_y)
        checks["address_a2_m432"] = {
            "reference_file": str(a2_csv.relative_to(ROOT)),
            "count_match": len(cur_ids) == len(hist_ids) == 20290,
            "positives_match": int(np.sum(cur_y == 1)) == int(np.sum(hist_y == 1)) == 1753,
            "exact_ordered_id_match": bool(np.array_equal(cur_ids, hist_ids)),
            "exact_ordered_step_match": bool(np.array_equal(cur_steps, hist_steps)),
            "exact_ordered_label_match": bool(np.array_equal(cur_y, hist_y)),
            "val_cohort_sha256": ctx.cohorts["address"]["val_cohort_sha256"],
            "historical_val_cohort_sha256": hist_sha,
            "val_cohort_sha256_match": ctx.cohorts["address"]["val_cohort_sha256"] == hist_sha,
        }
    else:
        checks["address_a2_m432"] = {"reference_file_found": False}
    return checks


def _compute_degree_and_isolation_audit(
    ctx: PreparedHeteroContext,
    cutoffs: Sequence[int] = (1, 5, 15, 29, 30, 31, 32, 33, 34),
) -> dict[str, Any]:
    """Audit isolated-node rates, cutoff-33 degree concentration, and T4 cross-step bridges."""
    store = ctx.store
    valid_cutoffs = [c for c in cutoffs if c <= store.max_time_step]
    per_cutoff: dict[int, dict[str, Any]] = {}

    for c in valid_cutoffs:
        tx_elig_c = np.flatnonzero((ctx.tx_steps >= 1) & (ctx.tx_steps <= c))
        tx_at_c = np.flatnonzero(ctx.tx_steps == c)
        addr_elig_c = np.flatnonzero((ctx.addr_first_step >= 1) & (ctx.addr_first_step <= c))
        addr_at_c = np.flatnonzero(ctx.addr_first_step == c)

        # Compute incoming degree per relation for targets appearing at step c
        rel_deg_stats: dict[str, dict[str, Any]] = {}
        tx_any_bipartite = np.zeros(len(tx_at_c), dtype=bool)
        tx_any_txtx = np.zeros(len(tx_at_c), dtype=bool)
        addr_any_bipartite = np.zeros(len(addr_at_c), dtype=bool)
        addr_any_proj = np.zeros(len(addr_at_c), dtype=bool)

        for et, csr in sorted(store.relations.items()):
            targets = tx_at_c if et[2] == "transaction" else addr_at_c
            src_fs = store.node_first_step_by_type[et[0]]
            degs = np.zeros(len(targets), dtype=np.int32)
            for i, u in enumerate(targets.tolist()):
                cand = csr.slice_eligible_neighbors(
                    u, cutoff=c, temporal_mode="cumulative_prefix", src_first_step=src_fs
                )
                degs[i] = len(cand)
            key = f"{et[0]}:{et[1]}:{et[2]}"
            rel_deg_stats[key] = {
                "n_step_targets": len(targets),
                "isolated_count": int(np.sum(degs == 0)),
                "mean_deg": float(np.mean(degs)) if len(degs) else 0.0,
                "p95_deg": float(np.percentile(degs, 95)) if len(degs) else 0.0,
                "p99_deg": float(np.percentile(degs, 99)) if len(degs) else 0.0,
                "max_deg": int(np.max(degs)) if len(degs) else 0,
                "count_gt_15": int(np.sum(degs > 15)),
            }
            if et in TX_ONLY_RELATIONS:
                tx_any_txtx |= degs > 0
            elif et in BIPARTITE_RELATIONS and et[2] == "transaction":
                tx_any_bipartite |= degs > 0
            elif et in BIPARTITE_RELATIONS and et[2] == "address":
                addr_any_bipartite |= degs > 0
            elif et in PROJECTED_ADDR_RELATIONS:
                addr_any_proj |= degs > 0

        # T4 cross-step reused-address bridge audit at cutoff c:
        # How many step-c transactions connect to at least one address with first_seen_step < c
        # (and via that address to a prior transaction at step < c)?
        reused_addr_tx_cnt = 0
        prior_tx_bridge_cnt = 0
        if len(tx_at_c) > 0:
            csr_in = store.relations[REL_ADDR_INPUT_TO_TX]
            csr_rout = store.relations[REL_ADDR_REV_OUTPUT_TO_TX]
            csr_out = store.relations[REL_TX_OUTPUT_TO_ADDR]
            csr_rin = store.relations[REL_TX_REV_INPUT_TO_ADDR]
            addr_fs = store.node_first_step_by_type["address"]
            tx_fs = store.node_first_step_by_type["transaction"]
            for u in tx_at_c.tolist():
                a1 = csr_in.slice_eligible_neighbors(
                    u, cutoff=c, temporal_mode="cumulative_prefix", src_first_step=addr_fs
                )
                a2 = csr_rout.slice_eligible_neighbors(
                    u, cutoff=c, temporal_mode="cumulative_prefix", src_first_step=addr_fs
                )
                inc_addrs = np.union1d(a1, a2)
                if len(inc_addrs) == 0:
                    continue
                prior_addrs = inc_addrs[addr_fs[inc_addrs] < c]
                if len(prior_addrs) > 0:
                    reused_addr_tx_cnt += 1
                    has_prior_tx = False
                    for a_id in prior_addrs.tolist():
                        t1 = csr_out.slice_eligible_neighbors(
                            a_id, cutoff=c, temporal_mode="cumulative_prefix", src_first_step=tx_fs
                        )
                        if len(t1) > 0 and bool(np.any(tx_fs[t1] < c)):
                            has_prior_tx = True
                            break
                        t2 = csr_rin.slice_eligible_neighbors(
                            a_id, cutoff=c, temporal_mode="cumulative_prefix", src_first_step=tx_fs
                        )
                        if len(t2) > 0 and bool(np.any(tx_fs[t2] < c)):
                            has_prior_tx = True
                            break
                    if has_prior_tx:
                        prior_tx_bridge_cnt += 1

        per_cutoff[c] = {
            "eligible_tx_cumulative": len(tx_elig_c),
            "step_tx_count": len(tx_at_c),
            "eligible_addr_cumulative": len(addr_elig_c),
            "step_addr_first_seen_count": len(addr_at_c),
            "tx_isolated_tx_only": int(np.sum(~tx_any_txtx)),
            "tx_isolated_bipartite": int(np.sum(~tx_any_bipartite)),
            "tx_isolated_full_hetero": int(np.sum(~(tx_any_txtx | tx_any_bipartite))),
            "addr_isolated_projected": int(np.sum(~addr_any_proj)),
            "addr_isolated_bipartite": int(np.sum(~addr_any_bipartite)),
            "tx_incident_to_reused_prior_addr": reused_addr_tx_cnt,
            "tx_2hop_bridged_to_prior_step_tx": prior_tx_bridge_cnt,
            "per_relation_step_degrees": rel_deg_stats,
        }

    return {"per_cutoff": per_cutoff}


def build_parameter_count_table(
    variants: Sequence[HeteroVariantSpec],
    *,
    in_channels_by_type: dict[NodeType, int],
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
) -> list[dict[str, Any]]:
    """Compute exact parameter counts, layer reachability, and matched-capacity notes."""
    rows: list[dict[str, Any]] = []
    for spec in variants:
        model = build_hetero_graphsage_model(
            in_channels_by_type=in_channels_by_type,
            edge_types=spec.relations,
            target_node_type=spec.task,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        bd = model.parameter_breakdown()
        # Synthetic smoke graph with >=1 edge per active relation to prove exact loss-connectivity
        n_syn = 6
        x_syn: dict[NodeType, torch.Tensor] = {
            "transaction": torch.ones(
                (n_syn, in_channels_by_type["transaction"]), dtype=torch.float32
            ),
            "address": torch.ones((n_syn, in_channels_by_type["address"]), dtype=torch.float32),
        }
        ei_syn: dict[EdgeType, torch.Tensor] = {
            r: torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long) for r in spec.relations
        }
        lc = measure_loss_connected_parameters(model, x_syn, ei_syn)
        l0 = bd["per_layer_params"][0]
        l1 = bd["per_layer_params"][1] if len(bd["per_layer_params"]) > 1 else {}

        # Matched-capacity reference hidden dim for T0/A0 controls to approximately match T2/A2
        matched_note = "primary_or_ablation_variant"
        if spec.variant_id == "HTX_T0_tx_only":
            # At h=94: 18*94+94 + 2*(3*94*94+94) + 95 = 55,085 (close to HTX_T2=56,001)
            matched_note = (
                "For future confirmation, h=95 yields 56,241 params (~matching HTX_T2=56,001)"
            )
        elif spec.variant_id == "HADDR_A0_proj_only":
            # At h=87: 19*87+87 + 2*(3*87*87+87) + 88 = 47,416 (close to HADDR_A2=47,809)
            matched_note = (
                "For future confirmation, h=87 yields 47,416 params (~matching HADDR_A2=47,809)"
            )

        rows.append(
            {
                "variant_id": spec.variant_id,
                "short_code": spec.short_code,
                "task": spec.task,
                "auxiliary_feature_mode": spec.auxiliary_feature_mode,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "configured_relation_count": len(spec.relations),
                "reachable_relation_count": len(model.reachability.reachable_relations),
                "unreachable_relation_count": len(model.reachability.unreachable_relations),
                "layer0_active_relations": len(l0.get("active_relations", [])),
                "layer1_active_relations": len(l1.get("active_relations", [])),
                "layer1_pruned_relations": len(model.reachability.per_layer_pruned_relations[-1]),
                "input_projection_params": bd["input_projection_params"],
                "layer0_params": l0.get("layer_total_params", 0),
                "layer1_params": l1.get("layer_total_params", 0),
                "classification_head_params": bd["classification_head_params"],
                "total_parameters": bd["total_parameters"],
                "trainable_parameters": bd["trainable_parameters"],
                "loss_connected_parameters": lc["loss_connected_parameters"],
                "nonzero_grad_parameters": lc["nonzero_grad_parameters"],
                "all_params_loss_connected": (
                    bd["total_parameters"]
                    == bd["trainable_parameters"]
                    == lc["loss_connected_parameters"]
                    == lc["nonzero_grad_parameters"]
                ),
                "matched_capacity_note": matched_note,
            }
        )
    return rows


def build_planned_experiment_manifest(
    variants: Sequence[HeteroVariantSpec],
    *,
    param_rows: list[dict[str, Any]],
    seed: int = 42,
    hidden_dim: int = 64,
    num_layers: int = 2,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    fanout_policy: FanoutPolicy = "total_budget_waterfill",
    temporal_mode: TemporalMode = "cumulative_prefix",
) -> list[dict[str, Any]]:
    """Generate the frozen planned Milestone 4.4.1 experiment manifest (status = planned)."""
    pmap = {r["variant_id"]: r for r in param_rows}
    out: list[dict[str, Any]] = []
    for spec in variants:
        pr = pmap[spec.variant_id]
        out.append(
            {
                "variant_id": spec.variant_id,
                "short_code": spec.short_code,
                "task": spec.task,
                "label": spec.label,
                "pilot_recommended": spec.pilot_recommended,
                "seed": seed,
                "tx_feature_set": (
                    "constant_ones_18d"
                    if (spec.task == "address" and spec.auxiliary_feature_mode == "constant_ones")
                    else (
                        "none"
                        if spec.task == "address" and spec.auxiliary_feature_mode == "none"
                        else "tx_provenance_restricted_18"
                    )
                ),
                "addr_feature_set": (
                    "constant_ones_19d"
                    if (
                        spec.task == "transaction"
                        and spec.auxiliary_feature_mode == "constant_ones"
                    )
                    else (
                        "none"
                        if spec.task == "transaction" and spec.auxiliary_feature_mode == "none"
                        else "address_historical_topology"
                    )
                ),
                "relations": ";".join(f"{r[0]}:{r[1]}:{r[2]}" for r in spec.relations),
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "total_parameters": pr["total_parameters"],
                "loss_connected_parameters": pr["loss_connected_parameters"],
                "temporal_mode": temporal_mode,
                "fanouts": str(list(fanouts)),
                "fanout_policy": fanout_policy,
                "batch_size": batch_size,
                "max_epochs": max_epochs,
                "patience": patience,
                "execution_status": "planned_not_executed",
                "held_out_evaluated": False,
                "control_role": spec.control_role,
            }
        )
    return out


def run_audit_mode(
    ctx: PreparedHeteroContext,
    variants: Sequence[HeteroVariantSpec],
    *,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    fanouts: tuple[int, ...],
    fanout_policy: FanoutPolicy,
    temporal_mode: TemporalMode,
    seed: int,
    report_dir: Path,
    write_artifacts: bool,
) -> dict[str, Any]:
    """Execute read-only heterogeneous graph, cohort, parameter, and provenance audit."""
    hist_checks = _verify_historical_m432_cohorts(ctx)
    deg_audit = _compute_degree_and_isolation_audit(ctx)
    param_rows = build_parameter_count_table(
        variants,
        in_channels_by_type=ctx.in_channels_by_type(),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )
    manifest_rows = build_planned_experiment_manifest(
        variants,
        param_rows=param_rows,
        seed=seed,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        fanouts=fanouts,
        fanout_policy=fanout_policy,
        temporal_mode=temporal_mode,
    )

    relation_rows = list(ctx.store.relation_audit_rows)
    relation_rows.append(
        {
            "src_type": "address",
            "relation": "interacts_with_EXCLUDED",
            "dst_type": "address",
            "direction_role": "excluded_untimestamped_archival",
            "source_file": ADDR_ADDR_EDGELIST_FILE,
            "timestamp_provenance": "timestamp_unavailable",
            "raw_edges_le_cutoff": 0,
            "self_loops_removed": 0,
            "duplicates_collapsed": 0,
            "effective_edges_le_cutoff": 0,
            "edges_steps_1_29": 0,
            "edges_steps_30_34": 0,
            "storage_mb": 0.0,
            "edge_sha256": "EXCLUDED_UNCONDITIONALLY",
        }
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "mode": "audit",
        "source_fingerprint": collect_source_fingerprint(),
        "dataset_fingerprints": ctx.dataset_fingerprints,
        "load_duration_sec": ctx.load_duration_sec,
        "prep_duration_sec": ctx.prep_duration_sec,
        "graph_build_duration_sec": ctx.store.build_duration_sec,
        "graph_store_storage_mb": ctx.store.storage_mb,
        "node_counts": {
            "raw_transactions_total": ctx.raw_tx_total,
            "raw_addresses_total": ctx.raw_addr_total,
            "eligible_transactions_le_34": int(np.sum(ctx.tx_permitted_mask)),
            "eligible_addresses_le_34": int(np.sum(ctx.addr_permitted_mask)),
            "held_out_transactions_35_49_excluded": int(
                ctx.raw_tx_total - np.sum(ctx.tx_permitted_mask)
            ),
            "held_out_addresses_35_49_excluded": int(
                ctx.raw_addr_total - np.sum(ctx.addr_permitted_mask)
            ),
            "held_out_tx_labeled_excluded_inventory_only": ctx.tx_test_labeled_count,
            "held_out_addr_labeled_excluded_inventory_only": ctx.addr_test_labeled_count,
        },
        "cohorts": ctx.cohorts,
        "historical_m432_cohort_alignment": hist_checks,
        "tx_preprocessing": ctx.tx_prep_meta,
        "addr_preprocessing": ctx.addr_prep_meta,
        "projected_graph_manifest": ctx.store.projected_graph_manifest,
        "degree_and_isolation_audit": deg_audit,
        "relation_schema_rows": relation_rows,
        "parameter_count_rows": param_rows,
        "peak_cpu_rss_mb": _peak_rss_mb(),
        "held_out_evaluated": False,
    }

    if write_artifacts:
        report_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(relation_rows).to_csv(report_dir / "relation_schema.csv", index=False)
        pd.DataFrame(param_rows).to_csv(report_dir / "parameter_count_analysis.csv", index=False)
        pd.DataFrame(manifest_rows).to_csv(report_dir / "experiment_manifest.csv", index=False)
        (report_dir / "audit_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Resource-Aware CUDA Preflight (--mode preflight, ZERO optimizer steps)
# ---------------------------------------------------------------------------


def _count_train_batches_per_epoch(
    train_labeled_mask: np.ndarray,
    node_steps: np.ndarray,
    *,
    train_end: int,
    batch_size: int,
) -> tuple[int, dict[int, int]]:
    per_cutoff: dict[int, int] = {}
    total = 0
    for c in range(1, train_end + 1):
        n_c = int(np.sum(train_labeled_mask & (node_steps == c)))
        if n_c > 0:
            n_b = (n_c + batch_size - 1) // batch_size
            per_cutoff[c] = n_b
            total += n_b
    return total, per_cutoff


def run_preflight_mode(
    ctx: PreparedHeteroContext,
    variants: Sequence[HeteroVariantSpec],
    *,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    activation: Literal["relu"],
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    fanouts: tuple[int, ...],
    fanout_policy: FanoutPolicy,
    temporal_mode: TemporalMode,
    seed: int,
    device: torch.device,
    output_root: Path,
    report_dir: Path,
    permission_meta: dict[str, Any],
    write_artifacts: bool,
) -> dict[str, Any]:
    """Execute read-only CUDA/CPU resource preflight with ZERO optimizer steps."""
    assert_not_protected(output_root)
    source_fp = collect_source_fingerprint()
    env_info = collect_software_and_hardware_info(device)
    criterion = nn.BCEWithLogitsLoss()

    preflight_rows: list[dict[str, Any]] = []
    detailed_variants: dict[str, Any] = {}

    for spec in variants:
        _seed_everything(seed)
        eff_cfg = resolve_effective_config(
            spec=spec,
            ctx=ctx,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            fanouts=fanouts,
            fanout_policy=fanout_policy,
            temporal_mode=temporal_mode,
            seed=seed,
            device_str=str(device),
            source_fp=source_fp,
            permission_meta=permission_meta,
        )
        cfg_sha = _canonical_json_sha256(eff_cfg)

        # Read-only compatibility check if a completed run already exists under output_root
        run_dir = output_root / spec.task / spec.variant_id / f"seed_{seed}"
        existing_status = "not_present"
        if run_dir.exists():
            validate_completed_run(run_dir, eff_cfg)
            existing_status = "valid_completed_compatible"

        target_nt: NodeType = spec.task
        train_mask = ctx.tx_train_labeled if target_nt == "transaction" else ctx.addr_train_labeled
        val_mask = ctx.tx_val_labeled if target_nt == "transaction" else ctx.addr_val_labeled
        node_steps = ctx.tx_steps if target_nt == "transaction" else ctx.addr_first_step
        y_all = ctx.y_tx if target_nt == "transaction" else ctx.y_addr
        x_by_type = ctx.x_dict_for_variant(spec)

        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx.in_channels_by_type(),
            edge_types=spec.relations,
            target_node_type=target_nt,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
        ).to(device)
        bd = model.parameter_breakdown()
        weights_before_sha = _model_weights_sha256(model)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        # Pick representative training cutoffs spanning early -> late
        avail_tr_cutoffs = [
            c
            for c in range(1, ctx.train_end + 1)
            if int(np.sum(train_mask & (node_steps == c))) > 0
        ]
        probe_cutoffs = sorted(
            {
                avail_tr_cutoffs[0],
                avail_tr_cutoffs[len(avail_tr_cutoffs) // 4],
                avail_tr_cutoffs[len(avail_tr_cutoffs) // 2],
                avail_tr_cutoffs[(3 * len(avail_tr_cutoffs)) // 4],
                avail_tr_cutoffs[-1],
            }
            | ({5, 15, 29} & set(avail_tr_cutoffs))
        )

        early_c = 5 if 5 in avail_tr_cutoffs else avail_tr_cutoffs[0]
        late_c = ctx.train_end if ctx.train_end in avail_tr_cutoffs else avail_tr_cutoffs[-1]

        batch_profiles: list[dict[str, Any]] = []
        param_grad_seen: dict[str, bool] = {n: False for n, _ in model.named_parameters()}
        param_nonzero_seen: dict[str, bool] = {n: False for n, _ in model.named_parameters()}
        all_grads_finite = True

        for c in probe_cutoffs:
            c_nodes = np.flatnonzero(train_mask & (node_steps == c)).astype(np.int32)
            seeds_b = c_nodes[: min(len(c_nodes), batch_size)]

            t_s0 = time.perf_counter()
            sub = sample_k_hop_hetero_subgraph(
                store=ctx.store,
                target_node_type=target_nt,
                seed_targets=seeds_b,
                edge_types=spec.relations,
                cutoff=c,
                fanouts=fanouts,
                fanout_policy=fanout_policy,
                temporal_mode=temporal_mode,
                seed=seed,
                epoch=1,
            )
            sample_ms = float((time.perf_counter() - t_s0) * 1000.0)

            model.train()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_f0 = time.perf_counter()
            x_t, ei_t = _subgraph_to_device_tensors(sub, x_by_type, device)
            y_t = torch.from_numpy(y_all[seeds_b].astype(np.float32)).to(device)
            logits = model(x_t, ei_t)
            loss = criterion(logits[: sub.num_seed_targets], y_t)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fwd_ms = float((time.perf_counter() - t_f0) * 1000.0)

            t_b0 = time.perf_counter()
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            bwd_ms = float((time.perf_counter() - t_b0) * 1000.0)

            for name, p in model.named_parameters():
                if p.grad is not None:
                    param_grad_seen[name] = True
                    if not bool(torch.isfinite(p.grad).all().item()):
                        all_grads_finite = False
                    if bool(torch.any(p.grad != 0).item()):
                        param_nonzero_seen[name] = True

            model.zero_grad(set_to_none=True)
            del x_t, ei_t, y_t, logits, loss

            # Compute effective hop-0 fanout into seed targets per relation
            eff_per_rel: dict[str, float] = {}
            total_seed_in_edges = 0
            for et, ei in sub.edge_index_dict.items():
                if et[2] == target_nt and ei.shape[1] > 0:
                    in_seeds = int(np.sum(ei[1] < sub.num_seed_targets))
                else:
                    in_seeds = 0
                total_seed_in_edges += in_seeds
                eff_per_rel[f"{et[0]}:{et[1]}:{et[2]}"] = float(
                    in_seeds / max(sub.num_seed_targets, 1)
                )

            batch_profiles.append(
                {
                    "cutoff": c,
                    "batch_seeds": len(seeds_b),
                    "sampled_tx_nodes": len(sub.global_node_ids_by_type["transaction"]),
                    "sampled_addr_nodes": len(sub.global_node_ids_by_type["address"]),
                    "sampled_total_edges": sum(sub.per_relation_sampled_counts.values()),
                    "per_relation_sampled_edges": {
                        f"{k[0]}:{k[1]}:{k[2]}": int(v)
                        for k, v in sub.per_relation_sampled_counts.items()
                    },
                    "effective_hop0_total_fanout": float(
                        total_seed_in_edges / max(sub.num_seed_targets, 1)
                    ),
                    "effective_hop0_per_rel_fanout": eff_per_rel,
                    "sample_ms": sample_ms,
                    "fwd_ms": fwd_ms,
                    "bwd_ms": bwd_ms,
                    "fwdbwd_ms": fwd_ms + bwd_ms,
                }
            )

        loss_connected_info = {
            "connected_params": sum(
                int(p.numel()) for n, p in model.named_parameters() if param_grad_seen[n]
            ),
            "nonzero_grad_params": sum(
                int(p.numel()) for n, p in model.named_parameters() if param_nonzero_seen[n]
            ),
            "disconnected_names": [n for n, seen in param_grad_seen.items() if not seen],
        }

        # Verify zero weight mutation after all smoke backward passes
        weights_after_sha = _model_weights_sha256(model)
        if weights_after_sha != weights_before_sha:
            raise RuntimeError(
                f"Preflight weight mutation violation detected for {spec.variant_id}!"
            )

        # Prebuild & execute exact 2-hop validation across ALL validation cutoffs 30..34
        t_vbuild0 = time.perf_counter()
        val_subs = prebuild_exact_hetero_val_subgraphs(
            store=ctx.store,
            target_node_type=target_nt,
            val_labeled_mask=val_mask,
            edge_types=spec.relations,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
            temporal_mode=temporal_mode,
        )
        val_sub_build_sec = float(time.perf_counter() - t_vbuild0)

        t_vinf0 = time.perf_counter()
        _v_idx, v_probs, val_cutoff_stats = eval_exact_hetero_cutoffs(
            model=model,
            ctx=ctx,
            spec=spec,
            device=device,
            temporal_mode=temporal_mode,
            precomputed_val_subgraphs=val_subs,
        )
        val_exact_total_ms = float((time.perf_counter() - t_vinf0) * 1000.0)
        val_probs_finite = bool(np.all(np.isfinite(v_probs)))

        peak_cuda_alloc_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
            if device.type == "cuda"
            else 0.0
        )
        peak_cuda_reserved_mb = (
            float(torch.cuda.max_memory_reserved(device) / (1024 * 1024))
            if device.type == "cuda"
            else 0.0
        )
        peak_rss = _peak_rss_mb()

        total_tr_batches, _ = _count_train_batches_per_epoch(
            train_mask, node_steps, train_end=ctx.train_end, batch_size=batch_size
        )
        mean_sample_ms = float(np.mean([b["sample_ms"] for b in batch_profiles]))
        mean_fwdbwd_ms = float(np.mean([b["fwdbwd_ms"] for b in batch_profiles]))
        est_epoch_sec = float(
            (total_tr_batches * (mean_sample_ms + mean_fwdbwd_ms) + val_exact_total_ms) / 1000.0
        )
        est_60ep_min = float((est_epoch_sec * 60.0 + val_sub_build_sec) / 60.0)
        est_200ep_min = float((est_epoch_sec * float(max_epochs) + val_sub_build_sec) / 60.0)

        early_prof = next(b for b in batch_profiles if b["cutoff"] == early_c)
        late_prof = next(b for b in batch_profiles if b["cutoff"] == late_c)
        c33_stat = val_cutoff_stats.get(33, {})

        row = {
            "variant_id": spec.variant_id,
            "short_code": spec.short_code,
            "task": spec.task,
            "auxiliary_feature_mode": spec.auxiliary_feature_mode,
            "total_parameters": bd["total_parameters"],
            "loss_connected_parameters": (
                loss_connected_info["connected_params"] if loss_connected_info else 0
            ),
            "weights_unmodified": weights_after_sha == weights_before_sha,
            "all_grads_finite": all_grads_finite,
            "val_probs_finite": val_probs_finite,
            "existing_run_status": existing_status,
            "graph_build_sec": round(ctx.store.build_duration_sec, 3),
            "val_subgraph_build_sec": round(val_sub_build_sec, 3),
            "train_batches_per_epoch": total_tr_batches,
            "early_cutoff": early_c,
            "early_batch_tx_nodes": early_prof["sampled_tx_nodes"],
            "early_batch_addr_nodes": early_prof["sampled_addr_nodes"],
            "early_batch_edges": early_prof["sampled_total_edges"],
            "early_eff_hop0_fanout": round(early_prof["effective_hop0_total_fanout"], 3),
            "early_sample_ms": round(early_prof["sample_ms"], 2),
            "early_fwdbwd_ms": round(early_prof["fwdbwd_ms"], 2),
            "late_cutoff": late_c,
            "late_batch_tx_nodes": late_prof["sampled_tx_nodes"],
            "late_batch_addr_nodes": late_prof["sampled_addr_nodes"],
            "late_batch_edges": late_prof["sampled_total_edges"],
            "late_eff_hop0_fanout": round(late_prof["effective_hop0_total_fanout"], 3),
            "late_sample_ms": round(late_prof["sample_ms"], 2),
            "late_fwdbwd_ms": round(late_prof["fwdbwd_ms"], 2),
            "val_c33_targets": c33_stat.get("n_val_targets", 0),
            "val_c33_tx_nodes": c33_stat.get("sub_tx_nodes", 0),
            "val_c33_addr_nodes": c33_stat.get("sub_addr_nodes", 0),
            "val_c33_edges": c33_stat.get("sub_total_edges", 0),
            "val_c33_inf_ms": round(float(c33_stat.get("inference_ms", 0.0)), 2),
            "val_all_exact_inf_ms": round(val_exact_total_ms, 2),
            "peak_cuda_alloc_mb": round(peak_cuda_alloc_mb, 2),
            "peak_cuda_reserved_mb": round(peak_cuda_reserved_mb, 2),
            "peak_cpu_rss_mb": round(peak_rss, 2) if peak_rss is not None else None,
            "est_sec_per_epoch": round(est_epoch_sec, 3),
            "est_60ep_run_min": round(est_60ep_min, 2),
            "est_200ep_ceiling_min": round(est_200ep_min, 2),
            "canonical_config_sha256": cfg_sha,
        }
        preflight_rows.append(row)
        detailed_variants[spec.variant_id] = {
            "summary_row": row,
            "batch_profiles": batch_profiles,
            "val_cutoff_stats": val_cutoff_stats,
            "loss_connected_late_batch": loss_connected_info,
            "effective_config_sha256": cfg_sha,
        }
        del model, val_subs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_pilot_60ep_min = sum(
        r["est_60ep_run_min"]
        for r in preflight_rows
        if VARIANT_BY_ID.get(r["variant_id"], DEFAULT_VARIANTS[0]).pilot_recommended
    )
    total_pilot_200ep_min = sum(
        r["est_200ep_ceiling_min"]
        for r in preflight_rows
        if VARIANT_BY_ID.get(r["variant_id"], DEFAULT_VARIANTS[0]).pilot_recommended
    )
    total_all10_60ep_min = sum(r["est_60ep_run_min"] for r in preflight_rows)
    total_all10_200ep_min = sum(r["est_200ep_ceiling_min"] for r in preflight_rows)

    result = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "mode": "preflight",
        "optimizer_steps_executed": 0,
        "held_out_evaluated": False,
        "source_fingerprint": source_fp,
        "dataset_fingerprints": ctx.dataset_fingerprints,
        "environment": env_info,
        "fanouts": list(fanouts),
        "fanout_policy": fanout_policy,
        "temporal_mode": temporal_mode,
        "batch_size": batch_size,
        "graph_store_storage_mb": ctx.store.storage_mb,
        "runtime_estimates_minutes": {
            "recommended_pilot_8_runs_60ep_est_min": round(total_pilot_60ep_min, 2),
            "recommended_pilot_8_runs_200ep_ceiling_min": round(total_pilot_200ep_min, 2),
            "full_10_runs_1seed_60ep_est_min": round(total_all10_60ep_min, 2),
            "full_10_runs_1seed_200ep_ceiling_min": round(total_all10_200ep_min, 2),
            "full_3seed_confirmation_10variants_30runs_60ep_est_min": round(
                total_all10_60ep_min * 3.0, 2
            ),
            "full_3seed_confirmation_10variants_30runs_200ep_ceiling_min": round(
                total_all10_200ep_min * 3.0, 2
            ),
        },
        "preflight_rows": preflight_rows,
        "variants": detailed_variants,
    }

    if write_artifacts:
        report_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(preflight_rows).to_csv(report_dir / "preflight_results.csv", index=False)
        (report_dir / "preflight_summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
    return result


# ---------------------------------------------------------------------------
# Mode 3: Resumable Atomic Training Runner (--mode run; NOT called on real data in Phase 1)
# ---------------------------------------------------------------------------


def run_single_hetero_experiment(
    *,
    ctx: PreparedHeteroContext,
    spec: HeteroVariantSpec,
    output_root: Path,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: Literal["relu"] = "relu",
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    fanout_policy: FanoutPolicy = "total_budget_waterfill",
    temporal_mode: TemporalMode = "cumulative_prefix",
    seed: int = 42,
    device: torch.device,
    permission_meta: dict[str, Any],
    recover_incomplete: bool = False,
) -> dict[str, Any]:
    """Train, validate, atomically publish, and reload-verify one Heterogeneous GraphSAGE run."""
    assert_not_protected(output_root)
    source_fp = collect_source_fingerprint()
    env_info = collect_software_and_hardware_info(device)

    eff_cfg = resolve_effective_config(
        spec=spec,
        ctx=ctx,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        fanouts=fanouts,
        fanout_policy=fanout_policy,
        temporal_mode=temporal_mode,
        seed=seed,
        device_str=str(device),
        source_fp=source_fp,
        permission_meta=permission_meta,
    )
    cfg_sha = _canonical_json_sha256(eff_cfg)

    run_dir = output_root / spec.task / spec.variant_id / f"seed_{seed}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    # Lock-first protocol (Milestone 4.3.1 B01 safeguard): acquire lock BEFORE any cleanup/recovery
    with ExclusiveRunLock(run_dir):
        if run_dir.exists():
            try:
                existing = validate_completed_run(run_dir, eff_cfg)
                return existing
            except RunArtifactValidationError:
                if not recover_incomplete:
                    raise
                shutil.rmtree(run_dir)

        # Clean stale sibling staging dirs ONLY while holding the exclusive lock
        for stale in run_dir.parent.glob(f".{run_dir.name}.staging_*"):
            if recover_incomplete and stale.is_dir():
                shutil.rmtree(stale)

        _seed_everything(seed)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        target_nt: NodeType = spec.task
        train_mask = ctx.tx_train_labeled if target_nt == "transaction" else ctx.addr_train_labeled
        val_mask = ctx.tx_val_labeled if target_nt == "transaction" else ctx.addr_val_labeled
        node_steps = ctx.tx_steps if target_nt == "transaction" else ctx.addr_first_step
        entity_ids = ctx.tx_ids if target_nt == "transaction" else ctx.addr_ids
        y_all = ctx.y_tx if target_nt == "transaction" else ctx.y_addr
        x_by_type = ctx.x_dict_for_variant(spec)

        model = build_hetero_graphsage_model(
            in_channels_by_type=ctx.in_channels_by_type(),
            edge_types=spec.relations,
            target_node_type=target_nt,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
        ).to(device)
        bd = model.parameter_breakdown()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.BCEWithLogitsLoss()

        # Pre-group training targets by cutoff 1..train_end
        train_by_cutoff: dict[int, np.ndarray] = {}
        for c in range(1, ctx.train_end + 1):
            idx_c = np.flatnonzero(train_mask & (node_steps == c)).astype(np.int32)
            if len(idx_c) > 0:
                train_by_cutoff[c] = idx_c

        val_subs = prebuild_exact_hetero_val_subgraphs(
            store=ctx.store,
            target_node_type=target_nt,
            val_labeled_mask=val_mask,
            edge_types=spec.relations,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
            temporal_mode=temporal_mode,
        )
        val_global_idx = np.flatnonzero(val_mask)
        y_val_np = y_all[val_global_idx]

        history: list[dict[str, Any]] = []
        best_val_ap = -1.0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        optimizer_steps = 0

        t_train0 = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            model.train()
            rng_ep = np.random.default_rng(seed * 10007 + epoch)
            cutoffs_order = list(train_by_cutoff.keys())
            rng_ep.shuffle(cutoffs_order)

            ep_loss_sum = 0.0
            ep_count = 0

            for c in cutoffs_order:
                c_nodes = train_by_cutoff[c]
                perm = c_nodes[rng_ep.permutation(len(c_nodes))]
                for start in range(0, len(perm), batch_size):
                    seeds_b = perm[start : start + batch_size]
                    sub = sample_k_hop_hetero_subgraph(
                        store=ctx.store,
                        target_node_type=target_nt,
                        seed_targets=seeds_b,
                        edge_types=spec.relations,
                        cutoff=c,
                        fanouts=fanouts,
                        fanout_policy=fanout_policy,
                        temporal_mode=temporal_mode,
                        seed=seed,
                        epoch=epoch,
                    )
                    x_t, ei_t = _subgraph_to_device_tensors(sub, x_by_type, device)
                    y_t = torch.from_numpy(y_all[seeds_b].astype(np.float32)).to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x_t, ei_t)
                    loss = criterion(logits[: sub.num_seed_targets], y_t)
                    loss.backward()
                    optimizer.step()
                    optimizer_steps += 1
                    n_s = sub.num_seed_targets
                    ep_loss_sum += float(loss.item()) * n_s
                    ep_count += n_s
                    del x_t, ei_t, y_t, logits, loss

            train_loss = ep_loss_sum / max(ep_count, 1)
            _, va_probs, _ = eval_exact_hetero_cutoffs(
                model=model,
                ctx=ctx,
                spec=spec,
                device=device,
                temporal_mode=temporal_mode,
                precomputed_val_subgraphs=val_subs,
            )
            ev = compute_metrics(y_val_np, va_probs, threshold=0.5, include_ranking=False)
            val_ap = float(ev["metrics"]["average_precision"])
            val_auc = float(ev["metrics"]["roc_auc"])
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_ap": val_ap,
                    "val_roc_auc": val_auc,
                    "optimizer_steps": optimizer_steps,
                }
            )
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        train_sec = float(time.perf_counter() - t_train0)
        assert best_state is not None
        model.load_state_dict(best_state)

        t_inf0 = time.perf_counter()
        v_idx, best_val_probs, val_c_stats = eval_exact_hetero_cutoffs(
            model=model,
            ctx=ctx,
            spec=spec,
            device=device,
            temporal_mode=temporal_mode,
            precomputed_val_subgraphs=val_subs,
        )
        inf_sec = float(time.perf_counter() - t_inf0)

        m_ref = compute_metrics(y_val_np, best_val_probs, threshold=0.5, include_ranking=False)
        thr_sel = select_threshold(y_val_np, best_val_probs, objective="f1")
        opt_thr = 0.5 if thr_sel.threshold is None else float(thr_sel.threshold)
        m_opt = compute_metrics(y_val_np, best_val_probs, threshold=opt_thr, include_ranking=False)

        # Stage all artifacts atomically in sibling staging dir before promotion
        staging = run_dir.parent / f".{run_dir.name}.staging_{os.getpid()}_{time.time_ns()}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            ckpt_path = staging / "model_best.pt"
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "variant_id": spec.variant_id,
                    "task": spec.task,
                    "seed": seed,
                    "state_dict": best_state,
                    "model_kwargs": {
                        "in_channels_by_type": ctx.in_channels_by_type(),
                        "edge_types": [list(r) for r in spec.relations],
                        "target_node_type": target_nt,
                        "hidden_dim": hidden_dim,
                        "num_layers": num_layers,
                        "dropout": dropout,
                        "activation": activation,
                        "relation_aggregation": "nonempty_mean",
                    },
                },
                ckpt_path,
            )

            # Independent reload parity check from staged checkpoint
            reloaded = build_hetero_graphsage_model(
                in_channels_by_type=ctx.in_channels_by_type(),
                edge_types=spec.relations,
                target_node_type=target_nt,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                activation=activation,
            ).to(device)
            ckpt_loaded = torch.load(ckpt_path, map_location=device, weights_only=True)
            reloaded.load_state_dict(ckpt_loaded["state_dict"])
            _, rel_probs, _ = eval_exact_hetero_cutoffs(
                model=reloaded,
                ctx=ctx,
                spec=spec,
                device=device,
                temporal_mode=temporal_mode,
                precomputed_val_subgraphs=val_subs,
            )
            reload_diff = (
                float(np.max(np.abs(best_val_probs - rel_probs))) if len(rel_probs) else 0.0
            )
            if reload_diff > 1e-5:
                raise RuntimeError(
                    f"Checkpoint reload parity failed for {spec.variant_id}: max_diff={reload_diff:.3e}"
                )

            pred_df = pd.DataFrame(
                {
                    "entity_id": entity_ids[v_idx],
                    "cutoff_step": node_steps[v_idx].astype(np.int64),
                    "y_true": y_val_np.astype(np.int64),
                    "y_prob": best_val_probs,
                }
            )
            pred_df.to_csv(staging / "validation_predictions.csv", index=False)
            pd.DataFrame(history).to_csv(staging / "training_history.csv", index=False)
            joblib.dump(
                {"tx_scaler": ctx.tx_scaler, "addr_scaler": ctx.addr_scaler},
                staging / "scalers.joblib",
            )

            (staging / "config.json").write_text(
                json.dumps(eff_cfg, indent=2, sort_keys=True), encoding="utf-8"
            )

            peak_cuda_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                if device.type == "cuda"
                else 0.0
            )
            summary = {
                "schema_version": SCHEMA_VERSION,
                "execution_status": "completed",
                "held_out_evaluated": False,
                "canonical_config_sha256": cfg_sha,
                "variant_id": spec.variant_id,
                "task": spec.task,
                "seed": seed,
                "total_parameters": bd["total_parameters"],
                "trainable_parameters": bd["trainable_parameters"],
                "best_epoch": best_epoch,
                "total_epochs": len(history),
                "optimizer_steps": optimizer_steps,
                "val_ap": float(m_ref["metrics"]["average_precision"]),
                "val_roc_auc": float(m_ref["metrics"]["roc_auc"]),
                "val_f1_05": float(m_ref["metrics"]["f1"]),
                "val_threshold_opt": opt_thr,
                "val_f1_opt": float(m_opt["metrics"]["f1"]),
                "val_precision_opt": float(m_opt["metrics"]["precision"]),
                "val_recall_opt": float(m_opt["metrics"]["recall"]),
                "val_mcc_opt": (
                    None if m_opt["metrics"]["mcc"] is None else float(m_opt["metrics"]["mcc"])
                ),
                "train_duration_sec": train_sec,
                "inference_duration_sec": inf_sec,
                "peak_cuda_mb": peak_cuda_mb,
                "peak_cpu_rss_mb": _peak_rss_mb(),
                "reload_max_abs_diff": reload_diff,
                "val_cutoff_stats": val_c_stats,
                "environment": env_info,
                "completed_utc": datetime.now(UTC).isoformat(),
            }
            (staging / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )

            artifact_hashes = {
                fname: _sha256_file(staging / fname)
                for fname in REQUIRED_RUN_ARTIFACTS
                if fname != "artifact_manifest.json"
            }
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "canonical_config_sha256": cfg_sha,
                "source_fingerprint_sha256": source_fp["combined_sha256"],
                "dataset_required_sha256": ctx.dataset_fingerprints["combined_required_sha256"],
                "artifact_sha256": artifact_hashes,
                "provenance_note": (
                    "Self-generated SHA-256 hashes verify local artifact integrity and "
                    "reproducibility consistency, not independently authenticated provenance."
                ),
            }
            (staging / "artifact_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )

            validate_completed_run(staging, eff_cfg)
            os.replace(str(staging), str(run_dir))
            return validate_completed_run(run_dir, eff_cfg)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Milestone 4.4.1 — Heterogeneous GraphSAGE Audit, CUDA Preflight, and Runner."
    )
    parser.add_argument(
        "--task",
        choices=("transaction", "address", "all"),
        default="all",
        help="Target classification task to audit, preflight, or run.",
    )
    parser.add_argument(
        "--mode",
        choices=("audit", "preflight", "run"),
        default="preflight",
        help="Execution mode: audit (read-only stats), preflight (zero-step CUDA check), or run (training).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of explicit variant IDs (e.g. HTX_T0_tx_only HADDR_A1_bipartite).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional explicit path to Elliptic++ raw CSV directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output root for trained runs (only mutated in --mode run).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Report directory for audit/preflight tables when --write-artifacts is set.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu", "auto"),
        default=None,
        help="Compute device override.",
    )
    parser.add_argument("--hidden-dim", type=int, default=None, help="Hidden dimension override.")
    parser.add_argument(
        "--num-layers", type=int, default=None, help="Message-passing layers override."
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Maximum epochs override.")
    parser.add_argument(
        "--patience", type=int, default=None, help="Early-stopping patience override."
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size override.")
    parser.add_argument(
        "--fanouts",
        nargs="+",
        type=int,
        default=None,
        help="Per-hop fanout budgets (default: 15 10).",
    )
    parser.add_argument(
        "--fanout-policy",
        choices=SUPPORTED_FANOUT_POLICIES,
        default=None,
        help="Whether fanouts cap total neighbors across all relations (waterfill) or per relation.",
    )
    parser.add_argument(
        "--temporal-mode",
        choices=SUPPORTED_TEMPORAL_MODES,
        default=None,
        help="Cutoff graph semantics: cumulative_prefix (default) or snapshot_isolated.",
    )
    parser.add_argument(
        "--permission-basis-doc",
        type=Path,
        default=None,
        help="Path to verified Elliptic++ academic research permission document.",
    )
    parser.add_argument(
        "--recover-incomplete",
        action="store_true",
        help="Authorize lock-protected cleanup of incomplete run directories during --mode run.",
    )
    parser.add_argument(
        "--write-artifacts",
        action="store_true",
        help="Write audit/preflight CSV and JSON artifacts into --report-dir.",
    )
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested via --device cuda, but torch.cuda.is_available() is False."
        )
    return torch.device(device_arg)


def _resolve_selected_variants(
    registry: dict[str, HeteroVariantSpec],
    *,
    task: str,
    requested: Iterable[str] | None,
) -> list[HeteroVariantSpec]:
    if requested is not None:
        out: list[HeteroVariantSpec] = []
        for vid in requested:
            if vid not in registry:
                raise ValueError(f"Unknown variant ID {vid!r}; available: {sorted(registry)}")
            spec = registry[vid]
            if task != "all" and spec.task != task:
                raise ValueError(
                    f"Variant {vid!r} targets task={spec.task!r}, incompatible with --task {task!r}."
                )
            out.append(spec)
        return out
    return [v for v in registry.values() if task == "all" or v.task == task]


def main(
    argv: Sequence[str] | None = None,
    *,
    dataset_override: EllipticPlusPlusDataset | None = None,
) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    registry = parse_variants_from_config(cfg)
    selected = _resolve_selected_variants(registry, task=args.task, requested=args.variants)
    if not selected:
        raise ValueError("No experiment variants selected.")

    exp_cfg = cfg.get("experiment", {})
    split_cfg = cfg.get("split", {})
    graph_cfg = cfg.get("graph", {})
    model_cfg = cfg.get("model", {})
    tr_cfg = cfg.get("training", {})

    seed = int(args.seed if args.seed is not None else exp_cfg.get("seed", 42))
    device_str = str(args.device if args.device is not None else exp_cfg.get("device", "cuda"))
    hidden_dim = int(
        args.hidden_dim if args.hidden_dim is not None else model_cfg.get("hidden_dim", 64)
    )
    num_layers = int(
        args.num_layers if args.num_layers is not None else model_cfg.get("num_layers", 2)
    )
    dropout = float(model_cfg.get("dropout", 0.3))
    activation: Literal["relu"] = str(model_cfg.get("activation", "relu"))  # type: ignore[assignment]
    lr = float(tr_cfg.get("learning_rate", 0.001))
    weight_decay = float(tr_cfg.get("weight_decay", 0.0005))
    max_epochs = int(
        args.max_epochs if args.max_epochs is not None else tr_cfg.get("max_epochs", 200)
    )
    patience = int(args.patience if args.patience is not None else tr_cfg.get("patience", 20))
    batch_size = int(
        args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 1024)
    )
    fanouts = tuple(
        int(f)
        for f in (args.fanouts if args.fanouts is not None else tr_cfg.get("fanouts", [15, 10]))
    )
    fanout_policy: FanoutPolicy = str(
        args.fanout_policy
        if args.fanout_policy is not None
        else tr_cfg.get("fanout_policy", "total_budget_waterfill")
    )  # type: ignore[assignment]
    temporal_mode: TemporalMode = str(
        args.temporal_mode
        if args.temporal_mode is not None
        else graph_cfg.get("temporal_mode", "cumulative_prefix")
    )  # type: ignore[assignment]
    train_end = int(split_cfg.get("train_end", 29))
    val_end = int(split_cfg.get("val_end", 34))
    test_end = int(split_cfg.get("test_end", 49))

    output_root = (
        args.output_root
        if args.output_root is not None
        else (ROOT / str(exp_cfg.get("output_root", DEFAULT_OUTPUT_ROOT)))
    )
    report_dir = (
        args.report_dir
        if args.report_dir is not None
        else (ROOT / str(exp_cfg.get("report_dir", DEFAULT_REPORT_DIR)))
    )
    permission_doc = (
        args.permission_basis_doc
        if args.permission_basis_doc is not None
        else (ROOT / str(exp_cfg.get("permission_basis_doc", DEFAULT_PERMISSION_DOC)))
    )

    assert_not_protected(output_root)
    if dataset_override is None:
        permission_meta = verify_permission_basis(permission_doc)
    else:
        permission_meta = {"permission_doc": "synthetic_fixture", "verified": True}

    include_projected = any(v.uses_projected_control for v in selected) or args.mode == "audit"
    ctx = prepare_hetero_context(
        dataset_override=dataset_override,
        data_dir=args.data_dir,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
        include_projected_addr_control=include_projected,
        projection_seed=42,
    )

    if args.mode == "audit":
        out = run_audit_mode(
            ctx,
            selected,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            fanouts=fanouts,
            fanout_policy=fanout_policy,
            temporal_mode=temporal_mode,
            seed=seed,
            report_dir=report_dir,
            write_artifacts=args.write_artifacts,
        )
        print(
            f"[AUDIT] Completed: {len(selected)} variants, "
            f"tx_val={ctx.cohorts['transaction']['n_val_labeled']} "
            f"(pos={ctx.cohorts['transaction']['n_val_positives']}), "
            f"addr_val={ctx.cohorts['address']['n_val_labeled']} "
            f"(pos={ctx.cohorts['address']['n_val_positives']}), "
            f"graph_store={ctx.store.storage_mb:.2f} MB."
        )
        return out

    device = _resolve_device(device_str)
    if args.mode == "preflight":
        out = run_preflight_mode(
            ctx,
            selected,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            fanouts=fanouts,
            fanout_policy=fanout_policy,
            temporal_mode=temporal_mode,
            seed=seed,
            device=device,
            output_root=output_root,
            report_dir=report_dir,
            permission_meta=permission_meta,
            write_artifacts=args.write_artifacts,
        )
        print(
            f"[PREFLIGHT] Passed ({len(selected)} variants on {device}, 0 optimizer steps). "
            f"Est pilot (60ep): {out['runtime_estimates_minutes']['recommended_pilot_8_runs_60ep_est_min']} min; "
            f"ceiling (200ep): {out['runtime_estimates_minutes']['recommended_pilot_8_runs_200ep_ceiling_min']} min."
        )
        return out

    if args.mode == "run":
        summaries: dict[str, Any] = {}
        for spec in selected:
            summaries[spec.variant_id] = run_single_hetero_experiment(
                ctx=ctx,
                spec=spec,
                output_root=output_root,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                activation=activation,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                fanouts=fanouts,
                fanout_policy=fanout_policy,
                temporal_mode=temporal_mode,
                seed=seed,
                device=device,
                permission_meta=permission_meta,
                recover_incomplete=args.recover_incomplete,
            )
            print(
                f"[RUN] {spec.variant_id} seed={seed}: val_ap={summaries[spec.variant_id]['val_ap']:.6f} "
                f"(best_epoch={summaries[spec.variant_id]['best_epoch']})"
            )
        return {"mode": "run", "results": summaries}

    raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    main()
