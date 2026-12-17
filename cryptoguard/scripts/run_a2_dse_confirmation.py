"""Milestone 4.3.2 — Bounded Nine-Run Address A2 Directed Structural Encoding (DSE) Runner.

Implements the prespecified 3-configuration x 3-seed (``42, 123, 2024``) Address A2 extension
on the Directional GraphSAGE MEAN (``direction_mode="separate"``) backbone:

- ``A2_C0_dir_baseline``:      19 original first-appearance A2 features, h=64 (16,129 params)
- ``A2_C1_dir_dse``:           19 A2 + 6 cutoff-specific DSE features, h=64 (17,281 params)
- ``A2_C2_dir_noise_control``: 19 A2 + 6 fixed entity-aligned N(0,1) noise, h=64 (17,281 params)

Key temporal, preprocessing, and memory guarantees:
1. Never materializes or accesses held-out steps ``> val_end`` (``35..49``).
2. Computes 6d DSE strictly on each cumulative prefix graph ``G_{<= c}`` (``c = 1..34``) using
   iterative ``float64`` sparse matrix-vector products with ``check_closed_walks=False``
   (never constructs explicit adjacency powers ``A @ A``).
3. Applies cutoff-specific DSE features uniformly to target nodes, 1st-hop context nodes,
   2nd-hop context nodes, and all active exact-validation nodes at target cutoff ``c``.
4. Fits train-only preprocessing ONCE on exactly one observation per eligible training address
   at its first-appearance cutoff within steps ``1..29``, freezes the scaler, and applies it to
   all cutoff-dependent context and validation features.
5. Uses exact 2-hop dependency-induced cutoff validation (zero fanout truncation, empirically
   verified to ``max_abs_prob_diff = 1.49e-7`` against full-graph M4.3 validation) and optional
   cryptographically verified read-only ``mmap`` context caching so CPU CSV/audit memory never
   competes with CUDA DLL commit charge on 16 GiB RAM / 8 GiB VRAM laptops.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
import sklearn
import torch
import torch_geometric
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.data.elliptic_pp import (
    REL_ADDR_INPUT_TO_TX,
    REL_TX_OUTPUT_TO_ADDR,
    EllipticPlusPlusDataset,
    EllipticPlusPlusLoader,
    ProjectedAddressGraph,
    SampledSubgraph,
    build_address_split,
    extract_historical_topology_features,
    preprocess_node_features,
    project_timestamped_addr_edges,
    sample_k_hop_temporal_subgraph,
)
from cryptoguard.data.scaling import TrainOnlyStandardScaler
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.graph.encodings import (
    DirectedSEConfig,
    compute_cutoff_historical_encodings,
)
from cryptoguard.models.gnn import build_gnn_model, build_gnn_optimizer_param_groups

SCHEMA_VERSION = "4.3.2-a2-dse-confirmation-1.0"
A2_NOISE_RNG_SALT = 94322
NOISE_DIM = 6
A2_CONFIRMATION_SEEDS: tuple[int, ...] = (42, 123, 2024)
A2_DSE_CONFIG = DirectedSEConfig(
    max_hops=3,
    apply_log1p=True,
    remove_self_loops=True,
    deduplicate_edges=True,
    check_closed_walks=False,
)

DEFAULT_OUTPUT_ROOT = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_confirmation"
)
DEFAULT_REPORT_DIR = ROOT / "reports" / "milestone_4_3_2_a2"

PROTECTED_ROOTS: tuple[Path, ...] = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_encoding",
    ROOT
    / "experiments"
    / "elliptic_pp"
    / "gnn"
    / "structural_positional_confirmation"
    / "transaction_t4",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_ablation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_confirmation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "transaction",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "address",
    ROOT / "experiments" / "elliptic_pp" / "tabular",
    ROOT / "experiments" / "gnn",
    ROOT / "experiments" / "tabular",
)

ExtraFeatureMode = Literal["none", "directed_se", "noise_6d"]


@dataclass(frozen=True)
class A2VariantSpec:
    """Prespecified Milestone 4.3.2 Address A2 DSE confirmation variant."""

    variant_id: str
    label: str
    extra_feature_mode: ExtraFeatureMode
    expected_input_dim: int
    hidden_dim: int
    expected_params: int
    control_role: str


A2_VARIANTS: tuple[A2VariantSpec, ...] = (
    A2VariantSpec(
        variant_id="A2_C0_dir_baseline",
        label="A2 Dir-GraphSAGE MEAN (19d baseline, h=64)",
        extra_feature_mode="none",
        expected_input_dim=19,
        hidden_dim=64,
        expected_params=16_129,
        control_role="Directional GraphSAGE MEAN baseline on original 19 first-appearance A2 features",
    ),
    A2VariantSpec(
        variant_id="A2_C1_dir_dse",
        label="A2 Dir-GraphSAGE MEAN + Cutoff DSE (25d, h=64)",
        extra_feature_mode="directed_se",
        expected_input_dim=25,
        hidden_dim=64,
        expected_params=17_281,
        control_role="Cutoff-specific 6d Directed Structural Encoding concatenated with 19d A2 features",
    ),
    A2VariantSpec(
        variant_id="A2_C2_dir_noise_control",
        label="A2 Dir-GraphSAGE MEAN + 6d Noise Control (25d, h=64)",
        extra_feature_mode="noise_6d",
        expected_input_dim=25,
        hidden_dim=64,
        expected_params=17_281,
        control_role="Exact input-shape & parameter-matched fixed 6d N(0,1) entity-aligned noise control",
    ),
)

A2_VARIANT_BY_ID: dict[str, A2VariantSpec] = {v.variant_id: v for v in A2_VARIANTS}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode())
    h.update(str(c.dtype).encode())
    h.update(c.tobytes())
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
            raise ValueError(
                f"Refusing to write inside protected experiment namespace: {path} (matches {prot})."
            )


def collect_a2_source_fingerprint() -> dict[str, Any]:
    """Deterministic SHA-256 fingerprint of the A2 DSE production dependency closure."""
    rel_files = sorted(
        [
            "scripts/run_a2_dse_confirmation.py",
            "src/cryptoguard/graph/encodings/__init__.py",
            "src/cryptoguard/graph/encodings/directed_se.py",
            "src/cryptoguard/graph/encodings/pipeline.py",
            "src/cryptoguard/models/gnn/__init__.py",
            "src/cryptoguard/models/gnn/graphsage.py",
            "src/cryptoguard/data/elliptic_pp/historical_topology.py",
            "src/cryptoguard/data/elliptic_pp/homogeneous_graphs.py",
            "src/cryptoguard/data/elliptic_pp/loader.py",
            "src/cryptoguard/data/elliptic_pp/splits.py",
            "src/cryptoguard/data/scaling.py",
            "src/cryptoguard/evaluation/metrics.py",
            "src/cryptoguard/evaluation/thresholding.py",
        ]
    )
    file_hashes: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in rel_files:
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


def _hash_prefix_graph_state(
    cutoff: int,
    active_node_indices: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_first_step: np.ndarray,
    active_mask: np.ndarray,
) -> str:
    """Cryptographic fingerprint binding a cached cutoff DSE entry to exact G_{<= cutoff}."""
    h = hashlib.sha256()
    h.update(f"cutoff={int(cutoff)}|".encode())
    h.update(np.ascontiguousarray(active_node_indices, dtype=np.int32).tobytes())
    if len(edge_src) > 0:
        em = (edge_first_step <= cutoff) & active_mask[edge_src] & active_mask[edge_dst]
        h.update(np.ascontiguousarray(edge_src[em], dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(edge_dst[em], dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(edge_first_step[em], dtype=np.int16).tobytes())
    return h.hexdigest()


@dataclass
class CutoffDSEEntry:
    """Memory-efficient compact DSE representation strictly for one historical cutoff ``c``."""

    cutoff: int
    graph_prefix_sha256: str
    dse_config_sha256: str
    active_node_indices: np.ndarray  # sorted int32 global address IDs (1 <= first_seen <= c)
    raw_features: np.ndarray  # float32, shape (n_act, 6)
    scaled_features: np.ndarray | None  # float32, shape (n_act, 6) after frozen train-only scaler
    feature_sha256: str
    build_duration_sec: float
    diagnostics: dict[str, Any]

    @property
    def n_active(self) -> int:
        return len(self.active_node_indices)

    def raw_storage_bytes(self) -> int:
        return int(self.active_node_indices.nbytes + self.raw_features.nbytes)

    def scaled_storage_bytes(self) -> int:
        sc_b = self.scaled_features.nbytes if self.scaled_features is not None else 0
        return int(self.active_node_indices.nbytes + sc_b)


class CutoffDSEStore:
    """Cutoff-indexed compact DSE store enforcing identity validation and prefix isolation."""

    def __init__(
        self,
        *,
        entries: dict[int, CutoffDSEEntry],
        feature_names: tuple[str, ...],
        dse_config: DirectedSEConfig,
        total_build_duration_sec: float,
    ) -> None:
        self.entries = entries
        self.feature_names = feature_names
        self.dse_config = dse_config
        self.dse_config_sha256 = _canonical_json_sha256(dse_config.to_dict())
        self.total_build_duration_sec = float(total_build_duration_sec)
        self.scaler_fingerprint: str | None = None

    @classmethod
    def build_from_projected_graph(
        cls,
        *,
        num_addresses: int,
        node_first_step: np.ndarray,
        address_ids: np.ndarray,
        proj: ProjectedAddressGraph,
        target_cutoffs: list[int] | tuple[int, ...],
        dse_config: DirectedSEConfig = A2_DSE_CONFIG,
    ) -> CutoffDSEStore:
        """Build compact DSE entries for every cutoff using ``compute_cutoff_historical_encodings``."""
        if dse_config.check_closed_walks:
            raise ValueError(
                "A2 cumulative graph DSE must set check_closed_walks=False so explicit "
                "adjacency powers (A @ A) are never materialized."
            )
        t0 = time.perf_counter()
        cutoffs = [int(c) for c in target_cutoffs]
        enc_map = compute_cutoff_historical_encodings(
            num_nodes=num_addresses,
            node_first_step=node_first_step,
            entity_ids=address_ids,
            edge_src=proj.edge_src,
            edge_dst=proj.edge_dst,
            edge_first_step=proj.edge_first_step,
            target_cutoffs=cutoffs,
            encoding_kind="directed_se",
            dse_config=dse_config,
            compact=True,
        )
        cfg_sha = _canonical_json_sha256(dse_config.to_dict())
        entries: dict[int, CutoffDSEEntry] = {}
        feature_names: tuple[str, ...] = ()
        for c in cutoffs:
            res_c = enc_map[c]
            assert res_c.active_node_indices is not None
            if not feature_names:
                feature_names = res_c.feature_names
            prefix_sha = _hash_prefix_graph_state(
                cutoff=c,
                active_node_indices=res_c.active_node_indices,
                edge_src=proj.edge_src,
                edge_dst=proj.edge_dst,
                edge_first_step=proj.edge_first_step,
                active_mask=res_c.eligible_mask,
            )
            entries[c] = CutoffDSEEntry(
                cutoff=c,
                graph_prefix_sha256=prefix_sha,
                dse_config_sha256=cfg_sha,
                active_node_indices=res_c.active_node_indices,
                raw_features=res_c.features,
                scaled_features=None,
                feature_sha256=res_c.feature_sha256,
                build_duration_sec=res_c.build_duration_sec,
                diagnostics=dict(res_c.aggregate_diagnostics),
            )
        total_sec = float(time.perf_counter() - t0)
        return cls(
            entries=entries,
            feature_names=feature_names,
            dse_config=dse_config,
            total_build_duration_sec=total_sec,
        )

    def combined_feature_sha256(self) -> str:
        h = hashlib.sha256()
        for c in sorted(self.entries):
            e = self.entries[c]
            h.update(f"{c}:{e.graph_prefix_sha256}:{e.feature_sha256}\n".encode())
        return h.hexdigest()

    def total_raw_storage_mb(self) -> float:
        return float(sum(e.raw_storage_bytes() for e in self.entries.values()) / (1024 * 1024))

    def total_scaled_storage_mb(self) -> float:
        return float(sum(e.scaled_storage_bytes() for e in self.entries.values()) / (1024 * 1024))

    def validate_entry(
        self,
        cutoff: int,
        *,
        expected_graph_prefix_sha256: str | None = None,
        expected_dse_config_sha256: str | None = None,
    ) -> CutoffDSEEntry:
        """Verify cache cutoff identity and reject mismatched entries explicitly."""
        c = int(cutoff)
        if c not in self.entries:
            raise KeyError(f"CutoffDSEStore missing entry for cutoff={c}.")
        entry = self.entries[c]
        if entry.cutoff != c:
            raise ValueError(
                f"Cache cutoff identity mismatch: key={c} holds entry.cutoff={entry.cutoff}."
            )
        if (
            expected_graph_prefix_sha256 is not None
            and entry.graph_prefix_sha256 != expected_graph_prefix_sha256
        ):
            raise ValueError(
                f"Cache invalidated for cutoff={c}: graph_prefix_sha256 mismatch "
                f"({entry.graph_prefix_sha256[:12]} != {expected_graph_prefix_sha256[:12]})."
            )
        if (
            expected_dse_config_sha256 is not None
            and entry.dse_config_sha256 != expected_dse_config_sha256
        ):
            raise ValueError(
                f"Cache invalidated for cutoff={c}: dse_config_sha256 mismatch "
                f"({entry.dse_config_sha256[:12]} != {expected_dse_config_sha256[:12]})."
            )
        return entry

    def save_cache(self, cache_path: Path) -> None:
        """Persist compact cutoff DSE entries alongside cutoff identity hashes."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "feature_names": self.feature_names,
            "dse_config": self.dse_config.to_dict(),
            "dse_config_sha256": self.dse_config_sha256,
            "entries": {
                c: {
                    "cutoff": e.cutoff,
                    "graph_prefix_sha256": e.graph_prefix_sha256,
                    "dse_config_sha256": e.dse_config_sha256,
                    "active_node_indices": e.active_node_indices,
                    "raw_features": e.raw_features,
                    "feature_sha256": e.feature_sha256,
                    "build_duration_sec": e.build_duration_sec,
                    "diagnostics": e.diagnostics,
                }
                for c, e in self.entries.items()
            },
        }
        joblib.dump(payload, cache_path, compress=0)

    @classmethod
    def load_and_validate_cache(
        cls,
        cache_path: Path,
        *,
        expected_prefix_hashes: dict[int, str],
        expected_dse_config: DirectedSEConfig = A2_DSE_CONFIG,
    ) -> CutoffDSEStore:
        """Load disk cache and reject if any cutoff, graph prefix hash, or feature hash differs."""
        payload = joblib.load(cache_path)
        exp_cfg_sha = _canonical_json_sha256(expected_dse_config.to_dict())
        if payload.get("dse_config_sha256") != exp_cfg_sha:
            raise ValueError("Disk DSE cache invalidated: dse_config_sha256 mismatch.")
        raw_entries: dict[int, dict[str, Any]] = payload["entries"]
        entries: dict[int, CutoffDSEEntry] = {}
        for c, exp_prefix_sha in sorted(expected_prefix_hashes.items()):
            if c not in raw_entries:
                raise ValueError(f"Disk DSE cache invalidated: missing cutoff={c}.")
            rec = raw_entries[c]
            if int(rec["cutoff"]) != int(c):
                raise ValueError(
                    f"Disk DSE cache invalidated: key={c} != entry cutoff={rec['cutoff']}."
                )
            if rec["graph_prefix_sha256"] != exp_prefix_sha:
                raise ValueError(
                    f"Disk DSE cache invalidated for cutoff={c}: graph_prefix_sha256 mismatch."
                )
            if rec["dse_config_sha256"] != exp_cfg_sha:
                raise ValueError(
                    f"Disk DSE cache invalidated for cutoff={c}: entry dse_config_sha256 mismatch."
                )
            raw_f = np.ascontiguousarray(rec["raw_features"], dtype=np.float32)
            actual_sha = _array_sha256(raw_f)
            if actual_sha != rec["feature_sha256"]:
                raise ValueError(
                    f"Disk DSE cache corrupted for cutoff={c}: feature_sha256 mismatch."
                )
            entries[c] = CutoffDSEEntry(
                cutoff=int(c),
                graph_prefix_sha256=str(rec["graph_prefix_sha256"]),
                dse_config_sha256=str(rec["dse_config_sha256"]),
                active_node_indices=np.ascontiguousarray(
                    rec["active_node_indices"], dtype=np.int32
                ),
                raw_features=raw_f,
                scaled_features=None,
                feature_sha256=actual_sha,
                build_duration_sec=float(rec["build_duration_sec"]),
                diagnostics=dict(rec["diagnostics"]),
            )
        return cls(
            entries=entries,
            feature_names=tuple(payload["feature_names"]),
            dse_config=expected_dse_config,
            total_build_duration_sec=sum(e.build_duration_sec for e in entries.values()),
        )

    def release_raw_features(self) -> None:
        """Drop unscaled raw DSE buffers after audit & frozen scaling."""
        for e in self.entries.values():
            if e.scaled_features is None:
                raise RuntimeError("Cannot release raw_features before applying frozen scaler.")
            e.raw_features = np.empty((0, len(self.feature_names)), dtype=np.float32)

    def gather_raw(self, cutoff: int, global_node_ids: np.ndarray) -> np.ndarray:
        """Return exact cutoff-``c`` raw DSE vectors for ``global_node_ids`` with strict alignment."""
        entry = self.validate_entry(cutoff)
        gids = np.asarray(global_node_ids, dtype=np.int32)
        if len(gids) == 0:
            return np.empty((0, len(self.feature_names)), dtype=np.float32)
        active = entry.active_node_indices
        pos = np.searchsorted(active, gids)
        if np.any(pos >= len(active)) or not np.array_equal(active[pos], gids):
            raise ValueError(
                f"Temporal/alignment violation at cutoff={cutoff}: requested node IDs are not "
                "active in G_{<= cutoff}."
            )
        return entry.raw_features[pos]

    def gather_scaled(self, cutoff: int, global_node_ids: np.ndarray) -> np.ndarray:
        """Return exact cutoff-``c`` frozen-scaled DSE vectors for ``global_node_ids``."""
        entry = self.validate_entry(cutoff)
        if entry.scaled_features is None:
            raise RuntimeError(
                "CutoffDSEStore has not been scaled with a frozen train-only scaler."
            )
        gids = np.asarray(global_node_ids, dtype=np.int32)
        if len(gids) == 0:
            return np.empty((0, len(self.feature_names)), dtype=np.float32)
        active = entry.active_node_indices
        pos = np.searchsorted(active, gids)
        if np.any(pos >= len(active)) or not np.array_equal(active[pos], gids):
            raise ValueError(
                f"Temporal/alignment violation at cutoff={cutoff}: requested node IDs are not "
                "active in G_{<= cutoff}."
            )
        return entry.scaled_features[pos]

    def extract_first_appearance_matrix(
        self,
        node_first_step: np.ndarray,
        target_indices: np.ndarray,
    ) -> np.ndarray:
        """Extract exactly ONE raw DSE vector per address at its first-appearance cutoff."""
        t_idx = np.asarray(target_indices, dtype=np.int32)
        out = np.empty((len(t_idx), len(self.feature_names)), dtype=np.float32)
        seen = np.zeros(len(t_idx), dtype=bool)
        steps = np.asarray(node_first_step, dtype=np.int64)[t_idx]
        for c in sorted(int(s) for s in np.unique(steps).tolist()):
            pos_c = np.flatnonzero(steps == c)
            out[pos_c] = self.gather_raw(c, t_idx[pos_c])
            seen[pos_c] = True
        if not bool(np.all(seen)):
            raise RuntimeError("Failed to populate all first-appearance DSE observations.")
        return out

    def apply_frozen_scaler(
        self,
        scaler: TrainOnlyStandardScaler,
        *,
        in_place: bool = False,
    ) -> str:
        """Transform every cutoff entry strictly with a frozen train-only scaler."""
        mean = np.asarray(scaler.mean_, dtype=np.float32)
        scale = np.asarray(scaler.scale_, dtype=np.float32)
        for c in sorted(self.entries):
            e = self.entries[c]
            if in_place:
                buf = e.raw_features
                buf -= mean
                buf /= scale
                e.scaled_features = np.ascontiguousarray(buf, dtype=np.float32)
                e.raw_features = np.empty((0, len(self.feature_names)), dtype=np.float32)
            else:
                e.scaled_features = np.ascontiguousarray(
                    scaler.transform(e.raw_features), dtype=np.float32
                )
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(scaler.mean_, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(scaler.scale_, dtype=np.float64).tobytes())
        self.scaler_fingerprint = h.hexdigest()
        return self.scaler_fingerprint

    def offload_scaled_to_mmap(self, mmap_dir: Path) -> Path:
        """Back scaled cutoff DSE arrays with a read-only file mmap to free private host commit."""
        mmap_dir.mkdir(parents=True, exist_ok=True)
        bin_path = mmap_dir / "a2_dse_scaled_cutoffs.bin"
        offsets: dict[int, tuple[int, tuple[int, int]]] = {}
        dim = len(self.feature_names)
        byte_offset = 0
        with bin_path.open("wb") as fh:
            for c in sorted(self.entries):
                e = self.entries[c]
                if e.scaled_features is None:
                    raise RuntimeError(f"Cutoff {c} not scaled before mmap offload.")
                arr = np.ascontiguousarray(e.scaled_features, dtype=np.float32)
                fh.write(arr.tobytes())
                offsets[c] = (byte_offset, arr.shape)
                byte_offset += arr.nbytes
                e.scaled_features = np.empty((0, dim), dtype=np.float32)
        gc.collect()
        for c, (off, shape) in offsets.items():
            if shape[0] == 0:
                self.entries[c].scaled_features = np.empty(shape, dtype=np.float32)
            else:
                self.entries[c].scaled_features = np.memmap(
                    bin_path, dtype=np.float32, mode="r", offset=off, shape=shape
                )
        return bin_path

    def close_mmaps(self) -> None:
        """Close any read-only memmap handles cleanly (required on Windows before temp cleanup)."""
        for e in self.entries.values():
            arr = e.scaled_features
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()  # type: ignore[union-attr]
            e.scaled_features = None
        gc.collect()


def generate_address_noise_features(
    address_ids: np.ndarray,
    eligible_mask: np.ndarray,
    *,
    seed: int,
    noise_dim: int = NOISE_DIM,
) -> tuple[np.ndarray, tuple[str, ...], str]:
    """Generate deterministic fixed 6d N(0,1) noise aligned to stable address strings.

    Guarantees:
    - Dedicated isolated ``PCG64([int(seed), A2_NOISE_RNG_SALT])`` stream (never touches
      Python ``random``, NumPy global RNG, PyTorch RNG, or temporal-sampling RNG).
    - Sorted canonically by stable address string over ``eligible_mask`` ONLY
      (``1 <= first_seen_step <= val_end``); held-out addresses remain strictly ``0.0``.
    - Fixed across cutoffs and epochs for recurring context nodes.
    """
    ids = np.asarray(address_ids)
    elig = np.asarray(eligible_mask, dtype=bool)
    if ids.ndim != 1 or elig.ndim != 1 or len(ids) != len(elig):
        raise ValueError("address_ids and eligible_mask must be matching 1D arrays.")
    if noise_dim < 1:
        raise ValueError(f"noise_dim must be >= 1, got {noise_dim}.")

    elig_idx = np.flatnonzero(elig)
    elig_vals = ids[elig_idx]
    if elig_vals.dtype != object and not np.issubdtype(elig_vals.dtype, np.str_):
        elig_vals = elig_vals.astype(str)

    canon_ord = np.argsort(elig_vals, kind="mergesort")
    if len(canon_ord) > 1:
        sorted_vals = elig_vals[canon_ord]
        if bool(np.any(sorted_vals[1:] == sorted_vals[:-1])):
            raise ValueError(
                "Eligible address_ids must be unique for entity-aligned noise generation."
            )
        del sorted_vals
    canon_global_idx = elig_idx[canon_ord]
    del elig_vals, canon_ord

    rng = np.random.Generator(np.random.PCG64([int(seed), A2_NOISE_RNG_SALT]))
    noise_canon = rng.standard_normal(size=(len(canon_global_idx), noise_dim)).astype(np.float32)

    out = np.zeros((len(ids), noise_dim), dtype=np.float32)
    out[canon_global_idx] = noise_canon
    del noise_canon, canon_global_idx
    names = tuple(f"a2_noise_ctrl_{j:02d}" for j in range(noise_dim))
    noise_sha = _array_sha256(out[elig_idx])
    return out, names, noise_sha


@dataclass
class A2FeatureProvider:
    """Cutoff-aware feature provider shared across training batches, validation, and reload."""

    variant: A2VariantSpec
    node_first_step: np.ndarray
    x_base_scaled: np.ndarray
    base_feature_names: tuple[str, ...]
    base_scaler: TrainOnlyStandardScaler
    extra_feature_names: tuple[str, ...]
    extra_scaler: TrainOnlyStandardScaler | None
    dse_store: CutoffDSEStore | None
    x_noise_scaled: np.ndarray | None
    val_end: int
    preprocessing_metadata: dict[str, Any]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.base_feature_names + self.extra_feature_names

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)

    def build_batch_features(self, cutoff: int, global_node_ids: np.ndarray) -> np.ndarray:
        """Build exact cutoff-``c`` input matrix for targets, 1st-hop, and 2nd-hop context nodes."""
        c = int(cutoff)
        if c < 1 or c > self.val_end:
            raise ValueError(f"Requested cutoff={c} outside permitted range [1, {self.val_end}].")
        gids = np.asarray(global_node_ids, dtype=np.int32)
        if len(gids) == 0:
            return np.empty((0, self.input_dim), dtype=np.float32)
        steps = self.node_first_step[gids]
        if np.any(steps < 1) or np.any(steps > c):
            raise ValueError(
                f"Temporal violation: requested nodes outside 1 <= first_seen_step <= {c}."
            )
        x_base = self.x_base_scaled[gids]
        if self.variant.extra_feature_mode == "none":
            return np.ascontiguousarray(x_base, dtype=np.float32)
        if self.variant.extra_feature_mode == "directed_se":
            assert self.dse_store is not None
            x_dse = self.dse_store.gather_scaled(c, gids)
            return np.ascontiguousarray(np.concatenate([x_base, x_dse], axis=1), dtype=np.float32)
        if self.variant.extra_feature_mode == "noise_6d":
            assert self.x_noise_scaled is not None
            x_n = self.x_noise_scaled[gids]
            return np.ascontiguousarray(np.concatenate([x_base, x_n], axis=1), dtype=np.float32)
        raise ValueError(f"Unsupported extra_feature_mode: {self.variant.extra_feature_mode!r}")

    def build_full_cutoff_features(self, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(active_nodes_c, x_c)`` for full-cutoff graph inspection/validation."""
        c = int(cutoff)
        if c < 1 or c > self.val_end:
            raise ValueError(f"Requested cutoff={c} outside permitted range [1, {self.val_end}].")
        active_nodes = np.flatnonzero(
            (self.node_first_step >= 1) & (self.node_first_step <= c)
        ).astype(np.int32)
        if self.variant.extra_feature_mode == "directed_se":
            assert self.dse_store is not None
            entry = self.dse_store.validate_entry(c)
            if not np.array_equal(active_nodes, entry.active_node_indices):
                raise ValueError(f"Active node set mismatch between graph and DSE store at c={c}.")
            assert entry.scaled_features is not None
            x_c = np.ascontiguousarray(
                np.concatenate([self.x_base_scaled[active_nodes], entry.scaled_features], axis=1),
                dtype=np.float32,
            )
            return active_nodes, x_c
        return active_nodes, self.build_batch_features(c, active_nodes)


def build_a2_model(
    spec: A2VariantSpec,
    in_channels: int,
    *,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: str = "relu",
) -> nn.Module:
    """Instantiate Directional GraphSAGE MEAN (``direction_mode="separate"``) and check params."""
    if in_channels != spec.expected_input_dim:
        raise ValueError(
            f"Input dimension mismatch for {spec.variant_id}: expected {spec.expected_input_dim}, "
            f"got {in_channels}."
        )
    model = build_gnn_model(
        "graphsage",
        in_channels,
        params={
            "hidden_dim": spec.hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": "separate",
        },
    )
    actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if actual_params != spec.expected_params:
        raise ValueError(
            f"Parameter count mismatch for {spec.variant_id}: expected {spec.expected_params}, "
            f"got {actual_params}."
        )
    return model


def build_a2_sampled_training_batch(
    *,
    batch_seeds: np.ndarray,
    cutoff: int,
    proj: ProjectedAddressGraph,
    feature_provider: A2FeatureProvider,
    y_float_all: np.ndarray,
    fanouts: tuple[int, ...] = (15, 10),
    seed: int = 42,
    epoch: int = 1,
) -> tuple[SampledSubgraph, np.ndarray, np.ndarray]:
    """Build one cutoff-pure dual-direction sampled training mini-batch with cutoff-specific X."""
    sub = sample_k_hop_temporal_subgraph(
        seed_targets=batch_seeds,
        cutoff=cutoff,
        csr_in=proj.csr_in,
        csr_out=proj.csr_out,
        fanouts=fanouts,
        seed=seed,
        epoch=epoch,
    )
    x_b = feature_provider.build_batch_features(cutoff, sub.global_node_ids)
    y_b = y_float_all[batch_seeds]
    return sub, x_b, y_b


def prebuild_exact_val_subgraphs(
    *,
    node_first_step: np.ndarray,
    val_labeled_mask: np.ndarray,
    proj: ProjectedAddressGraph,
    train_end: int = 29,
    val_end: int = 34,
) -> dict[int, tuple[np.ndarray, SampledSubgraph]]:
    """Prebuild exact 2-hop dependency subgraphs (zero truncation) once per validation cutoff."""
    unbounded = (10**9, 10**9)
    out: dict[int, tuple[np.ndarray, SampledSubgraph]] = {}
    for cutoff in range(train_end + 1, val_end + 1):
        step_val_global = np.flatnonzero(val_labeled_mask & (node_first_step == cutoff)).astype(
            np.int32
        )
        if len(step_val_global) == 0:
            continue
        sub_val = sample_k_hop_temporal_subgraph(
            seed_targets=step_val_global,
            cutoff=cutoff,
            csr_in=proj.csr_in,
            csr_out=proj.csr_out,
            fanouts=unbounded,
            seed=0,
            epoch=0,
        )
        out[cutoff] = (step_val_global, sub_val)
    return out


def eval_exact_a2_cutoffs(
    *,
    model: nn.Module,
    feature_provider: A2FeatureProvider,
    node_first_step: np.ndarray,
    val_labeled_mask: np.ndarray,
    proj: ProjectedAddressGraph,
    device: torch.device,
    train_end: int = 29,
    val_end: int = 34,
    precomputed_val_subgraphs: dict[int, tuple[np.ndarray, SampledSubgraph]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cutoff-by-cutoff 2-layer validation across ``train_end + 1 .. val_end``.

    Uses exact 2-hop incoming + outgoing dependency subgraphs inside ``G_{<= cutoff}`` with
    ZERO fanout truncation (mathematically identical to full-graph ``G_{<= cutoff}`` inference
    for 2-layer Directional GraphSAGE MEAN; empirically verified to ``1.49e-7`` on real M4.3 A2).
    """
    model.eval()
    val_global_idx = np.flatnonzero(val_labeled_mask)
    val_probs = np.empty(len(val_global_idx), dtype=np.float64)
    g2pos = np.full(len(node_first_step), -1, dtype=np.int32)
    g2pos[val_global_idx] = np.arange(len(val_global_idx), dtype=np.int32)
    sub_map = (
        precomputed_val_subgraphs
        if precomputed_val_subgraphs is not None
        else prebuild_exact_val_subgraphs(
            node_first_step=node_first_step,
            val_labeled_mask=val_labeled_mask,
            proj=proj,
            train_end=train_end,
            val_end=val_end,
        )
    )

    with torch.inference_mode():
        for cutoff, (step_val_global, sub_val) in sorted(sub_map.items()):
            x_c_np = feature_provider.build_batch_features(cutoff, sub_val.global_node_ids)
            x_t = torch.from_numpy(x_c_np).to(device, non_blocking=False)
            ei_in_t = torch.from_numpy(sub_val.edge_index_in).to(device)
            assert sub_val.edge_index_out is not None
            ei_out_t = torch.from_numpy(sub_val.edge_index_out).to(device)

            logits = model(x_t, ei_in_t, edge_index_out=ei_out_t)
            probs = (
                torch.sigmoid(logits[: sub_val.num_seed_targets])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            val_probs[g2pos[step_val_global]] = probs
            del x_t, ei_in_t, ei_out_t, logits

    return val_global_idx, val_probs


@dataclass
class PreparedA2Context:
    """Shared real/synthetic A2 data, projected graph, base preprocessing, and cutoff DSE store."""

    num_addresses: int
    address_ids: np.ndarray
    node_first_step: np.ndarray
    y_all: np.ndarray
    permitted_mask: np.ndarray
    permitted_idx: np.ndarray
    train_fit_mask: np.ndarray
    train_fit_idx: np.ndarray
    train_labeled_mask: np.ndarray
    val_labeled_mask: np.ndarray
    val_global_idx: np.ndarray
    val_cohort_sha256: str
    train_cohort_sha256: str
    proj: ProjectedAddressGraph
    proj_build_sec: float
    x_base_raw_permitted: np.ndarray
    x_base_scaled_all: np.ndarray
    base_feature_names: tuple[str, ...]
    base_scaler: TrainOnlyStandardScaler
    base_prep_meta: dict[str, Any]
    base_prep_sec: float
    dse_store: CutoffDSEStore
    dse_scaler: TrainOnlyStandardScaler
    dse_prep_meta: dict[str, Any]
    dse_prep_sec: float
    train_end: int
    val_end: int

    def finalize_dse_scaling_in_place(self) -> None:
        """Scale raw DSE buffers in place with the frozen train-only scaler and drop audit copies."""
        any_unscaled = any(e.scaled_features is None for e in self.dse_store.entries.values())
        if any_unscaled:
            self.dse_store.apply_frozen_scaler(self.dse_scaler, in_place=True)
        else:
            self.dse_store.release_raw_features()
        self.x_base_raw_permitted = np.empty((0, len(self.base_feature_names)), dtype=np.float32)
        gc.collect()


def _extract_lightweight_a2_inputs(
    *,
    dataset_override: EllipticPlusPlusDataset | None,
    train_end: int,
    val_end: int,
    projection_seed: int,
) -> tuple[dict[str, Any], float]:
    """Load Elliptic++ skipping unused tx/wallet static feature columns in a tight local scope."""
    t_load0 = time.perf_counter()
    ds = (
        dataset_override
        if dataset_override is not None
        else EllipticPlusPlusLoader().load(
            load_addr_addr=False,
            tx_feature_columns=[],
            addr_feature_columns=[],
        )
    )
    load_sec = float(time.perf_counter() - t_load0)

    addr = ds.addresses
    num_addresses = addr.num_nodes
    address_ids = addr.addresses
    nfs = addr.first_seen_step
    y_raw = addr.y
    y_all = y_raw.astype(np.int64, copy=False)
    split = build_address_split(
        addr,
        ds.address_time,
        protocol="first_appearance_cohort",
        train_end=train_end,
        val_end=val_end,
        test_end=max(49, val_end + 1),
    )

    permitted_mask = (nfs >= 1) & (nfs <= val_end)
    permitted_idx = np.flatnonzero(permitted_mask).astype(np.int32)
    train_fit_mask = split.masks.train_time
    train_fit_idx = np.flatnonzero(train_fit_mask).astype(np.int32)
    train_labeled_mask = split.masks.train_labeled
    val_labeled_mask = split.masks.val_labeled
    train_labeled_idx = np.flatnonzero(train_labeled_mask)
    val_global_idx = np.flatnonzero(val_labeled_mask)

    train_cohort_sha = _canonical_json_sha256(
        {
            "n": len(train_labeled_idx),
            "ids_sha": _array_sha256(
                np.asarray([str(x) for x in address_ids[train_labeled_idx]], dtype="U64")
            ),
            "y_sha": _array_sha256(y_raw[train_labeled_idx]),
        }
    )
    val_cohort_sha = _canonical_json_sha256(
        {
            "n": len(val_global_idx),
            "ids_sha": _array_sha256(
                np.asarray([str(x) for x in address_ids[val_global_idx]], dtype="U64")
            ),
            "y_sha": _array_sha256(y_raw[val_global_idx]),
        }
    )

    t_p0 = time.perf_counter()
    proj = project_timestamped_addr_edges(
        ds, max_time_step=val_end, max_edges_per_tx=None, seed=projection_seed
    )
    proj_sec = float(time.perf_counter() - t_p0)

    t_b0 = time.perf_counter()
    topo = extract_historical_topology_features(
        addr_tx=ds.relations[REL_ADDR_INPUT_TO_TX],
        tx_addr=ds.relations[REL_TX_OUTPUT_TO_ADDR],
        num_addresses=num_addresses,
        target_addr_indices=permitted_idx,
        target_cutoffs=nfs[permitted_idx],
        cutoff_policy="first_appearance_step_close",
    )
    topo_sec = float(time.perf_counter() - t_b0)

    payload = {
        "num_addresses": num_addresses,
        "address_ids": address_ids,
        "node_first_step": nfs,
        "y_all": y_all,
        "permitted_mask": permitted_mask,
        "permitted_idx": permitted_idx,
        "train_fit_mask": train_fit_mask,
        "train_fit_idx": train_fit_idx,
        "train_labeled_mask": train_labeled_mask,
        "val_labeled_mask": val_labeled_mask,
        "val_global_idx": val_global_idx,
        "train_cohort_sha256": train_cohort_sha,
        "val_cohort_sha256": val_cohort_sha,
        "proj": proj,
        "proj_build_sec": proj_sec,
        "x_base_raw_permitted": topo.x,
        "base_feature_names": topo.feature_names,
        "topo_extract_sec": topo_sec,
    }
    del ds, addr, split, topo
    gc.collect()
    return payload, load_sec


def _build_context_from_lightweight_inputs(
    inp: dict[str, Any],
    *,
    train_end: int = 29,
    val_end: int = 34,
    dse_config: DirectedSEConfig = A2_DSE_CONFIG,
    defer_dse_transform: bool = False,
) -> PreparedA2Context:
    """Scale 19d base features, build 34-cutoff compact DSE, and fit frozen train-only scaler."""
    num_addresses = inp["num_addresses"]
    address_ids = inp["address_ids"]
    nfs = inp["node_first_step"]
    permitted_idx = inp["permitted_idx"]
    train_fit_mask = inp["train_fit_mask"]
    train_fit_idx = inp["train_fit_idx"]
    fit_in_permitted = train_fit_mask[permitted_idx]
    x_base_raw_permitted = inp["x_base_raw_permitted"]
    base_feature_names = inp["base_feature_names"]
    proj = inp["proj"]

    t_bs0 = time.perf_counter()
    base_prep = preprocess_node_features(
        x_base_raw_permitted,
        feature_names=base_feature_names,
        fit_mask=fit_in_permitted,
        node_type="address",
        scale=True,
        missing_strategy="train_median",
    )
    assert base_prep.scaler is not None
    base_scaler = base_prep.scaler
    x_base_scaled_all = np.zeros((num_addresses, len(base_feature_names)), dtype=np.float32)
    x_base_scaled_all[permitted_idx] = base_prep.x
    base_prep_sec = float(inp["topo_extract_sec"] + (time.perf_counter() - t_bs0))

    base_scaler_sha = hashlib.sha256(
        np.ascontiguousarray(base_scaler.mean_, dtype=np.float64).tobytes()
        + np.ascontiguousarray(base_scaler.scale_, dtype=np.float64).tobytes()
    ).hexdigest()
    base_prep_meta = {
        "fit_sample_count": int(base_prep.fit_sample_count),
        "expected_train_addresses": len(train_fit_idx),
        "scaled": bool(base_prep.scaled),
        "missing_strategy": base_prep.missing_strategy,
        "imputed_columns": dict(base_prep.imputed_columns),
        "constant_columns_in_fit": list(base_prep.constant_columns_in_fit),
        "scaler_sha256": base_scaler_sha,
        "base_scaled_permitted_sha256": _array_sha256(base_prep.x),
    }
    del base_prep
    gc.collect()

    dse_store = CutoffDSEStore.build_from_projected_graph(
        num_addresses=num_addresses,
        node_first_step=nfs,
        address_ids=address_ids,
        proj=proj,
        target_cutoffs=list(range(1, val_end + 1)),
        dse_config=dse_config,
    )

    t_d0 = time.perf_counter()
    dse_train_first_app = dse_store.extract_first_appearance_matrix(nfs, train_fit_idx)
    dse_prep = preprocess_node_features(
        dse_train_first_app,
        feature_names=dse_store.feature_names,
        fit_mask=np.ones(len(train_fit_idx), dtype=bool),
        node_type="address_dse",
        scale=True,
        missing_strategy="raise",
    )
    del dse_train_first_app
    assert dse_prep.scaler is not None
    dse_scaler = dse_prep.scaler
    if defer_dse_transform:
        dse_scaler_sha = hashlib.sha256(
            np.ascontiguousarray(dse_scaler.mean_, dtype=np.float64).tobytes()
            + np.ascontiguousarray(dse_scaler.scale_, dtype=np.float64).tobytes()
        ).hexdigest()
    else:
        dse_scaler_sha = dse_store.apply_frozen_scaler(dse_scaler, in_place=False)
    dse_prep_sec = float(time.perf_counter() - t_d0)
    dse_prep_meta = {
        "fit_population_policy": "one_observation_per_eligible_training_address_at_first_appearance_steps_1_to_train_end",
        "fit_sample_count": int(dse_prep.fit_sample_count),
        "expected_train_addresses": len(train_fit_idx),
        "scaled": bool(dse_prep.scaled),
        "missing_strategy": dse_prep.missing_strategy,
        "imputed_columns": dict(dse_prep.imputed_columns),
        "constant_columns_in_fit": list(dse_prep.constant_columns_in_fit),
        "scaler_sha256": dse_scaler_sha,
        "dse_raw_combined_sha256": dse_store.combined_feature_sha256(),
    }
    del dse_prep
    gc.collect()

    return PreparedA2Context(
        num_addresses=num_addresses,
        address_ids=address_ids,
        node_first_step=nfs,
        y_all=inp["y_all"],
        permitted_mask=inp["permitted_mask"],
        permitted_idx=permitted_idx,
        train_fit_mask=train_fit_mask,
        train_fit_idx=train_fit_idx,
        train_labeled_mask=inp["train_labeled_mask"],
        val_labeled_mask=inp["val_labeled_mask"],
        val_global_idx=inp["val_global_idx"],
        val_cohort_sha256=inp["val_cohort_sha256"],
        train_cohort_sha256=inp["train_cohort_sha256"],
        proj=proj,
        proj_build_sec=inp["proj_build_sec"],
        x_base_raw_permitted=x_base_raw_permitted,
        x_base_scaled_all=x_base_scaled_all,
        base_feature_names=base_feature_names,
        base_scaler=base_scaler,
        base_prep_meta=base_prep_meta,
        base_prep_sec=base_prep_sec,
        dse_store=dse_store,
        dse_scaler=dse_scaler,
        dse_prep_meta=dse_prep_meta,
        dse_prep_sec=dse_prep_sec,
        train_end=train_end,
        val_end=val_end,
    )


def prepare_a2_context(
    dataset: EllipticPlusPlusDataset,
    *,
    train_end: int = 29,
    val_end: int = 34,
    projection_seed: int = 42,
    dse_config: DirectedSEConfig = A2_DSE_CONFIG,
) -> PreparedA2Context:
    """Build strictly cutoff-restricted A2 graph, 19d first-appearance features, and 34-cutoff DSE."""
    inp, _ = _extract_lightweight_a2_inputs(
        dataset_override=dataset,
        train_end=train_end,
        val_end=val_end,
        projection_seed=projection_seed,
    )
    return _build_context_from_lightweight_inputs(
        inp,
        train_end=train_end,
        val_end=val_end,
        dse_config=dse_config,
        defer_dse_transform=False,
    )


def build_feature_provider_for_variant(
    ctx: PreparedA2Context,
    spec: A2VariantSpec,
    *,
    seed: int,
) -> A2FeatureProvider:
    """Create the cutoff-aware feature provider for C0, C1, or C2 (with seed-keyed noise)."""
    if spec.extra_feature_mode == "none":
        prep_meta = {
            "base": ctx.base_prep_meta,
            "extra": None,
            "combined_fit_sample_count": ctx.base_prep_meta["fit_sample_count"],
            "combined_constant_columns_in_fit": list(ctx.base_prep_meta["constant_columns_in_fit"]),
        }
        return A2FeatureProvider(
            variant=spec,
            node_first_step=ctx.node_first_step,
            x_base_scaled=ctx.x_base_scaled_all,
            base_feature_names=ctx.base_feature_names,
            base_scaler=ctx.base_scaler,
            extra_feature_names=(),
            extra_scaler=None,
            dse_store=None,
            x_noise_scaled=None,
            val_end=ctx.val_end,
            preprocessing_metadata=prep_meta,
        )

    if spec.extra_feature_mode == "directed_se":
        prep_meta = {
            "base": ctx.base_prep_meta,
            "extra": ctx.dse_prep_meta,
            "combined_fit_sample_count": ctx.dse_prep_meta["fit_sample_count"],
            "combined_constant_columns_in_fit": list(ctx.base_prep_meta["constant_columns_in_fit"])
            + list(ctx.dse_prep_meta["constant_columns_in_fit"]),
        }
        return A2FeatureProvider(
            variant=spec,
            node_first_step=ctx.node_first_step,
            x_base_scaled=ctx.x_base_scaled_all,
            base_feature_names=ctx.base_feature_names,
            base_scaler=ctx.base_scaler,
            extra_feature_names=ctx.dse_store.feature_names,
            extra_scaler=ctx.dse_scaler,
            dse_store=ctx.dse_store,
            x_noise_scaled=None,
            val_end=ctx.val_end,
            preprocessing_metadata=prep_meta,
        )

    if spec.extra_feature_mode == "noise_6d":
        noise_raw, noise_names, noise_raw_sha = generate_address_noise_features(
            ctx.address_ids,
            ctx.permitted_mask,
            seed=seed,
            noise_dim=NOISE_DIM,
        )
        fit_in_permitted = ctx.train_fit_mask[ctx.permitted_idx]
        noise_perm = noise_raw[ctx.permitted_idx]
        del noise_raw
        noise_prep = preprocess_node_features(
            noise_perm,
            feature_names=noise_names,
            fit_mask=fit_in_permitted,
            node_type="address_noise",
            scale=True,
            missing_strategy="raise",
        )
        del noise_perm
        assert noise_prep.scaler is not None
        x_noise_scaled_all = np.zeros((ctx.num_addresses, NOISE_DIM), dtype=np.float32)
        x_noise_scaled_all[ctx.permitted_idx] = noise_prep.x
        noise_scaler_sha = hashlib.sha256(
            np.ascontiguousarray(noise_prep.scaler.mean_, dtype=np.float64).tobytes()
            + np.ascontiguousarray(noise_prep.scaler.scale_, dtype=np.float64).tobytes()
        ).hexdigest()
        noise_meta = {
            "fit_population_policy": "same_eligible_training_entity_population_steps_1_to_train_end",
            "fit_sample_count": int(noise_prep.fit_sample_count),
            "expected_train_addresses": len(ctx.train_fit_idx),
            "scaled": bool(noise_prep.scaled),
            "missing_strategy": noise_prep.missing_strategy,
            "imputed_columns": dict(noise_prep.imputed_columns),
            "constant_columns_in_fit": list(noise_prep.constant_columns_in_fit),
            "rng_stream": f"PCG64([{int(seed)}, {A2_NOISE_RNG_SALT}])",
            "noise_raw_eligible_sha256": noise_raw_sha,
            "noise_scaled_eligible_sha256": _array_sha256(noise_prep.x),
            "scaler_sha256": noise_scaler_sha,
        }
        prep_meta = {
            "base": ctx.base_prep_meta,
            "extra": noise_meta,
            "combined_fit_sample_count": int(noise_prep.fit_sample_count),
            "combined_constant_columns_in_fit": list(ctx.base_prep_meta["constant_columns_in_fit"])
            + list(noise_prep.constant_columns_in_fit),
        }
        return A2FeatureProvider(
            variant=spec,
            node_first_step=ctx.node_first_step,
            x_base_scaled=ctx.x_base_scaled_all,
            base_feature_names=ctx.base_feature_names,
            base_scaler=ctx.base_scaler,
            extra_feature_names=noise_names,
            extra_scaler=noise_prep.scaler,
            dse_store=None,
            x_noise_scaled=x_noise_scaled_all,
            val_end=ctx.val_end,
            preprocessing_metadata=prep_meta,
        )

    raise ValueError(f"Unsupported extra_feature_mode: {spec.extra_feature_mode!r}")


def save_prepared_a2_cache(
    ctx: PreparedA2Context,
    cache_dir: Path,
    *,
    seeds: tuple[int, ...] = A2_CONFIRMATION_SEEDS,
) -> Path:
    """Persist scaled A2 arrays, 34-cutoff DSE, static val subgraphs, and C2 noise for mmap load."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx.finalize_dse_scaling_in_place()

    base_bin = cache_dir / "x_base_scaled.bin"
    x_base_c = np.ascontiguousarray(ctx.x_base_scaled_all, dtype=np.float32)
    base_bin.write_bytes(x_base_c.tobytes())
    base_bin_sha = _sha256_file(base_bin)

    dse_bin = cache_dir / "a2_dse_scaled_cutoffs.bin"
    dse_offsets: dict[int, dict[str, Any]] = {}
    byte_off = 0
    with dse_bin.open("wb") as fh:
        for c in sorted(ctx.dse_store.entries):
            e = ctx.dse_store.entries[c]
            assert e.scaled_features is not None
            arr = np.ascontiguousarray(e.scaled_features, dtype=np.float32)
            fh.write(arr.tobytes())
            dse_offsets[c] = {
                "cutoff": c,
                "offset": byte_off,
                "shape": list(arr.shape),
                "graph_prefix_sha256": e.graph_prefix_sha256,
                "dse_config_sha256": e.dse_config_sha256,
                "active_node_indices": e.active_node_indices,
                "feature_sha256": e.feature_sha256,
                "build_duration_sec": e.build_duration_sec,
                "diagnostics": e.diagnostics,
            }
            byte_off += arr.nbytes
    dse_bin_sha = _sha256_file(dse_bin)

    t_vs0 = time.perf_counter()
    val_subgraphs = prebuild_exact_val_subgraphs(
        node_first_step=ctx.node_first_step,
        val_labeled_mask=ctx.val_labeled_mask,
        proj=ctx.proj,
        train_end=ctx.train_end,
        val_end=ctx.val_end,
    )
    val_subgraphs_sec = float(time.perf_counter() - t_vs0)

    c2_spec = A2_VARIANT_BY_ID["A2_C2_dir_noise_control"]
    noise_index: dict[int, dict[str, Any]] = {}
    for s in seeds:
        prov_n = build_feature_provider_for_variant(ctx, c2_spec, seed=int(s))
        assert prov_n.x_noise_scaled is not None and prov_n.extra_scaler is not None
        n_arr = np.ascontiguousarray(prov_n.x_noise_scaled, dtype=np.float32)
        n_bin = cache_dir / f"x_noise_scaled_seed_{int(s)}.bin"
        n_bin.write_bytes(n_arr.tobytes())
        noise_index[int(s)] = {
            "filename": n_bin.name,
            "shape": list(n_arr.shape),
            "sha256": _sha256_file(n_bin),
            "extra_feature_names": prov_n.extra_feature_names,
            "extra_scaler": prov_n.extra_scaler,
            "preprocessing_metadata": prov_n.preprocessing_metadata,
        }
        del prov_n, n_arr
    gc.collect()

    joblib.dump(
        {
            "schema_version": SCHEMA_VERSION,
            "dse_config": ctx.dse_store.dse_config.to_dict(),
            "dse_config_sha256": ctx.dse_store.dse_config_sha256,
            "dse_feature_names": ctx.dse_store.feature_names,
            "dse_total_build_duration_sec": ctx.dse_store.total_build_duration_sec,
            "dse_scaler_fingerprint": ctx.dse_store.scaler_fingerprint,
            "num_addresses": ctx.num_addresses,
            "address_ids": ctx.address_ids,
            "node_first_step": ctx.node_first_step,
            "y_all": ctx.y_all,
            "permitted_mask": ctx.permitted_mask,
            "permitted_idx": ctx.permitted_idx,
            "train_fit_mask": ctx.train_fit_mask,
            "train_fit_idx": ctx.train_fit_idx,
            "train_labeled_mask": ctx.train_labeled_mask,
            "val_labeled_mask": ctx.val_labeled_mask,
            "val_global_idx": ctx.val_global_idx,
            "val_cohort_sha256": ctx.val_cohort_sha256,
            "train_cohort_sha256": ctx.train_cohort_sha256,
            "proj": ctx.proj,
            "proj_build_sec": ctx.proj_build_sec,
            "base_bin_shape": list(x_base_c.shape),
            "base_bin_sha256": base_bin_sha,
            "base_feature_names": ctx.base_feature_names,
            "base_scaler": ctx.base_scaler,
            "base_prep_meta": ctx.base_prep_meta,
            "base_prep_sec": ctx.base_prep_sec,
            "dse_bin_sha256": dse_bin_sha,
            "dse_offsets": dse_offsets,
            "dse_scaler": ctx.dse_scaler,
            "dse_prep_meta": ctx.dse_prep_meta,
            "dse_prep_sec": ctx.dse_prep_sec,
            "train_end": ctx.train_end,
            "val_end": ctx.val_end,
            "val_subgraphs": val_subgraphs,
            "val_subgraphs_build_sec": val_subgraphs_sec,
            "noise_index": noise_index,
        },
        cache_dir / "a2_context_meta.joblib",
        compress=0,
    )
    return cache_dir


def load_prepared_a2_cache(
    cache_dir: Path,
    *,
    expected_dse_config: DirectedSEConfig = A2_DSE_CONFIG,
) -> tuple[
    PreparedA2Context,
    dict[int, tuple[np.ndarray, SampledSubgraph]],
    float,
    dict[int, tuple[np.ndarray, tuple[str, ...], TrainOnlyStandardScaler, dict[str, Any]]],
    list[np.memmap[Any, Any]],
]:
    """Load and cryptographically validate a prepared read-only mmap A2 context cache."""
    meta = joblib.load(cache_dir / "a2_context_meta.joblib")
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"A2 context cache schema mismatch: {meta.get('schema_version')} != {SCHEMA_VERSION}."
        )
    exp_cfg_sha = _canonical_json_sha256(expected_dse_config.to_dict())
    if meta.get("dse_config_sha256") != exp_cfg_sha:
        raise ValueError("A2 context cache invalidated: dse_config_sha256 mismatch.")

    base_bin = cache_dir / "x_base_scaled.bin"
    if _sha256_file(base_bin) != meta["base_bin_sha256"]:
        raise ValueError("A2 context cache corrupted: x_base_scaled.bin SHA-256 mismatch.")
    dse_bin = cache_dir / "a2_dse_scaled_cutoffs.bin"
    if _sha256_file(dse_bin) != meta["dse_bin_sha256"]:
        raise ValueError("A2 context cache corrupted: a2_dse_scaled_cutoffs.bin SHA-256 mismatch.")

    mmaps: list[np.memmap[Any, Any]] = []
    x_base_mm = np.memmap(base_bin, dtype=np.float32, mode="r", shape=tuple(meta["base_bin_shape"]))
    mmaps.append(x_base_mm)

    entries: dict[int, CutoffDSEEntry] = {}
    dim = len(meta["dse_feature_names"])
    for c, rec in sorted(meta["dse_offsets"].items()):
        if int(rec["cutoff"]) != int(c) or rec["dse_config_sha256"] != exp_cfg_sha:
            raise ValueError(f"A2 context cache cutoff identity mismatch at c={c}.")
        shape = tuple(rec["shape"])
        if shape[0] == 0:
            sc_arr: np.ndarray = np.empty(shape, dtype=np.float32)
        else:
            mm = np.memmap(
                dse_bin, dtype=np.float32, mode="r", offset=int(rec["offset"]), shape=shape
            )
            mmaps.append(mm)
            sc_arr = mm
        entries[int(c)] = CutoffDSEEntry(
            cutoff=int(c),
            graph_prefix_sha256=str(rec["graph_prefix_sha256"]),
            dse_config_sha256=str(rec["dse_config_sha256"]),
            active_node_indices=rec["active_node_indices"],
            raw_features=np.empty((0, dim), dtype=np.float32),
            scaled_features=sc_arr,
            feature_sha256=str(rec["feature_sha256"]),
            build_duration_sec=float(rec["build_duration_sec"]),
            diagnostics=dict(rec["diagnostics"]),
        )

    dse_store = CutoffDSEStore(
        entries=entries,
        feature_names=tuple(meta["dse_feature_names"]),
        dse_config=expected_dse_config,
        total_build_duration_sec=float(meta["dse_total_build_duration_sec"]),
    )
    dse_store.scaler_fingerprint = meta["dse_scaler_fingerprint"]

    noise_cache: dict[
        int, tuple[np.ndarray, tuple[str, ...], TrainOnlyStandardScaler, dict[str, Any]]
    ] = {}
    for s_seed, n_rec in meta["noise_index"].items():
        n_bin = cache_dir / n_rec["filename"]
        if _sha256_file(n_bin) != n_rec["sha256"]:
            raise ValueError(f"A2 context cache corrupted: {n_rec['filename']} SHA-256 mismatch.")
        n_mm = np.memmap(n_bin, dtype=np.float32, mode="r", shape=tuple(n_rec["shape"]))
        mmaps.append(n_mm)
        noise_cache[int(s_seed)] = (
            n_mm,
            tuple(n_rec["extra_feature_names"]),
            n_rec["extra_scaler"],
            dict(n_rec["preprocessing_metadata"]),
        )

    ctx = PreparedA2Context(
        num_addresses=int(meta["num_addresses"]),
        address_ids=meta["address_ids"],
        node_first_step=meta["node_first_step"],
        y_all=meta["y_all"],
        permitted_mask=meta["permitted_mask"],
        permitted_idx=meta["permitted_idx"],
        train_fit_mask=meta["train_fit_mask"],
        train_fit_idx=meta["train_fit_idx"],
        train_labeled_mask=meta["train_labeled_mask"],
        val_labeled_mask=meta["val_labeled_mask"],
        val_global_idx=meta["val_global_idx"],
        val_cohort_sha256=str(meta["val_cohort_sha256"]),
        train_cohort_sha256=str(meta["train_cohort_sha256"]),
        proj=meta["proj"],
        proj_build_sec=float(meta["proj_build_sec"]),
        x_base_raw_permitted=np.empty((0, len(meta["base_feature_names"])), dtype=np.float32),
        x_base_scaled_all=x_base_mm,
        base_feature_names=tuple(meta["base_feature_names"]),
        base_scaler=meta["base_scaler"],
        base_prep_meta=dict(meta["base_prep_meta"]),
        base_prep_sec=float(meta["base_prep_sec"]),
        dse_store=dse_store,
        dse_scaler=meta["dse_scaler"],
        dse_prep_meta=dict(meta["dse_prep_meta"]),
        dse_prep_sec=float(meta["dse_prep_sec"]),
        train_end=int(meta["train_end"]),
        val_end=int(meta["val_end"]),
    )
    return ctx, meta["val_subgraphs"], float(meta["val_subgraphs_build_sec"]), noise_cache, mmaps


def run_a2_production_smoke_check(
    ctx: PreparedA2Context,
    feature_provider: A2FeatureProvider,
    *,
    seed: int,
    device: torch.device,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    precomputed_val_subgraphs: dict[int, tuple[np.ndarray, SampledSubgraph]] | None = None,
) -> dict[str, Any]:
    """Representative production training-batch fwd/bwd (NO optimizer step!) + exact val smoke."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_everything(seed)
    model = build_a2_model(feature_provider.variant, feature_provider.input_dim).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.BCEWithLogitsLoss()
    y_float_all = ctx.y_all.astype(np.float32)

    init_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    smoke_cutoff = ctx.train_end
    smoke_candidates = np.empty(0, dtype=np.int32)
    for c in range(ctx.train_end, 0, -1):
        cand = np.flatnonzero(ctx.train_labeled_mask & (ctx.node_first_step == c)).astype(np.int32)
        if len(cand) > 0:
            smoke_cutoff = c
            smoke_candidates = cand
            break
    batch_seeds = smoke_candidates[: min(batch_size, len(smoke_candidates))]

    t_s0 = time.perf_counter()
    sub, x_b_np, y_b_np = build_a2_sampled_training_batch(
        batch_seeds=batch_seeds,
        cutoff=smoke_cutoff,
        proj=ctx.proj,
        feature_provider=feature_provider,
        y_float_all=y_float_all,
        fanouts=fanouts,
        seed=seed,
        epoch=1,
    )
    sample_gather_sec = float(time.perf_counter() - t_s0)

    t_h2d0 = time.perf_counter()
    x_b = torch.from_numpy(x_b_np).to(device)
    y_b = torch.from_numpy(y_b_np).to(device)
    ei_in_b = torch.from_numpy(sub.edge_index_in).to(device)
    assert sub.edge_index_out is not None
    ei_out_b = torch.from_numpy(sub.edge_index_out).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_h2d_sec = float(time.perf_counter() - t_h2d0)

    t_fb0 = time.perf_counter()
    model.train()
    model.zero_grad(set_to_none=True)
    logits_b = model(x_b, ei_in_b, edge_index_out=ei_out_b)
    loss_b = criterion(logits_b[: sub.num_seed_targets], y_b)
    loss_b.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_fwd_bwd_sec = float(time.perf_counter() - t_fb0)

    if not torch.isfinite(loss_b):
        raise FloatingPointError("Nonfinite training smoke loss.")
    grad_finite = all(
        p.grad is not None and bool(torch.all(torch.isfinite(p.grad)).item())
        for p in model.parameters()
        if p.requires_grad
    )
    if not grad_finite:
        raise FloatingPointError("Nonfinite or missing gradients during training smoke check.")
    model.zero_grad(set_to_none=True)
    for k, v in model.state_dict().items():
        if not torch.equal(v, init_weights[k]):
            raise RuntimeError(f"Smoke check unexpectedly modified parameter {k}!")

    del x_b, y_b, ei_in_b, ei_out_b, logits_b, loss_b

    val_prep_sec = 0.0
    val_h2d_sec = 0.0
    val_fwd_sec = 0.0
    val_sub_nodes_total = 0
    val_sub_edges_total = 0
    val_targets_total = 0
    sub_map = (
        precomputed_val_subgraphs
        if precomputed_val_subgraphs is not None
        else prebuild_exact_val_subgraphs(
            node_first_step=ctx.node_first_step,
            val_labeled_mask=ctx.val_labeled_mask,
            proj=ctx.proj,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
        )
    )
    model.eval()
    with torch.inference_mode():
        for val_c, (step_val_global, sub_v) in sorted(sub_map.items()):
            t_vc0 = time.perf_counter()
            x_c_np = feature_provider.build_batch_features(val_c, sub_v.global_node_ids)
            val_prep_sec += float(time.perf_counter() - t_vc0)

            t_vh0 = time.perf_counter()
            x_v = torch.from_numpy(x_c_np).to(device)
            ei_in_v = torch.from_numpy(sub_v.edge_index_in).to(device)
            assert sub_v.edge_index_out is not None
            ei_out_v = torch.from_numpy(sub_v.edge_index_out).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_h2d_sec += float(time.perf_counter() - t_vh0)

            t_vf0 = time.perf_counter()
            logits_v = model(x_v, ei_in_v, edge_index_out=ei_out_v)
            probs_v = torch.sigmoid(logits_v[: sub_v.num_seed_targets]).detach().cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_fwd_sec += float(time.perf_counter() - t_vf0)

            if len(probs_v) > 0 and (
                not np.all(np.isfinite(probs_v))
                or float(np.min(probs_v)) < 0.0
                or float(np.max(probs_v)) > 1.0
            ):
                raise FloatingPointError(
                    "Nonfinite or out-of-range validation smoke probabilities."
                )

            val_sub_nodes_total += len(sub_v.global_node_ids)
            val_sub_edges_total += int(sub_v.edge_index_in.shape[1]) + int(
                sub_v.edge_index_out.shape[1]
            )
            val_targets_total += len(step_val_global)
            del x_v, ei_in_v, ei_out_v, logits_v

    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else None
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "parameter_count": param_count,
        "smoke_train_cutoff": int(smoke_cutoff),
        "smoke_batch_seed_targets": int(sub.num_seed_targets),
        "smoke_batch_sampled_nodes": len(sub.global_node_ids),
        "smoke_batch_sampled_edges_in": int(sub.edge_index_in.shape[1]),
        "smoke_batch_sampled_edges_out": int(sub.edge_index_out.shape[1]),
        "train_sample_gather_sec": sample_gather_sec,
        "train_h2d_sec": train_h2d_sec,
        "train_fwd_bwd_sec": train_fwd_bwd_sec,
        "smoke_val_cutoff": f"{ctx.train_end + 1}-{ctx.val_end}",
        "smoke_val_active_nodes": val_sub_nodes_total,
        "smoke_val_active_edges": val_sub_edges_total,
        "smoke_val_targets": val_targets_total,
        "val_prep_sec": val_prep_sec,
        "val_h2d_sec": val_h2d_sec,
        "val_fwd_sec": val_fwd_sec,
        "peak_cuda_mb": peak_cuda_mb,
        "peak_cpu_rss_mb": _peak_rss_mb(),
        "weights_unmodified_after_smoke": True,
        "grads_all_finite": True,
        "val_probs_finite_in_0_1": True,
    }


def compute_real_data_encoding_and_redundancy_audit(
    ctx: PreparedA2Context,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Section 10 real-data encoding, redundancy, and context-evolution audit."""
    dse_names = ctx.dse_store.feature_names
    rows: list[dict[str, Any]] = []
    for c in range(1, ctx.val_end + 1):
        e = ctx.dse_store.entries[c]
        d = e.diagnostics
        min_by = d.get("min_raw_walk_count_by_col", {})
        max_by = d.get("max_raw_walk_count_by_col", {})
        const_cols = [
            dse_names[j]
            for j in range(len(dse_names))
            if float(np.min(e.raw_features[:, j])) == float(np.max(e.raw_features[:, j]))
        ]
        rows.append(
            {
                "cutoff": c,
                "partition": "train" if c <= ctx.train_end else "val",
                "eligible_nodes": e.n_active,
                "directed_edges": int(d["num_edges"]),
                "is_dag": bool(d["is_dag"]),
                "cycle_node_count": int(d["cycle_node_count"]),
                "output_dim": int(d["output_dim"]),
                "nonfinite_count": int(d["nonfinite_count"]),
                "max_raw_walk_count": float(d["max_raw_walk_count"]),
                "exceeds_float64_2p53": bool(d["exceeds_float64_exact_int_limit"]),
                "in1_min": float(min_by.get(dse_names[0], 0.0)),
                "in1_max": float(max_by.get(dse_names[0], 0.0)),
                "in2_max": float(max_by.get(dse_names[1], 0.0)),
                "in3_max": float(max_by.get(dse_names[2], 0.0)),
                "out1_min": float(min_by.get(dse_names[3], 0.0)),
                "out1_max": float(max_by.get(dse_names[3], 0.0)),
                "out2_max": float(max_by.get(dse_names[4], 0.0)),
                "out3_max": float(max_by.get(dse_names[5], 0.0)),
                "zero_in_deg_nodes": int(d["zero_in_degree_nodes"]),
                "zero_out_deg_nodes": int(d["zero_out_degree_nodes"]),
                "isolated_nodes": int(d["isolated_nodes"]),
                "constant_dse_col_count": len(const_cols),
                "build_duration_sec": float(e.build_duration_sec),
                "raw_storage_mb": float(e.raw_storage_bytes() / (1024 * 1024)),
                "feature_sha256": e.feature_sha256,
            }
        )
    audit_df = pd.DataFrame(rows)

    val_time_idx = np.flatnonzero(
        (ctx.node_first_step > ctx.train_end) & (ctx.node_first_step <= ctx.val_end)
    ).astype(np.int32)
    dse_train_fa = ctx.dse_store.extract_first_appearance_matrix(
        ctx.node_first_step, ctx.train_fit_idx
    )
    dse_val_fa = ctx.dse_store.extract_first_appearance_matrix(ctx.node_first_step, val_time_idx)

    g2perm = np.full(ctx.num_addresses, -1, dtype=np.int32)
    g2perm[ctx.permitted_idx] = np.arange(len(ctx.permitted_idx), dtype=np.int32)
    base_train = ctx.x_base_raw_permitted[g2perm[ctx.train_fit_idx]]

    dse_ranks = [
        sp_stats.rankdata(dse_train_fa[:, j].astype(np.float64))
        if float(np.std(dse_train_fa[:, j])) > 0.0
        else None
        for j in range(len(dse_names))
    ]
    base_ranks = [
        sp_stats.rankdata(base_train[:, j].astype(np.float64))
        if float(np.std(base_train[:, j])) > 0.0
        else None
        for j in range(len(ctx.base_feature_names))
    ]

    corr_records: list[dict[str, Any]] = []
    exact_dups: list[dict[str, Any]] = []
    for j_d, d_name in enumerate(dse_names):
        d_vec = dse_train_fa[:, j_d].astype(np.float64)
        d_raw = np.expm1(d_vec)
        d_rk = dse_ranks[j_d]
        for j_b, b_name in enumerate(ctx.base_feature_names):
            b_vec = base_train[:, j_b].astype(np.float64)
            b_rk = base_ranks[j_b]
            if b_rk is None or d_rk is None:
                pearson_r = None
                spearman_r = None
                pearson_log1p = None
            else:
                pearson_r = float(np.corrcoef(d_vec, b_vec)[0, 1])
                spearman_r = float(np.corrcoef(d_rk, b_rk)[0, 1])
                b_log = np.log1p(np.maximum(b_vec, 0.0))
                pearson_log1p = (
                    float(np.corrcoef(d_vec, b_log)[0, 1]) if float(np.std(b_log)) > 0.0 else None
                )
                exact_same_raw = bool(np.max(np.abs(d_raw - b_vec)) < 1e-4)
                exact_same_log1p = bool(np.max(np.abs(d_vec - b_log)) < 1e-5)
                if exact_same_raw or exact_same_log1p or abs(pearson_r) >= 0.9999:
                    exact_dups.append(
                        {
                            "dse_col": d_name,
                            "a2_col": b_name,
                            "pearson_r": pearson_r,
                            "spearman_r": spearman_r,
                            "exact_same_raw": exact_same_raw,
                            "exact_same_log1p": exact_same_log1p,
                        }
                    )
            corr_records.append(
                {
                    "dse_col": d_name,
                    "a2_col": b_name,
                    "pearson_r": pearson_r,
                    "pearson_vs_log1p_a2": pearson_log1p,
                    "spearman_r": spearman_r,
                    "a2_is_constant_in_fit": bool(b_rk is None),
                }
            )
    del dse_ranks, base_ranks, base_train, g2perm
    gc.collect()

    dist_summary: dict[str, dict[str, Any]] = {}
    for j_d, d_name in enumerate(dse_names):
        tr_col = dse_train_fa[:, j_d]
        va_col = dse_val_fa[:, j_d]
        dist_summary[d_name] = {
            "train_mean": float(np.mean(tr_col)),
            "train_std": float(np.std(tr_col)),
            "train_p50": float(np.percentile(tr_col, 50)),
            "train_p95": float(np.percentile(tr_col, 95)),
            "train_p99": float(np.percentile(tr_col, 99)),
            "train_max": float(np.max(tr_col)),
            "train_zero_frac": float(np.mean(tr_col == 0.0)),
            "val_mean": float(np.mean(va_col)),
            "val_std": float(np.std(va_col)),
            "val_p50": float(np.percentile(va_col, 50)),
            "val_p95": float(np.percentile(va_col, 95)),
            "val_p99": float(np.percentile(va_col, 99)),
            "val_max": float(np.max(va_col)),
            "val_zero_frac": float(np.mean(va_col == 0.0)),
        }

    context_evolution: dict[str, Any] = {}
    for target_c in sorted({ctx.train_end, ctx.val_end}):
        ctx_dse = ctx.dse_store.gather_raw(target_c, ctx.train_fit_idx)
        abs_diff = np.abs(ctx_dse - dse_train_fa)
        changed_any = np.any(abs_diff > 1e-6, axis=1)
        per_col_changed = {
            dse_names[j]: {
                "fraction_changed": float(np.mean(abs_diff[:, j] > 1e-6)),
                "count_changed": int(np.sum(abs_diff[:, j] > 1e-6)),
                "mean_abs_delta": float(np.mean(abs_diff[:, j])),
                "p95_abs_delta": float(np.percentile(abs_diff[:, j], 95)),
                "max_abs_delta": float(np.max(abs_diff[:, j])),
            }
            for j in range(len(dse_names))
        }
        context_evolution[f"cutoff_{target_c}"] = {
            "evaluated_train_addresses": len(ctx.train_fit_idx),
            "addresses_with_any_dse_change": int(np.sum(changed_any)),
            "fraction_addresses_changed": float(np.mean(changed_any)),
            "per_col": per_col_changed,
        }

    summary = {
        "cutoffs_audited": len(audit_df),
        "total_cyclic_cutoffs": int(np.sum(~audit_df["is_dag"])),
        "max_cycle_node_count": int(audit_df["cycle_node_count"].max()),
        "global_max_raw_walk_count": float(audit_df["max_raw_walk_count"].max()),
        "float64_exact_int_limit": float(2**53),
        "headroom_factor_below_2p53": float(
            (2**53) / max(float(audit_df["max_raw_walk_count"].max()), 1.0)
        ),
        "any_exceeds_2p53": bool(audit_df["exceeds_float64_2p53"].any()),
        "total_nonfinite": int(audit_df["nonfinite_count"].sum()),
        "constant_dse_columns_in_train_fit": list(ctx.dse_prep_meta["constant_columns_in_fit"]),
        "exact_duplications": exact_dups,
        "correlations": corr_records,
        "distributions_train_vs_val": dist_summary,
        "first_appearance_vs_later_context_dse": context_evolution,
    }
    return audit_df, summary


def build_resolved_a2_run_config(
    *,
    ctx: PreparedA2Context,
    spec: A2VariantSpec,
    feature_provider: A2FeatureProvider,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    fanouts: tuple[int, ...],
    lr: float,
    weight_decay: float,
    dropout: float,
    device_str: str,
    source_fp: dict[str, Any],
    permission_basis_doc: str,
) -> dict[str, Any]:
    """Assemble the canonical resolved configuration for one A2 run."""
    return {
        "schema_version": SCHEMA_VERSION,
        "task": "address",
        "feature_set": "address_historical_topology",
        "graph_policy": "timestamped_addr_projection",
        "variant_id": spec.variant_id,
        "label": spec.label,
        "extra_feature_mode": spec.extra_feature_mode,
        "seed": int(seed),
        "input_dim": int(feature_provider.input_dim),
        "feature_names": list(feature_provider.feature_names),
        "model": {
            "family": "graphsage",
            "aggregation": "mean",
            "direction_mode": "separate",
            "hidden_dim": int(spec.hidden_dim),
            "num_layers": 2,
            "activation": "relu",
            "dropout": float(dropout),
            "expected_params": int(spec.expected_params),
        },
        "training": {
            "optimizer": "Adam",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "loss": "BCEWithLogitsLoss",
            "positive_class_weight": None,
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "fanouts": [int(f) for f in fanouts],
            "cutoff_pure_batches": True,
            "dual_direction_sampling": True,
            "val_inference_mode": "exact_per_cutoff_2hop_dependency_no_truncation_steps_30_34",
            "checkpoint_selection": "validation_ap",
            "threshold_selection": "validation_f1_in_sample",
            "device": device_str,
        },
        "split": {
            "protocol": "first_appearance_cohort",
            "train_steps": [1, int(ctx.train_end)],
            "val_steps": [int(ctx.train_end + 1), int(ctx.val_end)],
            "held_out_evaluated": False,
            "train_cohort_sha256": ctx.train_cohort_sha256,
            "val_cohort_sha256": ctx.val_cohort_sha256,
            "n_train_labeled": int(np.sum(ctx.train_labeled_mask)),
            "n_val_labeled": len(ctx.val_global_idx),
        },
        "graph_manifest": ctx.proj.manifest,
        "preprocessing": feature_provider.preprocessing_metadata,
        "dse_config": A2_DSE_CONFIG.to_dict() if spec.extra_feature_mode == "directed_se" else None,
        "source_code_fingerprint": source_fp["combined_sha256"],
        "permission_basis_doc": permission_basis_doc,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
    }


def run_a2_preflight(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    seeds: tuple[int, ...] = A2_CONFIRMATION_SEEDS,
    variants: tuple[str, ...] | None = None,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    dropout: float = 0.3,
    device_str: str = "cuda",
    train_end: int = 29,
    val_end: int = 34,
    permission_basis_doc: Path | None = None,
    dataset_override: EllipticPlusPlusDataset | None = None,
    run_audit: bool = True,
    context_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute read-only production preflight for all resolved A2 configurations (zero training)."""
    if dataset_override is None and (
        permission_basis_doc is None or not permission_basis_doc.is_file()
    ):
        raise ValueError(
            "BLOCKED: Real-data Elliptic++ A2 preflight requires --permission-basis-doc <path>."
        )
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    device = torch.device(device_str)

    selected_specs = (
        tuple(A2_VARIANT_BY_ID[v] for v in variants) if variants is not None else A2_VARIANTS
    )
    source_fp = collect_a2_source_fingerprint()

    loaded_mmaps: list[np.memmap[Any, Any]] = []
    if context_cache_dir is not None and (context_cache_dir / "a2_context_meta.joblib").is_file():
        t_c0 = time.perf_counter()
        ctx, val_subgraphs, val_subgraphs_build_sec, noise_cache, loaded_mmaps = (
            load_prepared_a2_cache(context_cache_dir, expected_dse_config=A2_DSE_CONFIG)
        )
        load_sec = float(time.perf_counter() - t_c0)
        dse_raw_storage_mb = ctx.dse_store.total_scaled_storage_mb()
        dse_scaled_storage_mb = ctx.dse_store.total_scaled_storage_mb()
        audit_df, audit_summary = None, None
        used_external_cache = True
    else:
        used_external_cache = False
        inp, load_sec = _extract_lightweight_a2_inputs(
            dataset_override=dataset_override,
            train_end=train_end,
            val_end=val_end,
            projection_seed=42,
        )
        ctx = _build_context_from_lightweight_inputs(
            inp, train_end=train_end, val_end=val_end, defer_dse_transform=True
        )
        del inp
        gc.collect()
        dse_raw_storage_mb = ctx.dse_store.total_raw_storage_mb()
        audit_df, audit_summary = (
            compute_real_data_encoding_and_redundancy_audit(ctx) if run_audit else (None, None)
        )
        ctx.finalize_dse_scaling_in_place()
        dse_scaled_storage_mb = ctx.dse_store.total_scaled_storage_mb()
        t_vs0 = time.perf_counter()
        val_subgraphs = prebuild_exact_val_subgraphs(
            node_first_step=ctx.node_first_step,
            val_labeled_mask=ctx.val_labeled_mask,
            proj=ctx.proj,
            train_end=train_end,
            val_end=val_end,
        )
        val_subgraphs_build_sec = float(time.perf_counter() - t_vs0)
        noise_cache = {}

    preflight_rows: list[dict[str, Any]] = []
    cohort_hashes_seen: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="cg_a2_dse_mmap_") as tmp_mmap:
        mmap_dir = Path(tmp_mmap)
        noise_mmaps: list[np.memmap[Any, Any]] = []
        if not used_external_cache:
            ctx.dse_store.offload_scaled_to_mmap(mmap_dir)
            if any(s.extra_feature_mode == "noise_6d" for s in selected_specs):
                c2_spec = A2_VARIANT_BY_ID["A2_C2_dir_noise_control"]
                for s_seed in seeds:
                    prov_tmp = build_feature_provider_for_variant(ctx, c2_spec, seed=int(s_seed))
                    assert prov_tmp.x_noise_scaled is not None and prov_tmp.extra_scaler is not None
                    n_arr = np.ascontiguousarray(prov_tmp.x_noise_scaled, dtype=np.float32)
                    n_bin = mmap_dir / f"a2_noise_seed_{int(s_seed)}.bin"
                    n_bin.write_bytes(n_arr.tobytes())
                    n_shape = n_arr.shape
                    del n_arr
                    n_mm = np.memmap(n_bin, dtype=np.float32, mode="r", shape=n_shape)
                    noise_mmaps.append(n_mm)
                    noise_cache[int(s_seed)] = (
                        n_mm,
                        prov_tmp.extra_feature_names,
                        prov_tmp.extra_scaler,
                        prov_tmp.preprocessing_metadata,
                    )
                    del prov_tmp
                gc.collect()
        try:
            for spec in selected_specs:
                for seed in seeds:
                    run_dir = output_root / "address_a2" / spec.variant_id / f"seed_{int(seed)}"
                    assert_not_protected(run_dir)

                    if spec.extra_feature_mode == "noise_6d" and int(seed) in noise_cache:
                        n_mm, n_names, n_scaler, n_meta = noise_cache[int(seed)]
                        provider = A2FeatureProvider(
                            variant=spec,
                            node_first_step=ctx.node_first_step,
                            x_base_scaled=ctx.x_base_scaled_all,
                            base_feature_names=ctx.base_feature_names,
                            base_scaler=ctx.base_scaler,
                            extra_feature_names=n_names,
                            extra_scaler=n_scaler,
                            dse_store=None,
                            x_noise_scaled=n_mm,
                            val_end=ctx.val_end,
                            preprocessing_metadata=n_meta,
                        )
                    else:
                        provider = build_feature_provider_for_variant(ctx, spec, seed=int(seed))
                    cfg = build_resolved_a2_run_config(
                        ctx=ctx,
                        spec=spec,
                        feature_provider=provider,
                        seed=int(seed),
                        max_epochs=max_epochs,
                        patience=patience,
                        batch_size=batch_size,
                        fanouts=fanouts,
                        lr=lr,
                        weight_decay=weight_decay,
                        dropout=dropout,
                        device_str=device_str,
                        source_fp=source_fp,
                        permission_basis_doc=str(permission_basis_doc)
                        if permission_basis_doc is not None
                        else "synthetic_override",
                    )
                    cfg_sha = _canonical_json_sha256(cfg)
                    smoke = run_a2_production_smoke_check(
                        ctx,
                        provider,
                        seed=int(seed),
                        device=device,
                        batch_size=batch_size,
                        fanouts=fanouts,
                        precomputed_val_subgraphs=val_subgraphs,
                    )
                    cohort_hashes_seen.add(ctx.val_cohort_sha256)

                    existing_status = (
                        "existing_artifact_present"
                        if (run_dir / "summary.json").exists()
                        else "pending"
                    )
                    preflight_rows.append(
                        {
                            "variant_id": spec.variant_id,
                            "seed": int(seed),
                            "input_dim": int(provider.input_dim),
                            "hidden_dim": int(spec.hidden_dim),
                            "parameter_count": int(smoke["parameter_count"]),
                            "expected_params": int(spec.expected_params),
                            "params_match": bool(smoke["parameter_count"] == spec.expected_params),
                            "fit_sample_count": int(
                                provider.preprocessing_metadata["combined_fit_sample_count"]
                            ),
                            "n_train_labeled": int(np.sum(ctx.train_labeled_mask)),
                            "n_val_labeled": len(ctx.val_global_idx),
                            "val_cohort_sha256": ctx.val_cohort_sha256,
                            "config_canonical_sha256": cfg_sha,
                            "source_code_sha256": source_fp["combined_sha256"],
                            "smoke_train_cutoff": int(smoke["smoke_train_cutoff"]),
                            "smoke_batch_sampled_nodes": int(smoke["smoke_batch_sampled_nodes"]),
                            "smoke_batch_sampled_edges": int(
                                smoke["smoke_batch_sampled_edges_in"]
                                + smoke["smoke_batch_sampled_edges_out"]
                            ),
                            "train_sample_gather_sec": float(smoke["train_sample_gather_sec"]),
                            "train_h2d_sec": float(smoke["train_h2d_sec"]),
                            "train_fwd_bwd_sec": float(smoke["train_fwd_bwd_sec"]),
                            "smoke_val_cutoff": str(smoke["smoke_val_cutoff"]),
                            "smoke_val_active_nodes": int(smoke["smoke_val_active_nodes"]),
                            "smoke_val_active_edges": int(smoke["smoke_val_active_edges"]),
                            "smoke_val_targets": int(smoke["smoke_val_targets"]),
                            "val_prep_sec": float(smoke["val_prep_sec"]),
                            "val_h2d_sec": float(smoke["val_h2d_sec"]),
                            "val_fwd_sec": float(smoke["val_fwd_sec"]),
                            "peak_cuda_mb": smoke["peak_cuda_mb"],
                            "peak_cpu_rss_mb": smoke["peak_cpu_rss_mb"],
                            "weights_unmodified_after_smoke": bool(
                                smoke["weights_unmodified_after_smoke"]
                            ),
                            "grads_all_finite": bool(smoke["grads_all_finite"]),
                            "val_probs_finite": bool(smoke["val_probs_finite_in_0_1"]),
                            "existing_status": existing_status,
                            "preflight_status": "PASS",
                            "test_set_evaluated": False,
                            "output_dir": str(run_dir.relative_to(ROOT))
                            if run_dir.is_relative_to(ROOT)
                            else str(run_dir),
                        }
                    )
                    del provider, cfg, smoke
                    gc.collect()
        finally:
            ctx.dse_store.close_mmaps()
            for n_mm in noise_mmaps + loaded_mmaps:
                if getattr(n_mm, "_mmap", None) is not None:
                    n_mm._mmap.close()  # type: ignore[union-attr]
            noise_cache.clear()
            noise_mmaps.clear()
            loaded_mmaps.clear()
            gc.collect()

    if len(cohort_hashes_seen) != 1:
        raise RuntimeError("Target validation cohort identity diverged across configurations!")

    batches_per_epoch = 0
    for c in range(1, train_end + 1):
        n_c = int(np.sum(ctx.train_labeled_mask & (ctx.node_first_step == c)))
        if n_c > 0:
            batches_per_epoch += (n_c + batch_size - 1) // batch_size

    resource_summary = {
        "used_verified_mmap_cache": used_external_cache,
        "load_sec": load_sec,
        "projected_graph_build_sec": ctx.proj_build_sec,
        "projected_graph_storage_mb": float(
            (
                ctx.proj.edge_src.nbytes
                + ctx.proj.edge_dst.nbytes
                + ctx.proj.edge_first_step.nbytes
                + ctx.proj.csr_in.indptr.nbytes
                + ctx.proj.csr_in.neighbors.nbytes
                + ctx.proj.csr_in.edge_ts.nbytes
                + ctx.proj.csr_out.indptr.nbytes
                + ctx.proj.csr_out.neighbors.nbytes
                + ctx.proj.csr_out.edge_ts.nbytes
            )
            / (1024 * 1024)
        ),
        "base_19d_extract_and_scale_sec": ctx.base_prep_sec,
        "base_19d_scaled_storage_mb": float(ctx.x_base_scaled_all.nbytes / (1024 * 1024)),
        "dse_34cutoffs_build_sec": ctx.dse_store.total_build_duration_sec,
        "dse_train_fit_and_scale_sec": ctx.dse_prep_sec,
        "dse_34cutoffs_raw_storage_mb": dse_raw_storage_mb,
        "dse_34cutoffs_scaled_storage_mb": dse_scaled_storage_mb,
        "val_subgraphs_prebuild_sec": val_subgraphs_build_sec,
        "batches_per_epoch": int(batches_per_epoch),
        "current_cpu_rss_mb": _current_rss_mb(),
        "peak_cpu_rss_mb": _peak_rss_mb(),
        "max_peak_cuda_mb": max(
            (float(r["peak_cuda_mb"]) for r in preflight_rows if r["peak_cuda_mb"] is not None),
            default=0.0,
        ),
        "source_code_fingerprint": source_fp,
        "dse_combined_feature_sha256": ctx.dse_store.combined_feature_sha256(),
        "base_preprocessing_metadata": ctx.base_prep_meta,
        "dse_preprocessing_metadata": ctx.dse_prep_meta,
    }

    return {
        "checked_count": len(preflight_rows),
        "all_passed": all(r["preflight_status"] == "PASS" for r in preflight_rows),
        "preflight_df": pd.DataFrame(preflight_rows),
        "audit_df": audit_df,
        "audit_summary": audit_summary,
        "resource_summary": resource_summary,
        "source_code_fingerprint": source_fp,
    }


def run_single_a2_experiment(
    *,
    ctx: PreparedA2Context,
    spec: A2VariantSpec,
    seed: int,
    output_root: Path,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 1024,
    fanouts: tuple[int, ...] = (15, 10),
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    dropout: float = 0.3,
    device_str: str = "cuda",
    source_fp: dict[str, Any],
    permission_basis_doc: str,
    precomputed_val_subgraphs: dict[int, tuple[np.ndarray, SampledSubgraph]] | None = None,
    feature_provider_override: A2FeatureProvider | None = None,
) -> dict[str, Any]:
    """Train, validate, persist, and reload-verify one A2 confirmation run."""
    run_dir = output_root / "address_a2" / spec.variant_id / f"seed_{int(seed)}"
    assert_not_protected(run_dir)
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    device = torch.device(device_str)

    provider = (
        feature_provider_override
        if feature_provider_override is not None
        else build_feature_provider_for_variant(ctx, spec, seed=int(seed))
    )
    cfg = build_resolved_a2_run_config(
        ctx=ctx,
        spec=spec,
        feature_provider=provider,
        seed=int(seed),
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        fanouts=fanouts,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        device_str=device_str,
        source_fp=source_fp,
        permission_basis_doc=permission_basis_doc,
    )
    cfg_sha = _canonical_json_sha256(cfg)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_everything(int(seed))
    model = build_a2_model(spec, provider.input_dim, dropout=dropout).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_groups = build_gnn_optimizer_param_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.Adam(param_groups, lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    y_float_all = ctx.y_all.astype(np.float32)
    y_val_true = ctx.y_all[ctx.val_global_idx]
    cutoff_groups: list[tuple[int, np.ndarray]] = []
    for c in range(1, ctx.train_end + 1):
        c_nodes = np.flatnonzero(ctx.train_labeled_mask & (ctx.node_first_step == c)).astype(
            np.int32
        )
        if len(c_nodes) > 0:
            cutoff_groups.append((c, c_nodes))

    val_subgraphs = (
        precomputed_val_subgraphs
        if precomputed_val_subgraphs is not None
        else prebuild_exact_val_subgraphs(
            node_first_step=ctx.node_first_step,
            val_labeled_mask=ctx.val_labeled_mask,
            proj=ctx.proj,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
        )
    )
    history: list[dict[str, Any]] = []
    best_val_ap = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    optimizer_steps = 0

    t_train0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        rng_ep = np.random.default_rng(int(seed) * 10007 + epoch)
        epoch_batches: list[tuple[int, np.ndarray]] = []
        for c, c_nodes in cutoff_groups:
            perm_c = c_nodes[rng_ep.permutation(len(c_nodes))]
            for start in range(0, len(perm_c), batch_size):
                epoch_batches.append((c, perm_c[start : start + batch_size]))
        batch_order = rng_ep.permutation(len(epoch_batches))

        ep_loss_sum = 0.0
        ep_count = 0
        for b_i in batch_order.tolist():
            c, batch_seeds = epoch_batches[b_i]
            sub, x_b_np, y_b_np = build_a2_sampled_training_batch(
                batch_seeds=batch_seeds,
                cutoff=c,
                proj=ctx.proj,
                feature_provider=provider,
                y_float_all=y_float_all,
                fanouts=fanouts,
                seed=int(seed),
                epoch=epoch,
            )
            x_b = torch.from_numpy(x_b_np).to(device)
            y_b = torch.from_numpy(y_b_np).to(device)
            ei_in_b = torch.from_numpy(sub.edge_index_in).to(device)
            assert sub.edge_index_out is not None
            ei_out_b = torch.from_numpy(sub.edge_index_out).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits_b = model(x_b, ei_in_b, edge_index_out=ei_out_b)
            loss = criterion(logits_b[: sub.num_seed_targets], y_b)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            ep_loss_sum += float(loss.item()) * sub.num_seed_targets
            ep_count += sub.num_seed_targets

        train_loss = ep_loss_sum / max(ep_count, 1)
        _, va_probs = eval_exact_a2_cutoffs(
            model=model,
            feature_provider=provider,
            node_first_step=ctx.node_first_step,
            val_labeled_mask=ctx.val_labeled_mask,
            proj=ctx.proj,
            device=device,
            train_end=ctx.train_end,
            val_end=ctx.val_end,
            precomputed_val_subgraphs=val_subgraphs,
        )
        ev = compute_metrics(y_val_true, va_probs, threshold=0.5, include_ranking=False)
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

    assert best_state is not None
    train_duration_sec = float(time.perf_counter() - t_train0)
    model.load_state_dict(best_state)
    val_global_idx, best_val_probs = eval_exact_a2_cutoffs(
        model=model,
        feature_provider=provider,
        node_first_step=ctx.node_first_step,
        val_labeled_mask=ctx.val_labeled_mask,
        proj=ctx.proj,
        device=device,
        train_end=ctx.train_end,
        val_end=ctx.val_end,
        precomputed_val_subgraphs=val_subgraphs,
    )
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else None
    )
    peak_rss_mb = _peak_rss_mb()

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "model.pt"
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "variant_id": spec.variant_id,
            "seed": int(seed),
            "in_channels": int(provider.input_dim),
            "hidden_dim": int(spec.hidden_dim),
            "config_canonical_sha256": cfg_sha,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    reloaded_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    fresh_model = build_a2_model(spec, provider.input_dim, dropout=dropout).to(device)
    fresh_model.load_state_dict(reloaded_ckpt["state_dict"])
    _, reloaded_probs = eval_exact_a2_cutoffs(
        model=fresh_model,
        feature_provider=provider,
        node_first_step=ctx.node_first_step,
        val_labeled_mask=ctx.val_labeled_mask,
        proj=ctx.proj,
        device=device,
        train_end=ctx.train_end,
        val_end=ctx.val_end,
        precomputed_val_subgraphs=val_subgraphs,
    )
    reload_max_abs_diff = float(np.max(np.abs(best_val_probs - reloaded_probs)))

    ref_eval = compute_metrics(y_val_true, best_val_probs, threshold=0.5, include_ranking=False)
    sel_thr = select_threshold(y_val_true, best_val_probs, objective="f1")
    opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
    opt_eval = compute_metrics(y_val_true, best_val_probs, threshold=opt_thr, include_ranking=False)

    pred_df = pd.DataFrame(
        {
            "entity_id": ctx.address_ids[val_global_idx],
            "time_step": ctx.node_first_step[val_global_idx].astype(np.int64),
            "y_true": y_val_true,
            "y_prob": best_val_probs,
            "y_pred_opt": (best_val_probs >= opt_thr).astype(np.int64),
        }
    )
    (run_dir / "validation_predictions.csv").write_text(
        pred_df.to_csv(index=False), encoding="utf-8"
    )
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "variant_id": spec.variant_id,
        "seed": int(seed),
        "input_dim": int(provider.input_dim),
        "hidden_dim": int(spec.hidden_dim),
        "trainable_parameters": int(param_count),
        "config_canonical_sha256": cfg_sha,
        "source_code_sha256": source_fp["combined_sha256"],
        "val_ap": float(ref_eval["metrics"]["average_precision"]),
        "val_roc_auc": float(ref_eval["metrics"]["roc_auc"]),
        "val_f1_05": float(ref_eval["metrics"]["f1"]),
        "val_threshold_opt": opt_thr,
        "val_f1_opt": float(opt_eval["metrics"]["f1"]),
        "val_precision_opt": float(opt_eval["metrics"]["precision"]),
        "val_recall_opt": float(opt_eval["metrics"]["recall"]),
        "val_mcc_opt": opt_eval["metrics"]["mcc"],
        "best_epoch": int(best_epoch),
        "total_epochs": len(history),
        "optimizer_steps": int(optimizer_steps),
        "train_duration_sec": train_duration_sec,
        "peak_cuda_mb": peak_cuda_mb,
        "peak_cpu_rss_mb": peak_rss_mb,
        "reload_max_abs_diff": reload_max_abs_diff,
        "execution_status": "completed",
        "test_set_evaluated": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    files_manifest = {
        fname: {
            "sha256": _sha256_file(run_dir / fname),
            "size_bytes": (run_dir / fname).stat().st_size,
        }
        for fname in [
            "config.json",
            "model.pt",
            "summary.json",
            "training_history.csv",
            "validation_predictions.csv",
        ]
    }
    (run_dir / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "variant_id": spec.variant_id,
                "seed": int(seed),
                "config_canonical_sha256": cfg_sha,
                "test_set_evaluated": False,
                "files": files_manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Milestone 4.3.2 — Address A2 Directed Structural Encoding (DSE) Runner"
    )
    parser.add_argument(
        "--mode",
        choices=["audit", "preflight", "run"],
        default="preflight",
        help="Execution mode: 'audit' (CPU 34-cutoff audit + optional cache), 'preflight', or 'run'.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(A2_CONFIRMATION_SEEDS))
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        choices=[v.variant_id for v in A2_VARIANTS],
        default=None,
    )
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--fanouts", type=int, nargs="+", default=[15, 10])
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--write-preflight-artifacts", action="store_true")
    parser.add_argument(
        "--context-cache-dir",
        type=Path,
        default=None,
        help="Optional verified mmap-backed prepared A2 cache directory.",
    )
    parser.add_argument(
        "--permission-basis-doc",
        type=Path,
        default=ROOT / "docs" / "permissions" / "elliptic_pp_permission.md",
    )
    args = parser.parse_args()

    seeds_t = tuple(int(s) for s in args.seeds)
    variants_t = tuple(args.variants) if args.variants is not None else None
    fanouts_t = tuple(int(f) for f in args.fanouts)

    if args.mode == "audit":
        if args.permission_basis_doc is None or not args.permission_basis_doc.is_file():
            print("BLOCKED: Real-data A2 audit requires --permission-basis-doc.", file=sys.stderr)
            return 2
        inp, load_sec = _extract_lightweight_a2_inputs(
            dataset_override=None, train_end=29, val_end=34, projection_seed=42
        )
        ctx = _build_context_from_lightweight_inputs(
            inp, train_end=29, val_end=34, defer_dse_transform=True
        )
        del inp
        gc.collect()
        dse_raw_storage_mb = ctx.dse_store.total_raw_storage_mb()
        audit_df, audit_summary = compute_real_data_encoding_and_redundancy_audit(ctx)
        source_fp = collect_a2_source_fingerprint()
        args.report_dir.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(args.report_dir / "a2_encoding_audit.csv", index=False)
        (args.report_dir / "a2_audit_summary.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(UTC).isoformat(),
                    "dataset_load_sec": load_sec,
                    "projected_graph_build_sec": ctx.proj_build_sec,
                    "base_19d_extract_and_scale_sec": ctx.base_prep_sec,
                    "dse_34cutoffs_build_sec": ctx.dse_store.total_build_duration_sec,
                    "dse_train_fit_and_scale_sec": ctx.dse_prep_sec,
                    "dse_34cutoffs_raw_storage_mb": dse_raw_storage_mb,
                    "dse_combined_feature_sha256": ctx.dse_store.combined_feature_sha256(),
                    "peak_cpu_rss_mb": _peak_rss_mb(),
                    "base_preprocessing_metadata": ctx.base_prep_meta,
                    "dse_preprocessing_metadata": ctx.dse_prep_meta,
                    "graph_manifest": ctx.proj.manifest,
                    "source_code_fingerprint": source_fp,
                    "audit_summary": audit_summary,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if args.context_cache_dir is not None:
            save_prepared_a2_cache(ctx, args.context_cache_dir, seeds=seeds_t)
        print(
            f"A2_AUDIT_OK: cutoffs={len(audit_df)} | cyclic={audit_summary['total_cyclic_cutoffs']} "
            f"| max_walk={audit_summary['global_max_raw_walk_count']:.0f} "
            f"| nonfinite={audit_summary['total_nonfinite']} "
            f"| dse_34c_sec={ctx.dse_store.total_build_duration_sec:.2f}s "
            f"| peak_rss={_peak_rss_mb() or 0.0:.1f} MiB"
        )
        return 0

    if args.mode == "preflight":
        out = run_a2_preflight(
            output_root=args.output_root,
            seeds=seeds_t,
            variants=variants_t,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            fanouts=fanouts_t,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            device_str=args.device,
            permission_basis_doc=args.permission_basis_doc,
            run_audit=not args.skip_audit,
            context_cache_dir=args.context_cache_dir,
        )
        if args.write_preflight_artifacts:
            args.report_dir.mkdir(parents=True, exist_ok=True)
            out["preflight_df"].to_csv(args.report_dir / "a2_preflight_results.csv", index=False)
            if out["audit_df"] is not None:
                out["audit_df"].to_csv(args.report_dir / "a2_encoding_audit.csv", index=False)
            (args.report_dir / "a2_preflight_summary.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": datetime.now(UTC).isoformat(),
                        "checked_count": out["checked_count"],
                        "all_passed": out["all_passed"],
                        "resource_summary": out["resource_summary"],
                        "audit_summary": out["audit_summary"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        rs = out["resource_summary"]
        print(
            f"A2_PREFLIGHT_OK: checked={out['checked_count']} | all_passed={out['all_passed']} "
            f"| cache={rs['used_verified_mmap_cache']} "
            f"| src_sha={rs['source_code_fingerprint']['combined_sha256'][:12]} "
            f"| max_cuda={rs['max_peak_cuda_mb']:.1f} MiB "
            f"| peak_rss={rs['peak_cpu_rss_mb'] or 0.0:.1f} MiB"
        )
        return 0 if out["all_passed"] else 1

    # Run mode (guarded; NOT executed during implementation & preflight milestone)
    if args.permission_basis_doc is None or not args.permission_basis_doc.is_file():
        print("BLOCKED: Real-data A2 run requires --permission-basis-doc.", file=sys.stderr)
        return 2
    source_fp = collect_a2_source_fingerprint()
    selected = (
        tuple(A2_VARIANT_BY_ID[v] for v in variants_t) if variants_t is not None else A2_VARIANTS
    )
    if (
        args.context_cache_dir is not None
        and (args.context_cache_dir / "a2_context_meta.joblib").is_file()
    ):
        ctx, val_subgraphs, _, noise_cache, loaded_mmaps = load_prepared_a2_cache(
            args.context_cache_dir, expected_dse_config=A2_DSE_CONFIG
        )
        try:
            for spec in selected:
                for s in seeds_t:
                    prov_ov = None
                    if spec.extra_feature_mode == "noise_6d" and int(s) in noise_cache:
                        n_mm, n_names, n_scaler, n_meta = noise_cache[int(s)]
                        prov_ov = A2FeatureProvider(
                            variant=spec,
                            node_first_step=ctx.node_first_step,
                            x_base_scaled=ctx.x_base_scaled_all,
                            base_feature_names=ctx.base_feature_names,
                            base_scaler=ctx.base_scaler,
                            extra_feature_names=n_names,
                            extra_scaler=n_scaler,
                            dse_store=None,
                            x_noise_scaled=n_mm,
                            val_end=ctx.val_end,
                            preprocessing_metadata=n_meta,
                        )
                    summ = run_single_a2_experiment(
                        ctx=ctx,
                        spec=spec,
                        seed=s,
                        output_root=args.output_root,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        fanouts=fanouts_t,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        dropout=args.dropout,
                        device_str=args.device,
                        source_fp=source_fp,
                        permission_basis_doc=str(args.permission_basis_doc),
                        precomputed_val_subgraphs=val_subgraphs,
                        feature_provider_override=prov_ov,
                    )
                    print(
                        f"DONE {spec.variant_id}/seed_{s}: val_ap={summ['val_ap']:.6f} "
                        f"| best_ep={summ['best_epoch']}/{summ['total_epochs']} "
                        f"| dur={summ['train_duration_sec']:.1f}s "
                        f"| reload={summ['reload_max_abs_diff']:.2e}",
                        flush=True,
                    )
        finally:
            ctx.dse_store.close_mmaps()
            for mm in loaded_mmaps:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()  # type: ignore[union-attr]
        return 0

    inp, _ = _extract_lightweight_a2_inputs(
        dataset_override=None, train_end=29, val_end=34, projection_seed=42
    )
    ctx = _build_context_from_lightweight_inputs(
        inp, train_end=29, val_end=34, defer_dse_transform=True
    )
    del inp
    ctx.finalize_dse_scaling_in_place()
    with tempfile.TemporaryDirectory(prefix="cg_a2_dse_run_mmap_") as tmp_mmap:
        ctx.dse_store.offload_scaled_to_mmap(Path(tmp_mmap))
        try:
            for spec in selected:
                for s in seeds_t:
                    summ = run_single_a2_experiment(
                        ctx=ctx,
                        spec=spec,
                        seed=s,
                        output_root=args.output_root,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        fanouts=fanouts_t,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        dropout=args.dropout,
                        device_str=args.device,
                        source_fp=source_fp,
                        permission_basis_doc=str(args.permission_basis_doc),
                    )
                    print(
                        f"DONE {spec.variant_id}/seed_{s}: val_ap={summ['val_ap']:.6f} "
                        f"| best_ep={summ['best_epoch']}/{summ['total_epochs']} "
                        f"| dur={summ['train_duration_sec']:.1f}s "
                        f"| reload={summ['reload_max_abs_diff']:.2e}",
                        flush=True,
                    )
        finally:
            ctx.dse_store.close_mmaps()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
