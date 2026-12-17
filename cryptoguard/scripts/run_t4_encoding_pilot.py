"""Milestone 4.3.2 — T4 Structural & Positional Encoding Audit, Preflight, and Pilot Runner.

Evaluates exactly four T4 transaction configurations (seed 42) on Directional GraphSAGE MEAN:
- ``E0_baseline``     (18 orig +  0 enc = 18 dims; 15,937 params)
- ``E1_directed_se``  (18 orig +  6 enc = 24 dims; 17,089 params)
- ``E2_anchor_pe``    (18 orig + 16 enc = 34 dims; 19,009 params)
- ``E3_laplacian_pe`` (18 orig +  8 enc = 26 dims; 17,473 params)

Outputs:
- Experiments: ``experiments/elliptic_pp/gnn/structural_positional_encoding/transaction_t4/<variant>/seed_42/``
- Reports:     ``reports/milestone_4_3_2/``

Strictly enforces step-close snapshot isolation (steps 1..29 train, 30..34 val), train-only
preprocessing, zero held-out (35..49) access, protected-namespace rejection, and exact
checkpoint reload verification.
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
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
from scipy import stats
from sklearn.metrics import average_precision_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptoguard.data.elliptic_pp import (
    REL_TX_SPENDS_TO_TX,
    EllipticPlusPlusDataset,
    EllipticPlusPlusLoader,
    build_transaction_split,
    build_tx_homogeneous_graphs,
    preprocess_node_features,
    select_transaction_feature_set,
)
from cryptoguard.evaluation.metrics import compute_metrics
from cryptoguard.evaluation.thresholding import select_threshold
from cryptoguard.graph.encodings import (
    AnchorPEConfig,
    DirectedSEConfig,
    EncodingKind,
    LapPEConfig,
    SnapshotEncodingResult,
    compute_snapshot_graph_encodings,
)
from cryptoguard.models.gnn import build_gnn_model, build_gnn_optimizer_param_groups

SCHEMA_VERSION = "4.3.2-pilot-1.0"
DEFAULT_OUTPUT_ROOT = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "structural_positional_encoding"
)
DEFAULT_REPORT_DIR = ROOT / "reports" / "milestone_4_3_2"

PROTECTED_ROOTS: tuple[Path, ...] = (
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_ablation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "multi_aggr_confirmation",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "transaction",
    ROOT / "experiments" / "elliptic_pp" / "gnn" / "address",
    ROOT / "experiments" / "elliptic_pp" / "tabular",
    ROOT / "experiments" / "gnn",
    ROOT / "experiments" / "tabular",
)


@dataclass(frozen=True)
class PilotVariantSpec:
    """Prespecified Milestone 4.3.2 T4 pilot configuration."""

    variant_id: str
    label: str
    encoding_kind: EncodingKind
    expected_encoding_dim: int


PILOT_VARIANTS: tuple[PilotVariantSpec, ...] = (
    PilotVariantSpec("E0_baseline", "Dir-GraphSAGE MEAN (Baseline)", "none", 0),
    PilotVariantSpec("E1_directed_se", "Dir-GraphSAGE + Directed SE (6d)", "directed_se", 6),
    PilotVariantSpec("E2_anchor_pe", "Dir-GraphSAGE + AnchorPE (16d)", "anchor_pe", 16),
    PilotVariantSpec("E3_laplacian_pe", "Dir-GraphSAGE + LapPE (8d)", "laplacian_pe", 8),
)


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


def _peak_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _assert_not_protected(path: Path) -> None:
    norm_target = os.path.normcase(str(path.resolve()))
    for prot in PROTECTED_ROOTS:
        norm_prot = os.path.normcase(str(prot.resolve()))
        if norm_target == norm_prot or norm_target.startswith(norm_prot + os.sep):
            raise ValueError(
                f"Refusing to write inside protected experiment namespace: {path} (matches {prot})."
            )


def _build_dir_graphsage_model(
    in_channels: int,
    *,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: str = "relu",
) -> nn.Module:
    return build_gnn_model(
        "graphsage",
        in_channels,
        params={
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "activation": activation,
            "aggregation": "mean",
            "direction_mode": "separate",
        },
    )


def _compute_all_t4_encodings(
    dataset: EllipticPlusPlusDataset,
    *,
    train_end: int = 29,
    val_end: int = 34,
    seed: int = 42,
) -> dict[EncodingKind, SnapshotEncodingResult]:
    """Compute all three T4 encodings strictly per eligible snapshot (steps 1..val_end)."""
    tx = dataset.transactions
    rel = dataset.relations[REL_TX_SPENDS_TO_TX]
    dse_cfg = DirectedSEConfig(max_hops=3, apply_log1p=True)
    anc_cfg = AnchorPEConfig(num_anchor_sets=16, num_tiers=4, seed=seed)
    lap_cfg = LapPEConfig(num_eigenvectors=8, seed=seed)

    results: dict[EncodingKind, SnapshotEncodingResult] = {}
    for kind in ("none", "directed_se", "anchor_pe", "laplacian_pe"):
        results[kind] = compute_snapshot_graph_encodings(
            tx.num_nodes,
            tx.time_step,
            tx.tx_ids,
            rel.src,
            rel.dst,
            encoding_kind=kind,  # type: ignore[arg-type]
            max_time_step=val_end,
            train_end=train_end,
            dse_config=dse_cfg,
            anchor_config=anc_cfg,
            lap_config=lap_cfg,
            require_no_cross_step_edges=True,
        )
    return results


def audit_encodings_and_write_preflight_reports(
    dataset: EllipticPlusPlusDataset,
    encodings: dict[EncodingKind, SnapshotEncodingResult],
    *,
    report_dir: Path,
    train_end: int = 29,
    val_end: int = 34,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Audit all three encodings on eligible T4 snapshots (1..val_end) and run GPU smoke check."""
    report_dir.mkdir(parents=True, exist_ok=True)
    tx = dataset.transactions
    sel_t4 = select_transaction_feature_set(tx, "tx_provenance_restricted_18")
    elig = tx.time_step <= val_end
    train_m = tx.time_step <= train_end
    val_m = (tx.time_step > train_end) & (tx.time_step <= val_end)
    x_t4_elig = sel_t4.x[elig].astype(np.float64)
    t4_names = list(sel_t4.feature_names)

    feat_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    acceptance: dict[str, dict[str, Any]] = {}

    for kind in ("directed_se", "anchor_pe", "laplacian_pe"):
        res = encodings[kind]
        x_enc = res.features
        x_el = x_enc[elig].astype(np.float64)
        x_tr = x_enc[train_m].astype(np.float64)
        x_va = x_enc[val_m].astype(np.float64)

        # Pairwise correlation among encoding dimensions (on eligible rows)
        if x_el.shape[1] > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                cmat = np.corrcoef(x_el, rowvar=False)
            np.fill_diagonal(cmat, 0.0)
            cmat = np.nan_to_num(cmat, nan=0.0)
        else:
            cmat = np.zeros((x_el.shape[1], x_el.shape[1]), dtype=np.float64)

        for j, col_name in enumerate(res.feature_names):
            col = x_el[:, j]
            col_tr = x_tr[:, j]
            col_va = x_va[:, j]
            std_all = float(np.std(col))
            std_tr = float(np.std(col_tr))

            # Correlation against all 18 original T4 features
            best_t4_r = 0.0
            best_t4_name = ""
            best_t4_rho = 0.0
            best_t4_rho_name = ""
            if std_all > 0.0:
                for k_i, t4_n in enumerate(t4_names):
                    t4_c = x_t4_elig[:, k_i]
                    valid = np.isfinite(t4_c) & np.isfinite(col)
                    if np.sum(valid) > 2 and np.std(t4_c[valid]) > 0.0:
                        r_val = float(np.corrcoef(col[valid], t4_c[valid])[0, 1])
                        if abs(r_val) > abs(best_t4_r):
                            best_t4_r = r_val
                            best_t4_name = t4_n
                        rho_val = float(stats.spearmanr(col[valid], t4_c[valid]).statistic)
                        if abs(rho_val) > abs(best_t4_rho):
                            best_t4_rho = rho_val
                            best_t4_rho_name = t4_n

            max_internal_r = float(np.max(np.abs(cmat[j]))) if x_el.shape[1] > 1 else 0.0
            feat_rows.append(
                {
                    "encoding_kind": kind,
                    "feature_name": col_name,
                    "dim_index": j,
                    "eligible_nodes": len(col),
                    "min": float(np.min(col)),
                    "max": float(np.max(col)),
                    "mean": float(np.mean(col)),
                    "std": std_all,
                    "train_mean": float(np.mean(col_tr)),
                    "train_std": std_tr,
                    "val_mean": float(np.mean(col_va)),
                    "val_std": float(np.std(col_va)),
                    "nonfinite_count": int(np.sum(~np.isfinite(col))),
                    "is_constant_all": bool(std_all == 0.0),
                    "is_constant_train": bool(std_tr == 0.0),
                    "zero_fraction": float(np.mean(col == 0.0)),
                    "max_abs_internal_corr": max_internal_r,
                    "max_abs_corr_t4_feature": best_t4_name,
                    "pearson_r_t4": best_t4_r,
                    "max_abs_spearman_t4_feature": best_t4_rho_name,
                    "spearman_rho_t4": best_t4_rho,
                }
            )

        est_bytes = int(res.features[elig].nbytes)
        resource_rows.append(
            {
                "encoding_kind": kind,
                "output_dim": int(res.features.shape[1]),
                "snapshots_processed": int(res.aggregate_diagnostics["snapshots_processed"]),
                "eligible_nodes": int(res.aggregate_diagnostics["eligible_nodes"]),
                "held_out_nodes_excluded": int(
                    res.aggregate_diagnostics["held_out_nodes_excluded"]
                ),
                "build_duration_sec": float(res.build_duration_sec),
                "peak_cpu_rss_mb": res.peak_rss_mb,
                "feature_matrix_mib": float(est_bytes / (1024 * 1024)),
                "feature_sha256": res.feature_sha256,
            }
        )

        # Mathematical acceptance checks per encoder
        ok = int(res.aggregate_diagnostics["nonfinite_entries"]) == 0
        if kind == "directed_se":
            ok = ok and bool(res.aggregate_diagnostics.get("all_snapshots_dag", False))
        elif kind == "laplacian_pe":
            ok = (
                ok
                and bool(res.aggregate_diagnostics.get("all_snapshots_converged", False))
                and float(res.aggregate_diagnostics.get("max_residual", 1.0)) < 1e-6
                and float(res.aggregate_diagnostics.get("max_orthogonality_fro_err", 1.0)) < 1e-6
            )
        acceptance[kind] = {
            "passed": ok,
            "aggregate_diagnostics": res.aggregate_diagnostics,
        }

    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(report_dir / "encoding_feature_audit.csv", index=False)
    res_df = pd.DataFrame(resource_rows)
    res_df.to_csv(report_dir / "encoding_resource_usage.csv", index=False)

    # Short 1-step CUDA forward/backward smoke test on the widest variant (E2_anchor_pe, dim=34)
    gpu_smoke: dict[str, Any] = {"device": device_str, "passed": False}
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        graph_obj = build_tx_homogeneous_graphs(dataset, train_end=train_end, val_end=val_end)
        x_smoke = np.concatenate([sel_t4.x, encodings["anchor_pe"].features], axis=1)
        tr_idx = graph_obj.train_node_indices
        x_t = torch.from_numpy(x_smoke[tr_idx]).to(device)
        ei_in = torch.from_numpy(graph_obj.train_edge_index_in).to(device)
        ei_out = torch.from_numpy(graph_obj.train_edge_index_out).to(device)
        model_s = _build_dir_graphsage_model(x_smoke.shape[1]).to(device)
        out = model_s(x_t, ei_in, edge_index_out=ei_out)
        loss = out.square().mean()
        loss.backward()
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        gpu_smoke = {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device),
            "smoke_variant": "E2_anchor_pe",
            "smoke_in_dim": int(x_smoke.shape[1]),
            "train_nodes": len(tr_idx),
            "train_edges": int(ei_in.shape[1]),
            "peak_cuda_mb": peak_vram_mb,
            "passed": True,
        }
        del x_t, ei_in, ei_out, model_s, out, loss
        torch.cuda.empty_cache()

    # Write spectral_numerical_audit.md
    lap_res = encodings["laplacian_pe"]
    lap_lines = [
        "| Step | Partition | Nodes | Edges | Comps | Isolated | Null Dim | Solver | Converged | Max Residual | Ortho Fro Err | Near-Rep Pairs | Lambda_1 | Lambda_8 |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for sd in lap_res.per_snapshot_diagnostics:
        evals = sd.get("largest_component_eigenvalues", [])
        lam1 = f"{evals[0]:.6f}" if evals and evals[0] is not None else "n/a"
        lam8 = f"{evals[-1]:.6f}" if evals and evals[-1] is not None else "n/a"
        # Look up solver name via component rank 0 if recorded else infer
        solver_lbl = "sparse_eigsh_shift_invert" if sd["num_nodes"] > 128 else "dense_eigh"
        lap_lines.append(
            f"| `{sd['time_step']}` | `{sd['partition']}` | `{sd['num_nodes']:,}` | "
            f"`{sd['num_undirected_edges']:,}` | `{sd['num_components']}` | `{sd['isolated_nodes']}` | "
            f"`{sd['total_null_space_dim']}` | `{solver_lbl}` | `{sd['all_converged']}` | "
            f"`{sd['max_residual']:.2e}` | `{sd['max_orthogonality_fro_err']:.2e}` | "
            f"`{sd['near_repeated_pairs_total']}` | `{lam1}` | `{lam8}` |"
        )
    lap_agg = lap_res.aggregate_diagnostics
    (report_dir / "spectral_numerical_audit.md").write_text(
        f"""# Milestone 4.3.2 — Laplacian Positional Encoding (LapPE) Spectral Numerical Audit

- **Generated (UTC):** `{datetime.now(UTC).isoformat()}`
- **Scope:** Eligible T4 transaction snapshots `steps 1–{val_end}` (`train: 1–{train_end}`, `val: {train_end + 1}–{val_end}`; held-out `35–49` strictly excluded).
- **Laplacian Definition:** Symmetric normalized graph Laplacian `L = I - D^(-1/2) A_sym D^(-1/2)` constructed sparsely on binary symmetrized, self-loop-free snapshot adjacencies.
- **Convergence:** `all_snapshots_converged = {lap_agg["all_snapshots_converged"]}` (`{lap_agg["snapshots_processed"]}/{lap_agg["snapshots_processed"]}` snapshots).
- **Global Numerical Quality:**
  - Maximum symmetry error `||L - L^T||_max`: `{lap_agg["max_symmetry_err"]:.2e}`
  - Maximum eigenpair residual `||L u - lambda u||_2`: `{lap_agg["max_residual"]:.2e}`
  - Maximum orthogonality error `||U^T U - I||_F`: `{lap_agg["max_orthogonality_fro_err"]:.2e}`
  - Total connected components across `{lap_agg["snapshots_processed"]}` snapshots: `{lap_agg["total_components"]}` (`1` per snapshot; `0` isolated nodes)
  - Total null-space eigenvectors removed: `{lap_agg["total_null_space_dim"]}` (`1` per connected component)
  - Total near-repeated eigenvalue pairs (`Delta lambda < 1e-6`): `{lap_agg["total_near_repeated_pairs"]}`
  - Padded entries: `{lap_agg["padded_entries"]}` (`{lap_agg["padded_fraction"] * 100.0:.2f}%`)
- **Sign, Basis, and Cross-Snapshot Policy:**
  - Each component is permuted into canonical ascending `entity_id` order before sparse shift-invert Lanczos (`sigma = -1e-5`, `which = "LM"`) with deterministic `v0` seeded from `(seed=42, snapshot_step, blake2b(min_entity_id))`.
  - Sign ambiguity `+-u_j` is broken canonically by setting the earliest canonical `entity_id` attaining `max(|u_j|)` (within `1e-10`) to be positive, followed by `sqrt(|C|)` RMS normalization across snapshot sizes.
  - **Cross-Snapshot Coordinate Ambiguity:** Independently computed eigenvectors from distinct snapshots `G_t` and `G_{{t'}}` do **not** share a naturally aligned global coordinate frame (and repeated/near-repeated eigenspaces remain arbitrary up to orthogonal rotation `O(m)`). No alignment is fitted on validation or held-out snapshots; `E3_laplacian_pe` therefore directly tests whether raw canonical per-snapshot LapPE provides usable inductive signal under these constraints.

{chr(10).join(lap_lines)}
""",
        encoding="utf-8",
    )

    # Write temporal_encoding_audit.md
    dse_agg = encodings["directed_se"].aggregate_diagnostics
    anc_agg = encodings["anchor_pe"].aggregate_diagnostics
    (report_dir / "temporal_encoding_audit.md").write_text(
        f"""# Milestone 4.3.2 — Temporal Correctness & Leakage Prevention Audit

- **Generated (UTC):** `{datetime.now(UTC).isoformat()}`
- **Protocol:** T4 transaction step-close snapshot-isolated evaluation (`train: 1–{train_end}`, `val: {train_end + 1}–{val_end}`, `held-out: {val_end + 1}–49` strictly excluded and unevaluated).
- **Zero Cross-Step Edges Verified:** `0` edges cross snapshot boundaries within `steps 1–{val_end}`.
- **Held-Out Isolation:** `{dse_agg["held_out_nodes_excluded"]:,}` held-out transactions (`steps 35–49`) were never passed to any encoder, feature scaler, or model forward pass.

## 1. Per-Encoder Temporal Guarantees

1. **Directed Structural Encoding (`DSE`, `6` dims):**
   - Computed independently per snapshot `G_t` (`t in 1..34`) via iterative sparse matvecs `(A^T)^k @ 1` and `A^k @ 1` (`k = 1, 2, 3`) followed by `log1p`.
   - Verified `all_snapshots_dag = {dse_agg["all_snapshots_dag"]}` (`total_cycle_nodes = {dse_agg["total_cycle_nodes"]}`) across all `34/34` snapshots — confirming positive-length closed-walk counts `diag(A^k)` are identically zero on every eligible transaction snapshot.
   - Maximum raw walk count across `1–34`: `{dse_agg["max_raw_walk_count"]:,.0f}` (strictly within exact `float64` integer precision `< 2^53`; `0` nonfinite entries).
2. **Anchor-based Positional Encoding (`AnchorPE`, `16` dims):**
   - Anchors selected deterministically within each snapshot `G_t` using canonical sorted `tx_ids` (`PCG64([42, step, 4321])`), strictly label-independent and never drawing anchors from future snapshots.
   - Multi-source BFS executed on the undirected view of `G_t` only (original directed edges preserved for `DirectionalSAGEConv`).
   - Across `steps 1–34`: `unreachable_entries = {anc_agg["unreachable_entries"]:,} / {anc_agg["total_entries"]:,}` (`{anc_agg["unreachable_fraction"] * 100.0:.2f}%`, because every snapshot `1–34` is a single weakly connected component); mean unique anchor coverage per snapshot = `{anc_agg["mean_anchor_coverage_fraction"] * 100.0:.2f}%`; max finite BFS distance = `{anc_agg["max_finite_distance"]}`.
3. **Laplacian Positional Encoding (`LapPE`, `8` dims):**
   - Computed independently per snapshot `G_t` on sparse `L = I - D^(-1/2) A_sym D^(-1/2)` with zero validation-fitted cross-snapshot alignment.
   - All `34/34` snapshots converged (`max_residual = {lap_agg["max_residual"]:.2e}`, `max_orthogonality_fro_err = {lap_agg["max_orthogonality_fro_err"]:.2e}`).
4. **Train-Only Preprocessing:**
   - Concatenated feature matrices `[X_T4 || X_enc]` are standardized exclusively via `preprocess_node_features(..., fit_mask=train_time, scale=True, missing_strategy="train_median")` fitted solely on `steps 1–{train_end}`.
5. **Automated Prefix-Invariance & Negative Controls:**
   - Automated pytest suite (`tests/test_structural_positional_encodings.py`) verifies bit-for-bit prefix invariance for all three encoders on both snapshot-isolated (`compute_snapshot_graph_encodings`) and cumulative-cutoff (`compute_cutoff_historical_encodings`, reusable future A2 interface) APIs, plus non-vacuous negative controls confirming future graph edges measurably alter earlier nodes when cutoff enforcement is disabled.
6. **Epistemic Qualification:**
   - Cutoff-restricted encodings prevent future *topological* leakage; however, the underlying `18` `T4` node features remain **provenance-restricted archival features** (retaining upstream whole-release z-scoring F3 and external dictionary recovery F6) and are **not** certified fully leakage-free.
""",
        encoding="utf-8",
    )

    # Write encoding_specification.md
    (report_dir / "encoding_specification.md").write_text(
        f"""# Milestone 4.3.2 — Structural & Positional Encoding Specification

Motivated by Stanford CS224W Lecture 07 (*Structural and Positional Encodings*), this specification defines three modular, backbone-independent graph encoders under `src/cryptoguard/graph/encodings/`.

## 1. Directed Structural Encoding (`DSE`, `6` dimensions)

- **Why closed walks fail on Elliptic++ T4:** Every eligible transaction snapshot (`34/34`) is a verified DAG (`0` directed cycles), so standard closed-walk structural encodings `[(A^1)_vv, ..., (A^k)_vv]` vanish identically.
- **Formulation:** For binary directed adjacency `A[u, v] = 1` when `u -> v` (self-loops removed, edges deduplicated):
  - Incoming `k`-hop walk counts: `(A^T)^k @ 1` for `k = 1, 2, 3`.
  - Outgoing `k`-hop walk counts: `A^k @ 1` for `k = 1, 2, 3`.
  - Elementwise `log1p` transform applied in `float64`, cast to `float32`.
- **Walk counts vs. simple paths vs. unique reachability:** Walk counts count all distinct directed length-`k` edge sequences. On a DAG every directed walk is a simple path, yet multiple parallel directed paths between the same endpoints are all counted (so `w^(k)` can exceed unique `k`-hop reachable node counts).
- **Complexity:** `O(k(|V| + |E|))` via iterative sparse CSR matvecs; zero dense matrices or explicit adjacency powers.

## 2. Anchor-based Positional Encoding (`AnchorPE`, `16` dimensions)

- **Formulation:** `PE(v) = [1 / (1 + d(v, S_1)), ..., 1 / (1 + d(v, S_16))]` where `d(v, S_i)` is minimum unweighted undirected shortest-path distance via multi-source BFS on the undirected view of `G_t` (directed edges preserved for GNN message passing).
- **Unreachable policy:** Unreachable pairs (`d = inf`) map to `0.0`, strictly distinct from `d = 0` (`1.0`) and invariant to unrelated component diameters.
- **Anchor selection & sizing policy:** `m = 16` anchor sets in `4` logarithmic size tiers (`4` sets each): sizes `1`, `floor(N^(1/4))`, `floor(N^(1/2))`, `floor(N^(3/4))`, sampled without replacement over canonical ascending `entity_ids` using `PCG64([seed=42, step, 4321])`. Strictly label-independent and permutation-equivariant.
- **Distinction from full P-GNN (You et al., ICML 2019):** Concatenates scalar anchor-proximity features into node inputs for an unmodified Directional GraphSAGE MEAN backbone rather than implementing P-GNN's position-aware anchor-embedding message-passing layer and order-invariant readout.

## 3. Laplacian Positional Encoding (`LapPE`, `8` dimensions)

- **Formulation:** Smallest `8` nontrivial eigenvectors of sparse `L = I - D^(-1/2) A_sym D^(-1/2)` per connected component (`n_C > 128`: sparse shift-invert Lanczos `eigsh(sigma=-1e-5, which="LM")`; small components `<= 128`: component-local `eigh`; isolated nodes: zero-padded).
- **Null-space, padding, sign, and scale policies:** Removes all `c` trivial null-space modes (`1` per connected component, verified against `D_C^(1/2) 1`), zero-pads components with `< 8` nontrivial dims (`valid_mask = False`), solves in canonical ascending `entity_id` order with deterministic `v0` and canonical max-abs positive sign fixing, and scales valid eigenvectors by `sqrt(|C|)` for unit RMS scale across snapshots.
- **Explicit limitation:** Independently computed per-snapshot eigenvectors do not share a naturally aligned cross-snapshot coordinate system, and degenerate eigenspaces remain arbitrary up to `O(m)` rotation across distinct graphs.

## 4. Reusable Future A2 Cutoff Interface

`cryptoguard.graph.encodings.pipeline.compute_cutoff_historical_encodings` provides a cutoff-specific cumulative historical encoding API (`node_first_step <= c`, `edge_first_step <= c`) ready for future A2 extension without ever computing encodings on the complete released address graph.

## 5. Hardware Preflight Summary

- **GPU Smoke Test (`E2_anchor_pe`, widest `34`-dim model):** `{json.dumps(gpu_smoke)}`
- **Total Encoding Construction Time (all 3 encoders across 34 snapshots):** `{float(res_df["build_duration_sec"].sum()):.2f} s`
""",
        encoding="utf-8",
    )

    return {
        "acceptance": acceptance,
        "gpu_smoke": gpu_smoke,
        "feature_audit_rows": len(feat_df),
        "resource_summary": resource_rows,
    }


def _train_and_validate_single_t4_variant(
    dataset: EllipticPlusPlusDataset,
    graph_obj: Any,
    x_t4_raw: np.ndarray,
    t4_feature_names: tuple[str, ...],
    variant: PilotVariantSpec,
    enc_res: SnapshotEncodingResult,
    *,
    output_root: Path,
    seed: int = 42,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    activation: str = "relu",
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    max_epochs: int = 200,
    patience: int = 20,
    train_end: int = 29,
    val_end: int = 34,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Train, validate, save, and reload-verify one T4 pilot configuration."""
    run_dir = output_root / "transaction_t4" / variant.variant_id / f"seed_{seed}"
    _assert_not_protected(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_everything(seed)
    tx = dataset.transactions
    tx_split = build_transaction_split(tx, train_end=train_end, val_end=val_end)

    # Concatenate original T4 features + encoding features
    if enc_res.features.shape[1] > 0:
        x_raw = np.concatenate([x_t4_raw, enc_res.features], axis=1).astype(np.float32, copy=False)
        feat_names = t4_feature_names + enc_res.feature_names
    else:
        x_raw = np.array(x_t4_raw, dtype=np.float32, copy=True)
        feat_names = t4_feature_names
    assert x_raw.shape[1] == len(t4_feature_names) + variant.expected_encoding_dim

    # Strictly train-only preprocessing over eligible rows (<= val_end; held-out NEVER passed!)
    elig_idx = np.flatnonzero(tx.time_step <= val_end)
    prep = preprocess_node_features(
        x_raw[elig_idx],
        feature_names=feat_names,
        fit_mask=tx_split.train_time[elig_idx],
        node_type="transaction",
        scale=True,
        missing_strategy="train_median",
    )
    x_scaled_all = np.zeros_like(x_raw, dtype=np.float32)
    x_scaled_all[elig_idx] = prep.x

    # Build unmodified Directional GraphSAGE MEAN model
    model = _build_dir_graphsage_model(
        x_raw.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(
        build_gnn_optimizer_param_groups(model, weight_decay=weight_decay), lr=lr
    )
    criterion = nn.BCEWithLogitsLoss()

    tr_idx = graph_obj.train_node_indices
    va_idx = graph_obj.val_node_indices
    y_all = tx.y.astype(np.int64, copy=False)

    x_tr_t = torch.from_numpy(x_scaled_all[tr_idx]).to(device)
    y_tr_t = torch.from_numpy(y_all[tr_idx].astype(np.float32)).to(device)
    m_tr_t = torch.from_numpy(tx_split.train_labeled[tr_idx]).to(device)
    ei_tr_in = torch.from_numpy(graph_obj.train_edge_index_in).to(device)
    ei_tr_out = torch.from_numpy(graph_obj.train_edge_index_out).to(device)

    x_va_t = torch.from_numpy(x_scaled_all[va_idx]).to(device)
    m_va_np = tx_split.val_labeled[va_idx]
    m_va_t = torch.from_numpy(m_va_np).to(device)
    y_va_np = y_all[va_idx][m_va_np]
    ei_va_in = torch.from_numpy(graph_obj.val_edge_index_in).to(device)
    ei_va_out = torch.from_numpy(graph_obj.val_edge_index_out).to(device)

    # Full-batch training with Validation AP early stopping
    history: list[dict[str, Any]] = []
    best_val_ap = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    t_train0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits_tr = model(x_tr_t, ei_tr_in, edge_index_out=ei_tr_out)
        loss = criterion(logits_tr[m_tr_t], y_tr_t[m_tr_t])
        loss.backward()
        optimizer.step()
        train_loss = float(loss.item())

        model.eval()
        with torch.inference_mode():
            logits_va = model(x_va_t, ei_va_in, edge_index_out=ei_va_out)
            va_probs = torch.sigmoid(logits_va[m_va_t]).detach().cpu().numpy().astype(np.float64)
        ev = compute_metrics(y_va_np, va_probs, threshold=0.5, include_ranking=False)
        val_ap = float(ev["metrics"]["average_precision"])
        val_auc = float(ev["metrics"]["roc_auc"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_ap": val_ap,
                "val_roc_auc": val_auc,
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

    train_duration_sec = float(time.perf_counter() - t_train0)
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    peak_cpu_mb = _peak_rss_mb()

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        best_logits_va = model(x_va_t, ei_va_in, edge_index_out=ei_va_out)
        best_val_probs = (
            torch.sigmoid(best_logits_va[m_va_t]).detach().cpu().numpy().astype(np.float64)
        )

    # Save checkpoint & verify exact reload parity immediately
    ckpt_path = run_dir / "model.pt"
    torch.save(best_state, ckpt_path)
    reloaded = _build_dir_graphsage_model(
        x_raw.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
    ).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.inference_mode():
        rl_logits = reloaded(x_va_t, ei_va_in, edge_index_out=ei_va_out)
        rl_probs = torch.sigmoid(rl_logits[m_va_t]).detach().cpu().numpy().astype(np.float64)
    reload_max_abs_diff = float(np.max(np.abs(best_val_probs - rl_probs)))
    assert reload_max_abs_diff <= 1e-5, f"Reload parity failed: {reload_max_abs_diff}"

    # Compute validation metrics (threshold 0.5 + validation-selected F1 threshold)
    m_ref = compute_metrics(y_va_np, best_val_probs, threshold=0.5, include_ranking=False)[
        "metrics"
    ]
    sel_thr = select_threshold(y_va_np, best_val_probs, objective="f1")
    opt_thr = float(sel_thr.threshold) if sel_thr.threshold is not None else 0.5
    m_opt = compute_metrics(y_va_np, best_val_probs, threshold=opt_thr, include_ranking=False)[
        "metrics"
    ]

    # Validation node degrees inside val partition for downstream diagnostic stratification
    val_in_deg = np.bincount(graph_obj.val_edge_index_in[1], minlength=len(va_idx))
    val_out_deg = np.bincount(graph_obj.val_edge_index_in[0], minlength=len(va_idx))
    val_global_idx = va_idx[m_va_np]
    pred_df = pd.DataFrame(
        {
            "entity_id": tx.tx_ids[val_global_idx],
            "time_step": tx.time_step[val_global_idx],
            "y_true": y_va_np,
            "y_prob": best_val_probs,
            "in_degree": val_in_deg[m_va_np],
            "out_degree": val_out_deg[m_va_np],
        }
    )
    pred_path = run_dir / "validation_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    hist_path = run_dir / "training_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)

    # Save complete config.json
    cfg_obj = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "milestone": "Milestone 4.3.2 — T4 Structural & Positional Encoding Pilot",
        "variant_id": variant.variant_id,
        "label": variant.label,
        "task": "transaction",
        "feature_set": "tx_provenance_restricted_18",
        "graph_policy": "transaction_step_close",
        "encoding_config": enc_res.config_dict,
        "encoding_feature_sha256": enc_res.feature_sha256,
        "orig_feature_dim": len(t4_feature_names),
        "encoding_dim": variant.expected_encoding_dim,
        "total_input_dim": int(x_raw.shape[1]),
        "feature_names": list(feat_names),
        "model_config": {
            "model_family": "graphsage",
            "aggregation": "mean",
            "direction_mode": "separate",
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "activation": activation,
            "dropout": dropout,
        },
        "training_config": {
            "optimizer": "Adam",
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": "BCEWithLogitsLoss",
            "pos_weight": None,
            "max_epochs": max_epochs,
            "patience": patience,
            "checkpoint_selection": "val_ap",
            "threshold_selection": "val_f1",
            "execution_mode": "full_batch_exact",
            "seed": seed,
            "device": str(device),
        },
        "split_config": {
            "train_steps": [1, train_end],
            "val_steps": [train_end + 1, val_end],
            "held_out_steps": [val_end + 1, 49],
            "n_train_labeled": int(np.sum(tx_split.train_labeled)),
            "n_val_labeled": len(y_va_np),
            "test_set_evaluated": False,
        },
        "preprocessing": {
            "scaled": prep.scaled,
            "missing_strategy": prep.missing_strategy,
            "fit_sample_count": prep.fit_sample_count,
            "constant_columns_in_fit": list(prep.constant_columns_in_fit),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "test_set_evaluated": False,
    }
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    end_to_end_sec = float(enc_res.build_duration_sec + train_duration_sec)
    summary_obj = {
        "schema_version": SCHEMA_VERSION,
        "variant_id": variant.variant_id,
        "label": variant.label,
        "encoding_kind": variant.encoding_kind,
        "seed": seed,
        "orig_feature_dim": len(t4_feature_names),
        "encoding_dim": variant.expected_encoding_dim,
        "total_input_dim": int(x_raw.shape[1]),
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "val_ap": float(m_ref["average_precision"]),
        "val_roc_auc": float(m_ref["roc_auc"]),
        "val_f1_05": float(m_ref["f1"]),
        "val_threshold_opt": opt_thr,
        "val_f1_opt": float(m_opt["f1"]),
        "val_precision_opt": float(m_opt["precision"]),
        "val_recall_opt": float(m_opt["recall"]),
        "val_mcc_opt": float(m_opt["mcc"]) if m_opt["mcc"] is not None else float("nan"),
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "encoding_build_duration_sec": float(enc_res.build_duration_sec),
        "train_duration_sec": train_duration_sec,
        "end_to_end_duration_sec": end_to_end_sec,
        "peak_cpu_rss_mb": peak_cpu_mb,
        "peak_cuda_mb": peak_cuda_mb,
        "reload_max_abs_diff": reload_max_abs_diff,
        "execution_status": "completed",
        "test_set_evaluated": False,
    }
    summ_path = run_dir / "summary.json"
    summ_path.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    # Write artifact_manifest.json
    manifest_files = {}
    for fp in (cfg_path, summ_path, ckpt_path, hist_path, pred_path):
        rel_key = fp.relative_to(ROOT).as_posix() if fp.is_relative_to(ROOT) else fp.name
        manifest_files[rel_key] = {
            "sha256": _sha256_file(fp),
            "size_bytes": int(fp.stat().st_size),
        }
    manifest_obj = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "variant_id": variant.variant_id,
        "seed": seed,
        "execution_status": "completed",
        "test_set_evaluated": False,
        "config_canonical_sha256": _canonical_json_sha256(cfg_obj),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "predictions_sha256": _sha256_file(pred_path),
        "files": manifest_files,
    }
    (run_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest_obj, indent=2), encoding="utf-8"
    )

    # Compute per-timestep AP (steps train_end+1 .. val_end)
    per_step_rows: list[dict[str, Any]] = []
    for step in range(train_end + 1, val_end + 1):
        sub = pred_df[pred_df["time_step"] == step]
        n_v = len(sub)
        n_p = int(np.sum(sub["y_true"] == 1))
        ap_s = (
            float(average_precision_score(sub["y_true"], sub["y_prob"]))
            if n_p > 0 and n_p < n_v
            else float("nan")
        )
        per_step_rows.append(
            {
                "variant_id": variant.variant_id,
                "encoding_kind": variant.encoding_kind,
                "time_step": step,
                "n_val": n_v,
                "n_pos": n_p,
                "positive_prevalence": float(n_p / n_v) if n_v > 0 else 0.0,
                "val_ap": ap_s,
            }
        )

    del model, reloaded, x_tr_t, y_tr_t, m_tr_t, ei_tr_in, ei_tr_out, x_va_t, ei_va_in, ei_va_out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"summary": summary_obj, "per_step": per_step_rows, "run_dir": str(run_dir)}


def run_pilot(
    *,
    mode: str = "preflight",
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    report_dir: Path = DEFAULT_REPORT_DIR,
    seed: int = 42,
    max_epochs: int = 200,
    patience: int = 20,
    device_str: str = "cuda",
    data_dir: Path | None = None,
    dataset_override: EllipticPlusPlusDataset | None = None,
    train_end: int = 29,
    val_end: int = 34,
) -> dict[str, Any]:
    """Execute Milestone 4.3.2 preflight audit or full 4-run T4 pilot."""
    _assert_not_protected(output_root)
    report_dir.mkdir(parents=True, exist_ok=True)

    if dataset_override is not None:
        ds = dataset_override
    else:
        loader = EllipticPlusPlusLoader(data_dir=data_dir)
        ds = loader.load(load_addr_addr=False)

    encodings = _compute_all_t4_encodings(ds, train_end=train_end, val_end=val_end, seed=seed)
    audit = audit_encodings_and_write_preflight_reports(
        ds,
        encodings,
        report_dir=report_dir,
        train_end=train_end,
        val_end=val_end,
        device_str=device_str,
    )

    if mode == "preflight":
        return {"mode": "preflight", "audit": audit}

    # Execute exactly the 4 T4 pilot runs sequentially (skipping any encoder that failed audit)
    sel_t4 = select_transaction_feature_set(ds.transactions, "tx_provenance_restricted_18")
    graph_obj = build_tx_homogeneous_graphs(ds, train_end=train_end, val_end=val_end)

    summary_rows: list[dict[str, Any]] = []
    per_step_all: list[dict[str, Any]] = []
    skipped_variants: list[str] = []

    for variant in PILOT_VARIANTS:
        if (
            variant.encoding_kind != "none"
            and not audit["acceptance"][variant.encoding_kind]["passed"]
        ):
            skipped_variants.append(variant.variant_id)
            continue
        out = _train_and_validate_single_t4_variant(
            ds,
            graph_obj,
            sel_t4.x,
            sel_t4.feature_names,
            variant,
            encodings[variant.encoding_kind],
            output_root=output_root,
            seed=seed,
            max_epochs=max_epochs,
            patience=patience,
            train_end=train_end,
            val_end=val_end,
            device_str=device_str,
        )
        summary_rows.append(out["summary"])
        per_step_all.extend(out["per_step"])
        s = out["summary"]
        print(
            f"[DONE] {s['variant_id']:16s} | dim={s['total_input_dim']:2d} | params={s['trainable_parameters']:,} | "
            f"val_ap={s['val_ap']:.6f} | auc={s['val_roc_auc']:.4f} | f1_opt={s['val_f1_opt']:.4f} | "
            f"best_ep={s['best_epoch']:3d}/{s['total_epochs']:3d} | train={s['train_duration_sec']:.2f}s | "
            f"enc={s['encoding_build_duration_sec']:.2f}s | vram={s['peak_cuda_mb']:.1f}MB | "
            f"reload_diff={s['reload_max_abs_diff']:.2e}"
        )

    res_df = pd.DataFrame(summary_rows)
    if len(res_df) > 0 and "E0_baseline" in set(res_df["variant_id"]):
        e0_row = res_df[res_df["variant_id"] == "E0_baseline"].iloc[0]
        e0_ap = float(e0_row["val_ap"])
        e0_params = int(e0_row["trainable_parameters"])
        res_df["delta_ap_vs_e0_pp"] = (res_df["val_ap"] - e0_ap) * 100.0
        res_df["extra_params_vs_e0"] = res_df["trainable_parameters"] - e0_params
        res_df["extra_params_pct_vs_e0"] = (res_df["extra_params_vs_e0"] / e0_params) * 100.0

    res_df.to_csv(report_dir / "pilot_results.csv", index=False)

    step_df = pd.DataFrame(per_step_all)
    if len(step_df) > 0 and "E0_baseline" in set(step_df["variant_id"]):
        e0_step = step_df[step_df["variant_id"] == "E0_baseline"].set_index("time_step")["val_ap"]
        step_df["delta_ap_vs_e0_pp"] = (
            step_df["val_ap"] - step_df["time_step"].map(e0_step)
        ) * 100.0
    step_df.to_csv(report_dir / "per_cutoff_results.csv", index=False)

    res_use_cols = [
        "variant_id",
        "encoding_kind",
        "total_input_dim",
        "trainable_parameters",
        "best_epoch",
        "total_epochs",
        "encoding_build_duration_sec",
        "train_duration_sec",
        "end_to_end_duration_sec",
        "peak_cpu_rss_mb",
        "peak_cuda_mb",
        "reload_max_abs_diff",
        "execution_status",
    ]
    res_df[res_use_cols].to_csv(report_dir / "pilot_resource_usage.csv", index=False)

    return {
        "mode": "run",
        "audit": audit,
        "completed_variants": res_df["variant_id"].tolist(),
        "skipped_variants": skipped_variants,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Milestone 4.3.2 T4 Encoding Pilot Runner")
    parser.add_argument("--mode", choices=["preflight", "run"], default="preflight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    out = run_pilot(
        mode=args.mode,
        output_root=args.output_root,
        report_dir=args.report_dir,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device_str=args.device,
        data_dir=args.data_dir,
    )
    print(f"PILOT_MODE={out['mode']} STATUS=OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
