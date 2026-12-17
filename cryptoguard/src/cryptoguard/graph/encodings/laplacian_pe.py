"""Laplacian Positional Encoding (LapPE) via sparse symmetric normalized Laplacian (Milestone 4.3.2).

Constructs the symmetrized undirected adjacency ``A_sym`` from each eligible directed graph
snapshot and forms the sparse symmetric normalized graph Laplacian:

    L = I - D^(-1/2) A_sym D^(-1/2)

Component, null-space, sign, and basis policies:
1. **Connected-component decomposition:** ``L`` is decomposed block-wise across connected
   components via ``scipy.sparse.csgraph.connected_components``. Every connected component
   ``C`` contributes exactly one trivial null-space eigenvector (``lambda_0 = 0``, spanned by
   ``D_C^(1/2) 1`` for ``|C| >= 2``, and the lone basis vector for isolated nodes ``|C| = 1``).
   Decomposing per component guarantees exact removal of ALL ``c`` trivial null-space vectors
   without ever assuming removing only the first global eigenvector removes all trivial modes.
2. **No graph-sized dense matrices:** Small components (``|C| <= dense_component_threshold``,
   default ``128``) use exact ``scipy.linalg.eigh`` on their tiny component block; any larger
   component uses strictly sparse shift-invert Lanczos (``scipy.sparse.linalg.eigsh`` with
   ``sigma = -1e-5``, ``which = "LM"``) on sparse ``L_C`` with automatic sparse fallback and
   explicit convergence/residual auditing.
3. **Insufficient nontrivial dimensions:** Components with ``|C| - 1 < k`` nontrivial eigenpairs
   (including isolated nodes with ``|C| = 1``) are deterministically zero-padded in dimensions
   ``[|C| - 1, ..., k - 1]``, tracked explicitly in ``valid_mask``.
4. **Canonical sign & permutation equivariance:** Before eigensolving each component ``C``,
   nodes are permuted into canonical ascending ``entity_ids`` order and solved with a
   deterministic ``v0`` vector derived from ``(seed, snapshot_key, component_min_entity_id)``.
   For each nontrivial eigenvector ``u_j``, the sign ambiguity ``+-u_j`` is broken by forcing
   the entry of largest absolute value (breaking near-ties within ``1e-10`` by earliest
   canonical ``entity_id``) to be positive.
5. **Repeated / near-repeated eigenvalues and cross-snapshot ambiguity:** Degenerate eigenspaces
   (``lambda_{j+1} - lambda_j < degeneracy_tol``) are explicitly audited and reported. Even with
   canonical per-snapshot sign fixing, independently computed eigenvectors from distinct
   snapshots ``G_t`` and ``G_{t'}`` do **not** share a naturally aligned global coordinate frame
   (no validation-fitted Procrustes/alignment is performed).
6. **RMS scale normalization:** Unit-norm eigenvectors have entry scale ``O(1 / sqrt(|C|))``.
   When ``scale_by_sqrt_n=True`` (default), each valid eigenvector on component ``C`` is scaled
   by ``sqrt(|C|)`` after verifying exact unit-norm residuals and orthogonality, giving unit
   RMS scale across snapshots of varying size.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigsh

_LAP_SALT = 7331


@dataclass(frozen=True)
class LapPEConfig:
    """Configuration for sparse Laplacian Positional Encoding."""

    num_eigenvectors: int = 8
    seed: int = 42
    dense_component_threshold: int = 128
    null_tol: float = 1e-8
    degeneracy_tol: float = 1e-6
    shift_sigma: float = -1e-5
    eigsh_tol: float = 1e-9
    eigsh_maxiter: int = 5000
    scale_by_sqrt_n: bool = True

    def __post_init__(self) -> None:
        if self.num_eigenvectors < 1:
            raise ValueError(f"num_eigenvectors must be >= 1, got {self.num_eigenvectors}.")
        if self.dense_component_threshold < 2:
            raise ValueError(
                f"dense_component_threshold must be >= 2, got {self.dense_component_threshold}."
            )
        if self.null_tol <= 0.0 or self.degeneracy_tol <= 0.0:
            raise ValueError("null_tol and degeneracy_tol must be strictly positive.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_eigenvectors": int(self.num_eigenvectors),
            "seed": int(self.seed),
            "dense_component_threshold": int(self.dense_component_threshold),
            "null_tol": float(self.null_tol),
            "degeneracy_tol": float(self.degeneracy_tol),
            "shift_sigma": float(self.shift_sigma),
            "eigsh_tol": float(self.eigsh_tol),
            "eigsh_maxiter": int(self.eigsh_maxiter),
            "scale_by_sqrt_n": bool(self.scale_by_sqrt_n),
            "sign_policy": "canonical_max_abs_positive_entity_id_tiebreak",
            "cross_snapshot_alignment": "none_independent_per_snapshot_no_val_fitting",
        }


@dataclass(frozen=True)
class LapPEResult:
    """Computed LapPE features, validity mask, eigenvalues, and spectral numerical audit."""

    features: np.ndarray  # float32, shape (N, k)
    feature_names: tuple[str, ...]
    valid_mask: np.ndarray  # bool, shape (N, k); False where zero-padded
    eigenvalues: np.ndarray  # float64, shape (k,) for largest component (NaN where padded)
    component_diagnostics: list[dict[str, Any]]
    diagnostics: dict[str, Any]


def build_symmetric_normalized_laplacian(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Construct sparse symmetrized adjacency ``A_sym``, degrees ``d``, and ``L = I - D^-1/2 A D^-1/2``.

    Isolated nodes (``d_v == 0``) have zero row/column in ``L`` (exact eigenvalue ``0``) so the
    null-space multiplicity equals the exact number of connected components.
    """
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}.")
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    if len(s) != len(d):
        raise ValueError(f"src and dst length mismatch: {len(s)} vs {len(d)}.")
    if len(s) > 0 and (
        int(s.min()) < 0
        or int(d.min()) < 0
        or int(s.max()) >= num_nodes
        or int(d.max()) >= num_nodes
    ):
        raise ValueError(f"Edge indices out of bounds for num_nodes={num_nodes}.")

    if num_nodes == 0:
        empty = sp.csr_matrix((0, 0), dtype=np.float64)
        return empty, empty, np.empty(0, dtype=np.float64)

    keep = s != d
    s = s[keep]
    d = d[keep]
    if len(s) == 0:
        zero_m = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)
        return zero_m, zero_m, np.zeros(num_nodes, dtype=np.float64)

    u = np.concatenate([s, d])
    v = np.concatenate([d, s])
    keys = (u << 32) | (v & 0xFFFFFFFF)
    _, uidx = np.unique(keys, return_index=True)
    u = u[uidx]
    v = v[uidx]

    a_sym = sp.csr_matrix(
        (np.ones(len(u), dtype=np.float64), (u, v)),
        shape=(num_nodes, num_nodes),
        dtype=np.float64,
    )
    deg = np.asarray(a_sym.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.zeros(num_nodes, dtype=np.float64)
    pos = deg > 0.0
    inv_sqrt[pos] = 1.0 / np.sqrt(deg[pos])

    diag_inv = sp.diags(inv_sqrt, format="csr")
    diag_id = sp.diags(pos.astype(np.float64), format="csr")
    lap = (diag_id - (diag_inv @ a_sym @ diag_inv)).tocsr()
    # Explicitly enforce exact floating-point symmetry: (L + L^T) / 2
    lap = (0.5 * (lap + lap.T)).tocsr()
    return lap, a_sym, deg


def _canonicalize_eigenvector_signs(vecs: np.ndarray, *, tie_tol: float = 1e-10) -> np.ndarray:
    """Fix ``+-u`` sign ambiguity assuming rows are already sorted by canonical ``entity_id``.

    For each column ``j``, finds the maximum absolute entry ``m = max(|u_j|)``, selects the
    earliest canonical index ``idx`` with ``|u_j[idx]| >= m - tie_tol``, and flips the column
    if ``u_j[idx] < 0``.
    """
    out = vecs.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        abs_col = np.abs(col)
        max_abs = float(np.max(abs_col))
        if max_abs == 0.0:
            continue
        first_max = int(np.flatnonzero(abs_col >= max_abs - tie_tol)[0])
        if col[first_max] < 0.0:
            out[:, j] = -col
    return out


def _solve_connected_component_lap(
    lap_c: sp.csr_matrix,
    deg_c: np.ndarray,
    *,
    k_target: int,
    seed: int,
    snapshot_key: int,
    comp_key: int,
    cfg: LapPEConfig,
) -> dict[str, Any]:
    """Solve smallest ``min(k_target, n_c - 1)`` nontrivial eigenpairs of one connected component."""
    n_c = int(lap_c.shape[0])
    k_avail = min(k_target, max(n_c - 1, 0))
    if n_c <= 1 or k_avail == 0:
        return {
            "n_nodes": n_c,
            "k_extracted": 0,
            "solver": "trivial_isolated",
            "converged": True,
            "null_eigenvalues_removed": 1 if n_c == 1 else 0,
            "null_alignment_cos": 1.0,
            "eigenvalues": np.empty(0, dtype=np.float64),
            "eigenvectors": np.empty((n_c, 0), dtype=np.float64),
            "max_residual": 0.0,
            "orthogonality_fro_err": 0.0,
            "near_repeated_pairs": 0,
            "symmetry_max_abs_err": 0.0,
        }

    sym_err = float(np.max(np.abs((lap_c - lap_c.T).data))) if (lap_c - lap_c.T).nnz > 0 else 0.0

    # Extra buffer of +2 vectors helps detect unexpected null vectors or near-degeneracy
    k_req = min(n_c - 1, k_avail + 2)
    solver_used = ""
    converged = True
    evals_all: np.ndarray
    evecs_all: np.ndarray

    if n_c <= cfg.dense_component_threshold or k_req >= n_c - 1:
        solver_used = "dense_eigh_small_component"
        evals_all, evecs_all = la.eigh(lap_c.toarray())
    else:
        rng = np.random.Generator(
            np.random.PCG64([int(seed), int(snapshot_key), int(comp_key), _LAP_SALT])
        )
        v0 = rng.standard_normal(n_c).astype(np.float64)
        try:
            solver_used = "sparse_eigsh_shift_invert"
            evals_all, evecs_all = eigsh(
                lap_c,
                k=k_req,
                sigma=cfg.shift_sigma,
                which="LM",
                v0=v0,
                tol=cfg.eigsh_tol,
                maxiter=cfg.eigsh_maxiter,
            )
        except (ArpackNoConvergence, ArpackError, RuntimeError):
            try:
                solver_used = "sparse_eigsh_sm_fallback"
                evals_all, evecs_all = eigsh(
                    lap_c,
                    k=k_req,
                    which="SM",
                    v0=v0,
                    tol=cfg.eigsh_tol,
                    maxiter=cfg.eigsh_maxiter,
                )
            except (ArpackNoConvergence, ArpackError, RuntimeError) as exc:
                converged = False
                return {
                    "n_nodes": n_c,
                    "k_extracted": 0,
                    "solver": f"failed:{type(exc).__name__}",
                    "converged": False,
                    "error": str(exc),
                    "null_eigenvalues_removed": 0,
                    "null_alignment_cos": float("nan"),
                    "eigenvalues": np.empty(0, dtype=np.float64),
                    "eigenvectors": np.empty((n_c, 0), dtype=np.float64),
                    "max_residual": float("nan"),
                    "orthogonality_fro_err": float("nan"),
                    "near_repeated_pairs": 0,
                    "symmetry_max_abs_err": sym_err,
                }

    order = np.argsort(evals_all, kind="mergesort")
    evals_all = np.asarray(evals_all[order], dtype=np.float64)
    evecs_all = np.asarray(evecs_all[:, order], dtype=np.float64)

    # Verify trivial null-space vector alignment with theoretical D^(1/2) * 1
    phi0_theory = np.sqrt(np.maximum(deg_c, 0.0))
    phi0_norm = float(np.linalg.norm(phi0_theory))
    if phi0_norm > 0.0:
        phi0_theory /= phi0_norm
    null_alignment = float(abs(np.dot(evecs_all[:, 0], phi0_theory)))

    # Remove ALL eigenvalues within the null-space tolerance (connected component -> expects 1)
    null_mask = evals_all <= cfg.null_tol
    n_null = int(np.sum(null_mask))
    if n_null == 0 and null_alignment > 0.999:
        # Defensive: if numerical noise pushed lambda_0 slightly above null_tol while matching phi0
        null_mask[0] = True
        n_null = 1

    nontrivial_idx = np.flatnonzero(~null_mask)[:k_avail]
    evals_nt = evals_all[nontrivial_idx]
    evecs_nt = evecs_all[:, nontrivial_idx]
    k_got = len(evals_nt)

    # Canonical deterministic sign fixing (component rows are already in canonical entity_id order)
    if k_got > 0:
        evecs_nt = _canonicalize_eigenvector_signs(evecs_nt)
        # Verify exact eigenpair residuals ||L u - lambda u||_2 and orthogonality ||U^T U - I||_F
        residuals = np.array(
            [
                float(np.linalg.norm(lap_c @ evecs_nt[:, j] - evals_nt[j] * evecs_nt[:, j]))
                for j in range(k_got)
            ],
            dtype=np.float64,
        )
        max_res = float(np.max(residuals))
        gram = evecs_nt.T @ evecs_nt
        ortho_err = float(np.linalg.norm(gram - np.eye(k_got, dtype=np.float64), ord="fro"))
        near_rep = int(np.sum(np.diff(evals_nt) < cfg.degeneracy_tol)) if k_got > 1 else 0
    else:
        max_res = 0.0
        ortho_err = 0.0
        near_rep = 0

    return {
        "n_nodes": n_c,
        "k_extracted": int(k_got),
        "solver": solver_used,
        "converged": converged,
        "null_eigenvalues_removed": n_null,
        "null_alignment_cos": null_alignment,
        "eigenvalues": evals_nt,
        "eigenvectors": evecs_nt,
        "max_residual": max_res,
        "orthogonality_fro_err": ortho_err,
        "near_repeated_pairs": near_rep,
        "symmetry_max_abs_err": sym_err,
    }


def compute_laplacian_positional_encoding(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    entity_ids: np.ndarray | None = None,
    snapshot_key: int = 0,
    config: LapPEConfig | None = None,
) -> LapPEResult:
    """Compute sparse symmetric normalized Laplacian Positional Encoding (``k = 8`` default)."""
    cfg = config if config is not None else LapPEConfig()
    k = cfg.num_eigenvectors
    feature_names = tuple(f"lap_pe_{j:02d}" for j in range(k))

    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative, got {num_nodes}.")
    if entity_ids is None:
        eids = np.arange(num_nodes, dtype=np.int64)
    else:
        eids = np.asarray(entity_ids)
        if len(eids) != num_nodes:
            raise ValueError(
                f"entity_ids length ({len(eids)}) does not match num_nodes ({num_nodes})."
            )
        if num_nodes > 1 and len(np.unique(eids)) != num_nodes:
            raise ValueError("entity_ids must contain unique values for permutation equivariance.")

    if num_nodes == 0:
        return LapPEResult(
            features=np.empty((0, k), dtype=np.float32),
            feature_names=feature_names,
            valid_mask=np.empty((0, k), dtype=bool),
            eigenvalues=np.full(k, np.nan, dtype=np.float64),
            component_diagnostics=[],
            diagnostics={
                "num_nodes": 0,
                "num_undirected_edges": 0,
                "num_components": 0,
                "isolated_nodes": 0,
                "total_null_space_dim": 0,
                "all_converged": True,
                "max_residual": 0.0,
                "max_orthogonality_fro_err": 0.0,
                "max_symmetry_err": 0.0,
                "near_repeated_pairs_total": 0,
                "padded_entries": 0,
                "padded_fraction": 0.0,
            },
        )

    lap_full, a_sym, deg_full = build_symmetric_normalized_laplacian(num_nodes, src, dst)
    n_comp, comp_labels = connected_components(a_sym, directed=False)

    # Group component node indices deterministically, sorted by canonical entity_id inside each comp
    features_f64 = np.zeros((num_nodes, k), dtype=np.float64)
    valid_mask = np.zeros((num_nodes, k), dtype=bool)
    comp_diags: list[dict[str, Any]] = []

    # Sort components deterministically by (-size, min_entity_id) so largest component is first
    comp_members: list[tuple[int, Any, np.ndarray]] = []
    # Fast CSR grouping by component label
    ord_lbl = np.argsort(comp_labels, kind="mergesort")
    counts = np.bincount(comp_labels, minlength=n_comp)
    offsets = np.zeros(n_comp + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    for cid in range(n_comp):
        nodes_c = ord_lbl[offsets[cid] : offsets[cid + 1]]
        # Sort component members by canonical ascending entity_id for permutation equivariance!
        c_ord = np.argsort(eids[nodes_c], kind="mergesort")
        nodes_canon = nodes_c[c_ord]
        min_eid = eids[nodes_canon[0]]
        comp_members.append((len(nodes_canon), min_eid, nodes_canon))
    comp_members.sort(key=lambda item: (-item[0], item[1]))

    largest_evals = np.full(k, np.nan, dtype=np.float64)
    isolated_nodes = 0
    total_null_removed = 0
    all_converged = True
    max_residual = 0.0
    max_ortho_err = 0.0
    max_sym_err = 0.0
    total_near_rep = 0

    for comp_rank, (n_c, min_eid, nodes_canon) in enumerate(comp_members):
        if n_c == 1:
            isolated_nodes += 1
            total_null_removed += 1
            comp_diags.append(
                {
                    "component_rank": comp_rank,
                    "n_nodes": 1,
                    "k_extracted": 0,
                    "solver": "trivial_isolated",
                    "converged": True,
                    "null_eigenvalues_removed": 1,
                    "max_residual": 0.0,
                    "orthogonality_fro_err": 0.0,
                    "near_repeated_pairs": 0,
                }
            )
            continue

        # Slice component block directly in canonical entity_id order (sparse O(|E_C|))
        lap_c = lap_full[nodes_canon, :][:, nodes_canon].tocsr()
        deg_c = deg_full[nodes_canon]
        comp_key = (
            int.from_bytes(
                hashlib.blake2b(str(min_eid).encode("utf-8"), digest_size=4).digest(), "little"
            )
            & 0x7FFFFFFF
        )
        solved = _solve_connected_component_lap(
            lap_c,
            deg_c,
            k_target=k,
            seed=cfg.seed,
            snapshot_key=snapshot_key,
            comp_key=comp_key,
            cfg=cfg,
        )

        k_got = int(solved["k_extracted"])
        all_converged = all_converged and bool(solved["converged"])
        total_null_removed += int(solved["null_eigenvalues_removed"])
        if np.isfinite(solved["max_residual"]):
            max_residual = max(max_residual, float(solved["max_residual"]))
        if np.isfinite(solved["orthogonality_fro_err"]):
            max_ortho_err = max(max_ortho_err, float(solved["orthogonality_fro_err"]))
        max_sym_err = max(max_sym_err, float(solved["symmetry_max_abs_err"]))
        total_near_rep += int(solved["near_repeated_pairs"])

        if k_got > 0:
            vecs = solved["eigenvectors"]
            if cfg.scale_by_sqrt_n:
                vecs = vecs * np.sqrt(float(n_c))
            features_f64[nodes_canon, :k_got] = vecs
            valid_mask[nodes_canon, :k_got] = True
            if comp_rank == 0:
                largest_evals[:k_got] = solved["eigenvalues"]

        comp_diags.append(
            {
                "component_rank": comp_rank,
                "n_nodes": n_c,
                "k_extracted": k_got,
                "solver": solved["solver"],
                "converged": bool(solved["converged"]),
                "null_eigenvalues_removed": int(solved["null_eigenvalues_removed"]),
                "null_alignment_cos": float(solved["null_alignment_cos"]),
                "eigenvalues": [float(v) for v in solved["eigenvalues"]],
                "max_residual": float(solved["max_residual"]),
                "orthogonality_fro_err": float(solved["orthogonality_fro_err"]),
                "near_repeated_pairs": int(solved["near_repeated_pairs"]),
            }
        )

    features = features_f64.astype(np.float32)
    if not np.all(np.isfinite(features)):
        raise FloatingPointError("Nonfinite value encountered in LapPE.")

    total_entries = int(num_nodes * k)
    padded_entries = int(np.sum(~valid_mask))
    diagnostics = {
        "num_nodes": int(num_nodes),
        "num_undirected_edges": int(a_sym.nnz // 2),
        "num_components": int(n_comp),
        "isolated_nodes": int(isolated_nodes),
        "largest_component_nodes": int(comp_members[0][0]) if comp_members else 0,
        "total_null_space_dim": int(total_null_removed),
        "all_converged": bool(all_converged),
        "max_residual": float(max_residual),
        "max_orthogonality_fro_err": float(max_ortho_err),
        "max_symmetry_err": float(max_sym_err),
        "near_repeated_pairs_total": int(total_near_rep),
        "padded_entries": padded_entries,
        "padded_fraction": float(padded_entries / total_entries),
        "largest_component_eigenvalues": [None if np.isnan(v) else float(v) for v in largest_evals],
    }

    return LapPEResult(
        features=features,
        feature_names=feature_names,
        valid_mask=valid_mask,
        eigenvalues=largest_evals,
        component_diagnostics=comp_diags,
        diagnostics=diagnostics,
    )


__all__ = [
    "LapPEConfig",
    "LapPEResult",
    "build_symmetric_normalized_laplacian",
    "compute_laplacian_positional_encoding",
]
