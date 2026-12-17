"""Modular structural and positional encodings for CryptoGuard GNNs (Milestone 4.3.2).

Implements three mathematically distinct, backbone-independent encodings motivated by
Stanford CS224W Lecture 07 (Structural and Positional Encodings):
- **Directed Structural Encoding (DSE):** Iterative sparse incoming/outgoing ``k``-hop
  walk counts ``(A^T)^k 1`` and ``A^k 1`` (``log1p``) for DAG transaction graphs where
  closed-walk counts ``diag(A^k)`` vanish identically.
- **Anchor-based Positional Encoding (AnchorPE):** Deterministic, label-independent,
  ``entity_id``-equivariant multi-source BFS shortest-path proximities ``1 / (1 + d(v, S_i))``
  to ``m`` logarithmically sized anchor sets (with ``0.0`` for unreachable pairs).
- **Laplacian Positional Encoding (LapPE):** Sparse symmetric normalized Laplacian
  ``L = I - D^(-1/2) A_sym D^(-1/2)`` nontrivial eigenvectors decomposed per connected
  component with exact null-space removal, canonical ``entity_id`` sign fixing, and
  eigenpair residual/orthogonality verification.
"""

from __future__ import annotations

from cryptoguard.graph.encodings.anchor_pe import (
    AnchorPEConfig,
    AnchorPEResult,
    compute_anchor_positional_encoding,
    select_deterministic_anchor_sets,
)
from cryptoguard.graph.encodings.directed_se import (
    DirectedSEConfig,
    DirectedSEResult,
    compute_directed_structural_encoding,
    verify_dag_and_closed_walks,
)
from cryptoguard.graph.encodings.laplacian_pe import (
    LapPEConfig,
    LapPEResult,
    build_symmetric_normalized_laplacian,
    compute_laplacian_positional_encoding,
)
from cryptoguard.graph.encodings.pipeline import (
    SUPPORTED_ENCODING_KINDS,
    EncodingKind,
    SnapshotEncodingResult,
    compute_cutoff_historical_encodings,
    compute_snapshot_graph_encodings,
)

__all__ = [
    "SUPPORTED_ENCODING_KINDS",
    "AnchorPEConfig",
    "AnchorPEResult",
    "DirectedSEConfig",
    "DirectedSEResult",
    "EncodingKind",
    "LapPEConfig",
    "LapPEResult",
    "SnapshotEncodingResult",
    "build_symmetric_normalized_laplacian",
    "compute_anchor_positional_encoding",
    "compute_cutoff_historical_encodings",
    "compute_directed_structural_encoding",
    "compute_laplacian_positional_encoding",
    "compute_snapshot_graph_encodings",
    "select_deterministic_anchor_sets",
    "verify_dag_and_closed_walks",
]
