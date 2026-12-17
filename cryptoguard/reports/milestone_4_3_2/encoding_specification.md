# Milestone 4.3.2 — Structural & Positional Encoding Specification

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

- **GPU Smoke Test (`E2_anchor_pe`, widest `34`-dim model):** `{"device": "cuda", "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU", "smoke_variant": "E2_anchor_pe", "smoke_in_dim": 34, "train_nodes": 120804, "train_edges": 140223, "peak_cuda_mb": 301.0634765625, "passed": true}`
- **Total Encoding Construction Time (all 3 encoders across 34 snapshots):** `3.28 s`
