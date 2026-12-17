# Milestone 4.3.2 — Laplacian Positional Encoding (LapPE) Spectral Numerical Audit

- **Generated (UTC):** `2026-12-16T14:18:23.082259+00:00`
- **Scope:** Eligible T4 transaction snapshots `steps 1–34` (`train: 1–29`, `val: 30–34`; held-out `35–49` strictly excluded).
- **Laplacian Definition:** Symmetric normalized graph Laplacian `L = I - D^(-1/2) A_sym D^(-1/2)` constructed sparsely on binary symmetrized, self-loop-free snapshot adjacencies.
- **Convergence:** `all_snapshots_converged = True` (`34/34` snapshots).
- **Global Numerical Quality:**
  - Maximum symmetry error `||L - L^T||_max`: `0.00e+00`
  - Maximum eigenpair residual `||L u - lambda u||_2`: `5.35e-13`
  - Maximum orthogonality error `||U^T U - I||_F`: `4.61e-15`
  - Total connected components across `34` snapshots: `34` (`1` per snapshot; `0` isolated nodes)
  - Total null-space eigenvectors removed: `34` (`1` per connected component)
  - Total near-repeated eigenvalue pairs (`Delta lambda < 1e-6`): `0`
  - Padded entries: `0` (`0.00%`)
- **Sign, Basis, and Cross-Snapshot Policy:**
  - Each component is permuted into canonical ascending `entity_id` order before sparse shift-invert Lanczos (`sigma = -1e-5`, `which = "LM"`) with deterministic `v0` seeded from `(seed=42, snapshot_step, blake2b(min_entity_id))`.
  - Sign ambiguity `+-u_j` is broken canonically by setting the earliest canonical `entity_id` attaining `max(|u_j|)` (within `1e-10`) to be positive, followed by `sqrt(|C|)` RMS normalization across snapshot sizes.
  - **Cross-Snapshot Coordinate Ambiguity:** Independently computed eigenvectors from distinct snapshots `G_t` and `G_{t'}` do **not** share a naturally aligned global coordinate frame (and repeated/near-repeated eigenspaces remain arbitrary up to orthogonal rotation `O(m)`). No alignment is fitted on validation or held-out snapshots; `E3_laplacian_pe` therefore directly tests whether raw canonical per-snapshot LapPE provides usable inductive signal under these constraints.

| Step | Partition | Nodes | Edges | Comps | Isolated | Null Dim | Solver | Converged | Max Residual | Ortho Fro Err | Near-Rep Pairs | Lambda_1 | Lambda_8 |
|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `1` | `train` | `7,880` | `9,164` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `3.88e-15` | `1.97e-15` | `0` | `0.000601` | `0.002176` |
| `2` | `train` | `4,544` | `5,241` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `3.30e-13` | `2.78e-15` | `0` | `0.000392` | `0.001680` |
| `3` | `train` | `6,621` | `8,316` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.27e-15` | `2.75e-15` | `0` | `0.000002` | `0.000518` |
| `4` | `train` | `5,693` | `8,180` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.35e-13` | `2.15e-15` | `0` | `0.000219` | `0.001644` |
| `5` | `train` | `6,803` | `8,623` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.39e-15` | `3.55e-15` | `0` | `0.000340` | `0.003680` |
| `6` | `train` | `4,328` | `5,242` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `8.07e-15` | `2.05e-15` | `0` | `0.000300` | `0.001965` |
| `7` | `train` | `6,048` | `7,253` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `7.77e-16` | `2.75e-15` | `0` | `0.000359` | `0.002361` |
| `8` | `train` | `4,457` | `5,186` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.81e-16` | `2.46e-15` | `0` | `0.001316` | `0.003108` |
| `9` | `train` | `4,996` | `5,939` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `2.18e-15` | `3.33e-15` | `0` | `0.000400` | `0.001161` |
| `10` | `train` | `6,727` | `8,588` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.66e-16` | `4.61e-15` | `0` | `0.001236` | `0.001937` |
| `11` | `train` | `4,296` | `4,656` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.98e-15` | `2.00e-15` | `0` | `0.000192` | `0.001458` |
| `12` | `train` | `2,047` | `2,213` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `7.25e-16` | `2.81e-15` | `0` | `0.000214` | `0.002638` |
| `13` | `train` | `4,528` | `4,827` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `6.90e-16` | `2.34e-15` | `0` | `0.000075` | `0.000686` |
| `14` | `train` | `2,022` | `2,078` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.46e-15` | `2.86e-15` | `0` | `0.000118` | `0.001057` |
| `15` | `train` | `3,639` | `3,823` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.72e-14` | `2.65e-15` | `0` | `0.000164` | `0.000935` |
| `16` | `train` | `2,975` | `3,120` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.58e-15` | `3.33e-15` | `0` | `0.000142` | `0.000780` |
| `17` | `train` | `3,385` | `3,650` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `4.75e-16` | `2.01e-15` | `0` | `0.000906` | `0.001614` |
| `18` | `train` | `1,976` | `2,115` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `9.79e-16` | `1.49e-15` | `0` | `0.000438` | `0.002013` |
| `19` | `train` | `3,506` | `3,838` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.38e-15` | `3.37e-15` | `0` | `0.000887` | `0.002052` |
| `20` | `train` | `4,291` | `4,755` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.49e-16` | `1.90e-15` | `0` | `0.000697` | `0.002413` |
| `21` | `train` | `3,537` | `3,959` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.46e-15` | `2.30e-15` | `0` | `0.000773` | `0.001726` |
| `22` | `train` | `5,894` | `7,014` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `8.04e-15` | `2.64e-15` | `0` | `0.000820` | `0.003599` |
| `23` | `train` | `4,165` | `4,584` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `6.52e-16` | `1.86e-15` | `0` | `0.000094` | `0.001320` |
| `24` | `train` | `4,592` | `5,124` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `3.07e-15` | `2.02e-15` | `0` | `0.000558` | `0.001469` |
| `25` | `train` | `2,314` | `2,619` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `6.11e-16` | `1.97e-15` | `0` | `0.001172` | `0.003185` |
| `26` | `train` | `2,523` | `2,690` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `6.29e-16` | `2.17e-15` | `0` | `0.000249` | `0.002177` |
| `27` | `train` | `1,089` | `1,168` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `1.18e-13` | `1.96e-15` | `0` | `0.000759` | `0.003049` |
| `28` | `train` | `1,653` | `1,717` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.95e-16` | `3.21e-15` | `0` | `0.000205` | `0.001481` |
| `29` | `train` | `4,275` | `4,541` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `3.08e-14` | `1.61e-15` | `0` | `0.000180` | `0.001353` |
| `30` | `val` | `2,483` | `2,561` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `4.89e-16` | `1.93e-15` | `0` | `0.000366` | `0.001264` |
| `31` | `val` | `2,816` | `3,049` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `5.86e-15` | `2.79e-15` | `0` | `0.000074` | `0.001886` |
| `32` | `val` | `4,525` | `4,952` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `2.79e-14` | `2.61e-15` | `0` | `0.000822` | `0.002851` |
| `33` | `val` | `3,151` | `3,366` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `6.78e-16` | `2.51e-15` | `0` | `0.000225` | `0.001255` |
| `34` | `val` | `2,486` | `2,692` | `1` | `0` | `1` | `sparse_eigsh_shift_invert` | `True` | `9.61e-16` | `3.50e-15` | `0` | `0.000188` | `0.004375` |
