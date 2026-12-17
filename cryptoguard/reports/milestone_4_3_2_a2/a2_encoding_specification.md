# Milestone 4.3.2 — Address A2 Directed Structural Encoding (DSE) Specification & Redundancy Audit

- **Generated (UTC):** `2026-12-16T17:47:00+00:00`
- **Source Modules:**
  - `src/cryptoguard/graph/encodings/directed_se.py` (`SHA-256: 0e979d71908188be5c9e70c4fc3d61bfba34c09d2b8de035df1f085b82aa3f4f`)
  - `src/cryptoguard/graph/encodings/pipeline.py` (`SHA-256: 553f53ed8f8e30dfb470b4db850accd12527d0baaec262750ff243279ae0f617`)
  - `scripts/run_a2_dse_confirmation.py` (`SHA-256: ad4bbf2d3e73b6e7fb287e651cc2eaafc53698181df47458de13424fb3b8371b`)
- **Audit Artifacts:** `reports/milestone_4_3_2_a2/a2_encoding_audit.csv`, `reports/milestone_4_3_2_a2/a2_audit_summary.json`
- **Combined 34-Cutoff Raw DSE SHA-256:** `0a3e0717d54f610051f87ececd87ef5deb86a4af06ccbe2380db29e1a3cdc309`

---

## 1. Mathematical Definition & Cyclic Walk Semantics

For each discrete cutoff $c \in \{1, 2, \dots, 34\}$, let $G_{\le c} = (V_{\le c}, E_{\le c})$ be the cumulative directed projected address graph constructed strictly from:
- eligible nodes $V_{\le c} = \{v : \text{first\_step}(v) \le c\}$, and
- unique directed timestamped projected edges $E_{\le c} = \{(u, v) : \text{edge\_step}(u, v) \le c,\; u \in V_{\le c},\; v \in V_{\le c},\; u \ne v\}$, where duplicate pairs across transactions are collapsed to their earliest observed step and self-loops are removed (`max_edges_per_tx = None`).

Let $A_c \in \{0, 1\}^{|V_{\le c}| \times |V_{\le c}|}$ denote the sparse binary adjacency matrix with convention $A_c[u, v] = 1 \iff (u \to v) \in E_{\le c}$. Using `float64` iterative sparse matrix-vector multiplication (`O(k(|V_{\le c}| + |E_{\le c}|))`) with zero dense matrices and zero explicit adjacency powers:

$$\mathbf{w}_{\text{in}}^{(0)} = \mathbf{1}, \qquad \mathbf{w}_{\text{in}}^{(k)} = A_c^{\top} \mathbf{w}_{\text{in}}^{(k-1)} \quad (k = 1, 2, 3)$$

$$\mathbf{w}_{\text{out}}^{(0)} = \mathbf{1}, \qquad \mathbf{w}_{\text{out}}^{(k)} = A_c \mathbf{w}_{\text{out}}^{(k-1)} \quad (k = 1, 2, 3)$$

$$\operatorname{DSE}_c(v) = \log\!\left(1 + \left[w_{\text{in}}^{(1)}(v),\; w_{\text{in}}^{(2)}(v),\; w_{\text{in}}^{(3)}(v),\; w_{\text{out}}^{(1)}(v),\; w_{\text{out}}^{(2)}(v),\; w_{\text{out}}^{(3)}(v)\right]\right) \in \mathbb{R}_{\ge 0}^6$$

The transformed features are cast to `float32` after applying `np.log1p` to nonnegative `float64` walk counts.

### Cyclic Graph Semantics & Kahn Residual Node Counts (Critical Distinction vs. T4 DAGs)

Unlike isolated Transaction T4 snapshots (all 34 DAGs), **all `34 / 34` cumulative Address A2 cutoff graphs contain directed cycles** (`is_dag = False`, certified by nonzero Kahn topological-peeling residual counts: `2,372` Kahn residual nodes at `c = 1`, growing to `72,870` at `c = 29` and `81,539` at `c = 34`).

> **R01 Distinction — Kahn Residual Node Count vs. Actual Cycle Membership:** The `cycle_node_count` diagnostic field emitted by `_kahn_cycle_count` in `directed_se.py` (and saved verbatim in `a2_encoding_audit.csv` / `a2_audit_summary.json`) records the **Kahn topological-peeling residual node count** — the number of nodes whose remaining in-degree never drops to zero during iterative removal of zero-in-degree nodes. A nonzero Kahn residual count **proves** the graph contains at least one directed cycle (`is_dag = False`), but it is an **upper bound** on actual cycle membership because the residual set includes **both** nodes strictly inside directed cycles (non-trivial strongly connected components) **and** all downstream nodes reachable from a cycle.

Consequently, on these cyclic graphs:
- $w_{\text{in}}^{(k)}(v)$ and $w_{\text{out}}^{(k)}(v)$ are **directed walk counts with multiplicity and node revisits** (including walks traversing 2-cycles and 3-cycles such as $a \to b \to a$ or $a \to b \to c \to a$).
- They are **NOT** simple-path counts and **NOT** unique $k$-hop reachable-node counts.
- Explicit cyclic walk verification (`test_directed_cyclic_walk_counts_multiplicity_revisits_and_zero_adj_powers`) confirms exact analytical agreement on a 5-node cyclic graph with a 2-cycle, 3-cycle, multi-path convergence, and isolated node.

---

## 2. Cyclic Diagnostic Correction (`directed_se.py` & `pipeline.py`)

In the initial T4 implementation, `verify_dag_and_closed_walks` computed `a2 = adj @ adj` to check $\operatorname{tr}(A^2)$ and $\operatorname{tr}(A^3)$ on small transaction snapshots. On large cumulative address graphs (`530,840` nodes, `1,733,646` edges, dense hubs up to `out_deg = 19,624`), constructing `adj @ adj` is computationally unnecessary and memory-prohibitive.

**Minimal Correction Applied:**
1. Added `check_closed_walks: bool = True` to `DirectedSEConfig` (default `True` preserves identical verified T4 pilot/confirmation behavior and diagnostics).
2. Factored Kahn's linear-time topological-peeling check (`_kahn_cycle_count(adj)`, `O(|V| + |E|)`, zero matrix-matrix products) in `src/cryptoguard/graph/encodings/directed_se.py` returning the Kahn residual node count (nonzero iff the graph contains a directed cycle). When `check_closed_walks=False`, `compute_directed_structural_encoding` runs Kahn's check directly on the already-built CSR adjacency and **never constructs `adj @ adj`** or any adjacency power.
3. Updated `compute_cutoff_historical_encodings` in `src/cryptoguard/graph/encodings/pipeline.py` to default `DirectedSEConfig(check_closed_walks=False)` and added an optional `compact=True` mode returning `(n_active, 6)` + sorted `int32` `active_node_indices` with identical `feature_sha256` digests.
4. Added runtime monkeypatch verification (`test_a2_production_encoding_path_never_builds_adjacency_powers`) proving `scipy.sparse.csr_matrix.__matmul__` is **never called with a sparse RHS** anywhere on the A2 encoding path.

---

## 3. Uniform Cutoff-Specific Target & Multi-Hop Context Semantics

For any target node $v$ evaluated or trained at cutoff $c = \text{first\_step}(v)$, every node $u$ participating in $v$'s 2-hop computation graph within $G_{\le c}$ — the target $v$ itself, every 1st-hop incoming/outgoing neighbor $u_1$, and every 2nd-hop neighbor $u_2$ — receives:

$$\mathbf{x}_c(u) = \left[\mathbf{x}_{\text{base}}^{\text{scaled}}(u) \;\Big\|\; \operatorname{DSE}_c^{\text{scaled}}(u)\right] \in \mathbb{R}^{25}$$

- **Base 19d features** (`x_base`): original A2 first-appearance historical topology features (preserving M4.3 A2 `Protocol A` base semantics).
- **6d DSE features**: evaluated at the **batch/target cutoff `c`**, never from any later cutoff $c' > c$ and never collapsed to a static first-appearance or final-cutoff table.
- **Noise control (`A2_C2_dir_noise_control`)**: replaces $\operatorname{DSE}_c^{\text{scaled}}(u)$ with fixed 6d entity-aligned noise $\mathbf{z}^{\text{scaled}}(u)$ generated per seed via `np.random.Generator(np.random.PCG64([seed, 94322]))` strictly over permitted addresses (`steps 1..34`), ordered by stable string address ID, fixed across all cutoffs and epochs, and fully isolated from model/dropout/sampling RNG streams.

---

## 4. Real-Data 34-Cutoff Encoding & Overflow Audit

Audited across all 34 real Elliptic++ cutoffs (`c = 1..34`, `reports/milestone_4_3_2_a2/a2_encoding_audit.csv`, `a2_audit_summary.json`):

| Metric | Observed Value | Verdict |
|---|---:|---|
| Cutoffs audited | `34` (`train: 1–29`, `val: 30–34`; `35–49` excluded from graph/encoding participation after raw loader ingestion) | PASS |
| Cyclic cutoffs (`is_dag = False`) | **`34 / 34`** (`2,372` Kahn residual nodes at `c=1` → `72,870` at `c=29` → `81,539` at `c=34`; upper bound on strict cycle membership) | Confirmed cyclic |
| Non-finite entries (NaN / Inf) | **`0`** across all 34 cutoffs | PASS |
| Global max raw walk count | **`1,389,849`** (`dse_out_walk_3` at `c = 34`) | Safe |
| `float64` exact-integer ceiling (`2^53`) | `9,007,199,254,740,992` (**`6.48 × 10^9`× headroom**) | Zero precision/overflow risk |
| Constant DSE columns in train fit (`n=474,120`) | **`0 / 6`** (all 6 columns non-constant) | PASS |
| Isolated nodes in projected active sets | `0` across all 34 cutoffs (zero-in-deg `113,360`, zero-out-deg `278,136` at `c=34`) | Handled cleanly |

### Selected Cutoff Trajectory (`a2_encoding_audit.csv`)

| Cutoff | Partition | Eligible Nodes | Directed Edges | Kahn Residual Nodes* | Max `in_1` | Max `in_3` | Max `out_1` | Max `out_3` | Build Time (s) | Storage (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | train | 34,853 | 61,242 | 2,372 | 3,577 | 284,660 | 13,107 | 382,950 | 0.075 | 0.93 |
| 10 | train | 220,639 | 675,161 | 32,539 | 5,019 | 286,633 | 15,187 | 539,706 | 0.318 | 5.89 |
| 20 | train | 345,524 | 1,038,322 | 47,788 | 5,019 | 288,212 | 15,187 | 624,764 | 1.143 | 9.23 |
| 29 | train | 474,120 | 1,443,070 | 72,870 | 5,019 | 321,736 | 17,906 | 1,366,201 | 1.636 | 12.66 |
| 30 | val | 482,733 | 1,456,954 | 73,681 | 5,019 | 332,178 | 17,906 | 1,371,135 | 1.892 | 12.89 |
| 31 | val | 495,199 | 1,483,764 | 75,145 | 5,019 | 338,751 | 17,906 | 1,375,138 | 1.628 | 13.22 |
| 32 | val | 509,931 | 1,526,244 | 76,165 | 5,019 | 344,183 | 17,906 | 1,378,801 | 1.537 | 13.62 |
| 33 | val | 521,595 | 1,714,679 | 80,956 | 5,019 | 346,943 | 17,906 | 1,381,376 | 2.095 | 13.93 |
| 34 | val | 530,840 | 1,733,646 | 81,539 | 5,019 | 350,822 | 19,624 | 1,389,849 | 1.743 | 14.17 |
| **Total (1–34)** | — | — | — | — | — | — | — | — | **31.851 s** | **282.26 MiB** |

*\*`Kahn Residual Nodes` corresponds to the raw `cycle_node_count` column in `a2_encoding_audit.csv`; it counts all nodes remaining with positive in-degree after Kahn's topological peeling (cycle members plus nodes downstream of cycles), certifying cyclic structure without equating to exact SCC cycle membership.*

---

## 5. Redundancy Audit vs. Original 19 A2 Features (`n = 474,120`)

Evaluated on the exact training fit population (`474,120` training addresses at their first-appearance cutoff in `steps 1–29`). Note that `9 / 19` A2 features are structurally constant at first appearance under Protocol A; correlations are computed across all `10` non-constant A2 features.

- **Exact Duplications (`max |diff| < 1e-6` vs. raw or `log1p(A2)`):** **`0` (none)**.
- **Strongest Pairwise Correlations per DSE Feature (Top Matches):**

| DSE Column | Strongest A2 Correlate | Pearson `r` (raw A2) | Pearson `r` (`log1p(A2)`) | Spearman `ρ` | Interpretation |
|---|---|---:|---:|---:|---|
| `dse_out_walk_1_log1p` | `hist_tx_as_input_count` / `hist_input_incidence_degree` | 0.3134 | **0.7870** | **0.9515** | High rank overlap: acting as tx input creates projected outgoing address edges (also `hist_input_role_ratio`: `ρ = 0.9077`, `r = 0.7137`) |
| `dse_in_walk_1_log1p` | `hist_tx_as_output_count` / `hist_output_incidence_degree` | 0.1804 | **0.5594** | **0.7341** | Moderate-to-high rank overlap: receiving tx outputs creates projected incoming edges (also `hist_input_role_ratio`: `ρ = -0.6214`) |
| `dse_out_walk_2_log1p` | `hist_tx_as_input_count` / `hist_input_incidence_degree` | 0.2187 | 0.5983 | **0.7968** | Retains role-conditioned correlation (`hist_input_role_ratio`: `ρ = 0.7702`), plus 2-hop successor branching |
| `dse_out_walk_3_log1p` | `hist_tx_as_input_count` / `hist_input_incidence_degree` | 0.2105 | 0.5396 | **0.6895** | Decaying overlap with 1-hop incidence; captures 3-hop outgoing walk density |
| `dse_in_walk_2_log1p` | `hist_tx_as_output_count` / `hist_output_incidence_degree` | 0.1065 | 0.3103 | **0.4940** | Substantially distinct 2-hop upstream walk density |
| `dse_in_walk_3_log1p` | `hist_tx_as_output_count` / `hist_output_incidence_degree` | 0.0831 | 0.2398 | **0.3847** | Lowest overlap; captures multi-hop incoming neighborhood/cycle amplification |

**Specification Policy:** Per the approved protocol, **no correlated features are removed** and the 6-dimensional DSE specification is preserved unchanged. The strong rank correlation between 1-hop projected DSE (`dse_out_walk_1_log1p`, `ρ = 0.9515`; `dse_in_walk_1_log1p`, `ρ = 0.7341`) and A2 incidence counts is recorded as a scientific interpretation consideration: any potential gain from `A2_C1_dir_dse` may reflect multi-hop (`k=2,3`) walk structure, nonlinear projected neighbor counts vs. transaction counts, and cutoff-evolving context DSE rather than novel 1-hop role information alone.

---

## 6. Distribution Shift (Train `1–29` vs. Val `30–34`) & Context Evolution Audit

### Train (`n = 474,120`) vs. Validation (`n = 56,720` first-appearance val nodes) DSE Distributions (`log1p` raw scale)

| DSE Column | Train Mean | Train Std | Train p95 | Train Zero Frac | Val Mean | Val Std | Val p95 | Val Zero Frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dse_in_walk_1_log1p` | 0.8672 | 0.7689 | 2.4849 | 21.80% | 0.8932 | 0.9392 | 3.3673 | 25.36% |
| `dse_in_walk_2_log1p` | 0.8071 | 1.3592 | 4.1109 | 49.76% | 0.8246 | 1.3009 | 4.1744 | 51.19% |
| `dse_in_walk_3_log1p` | 0.8959 | 1.9353 | 6.5117 | 63.56% | 1.0785 | 2.3086 | 8.1696 | 62.57% |
| `dse_out_walk_1_log1p` | 0.5738 | 0.7773 | 1.9459 | 53.45% | 0.5642 | 0.7738 | 1.3863 | 52.18% |
| `dse_out_walk_2_log1p` | 0.8243 | 1.4770 | 4.9127 | 63.04% | 0.5475 | 1.0448 | 2.6391 | 66.87% |
| `dse_out_walk_3_log1p` | 1.0194 | 2.0484 | 6.2206 | 70.19% | 0.5683 | 1.4234 | 3.3322 | 75.86% |

Notable distributional shift occurs on `dse_out_walk_2_log1p` (`0.8243 -> 0.5475`) and `dse_out_walk_3_log1p` (`1.0194 -> 0.5683`) as newly appearing validation addresses have fewer downstream outgoing paths at first appearance than older training addresses, while `dse_in_walk_3_log1p` increases (`0.8959 -> 1.0785`) due to cumulative upstream graph growth.

### First-Appearance DSE vs. Later-Cutoff Context DSE (`474,120` Training Addresses)

| Comparison Cutoff | Addresses Changing Any DSE Dim | Fraction Changed | `in_walk_1` Changed (max `|Δ|`) | `in_walk_3` Changed (max `|Δ|`) | `out_walk_1` Changed (max `|Δ|`) | `out_walk_3` Changed (max `|Δ|`) |
|---|---:|---:|---:|---:|---:|---:|
| First appearance → `c = 29` | `150,806 / 474,120` | **`31.81%`** | `6.49%` (`7.98`) | `17.80%` (`11.49`) | `2.07%` (`7.32`) | `13.07%` (`11.95`) |
| First appearance → `c = 34` | `157,727 / 474,120` | **`33.27%`** | `7.21%` (`7.98`) | `18.81%` (`11.51`) | `2.29%` (`8.01`) | `13.59%` (`12.13`) |

Nearly one-third of all training addresses undergo structural walk-count evolution between their first appearance and later cutoffs, empirically validating why cutoff-specific context DSE (rather than static first-appearance or leaked final-cutoff DSE) is essential for temporal soundness.
