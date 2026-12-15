# Milestone 4.3 — Address Graph Projection Complexity & Resource Audit

## 1. Exact Preflight Complexity Analysis (`E_projected(t) = n_in(t) × n_out(t)`)

Before materializing any projected edges, `m43_projection_preflight.py` evaluated exact distinct input/output address counts (`AddrTx_edgelist.csv` = `477,117` edges; `TxAddr_edgelist.csv` = `837,124` edges) across all `203,769` Elliptic++ transactions:

| Metric | Value | Notes |
|---|---:|---|
| Transactions with `E_projected(t) > 0` (`1–49`) | `202,804` | Exact complement of the `965` missing-extension transactions (`0` incidence edges) |
| Exact sum `Σ E_projected(t)` across `1–49` | **`2,868,964`** | **Identical to `AddrAddr_edgelist.csv` (`2,868,964`), proving `AddrAddr` was constructed as the full Cartesian projection!** |
| Exact sum `Σ E_projected(t)` across Train (`1–29`) | `1,510,474` | `135,864` active transactions across `1–34` |
| Exact sum `Σ E_projected(t)` across Val (`30–34`) | `299,599` | Held-out (`35–49`) = `1,058,891` (never materialized for M4.3) |
| **Total exact raw pairs materialized (`1–34`)** | **`1,810,073`** | Estimated RAM (`int32` src/dst + `int16` ts) = **`17.26 MiB`** |
| Median / p90 / p95 / p99 / p99.9 / Max `E_projected(t)` | `2` / `8` / `18` / `144` / `2,490` / **`22,545`** | Highly skewed heavy tail driven by coinjoin/payout transactions |

### Top-10 Highest-Degree Transactions (`E_projected(t)`)

| Rank | `tx_idx` | Time Step | Unique Input Addrs | Unique Output Addrs | `E_projected(t)` |
|---:|---:|---:|---:|---:|---:|
| 1 | `90604` | 21 | 45 | 501 | `22,545` |
| 2 | `70880` | 15 | 39 | 501 | `19,539` |
| 3 | `183237` | 45 *(held-out)* | 50 | 357 | `17,850` |
| 4 | `64316` | 13 | 6 | 2,438 | `14,628` |
| 5 | `90579` | 21 | 28 | 506 | `14,168` |
| 6 | `90606` | 21 | 27 | 501 | `13,527` |
| 7 | `4` | 1 | 1 | 13,107 | `13,107` |
| 8 | `130284` | 33 | 52 | 251 | `13,052` |
| 9 | `200384` | 49 *(held-out)* | 101 | 125 | `12,625` |
| 10 | `130301` | 33 | 46 | 251 | `11,546` |

## 2. Cap Sensitivity vs. Selected Exact Full Projection Policy

| Per-Tx Cap | Materialized Pairs (`1–34`) | Affected Txs (`1–34`) | Discarded Pairs (`1–34`) | Est. RAM (`1–34`, MiB) |
|---:|---:|---:|---:|---:|
| `64` | `660,200` | `2,303` | `1,149,873` | `6.30` |
| `256` | `923,249` | `981` | `886,824` | `8.80` |
| `1024` | `1,208,982` | `204` | `601,091` | `11.53` |
| **None (Selected Exact Full Projection)** | **`1,810,073`** | **`0`** | **`0`** | **`17.26`** |

**Decision:** Because exact full projection over steps `1–34` requires only **`17.26 MiB`** of CPU RAM (and `2.11 s` build time), Milestone 4.3 uses **`max_edges_per_tx = None` (zero discarded interactions)** for all six `A2` experiments. Deterministic prefix-invariant bounded projection (`PCG64([seed, txId])`) is also implemented and unit-tested in `homogeneous_graphs.py` / `test_elliptic_pp_gnn.py` for larger future datasets.

## 3. Materialized `timestamped_addr_projection` (`1–34`) Audit

- Raw projected directed pairs (`1–34`): `1,810,073` (`0` discarded)
- Self-loops removed (`u == v`): `35,265`
- Duplicate directed pairs collapsed to earliest observed time step (`min(t)`): `41,162`
- **Effective unique directed edges (`1–34`):** **`1,733,646`** (`1,443,070` with `first_edge_step <= 29`; `290,576` with `30 <= first_edge_step <= 34`)
- Canonical SHA-256 fingerprint: `19e145a8f27f48522cfab6bd10418019004f58d4bca780fa1eb42aa5be5f0e29`
- **Epistemic reminder:** Projected edges represent co-occurrence of input and output addresses within a transaction (`1` input → `13,107` outputs creates `13,107` edges), **not** verified pairwise BTC transfers. Heterogeneous bipartite `Addr–Tx` message passing (Milestone 4.4) completely eliminates this `n_in × n_out` expansion (`O(n_in + n_out)` instead of `O(n_in × n_out)`!).

## 4. Clarification Addendum (Milestone 4.3.1 Remediation — F02)

- The figure **`13,107`** in Table 1 (`tx_idx = 4`, step `1`, `1` input × `13,107` outputs) is a **transaction-level projected address-pair count**, **not** an `A2` validation target incoming degree (each of the `13,107` output addresses receives `1` incoming edge from that single input address, while that input address has large outgoing degree).
- Exact measured `A2` degree distributions from the materialized `timestamped_addr_projection` graph are recorded in `reports/milestone_4_3/a2_degree_audit.json`:
  - **Validation targets (`20,290` across steps `30–34`):** maximum incoming degree = **`557`** (step 30: `498`, step 31: `557`, step 32: `306`, step 33: `188`, step 34: `142`); targets exceeding first-hop training fanout `15` = **`3,355 / 20,290` (`16.54%`)**; maximum outgoing degree = `4,518`.
  - **Training targets (`152,613` across steps `1–29`):** full historical incoming degree max = `653` (`6,242 / 152,613 = 4.09%` exceeding `15`), vs. sampled mini-batch target incoming degree max = `15` (`fanouts = [15, 10]`).
  - **Context nodes (`30–34`):** 1-hop incoming senders to validation targets have max incoming degree `3,958` (exceeding 2nd-hop training fanout `10`) and max outgoing degree `19,624`; all active context nodes have max incoming degree `5,019` and max outgoing degree `19,624`.
