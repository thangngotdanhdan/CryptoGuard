# Milestone 4.3.2 — Address A2 Resource Measurement & Nine-Configuration CUDA Preflight Report

- **Generated (UTC):** `2026-12-16T17:47:00+00:00`
- **Hardware & Runtime Environment:**
  - **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,192 MiB` VRAM)
  - **Host OS / RAM:** Windows (`16 GiB` system RAM)
  - **Python / Stack:** Python `3.13.6`, PyTorch `2.15.0+cu132`, PyTorch Geometric `2.8.1`
- **Preflight Artifacts:** `reports/milestone_4_3_2_a2/a2_preflight_results.csv`, `reports/milestone_4_3_2_a2/a2_preflight_summary.json`, `reports/milestone_4_3_2_a2/a2_audit_summary.json`
- **Verified Read-Only Mmap Cache:** `data/processed/a2_dse_cache/` (gitignored; SHA-256 validated on every load)
- **Preflight Gate Result:** **`9 / 9` PASS (`all_passed = True`, `max_peak_cuda = 73.84 MiB`, `peak_cpu_rss = 1,670.22 MiB`)**

---

## 1. Stage-by-Stage Measured Resource Profile

### Stage 1 — Pure-CPU 34-Cutoff Preparation, Encoding Audit & Verified Cache Generation (`--mode audit`)

| Phase | Measured Wall Time | Measured Storage / Memory |
|---|---:|---:|
| Lightweight dataset load (`tx_feature_columns=[]`, `addr_feature_columns=[]`, `load_addr_addr=False`) | `14.44 s` | Validates all required source files/schemas while skipping unused 182 tx & 55 static wallet columns |
| Projected timestamped address graph (`steps 1–34`, `530,840` nodes, `1,733,646` unique directed edges) | `2.86 s` | `48.93 MiB` sparse graph storage |
| Base 19d A2 extraction & train-only scaling (`474,120` fit rows) | `0.88 s` | `59.65 MiB` scaled `float32` array |
| 34-cutoff DSE computation (`check_closed_walks=False`, iterative `float64` matvec) | `31.85 s` | `282.26 MiB` compact `(n_active, 6)` `float32` storage |
| DSE train-only scaling (in-place on `474,120` first-appearance train rows) | `0.24 s` | `282.26 MiB` (zero duplicate raw+scaled copy) |
| **Stage 1 Peak CPU RSS (including full redundancy & context-evolution audit)** | **`85 s` total** | **`1,217.15 MiB` (`1.19 GiB`)** |

### Stage 2 — 9-Configuration RTX 4060 CUDA Preflight (`--mode preflight --device cuda`)

| Resource Component | Measured Value | Headroom / Notes |
|---|---:|---|
| Verified mmap cache load + SHA-256 validation (`x_base`, 34-cutoff DSE, 3-seed noise) | `1.96 s` | Read-only OS file-backed `np.memmap` (`0 MiB` private Windows commit for feature buffers before CUDA init) |
| Prebuild of 5 static exact 2-hop validation subgraphs (`steps 30–34`, `20,290` targets) | `0.191 s` | Built once per run; reused every epoch |
| Training batches per epoch (`batch_size = 1,024`, cutoff-pure `steps 1–29`) | `163` batches/epoch | `152,613` labeled train addresses |
| **Maximum Peak CUDA VRAM (`A2_C0` / `A2_C1` & `A2_C2`)** | **`73.04 MiB` / `73.84 MiB`** | **`0.90%` of RTX 4060 `8,192 MiB` VRAM** |
| **Peak CPU RSS across all 9 CUDA preflight configs** | **`1,670.22 MiB` (`1.63 GiB`)** | Well within `16 GiB` Windows host RAM and commit budget |
| Total 9-config CUDA preflight wall time | `33 s` | Zero training run directories created |

---

## 2. Exact 2-Hop Dependency-Induced Validation Architecture & Parity Proof

During initial host-memory profiling on the 16 GiB Windows laptop, executing naive full-graph validation over `c = 34` (`530,840` nodes, `1,733,646` edges) required `1,036.9 MiB` of CUDA VRAM plus matching Windows WDDM host-commit backing, creating page-file commit pressure alongside Python heap and PyTorch CUDA DLLs (`~0.95 GiB`).

Because `DirectionAwareGraphSAGE` uses exactly **2 message-passing layers**, the prediction of every validation target $v$ at cutoff $c \in \{30, 31, 32, 33, 34\}$ depends **mathematically identically** on the exact untruncated 2-hop incoming + outgoing dependency subgraph induced by targets at cutoff $c$ within $G_{\le c}$ (`fanouts = (10^9, 10^9)`, zero neighbor sampling or truncation).

### Independent Parity Verification (Saved M4.3 Full-Graph `graphsage_dir` Checkpoint, `n = 20,290`)

| Metric | Naive Full-Graph `G_{<= c}` | Exact 2-Hop Dependency Subgraph (`fanouts=(10^9,10^9)`) | Difference / Improvement |
|---|---:|---:|---|
| Validation targets (`steps 30–34`) | `20,290` | `20,290` | Exact identity (`0` dropped) |
| Summed active nodes across 5 val cutoffs | `2,540,298` | `124,877` (`30: 21,437; 31: 24,467; 32: 23,851; 33: 20,143; 34: 34,979`) | **`20.3×` smaller** |
| Summed directed edges across 5 val cutoffs | `7,915,287` | `557,399` | **`14.2×` smaller** |
| Max `|p_full - p_2hop|` across all `20,290` targets | — | — | **`1.490 × 10^-7`** (float32 rounding only) |
| Mean `|p_full - p_2hop|` across all `20,290` targets | — | — | **`4.711 × 10^-9`** |
| Peak CUDA VRAM (19d / 25d) | `1,036.9 MiB` | **`73.04 MiB` / `73.84 MiB`** | **`14.2×` VRAM reduction** |
| Per-epoch 5-step validation GPU forward time | `~1.19 s` | **`24–38 ms`** (`50–105 ms` incl. feature gather + H2D) | **`>10×` faster validation** |

---

## 3. Complete Nine-Configuration CUDA Preflight Table (`a2_preflight_results.csv`)

Every configuration exercised a real CUDA training smoke batch (`cutoff = 29`, the densest training cutoff: `4,361–4,411` sampled 2-hop nodes, `8,809–8,849` edges) with forward + backward gradient finiteness verification (without stepping optimizer weights) and a complete 5-cutoff exact validation sweep (`steps 30–34`, `20,290` targets):

| Variant | Seed | Dim | Params (Exact) | Sample+Gather (ms) | Train H2D (ms) | Train Fwd+Bwd (ms) | Val Prep+H2D+Fwd (ms) | Peak CUDA (MiB) | Peak RSS (MiB) | Grads Finite | Probs Finite | Weights Untouched | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `A2_C0_dir_baseline` | 42 | 19 | 16,129 | 77.3 | 5.59 | 833.5* | 176.8* | 73.04 | 1,538.8 | True | True | True | **PASS** |
| `A2_C0_dir_baseline` | 123 | 19 | 16,129 | 42.6 | 0.76 | 9.83 | 49.3 | 73.04 | 1,540.6 | True | True | True | **PASS** |
| `A2_C0_dir_baseline` | 2024 | 19 | 16,129 | 45.6 | 0.92 | 10.38 | 63.3 | 73.04 | 1,541.3 | True | True | True | **PASS** |
| `A2_C1_dir_dse` | 42 | 25 | 17,281 | 53.5 | 0.73 | 11.74 | 105.4 | 73.84 | 1,612.5 | True | True | True | **PASS** |
| `A2_C1_dir_dse` | 123 | 25 | 17,281 | 55.7 | 0.89 | 14.86 | 74.9 | 73.84 | 1,613.4 | True | True | True | **PASS** |
| `A2_C1_dir_dse` | 2024 | 25 | 17,281 | 44.3 | 0.60 | 9.35 | 67.0 | 73.84 | 1,613.8 | True | True | True | **PASS** |
| `A2_C2_dir_noise_control` | 42 | 25 | 17,281 | 66.5 | 1.08 | 12.75 | 80.0 | 73.84 | 1,632.6 | True | True | True | **PASS** |
| `A2_C2_dir_noise_control` | 123 | 25 | 17,281 | 58.1 | 0.93 | 14.43 | 80.4 | 73.84 | 1,651.4 | True | True | True | **PASS** |
| `A2_C2_dir_noise_control` | 2024 | 25 | 17,281 | 46.6 | 0.89 | 10.24 | 73.6 | 73.84 | 1,670.2 | True | True | True | **PASS** |

*\*First-call CUDA kernel/cuBLAS JIT initialization occurs during `A2_C0_dir_baseline/seed_42`; steady-state kernel timings are reflected in all subsequent calls.*

---

## 4. Transparent Per-Run & Nine-Run Execution Estimates

Using the measured steady-state `cutoff = 29` batch latency (`53–80 ms/batch`, conservative upper bound because earlier cutoffs `c = 1..28` have smaller active graphs) across `163` batches/epoch plus `~0.07 s/epoch` exact 5-step validation:

| Regime | Estimated Epoch Duration | Estimated Epochs / Run | Estimated Time / Run | Estimated Total (9 Runs, Sequential) |
|---|---:|---:|---:|---:|
| Observed early-stopped regime (comparable to M4.3/M4.3.1 A2 under `patience = 20`) | `~8.5 – 11.5 s` | `60 – 100` | `~8.5 – 19 min` | **`~1.3 – 2.9 hours`** |
| Worst-case full-budget ceiling (zero early stopping on any run) | `~8.5 – 11.5 s` | `200` | `~28 – 38 min` | **`~4.3 – 5.7 hours`** |

**Execution Feasibility Verdict:** Both GPU memory (`73.84 MiB` vs. `8,192 MiB`) and host RAM (`1.63 GiB` via verified read-only mmap cache) have large safety margins. Sequential 9-run execution with `--context-cache-dir cryptoguard/data/processed/a2_dse_cache` is directly feasible on this RTX 4060 Laptop GPU without altering the training protocol, sampling fanouts, or exact validation semantics.
