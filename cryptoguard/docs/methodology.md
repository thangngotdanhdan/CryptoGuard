# Research Methodology

This document describes the problem formulation, mathematical definitions, implemented Milestone 1 data pipeline, and planned modeling and evaluation methodology for CryptoGuard++.

## Problem Formulation

Given a directed Bitcoin transaction graph $G = (V, E)$ with node feature matrix $X \in \mathbb{R}^{|V| \times d}$, discrete snapshot timestamps $t_v \in \{1, \dots, 49\}$, and partial binary labels $y_v \in \{-1, 0, 1\}$ (`-1` unlabeled, `0` licit, `1` illicit), the objective is to estimate illicit risk scores $\hat{p}_v \in [0, 1]$ for labeled transactions in future snapshots under a chronological split.

- **Research hypothesis:** Concatenating learned node embeddings from a graph encoder with raw transaction features may improve illicit-class detection over strong tabular baselines under identical chronological evaluation.
- **Null hypothesis:** Under a strict chronological protocol, hybrid graph embeddings do not provide measurable predictive improvement over strong tabular baselines.

Both positive and negative outcomes are valid research findings ([RESEARCH_PLAN.md](RESEARCH_PLAN.md)).

## Implemented Milestone 1 Pipeline

### 1. Data Loading and Directed Graph Construction

Raw CSV files are validated with strict `int64` parsing (`cryptoguard.data.elliptic_loader.load_elliptic`) and converted into a directed PyTorch Geometric `Data` graph (`cryptoguard.graph.build_graph.build_graph`) preserving edge direction (`src -> dst`), original transaction IDs (`tx_id`), and memory isolation.

### 2. Chronological Splitting and Graph Partitioning

Nodes are partitioned by snapshot timestamp into three disjoint, collectively exhaustive sets:

$$V_{\text{train}} = \{v \in V : 1 \le t_v \le 29\}, \quad V_{\text{val}} = \{v \in V : 30 \le t_v \le 34\}, \quad V_{\text{test}} = \{v \in V : 35 \le t_v \le 49\}.$$

For each split $s \in \{\text{train}, \text{val}, \text{test}\}$, the supervised node set excludes unknown labels:

$$V_s^{\text{sup}} = \{v \in V_s : y_v \in \{0, 1\}\}.$$

`partition_graph_by_time()` constructs three physically independent induced subgraphs $G_s = (V_s, E_s)$ with $E_s = \{(u, v) \in E : u \in V_s \land v \in V_s\}$ and locally remapped indices $0, \dots, |V_s| - 1$, retaining isolated and unlabeled nodes in $V_s$ as graph context.

### 3. Feature Selection and Train-Only Standardization

Two canonical feature subsets are supported (`select_feature_set()`):

- `local_only`: $X^{(93)} = X_{:, 0:93}$ (excludes precomputed 1-hop neighborhood aggregates).
- `local_plus_aggregated`: $X^{(165)} = X_{:, 0:165}$ (all released numerical features).

For linear models and GNNs, `TrainOnlyStandardScaler` computes population mean and variance in `float64` strictly over the training fit scope $F \subseteq V_{\text{train}}$ (default $F = V_{\text{train}}$, optional $F = V_{\text{train}}^{\text{sup}}$):

$$\mu_j = \frac{1}{|F|} \sum_{v \in F} x_{v,j}, \qquad \sigma_j^2 = \frac{1}{|F|} \sum_{v \in F} (x_{v,j} - \mu_j)^2.$$

To avoid division by numerical noise on constant or near-constant columns, feature $j$ is flagged constant via the Chan–Golub–LeVeque two-pass variance error bound (matching `sklearn.preprocessing.StandardScaler`):

$$\sigma_j^2 \le |F| \varepsilon \sigma_j^2 + (|F| \mu_j \varepsilon)^2,$$

where $\varepsilon$ is `float64` machine epsilon. Flagged features receive scale $s_j = 1.0$; all others receive $s_j = \sqrt{\sigma_j^2}$. Transformed features are computed in `float64`, checked against finite `float32` bounds, and cast to `float32`:

$$\tilde{x}_{v,j} = \frac{x_{v,j} - \mu_j}{s_j}.$$

Unscaled feature copies from `select_feature_set()` are provided for scale-invariant tree models (Random Forest, XGBoost).

## Planned Modeling Methodology (Milestones 2–4 — Not Yet Implemented)

1. **Tabular baselines (Milestone 2):** Logistic Regression (scaled), Random Forest (unscaled), and XGBoost (unscaled) on both `local_only` and `local_plus_aggregated`.
2. **Graph baselines (Milestone 3):** GCN, GraphSAGE, and GAT trained inductively on $G_{\text{train}}$, selected on $G_{\text{val}}$, and evaluated on $G_{\text{test}}$.
3. **Hybrid model (Milestone 4):** Node-level GraphSAGE–GAT encoder generating embeddings $\mathbf{z}_v = f_\theta(G_s, \tilde{X}_s)_v$, concatenated with raw features $\mathbf{q}_v = [\mathbf{x}_v \Vert \mathbf{z}_v]$ for XGBoost classification, with explicit documentation of training embedding generation to prevent in-sample overfitting.

## Evaluation Methodology

- **Identical test population:** All models are evaluated on the exact same supervised `tx_id` sets (`3,513` validation, `16,670` test).
- **Primary metrics:** Illicit-class PR-AUC (primary metric under severe class imbalance), illicit-class F1 / precision / recall at a validation-selected threshold, `Recall@K` and `Precision@K` for analyst triage, calibration checks, and inference latency (`p95`) / compute cost.
- **Statistical rigor:** Multi-seed runs reporting mean and variability rather than cherry-picked single runs.

## Methodological Justifications

- **Partition-first isolation over full-graph masks:** Prevents accidental global-operation leakage (e.g., global batch normalization or feature centering) across temporal splits. See [data_leakage.md](data_leakage.md).
- **Both `local_only` and `local_plus_aggregated`:** Isolates whether GNN gains persist when precomputed neighborhood features are removed versus retained.
- **Exact `sklearn` scaler parity with NumPy-only implementation:** Keeps lightweight CI (`numpy` + `pytest`) decoupled from `scikit-learn` while guaranteeing identical numerical behavior (`0.0` max diff verified on the full Elliptic dataset).
