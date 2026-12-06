# Research plan — CryptoGuard++

## Hypothesis

A graph encoder may produce complementary representations to anonymized tabular transaction features, and concatenating its node embeddings with raw features **may** improve XGBoost illicit-class Average Precision (AP) and Recall@K on future time windows.

## Null hypothesis

Under a strict chronological protocol, hybrid graph embeddings do not add measurable predictive value over strong tabular baselines.

## Experimental design

1. **Tabular baselines (Milestone 2.2 — all 5 models implemented; canonical validation benchmark stabilized):** Dummy Classifier (no-skill prior reference), Logistic Regression (linear baseline, train-only scaled), Random Forest (tree ensemble, unscaled), XGBoost (gradient-boosted trees, unscaled), and MLP (non-graph neural control, train-only scaled; `early_stopping=False`; explicit `batch_size=256` across fixed and tuned runs) evaluated across both `local_only` (93) and `local_plus_aggregated` (165) features on validation (`30–34`; held-out test `35–49` untouched). LightGBM is intentionally deferred because XGBoost provides the primary GBDT baseline.
2. **Graph baselines (Milestone 3):** GCN, GraphSAGE, and GAT as inductive graph-based node classifiers on isolated temporal partitions (`partition_graph_by_time` → `preprocess_graph_partitions`), testing whether explicit graph message passing adds predictive value beyond strong tabular baselines (especially on `local_only` features) without pre-assuming superiority.
3. **Hybrid model (Milestone 4):** GraphSAGE→GAT node encoder with learned embeddings fed into XGBoost.
4. **Ablations:** Controlled fixed-hyperparameter 93 vs. 165 feature ablation (separate from independently tuned configurations); future hybrid ablations covering raw only, embeddings only, raw + embeddings, and raw + structural statistics.
5. Optional Elliptic++ experiment with transaction and wallet/address node types, after establishing stable original-Elliptic results.

## Main metrics

Illicit-class Average Precision (AP, primary ranking metric); F1, precision, recall, and MCC with validation-chosen threshold (held-out test set untouched until candidate configurations are frozen); Recall@K, Precision@K, and Lift@K over the labeled evaluation population; Brier score / Log Loss calibration checks; temporal snapshot robustness; and training/inference compute cost.

## Result integrity

No model can be called "better" until evaluated with the same observed-information policy, test population, and split. Negative results are valid research outcomes. Record training compute and model complexity, not only accuracy.

## Paper outline

1. Introduction and motivation
2. Related work and dataset caveats
3. Research question, hypothesis, and evaluation protocol
4. Models and hybrid design
5. Baseline and ablation results
6. Robustness, leakage, explanations, and limitations
7. Engineering prototype and conclusion
