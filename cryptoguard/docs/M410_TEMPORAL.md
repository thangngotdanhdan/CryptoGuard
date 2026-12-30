# M4.10 · Temporal GraphSAGE at snapshot close

**ACCEPTED AND FROZEN** · [Notebook 15](../notebooks/15_elliptic_pp_temporal_gnn.ipynb) · [Decision](../reports/temporal_gnn/decision.md) · [Address analysis](../reports/temporal_gnn/ambiguity.md) · [Limitations](../reports/temporal_gnn/limitations.md) · [Benchmark](../reports/temporal_gnn/benchmark.csv)

## What was tested

Use the Track B graph through the end of each observed step. Transaction targets appear at observation and addresses at first appearance. Label release time is unknown. No within-step order is assumed. The two incidence directions and timestamp-preserving inverses are available. For eligible address sources, g is the current step minus the last strictly earlier interaction step. A zero sentinel means no history. Apply a scalar gain before relation-wise averaging at both layers.

* T0 uses unit gain on every message.
* T1 uses 1 + 2^(−g/4) on address-origin messages with positive gaps. Other messages retain unit gain.
* T2 uses the same rule after shuffling gaps including cold markers within each active snapshot and exact pair of directed incidence degrees. This tests assignment, combining reuse and duration.

Both layers divide by the ordinary relation degree. Normalized exponential edge-age weights would cancel for every training address target at both hops. Prior activity can enter through peers at a shared transaction. At validation close, 43.01% of transaction targets have direct prior context. Addresses have none directly but 70.42% can reach it within two hops. Shuffling preserves the full relation lag multiset and can assign fictitious history. Connectivity and timestamps stay fixed. The structural census uses full neighborhoods. The sampled training graph can offer less information.

Training uses 18 restricted transaction features, 19 first-appearance address features, training-only median imputation and scaling, 64 hidden units, two layers, dropout 0.3, unweighted logistic loss, batches up to 1,024 and fanouts 15 then 10. Keep epoch 30. Adam uses 0.001 and weight decay 0.0005. Seeds 42, 123 and 2024 are paired by task. Each fit has 39,617 parameters. Validation uses full eligible neighborhoods. See [aggregate metrics](../reports/temporal_gnn/aggregate.csv) and [paired results](../reports/temporal_gnn/paired.csv). AP and its sample SD refer to the same reused cohort. ECE uses ten equal-width bins. Validation-optimal classification summaries are descriptive.

## Offline reproduction

From the package directory use Python 3.11 with the development, tabular, ML and notebook extras. The in-memory [model](../scripts/m410_model.py) uses the existing graph adapters. The [history module](../scripts/m410_history.py) validates reverse incidence timestamps. The [statistics module](../scripts/m410_math.py) implements the calibration, grouping and paired summaries.

```powershell
python -m pip install -e ".[dev,tabular,ml,notebooks]"
python -m pytest -q tests/test_m410_temporal.py tests/test_m410_math.py tests/test_m410_release.py
python -m jupyter nbconvert --to notebook --execute notebooks/15_elliptic_pp_temporal_gnn.ipynb --output executed_15.ipynb
```

Run the notebook from its directory or the package root. It regenerates its figures from synthetic illustrations and reviewed aggregates. The integrity test checks released bytes, arithmetic and the previous document snapshot. The snapshot retains the prior release versions of six shared files whose current versions changed. Underlying records, fitted cutoffs and model artifacts are excluded. Independent training reproduction requires separately authorized data access. M4.11 is the next comparison, beginning with the matched evidence already available.
