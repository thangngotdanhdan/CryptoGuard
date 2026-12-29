# M4.8.1 · Temporal stacking with matched historical supervision

**Accepted and frozen · 30 December 2026.** [Notebook 14](../notebooks/14_elliptic_pp_temporal_stacking.ipynb) regenerates nine charts from reviewed aggregate CSVs. Read the [decision](../reports/temporal_stacking/decision.md), [limitations](../reports/temporal_stacking/limitations.md), [aggregate metrics](../reports/temporal_stacking/aggregate.csv), [paired comparisons](../reports/temporal_stacking/paired.csv) and [combined benchmark](../reports/temporal_stacking/benchmark.csv).

## Design

For each task and seed, train separate GraphSAGE and target-only MLP encoders through 14, 19, 24 and 29. Score only the next five snapshots, except for the first GraphSAGE encoder that also supplies the frozen comparator. The tree sample spans 15–29, except the expanded raw arm on 1–29. The final five steps 30–34 are a reused validation window. Steps 35–49 stay sealed. First-appearance address features are historical counts. Features and edges are available at snapshot close. The archival protocol assumes labels available at prefix close. No adjudication clock is verified.

Width 64, seed-matched batches, 30 epochs, binary logistic loss, Adam at 0.001, weight decay 0.0005 and dropout 0.3 are fixed. Graph sampling uses budgets 15 and 10 with full eligible neighborhoods at evaluation. Registered trees use CPU histogram training with 300 rounds, depth 6, learning rate 0.1, row sampling 0.8 and one thread. See [the shared tree implementation](../scripts/m48_tree.py).

The [stack utilities](../scripts/m481_stack.py) validate temporal blocks, preprocess features and assemble one scalar logit alongside optional raw fields. The [temporal adapter](../scripts/m481_temporal.py) builds typed in-memory views and binds each block to its expected training source. [Paired analysis](../scripts/m481_analysis.py) uses matched seed differences. Tests use generated fixtures. Private checkpoints, training ledgers, per-target scores, rare groups, exact decision cutoffs and raw data are excluded.

## Reading the figures

Whiskers show one sample SD across three seeds with denominator two. A narrow spread on a reused period says little about performance on a new period. Compare the paired differences directly. AP is on a zero-to-one scale and paired changes use percentage points. A favorable direction requires a positive mean, three positive differences and stable AP signs under double-precision sensitivity. A tie, mixed signs, absent sensitivity or a sign reversal cannot support that claim. The field ap64 means AP recomputed under numerical sensitivity. It has no ranking cutoff.

The distribution and concentration panels use rounded block means across seeds. ECE uses ten equal-width bins. The resource panel counts all required dependencies per path, including verification. Historical A and C use archived results. Shared dependencies make path times nonadditive.

## Offline reproduction

Use Python 3.11. From the cryptoguard directory install the notebook dependencies in a fresh environment and execute a copy with the working directory set to notebooks. The notebook validates each consumed table against [the public manifest](../reports/temporal_stacking/integrity.json). Keep the checked-in notebook unchanged.

```powershell
python -m pip install -e ".[dev,notebooks]" matplotlib nbclient
python -m jupyter nbconvert --to notebook --execute notebooks/14_elliptic_pp_temporal_stacking.ipynb --output 14_local.ipynb
python -m pytest -q tests/test_m481_release.py tests/test_m481_pairs.py
```

For the synthetic graph suite use the ML dependencies and set both deterministic process variables before starting Python.

```powershell
python -m pip install -e ".[dev,ml]"
$env:PYTHONHASHSEED = "0"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m pytest -q tests/test_m481_stack.py tests/test_m481_temporal.py
```

The versioned document snapshot preserves the exact M4.8 bytes for the shared navigation files, attributes and earlier release test. The original integrity manifest and Notebook 13 remain unchanged. The [roadmap](TRACK_B_ROADMAP.md) tracks current status. M4.10 remains prospective.
