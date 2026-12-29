# M4.8 | Reproduce the hybrid study

**ACCEPTED AND FROZEN** · [Notebook 13](../notebooks/13_elliptic_pp_hybrid_models.ipynb) · [Decision](../reports/hybrid/decision.md) · [Limitations](../reports/hybrid/limitations.md)

## Read the evidence

The [12 configuration summaries](../reports/hybrid/aggregate.csv) contain three-seed means and sample standard deviations. Precision, recall and MCC use the validation-optimal F1 rule. ECE and maximum calibration error use ten equal-width bins. The [ten paired contrasts](../reports/hybrid/paired.csv) report AP differences in percentage points. Stability records the FP64 direction check. Wins count favorable seeds. The [58 task rows](../reports/hybrid/benchmark.csv) cover 165 accepted reported runs because joint studies share fits between heads. The earlier 129 use different history and selection rules.

[Representation summaries](../reports/hybrid/representation.csv) average across encoders. [Step-wise AP](../reports/hybrid/lag_means.csv) averages within-step AP across seeds. It cannot reconstruct pooled AP. [Split and gain statistics](../reports/hybrid/group_means.csv) include per-column contributions for unequal group widths. The four structural address columns did not split. Noise could absorb substantial gain despite modest AP differences.

## Offline rendering

Use a Python environment with Jupyter, pandas, NumPy and Matplotlib. Start from the cryptoguard directory, open Notebook 13 from notebooks and run all cells with the notebook directory as the working directory. No data access, saved models or fitting are needed. Keep generated copies outside the checkout.

```bash
python -m pytest -q tests/test_m48_release.py
jupyter nbconvert --execute --to notebook notebooks/13_elliptic_pp_hybrid_models.ipynb --output-dir ../rendered
```

Verify the [public SHA-256 index](../reports/hybrid/integrity.json) from the repository root. Paths are repository-relative. The manifest excludes itself. Git checkout preserves the reviewed line endings.

## Implementation map

1. [Graph views](../scripts/m48_graph.py) fit time-restricted transforms, apply typed masks and construct cutoff neighborhoods. A local authorized archive needs independent permission and its own expected source digest.
2. [Neural routines](../scripts/m48_neural.py) use 64 coordinates, two layers, fanouts 15 and 10, batch size 1,024 and dropout 0.3. Adam uses learning rate 0.001 and weight decay 0.0005 for 30 epochs. G uses the final epoch. Prefix models use the earliest maximum on the selection window. Full dependency expansion is used for extraction. The public training helper is limited to synthetic fixtures.
3. [Extraction and feature assembly](../scripts/m48_features.py) and [cache validation](../scripts/m48_cache.py) enforce typed row identity and one frozen coordinate system per seed. Use design with the same task, seed and ordered columns for both downstream windows.
4. [CPU histogram trees](../scripts/m48_tree.py) use 300 rounds, depth six, learning rate 0.1, row fraction 0.8, all columns and one thread. [Metric checks](../scripts/m48_evaluation.py) verify independent ranking, decisions and serialization. [Statistics](../scripts/m48_stats.py) provide diagnostics and paired summaries.

For fixture tests use the graph and tabular dependencies including PyTorch, PyG, scikit-learn and XGBoost. The study environment used Python 3.13.6, PyTorch 2.15.0+cu132 and XGBoost 3.4.1. Set PYTHONHASHSEED to 0, CUBLAS_WORKSPACE_CONFIG to :4096:8 and OMP_NUM_THREADS to 1 before starting Python. Run the test_m48 modules under tests. GPU-specific parity checks require CUDA. Internal supervisors and individual records are excluded.

## Dataset and scope

Youssef Elmougy and Ling Liu, KDD 2023, [Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics](https://doi.org/10.1145/3580305.3599803). Follow the [authors' distribution instructions](https://github.com/git-disl/EllipticPlusPlus) and obtain appropriate permission independently. This release supplies no Elliptic++ records or rights to redistribute them.

See the [research roadmap](TRACK_B_ROADMAP.md) and [optional amendment](M481_PROPOSAL.md). Neither future study has been performed.
