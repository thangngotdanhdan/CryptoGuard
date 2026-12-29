# Multi-task validation release

[Notebook 12](../../../notebooks/12_elliptic_pp_multitask_gnn.ipynb) reads runs.csv (rounded seed-level validation summaries), aggregate.csv (three-seed mean and sample SD), pairs.csv (AP percentage points by matched seed, then summaries), gradients.csv (unweighted seed summaries) and benchmark.csv (46 task rows for 43 configurations). Joint heads share one run. The 38-configuration table one directory above is the historical four-study edition. Numbers are independently rounded to six decimals. Paired effects use full precision before rounding. No per-target results, private replay artifacts or fitted cutoffs are distributed.

Install the package with dev, ml and notebooks extras in an isolated environment. Launch from cryptoguard with the scripts and src directories on the Python path. The model and masked objectives are in scripts/m445_core.py. The update function in scripts/m445_fit.py uses per-cutoff batches, while the fixture entry point is restricted to synthetic contexts. The review, state, supervisor and analysis modules provide traversal, recovery, scheduling and paired summaries. The public package does not launch private production jobs.

Run `python -m pytest -q tests/test_m445.py tests/test_transfer_release.py tests/test_m445_release.py` for local checks. Re-execute Notebook 12 using a fresh Python kernel. For interpretation see the [synthesis](../../../docs/M44_SYNTHESIS.md). Respect the original Elliptic++ license and cite [Elmougy and Liu, KDD 2023](https://doi.org/10.1145/3580305.3599803).

### Reproduce the presentation

Use a Python environment with pandas, IPython and a Jupyter kernel. From the package directory, open the notebook or run `jupyter nbconvert --to notebook --execute notebooks/12_elliptic_pp_multitask_gnn.ipynb --output 12_executed.ipynb --output-dir build` after creating the build directory. The eight PNGs are reviewed validation summaries. No model runs in this workflow.

### Integrity

The [public manifest](../provenance.json) records normalized SHA-256 for text and exact bytes for PNGs. Paths in release_files are relative to the repository root. The earlier validation_ap.csv remains a historical table. The current combined table is benchmark.csv.
