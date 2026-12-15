# Notebook 06 Artifact-Driven Verification Report (F02 & F07 — Metadata Refreshed)

- **Notebook:** `cryptoguard/notebooks/06_elliptic_pp_homogeneous_gnn.ipynb`
- **Verified Size on Disk:** `1,767,537` bytes
- **Verified SHA-256:** `46e698fa2c310b744d4a85476cc4ed3caceceebc0a3af3e86fc3986dffb59f43`
- **Clean-Kernel Execution:** `jupyter nbconvert --to notebook --execute --inplace` succeeded with exit code `0` (content unchanged since passing independent review).
- **Zero Retraining Confirmed:** No training calls (`.backward()`, `opt.step()`, `run_t4_ablation()`, `run_a2_ablation()`) exist anywhere in the notebook.

## Automated Audit Results

| Verification Check | Result |
|---|---|
| Total cells (`code` / `markdown`) | `22` (`11` code, `11` markdown) |
| Sequential execution counts (`1..11`) | **PASS** (`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]`) |
| Cell execution error outputs | `0` (**PASS**) |
| Rendered embedded PNG figures | `8` (**PASS**) |
| Complete result tables retained (`13` T4 + `12` A2 = `25` rows) | **PASS** (verified against saved predictions, max AP diff `0.00e+00`) |
| Measured A2 validation targets (`30..34`) | `20,290` targets, max incoming deg `557`, `3,355` (`16.54%`) > fanout `15` |
