# Seed Isolation & Configuration-Aware Resumption Report (F01 & F05)

## 1. Root Cause Identified in Review (F01)

Prior to remediation, `scripts/run_multi_aggr_ablation.py` constructed run paths using only `<out_root>/<task>/<variant_id>/` without a seed directory and skipped execution whenever `summary.json` existed. Requesting `--seed 123` or `--seed 2024` would silently skip training and appear to reuse existing seed-42 artifacts.

## 2. Hardened Architecture Implemented

1. **Protected Legacy Separation:**
   - The 19 original exploratory runs remain untouched under `experiments/elliptic_pp/gnn/multi_aggr_ablation/` (`76 / 76` SHA-256 hashes verified in `legacy_artifact_manifest.json`).
   - `build_seed_run_dir()` and `main()` explicitly reject targeting `LEGACY_EXPLORATORY_ROOT` with `ValueError` / exit code `2`.
2. **Dedicated Seed-Isolated Confirmation Namespace:**
   - Default output root: `experiments/elliptic_pp/gnn/multi_aggr_confirmation/<task_dir>/<variant_id>/seed_<seed>/`
   - Distinct seeds (`seed_42`, `seed_123`, `seed_2024`) write to strictly disjoint directories.
3. **Unified Implementation for Confirmation Controls (F05):**
   - Added `V1_mean` (`("mean",)`, `hidden_dim=64`, `direction_mode="incoming"`) to both `TX_VARIANTS` and `ADDR_VARIANTS` so future confirmation runs instantiate `MEAN h=64`, `Raw SUM h=64`, `LogSUM h=64`, `MEAN h=94`, and `LogSUM+MEAN+MAX h=64` through the exact same `MultiAggrGraphSAGE` implementation and runner.
4. **Complete Provenance Persistence (All 16 Required Fields):**
   Every completed run atomically writes six required artifacts (`config.json`, `summary.json`, `artifact_manifest.json`, `model.pt`, `training_history.csv`, `validation_predictions.csv`) capturing:
   - Explicit random `seed`
   - Complete `training_config` (optimizer, lr, weight decay, loss, non-clipping grad-norm flag, max epochs, patience, train/val windows, checkpoint/threshold selection)
   - Complete `model_config` (implementation, aggregators, sum scaling, hidden dim, layers, dropout, activation, direction mode, bias init, parameter count)
   - `feature_set` (name, feature list, `provenance_qualification`, preprocessing)
   - `graph_construction` (policy, SHA-256 graph edge fingerprint, max step, cap policy)
   - `prediction_cutoff_policy`
   - `sampling_and_degree_semantics` (fanouts, batch size, sampled-vs-full degree semantics, `log_deg` attenuation heuristic note)
   - `train_cohort_sha256` and `val_cohort_sha256`
   - `dataset_identity` (dataset name + raw CSV SHA-256 hashes)
   - `parameter_count`
   - `software_versions` (Python, PyTorch, PyG, NumPy, Pandas, scikit-learn, CUDA)
   - `source_code_fingerprint` (SHA-256 hashes of 5 core implementation files)
   - `checkpoint_sha256` (`model.pt`) and `predictions_sha256` (`validation_predictions.csv`)
   - `execution_status: "completed"`
5. **Strict 5-Point Resumption Gate (`validate_or_prepare_run_dir`):**
   An existing `summary.json` alone **never** skips training. A run skips **only** when:
   1. All 6 required artifacts exist.
   2. `execution_status == "completed"` in both `summary.json` and `artifact_manifest.json`.
   3. Saved `seed` matches the requested seed in both `config.json` and `summary.json`.
   4. Canonical resolved `config.json` matches the expected resolved configuration identically.
   5. Every SHA-256 hash in `artifact_manifest.json` matches actual on-disk bytes and cross-matches `summary.json`.
   Any violation raises `RunArtifactValidationError` explicitly.

## 3. Automated Regression Proof

Verified in `tests/test_multi_aggr_graphsage.py::test_seed_isolation_resumption_validation_checkpoint_replay_and_alignment`:
- Protected legacy root rejected (`ValueError`).
- Seeds `42`, `123`, `2024` executed into distinct `seed_<seed>/` directories with 3 distinct checkpoint SHA-256 hashes.
- Re-running matching config/seed returns `"skipped"`.
- Changing `max_epochs` raises `RunArtifactValidationError("Resolved configuration mismatch ...")`.
- Directory containing only `summary.json` raises `RunArtifactValidationError("Incomplete artifact directory ...")`.
- Modifying bytes of `validation_predictions.csv` raises `RunArtifactValidationError("SHA-256 hash mismatch ...")`.
