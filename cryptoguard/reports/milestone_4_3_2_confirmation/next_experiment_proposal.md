# Milestone 4.3.2 — Next Stage Recommendation: Cutoff-Restricted DSE Extension to Address `A2`

## 1. Decision Summary

**Recommendation: PROCEED to a bounded, cutoff-restricted Address `A2` DSE confirmation study on the Directional GraphSAGE MEAN backbone.**

The 30-run controlled T4 confirmation study satisfied every prespecified advancement criterion for `Directed Structural Encoding (DSE)`:
- `C1_dir_dse` (`0.759600 ± 0.011583`) outperformed `C0_dir_baseline` on `4/5` seeds (`median +2.62 pp`, non-collapsed 4-seed mean `+1.74 pp`), outperformed parameter-matched `C2_dir_param_matched` (`+1.16%` more params) on `5/5` seeds (`median +3.26 pp`, non-collapsed 4-seed mean `+2.75 pp`), and outperformed collapse-free exact-shape `C3_dir_noise_control` on `5/5` seeds by **`+4.39 ± 1.44 pp`**.
- `DSE` improved multi-edge branching strata (`deg_3_5`: `5/5` vs. `C3`, `5/5` vs. `C0`) while adding negligible compute (`< 0.5 s` encoding build, `+10.5 MiB` VRAM).
- Naive concatenated `AnchorPE` and `LapPE` remain retired (not recommended for `A2`).

## 2. Proposed Address `A2` Cutoff-Restricted DSE Experiment (Not Yet Executed)

Because Address `A2` (`timestamped_addr_projection`, `822,942` unique addresses, `1,733,646` projected directed edges across `1–34`) is a cumulative historical graph (NOT disjoint snapshots) and `M4.3 Dir-GraphSAGE MEAN` (`direction_mode="separate"`, `16,129` params) achieved `AP = 0.771109` on `A2`:

1. **Strict Cutoff-Restricted DSE Construction (NO Full-Graph Encoding):**
   - Use the already-implemented `cryptoguard.graph.encodings.compute_cutoff_historical_encodings` interface to compute `6`-dim `log1p` directed walk counts strictly on $G_{\le c}$ (`node_first_step <= c`, `edge_first_step <= c`) for each target cutoff $c \in \{1, \dots, 34\}$.
   - Explicitly audit whether `A2`'s `19` historical topology features already duplicate 1-hop incoming/outgoing degrees (expecting high correlation for `k = 1`, while `k = 2, 3` multi-hop directed walk counts provide genuinely new multi-hop neighborhood volume!).
   - Explicitly verify DAG vs. cyclic status on projected address graphs (projected `Addr->Addr` graphs CAN contain directed cycles across multiple timesteps — verify overflow limits and distinguish walk counts from simple paths!).
2. **Prespecified Compact A2 Confirmation Matrix (3 Seeds: `42, 123, 2024`, `Directional GraphSAGE MEAN`):**
   - `A2_C0_dir_baseline`: `A2` (`19` dims), `h = 64`, `direction_mode = "separate"`.
   - `A2_C1_dir_dse`: `A2` (`19`) + cutoff-restricted `DSE` (`6`) = `25` dims, `h = 64`, `direction_mode = "separate"`.
   - `A2_C2_dir_noise_control`: `A2` (`19`) + entity-aligned `6`d noise = `25` dims, `h = 64`, `direction_mode = "separate"`.
   - *(Optional 4th arm if compute permits: `A2_C3_dir_param_matched` widened to match `A2_C1` params.)*
3. **Strict Temporal & Resource Guardrails:**
   - Retain `A2` mini-batch temporal CSR sampling (`batch_size = 1024`, `fanouts = [15, 10]`) during training and exact per-cutoff validation (`steps 30–34`), keeping held-out `steps 35–49` strictly unevaluated.
   - Preflight RAM, walk-count overflow (`float64` `< 2^53`), and `DSE` construction wall time across `34` cutoffs before launching any `A2` training.
