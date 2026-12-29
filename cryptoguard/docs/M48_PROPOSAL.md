# M4.8 | Prospective hybrid study for review

**Design only.** Sections 7–11 of the master specification cover the five heterogeneous studies. Section 12 returns control to the repository roadmap. Legacy 4.5, 4.6 and 4.7 cover R-GCN, heterogeneous GraphSAGE and HGT respectively, now accepted as M4.4.2, M4.4.1 and M4.4.3. Legacy 4.9 maps to M4.4.5. No unfinished architecture prerequisite was identified. Retain legacy 4.8 before 4.10 temporal GNNs. This proposal addresses the hybrid hypothesis of the research plan. A separate original-Elliptic track or GAT extension would need its own decision.

## Estimand and candidates

Does a representation learned exclusively from earlier labels improve a fixed gradient-boosted tree over the same raw inputs on later nodes? Estimate each task separately. Begin with typed GraphSAGE T1 and A1 for tractable cost and stable feature definitions. HGT with directed encoding is a strong address candidate but combines attention with extra features. A later study would need the same structural statistics in a raw-only control. Independent R-GCN is a relation-specific alternative. MTL embeddings are confounded by joint stopping and transaction losses. Defer these alternatives. XGBoost aligns with the existing tabular pipeline. LightGBM offers efficient histogram growth and CatBoost can test ordered boosting, but introducing both would add algorithm selection without isolating embedding value.

## One representation space per task and seed

Use a forward holdout cross-fit as the primary design. Train the supervised encoder only on known labels through step 14, using 1–11 for fitting and 12–14 for within-prefix selection. Freeze the selected weights and training-only transformations before the first tree row. Generate out-of-time embeddings for blocks 15–19, 20–24 and 25–29 with this same frozen encoder. At every step use only the graph through that step and strip labels and future-derived fields. Generate validation features for 30–34 in exactly the same coordinates. No encoder refit on tree targets or validation labels. Recompute cutoff-safe inputs from approved provenance. Reject features without sufficient timing evidence or limit claims to the archival setting.

This sacrifices early tree examples and encoder freshness to eliminate arbitrary rotations between folds. It is a single chronological split with blocked out-of-sample extraction, not full rotating cross-validation. For a later expanding-window design fit a separate tree within each encoder space and combine calibrated scores on a later disjoint calibration interval. Never stack independently trained embedding vectors by column without validated alignment. Avoid future anchors and transformations fitted on validation. An early supervised representation can drift. Report norm, missingness, prevalence and score shifts across blocks without adapting the model.

## Proposed matrix

For each transaction and first-seen address cohort and seeds 42, 123 and 2024, use one fixed tree specification across five arms. Use the same rows, tree rounds, depth, learning rate and feature sampling. Fix these before execution. Do not optimize on the reused validation window.

| Arm | Input and purpose |
| --- | --- |
| X | Raw, cutoff-safe tabular baseline |
| Z | 64-dimensional penultimate embedding alone |
| X + Z | Primary hybrid |
| X + N | 64 deterministic independent noise columns for dimensionality |
| X + S | Cutoff-safe structural statistics for the graph-feature control |
| G | End-to-end GraphSAGE trained on 15–29 with the same target cohort as trees and a fixed epoch budget |

This is 36 reported runs across 12 task-specific configurations, comprising 30 tree fits and 6 GNN references. Add 6 shared prefix encoders for **42 fit operations, 12 neural fits total**. Prefix labels benefit the hybrid, so interpret X + Z versus X as incremental value given historical supervision. A supplementary prefix-augmented raw control would require a separate amendment. Match first-appearance eligibility, training transforms, validation targets and order by exact typed keys. Fail on duplicates, missing joins, temporal overlap, unapproved feature sources or any fitted preprocessing beyond its permitted partition.

## Budget and decision rules

Reserve one GPU, 4–8 CPU cores, 16–32 GiB RAM and 10–20 GiB local storage. Allow 4–10 GPU reservation hours including extraction and checks, based on 12 neural fits at roughly 15–40 minutes each plus extraction. Allow 2–6 CPU wall hours for 30 fixed fits and verification. These are planning ranges, not measured GPU utilization. A 64-wide float32 matrix for 203,000 rows is about 50 MiB before indexing, copies and graph caches. Require a memory/time preflight before authorization.

Pre-register X + Z minus X paired AP per task and compare against X + N, X + S, Z and G separately. Report every seed, sample SD, signs, convergence, cost and calibration. Require source and cohort pins, proof of prefix exclusion for every row, stable row order, finite values, deterministic replay, independent metric agreement and a sealed 35–49 interval. Never discard a disappointing arm. Three reused validation seeds cannot support a confirmatory generalization claim.

Deliver a protocol, immutable matrix, provenance and leakage audit, synthetic tests, signed-off execution ledger, replay evidence, aggregate notebook, resource report and scientific review. No execution approval is implied. Optional MTL work could compare PCGrad under identical update budgets or one partially shared encoder with a parameter-matched control. Both require exposure-matched stopping before attributing a mechanism.
