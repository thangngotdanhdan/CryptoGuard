# M4.8 | GraphSAGE embeddings and XGBoost

**ACCEPTED AND FROZEN · 29 December 2026 · archival Track B**

Thirty-six validation experiments cover two tasks, six arms and three paired seeds (42, 123 and 2024). Six additional prefix encoders support the study. The combined benchmark now has 165 accepted reported experiments, comprising 129 from M4.4 and 36 from M4.8. Its 58 task rows include separate heads from shared multi-task runs. The six auxiliary fits never enter the reported count.

| Task | X | Z | XZ | XN | XS | G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transaction AP | 0.680494 | 0.874070 | 0.911612 | 0.683750 | 0.684299 | 0.915737 |
| Address AP | 0.353932 | 0.437399 | 0.525048 | 0.369303 | 0.353932 | 0.302423 |

The primary XZ minus X differences averaged +23.11 and +17.11 percentage points, respectively, positive for each seed. Raw features improved the embedding-only result on both tasks. XN controls width by adding noise. XS adds directed counts. These counts repeat existing orderings on first-appearance addresses. G is the separate end-to-end reference trained on the downstream window.

G led transaction mean AP. XZ won that contrast in only one seed. Address XZ had sample SD 0.104821. Its higher AP than X coexisted with lower ROC-AUC, a worse Brier score (0.086886 versus 0.059246) and larger ten-bin expected calibration error (0.072631 versus 0.015569). Brier combines several properties. The calibration concern also rests on the independent bin diagnostic.

Each task-specific GraphSAGE prefix trains on 1–11 and selects its first maximum AP on 12–14. A single frozen 64-dimensional representation per task and seed covers 15–19, 20–24, 25–29 and 30–34. All downstream training uses known labels from 15–29. Validation uses 30–34. No evaluation uses 35–49. Typed cumulative neighborhoods end at the target step. Addresses are supervised at first appearance. Prefix and downstream transforms fit within their respective training periods.

The six prefixes and six G fits passed three native reloads each and independent traversal. All 30 tree fits passed native and independent prediction checks. Native decisions agreed exactly. CPU FP64 sensitivity changed zero decisions at 0.5 and twelve at frozen optimal thresholds, including two prefix selection decisions and ten validation decisions. All ten paired AP directions survived perturbation. Formal cross-backend equivalence remains inconclusive.
