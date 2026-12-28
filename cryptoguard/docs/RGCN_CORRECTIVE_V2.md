# R-GCN on Elliptic++ | Validation record

**M4.4.2 R-GCN Corrective v2 — ACCEPTED AND FROZEN under the approved empirical numerical protocol.**

## What changed

The historical execution failed frozen optimal decision parity with 86 discrepancies. It remains **CLOSED WITH LIMITATIONS, ACCEPTANCE BLOCKED**. Historical T2 versus T1 and A0 versus GraphSAGE A0 remain inconclusive. No historical R-GCN runs enter the accepted benchmark.

The correction orders edges by destination then source using stable sorts, retains multiplicity, fixes random streams, requires strict deterministic algorithms and disables TF32. It records the selected outputs at the first strict maximum of validation AP. Replay compares those outputs byte for byte in identity order. Cutoffs remain frozen and inclusive. No threshold adjustment repairs near ties.

## Decision and limitations

The four studies comprise **114 accepted production runs** (24 + 36 + 18 + 36). Validation only. The 36 corrected experiments passed 108 CUDA checkpoint reloads with zero native decision discrepancies. CPU FP64 changed 119 decisions. T2 versus T1 and formal numerical certification remain inconclusive. The original failed execution is excluded.

Each of 12 configurations used seeds 42, 123 and 2024. Train steps 1–29 and validation steps 30–34 used cumulative cutoff graphs. Steps 35–49 stayed sealed. The probability error in independent native traversal was zero (limit 1e-5). Scalar metrics and thresholds had a 1e-10 limit. CPU FP64 was a separate sensitivity diagnostic. Its maximum score drift was 1.98413e-5. All 119 changes occurred at the frozen optimum, with none at 0.5.

Fifteen of 16 paired AP contrasts preserved their signs by seed and mean. T2 minus T1 moved from −0.000443 on CUDA to +0.000121 in FP64. Stable signs do not establish significance. Validation reuse, upstream feature construction and unknown within-step timing limit interpretation to retrospective classification.

![Corrected validation AP by task](../reports/heterogeneous/rgcn_ap.svg)

## Reproduce the public view

From the repository root, use Python 3.11 in a clean environment. Use PyTorch 2.12.0 CPU with PyG 2.8.1 for synthetic checks. PyG 2.8.1 still calls torch.jit.script, which is absent in PyTorch 2.16.0. The notebook needs only the notebook extra and reads aggregate files. It verifies their digests before rendering. The renderer regenerates both SVGs from the consolidated table.

```shell
python -m pip install -e "./cryptoguard[notebooks]"
python -m nbconvert --execute --to notebook --stdout cryptoguard/notebooks/09_elliptic_pp_rgcn.ipynb
python cryptoguard/scripts/render_heterogeneous.py
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e "./cryptoguard[ml,dev]"
cd cryptoguard
python -m pytest -q tests -k rgcn
```

[Notebook 09](../notebooks/09_elliptic_pp_rgcn.ipynb) documents the model, optimizer, sampling and comparisons. The [guide](HETEROGENEOUS_RELEASE.md) separates the four study protocols. AP differences are paired before rounding, so subtraction of displayed values may differ.

## Source boundary

[Provenance](../reports/heterogeneous/provenance.json) separates frozen source SHA-256 values from public fingerprints. The public core wraps the original typed layers. The standalone fit helper retains the numerical path without production recovery orchestration. The independent replay helper imports a namespaced sensitivity module. Private scheduling, journals, credentials and run bundles are excluded. The sensitivity helper updates the protocol heading and test import. The original fit and replay scripts remain for historical context. Synthetic tests cannot certify production CUDA behavior.

Real-data reproduction needs separate access, the approved input snapshot, pinned runtime, authorized plan, typed data context and private run artifacts. The public notebook cannot reproduce training or checkpoint evidence. Non-commercial academic research only under the project permission. Do not redistribute Elliptic++ data. Cite Youssef Elmougy and Ling Liu, [Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics](https://doi.org/10.1145/3580305.3599803), KDD 2023. See the [authors’ repository](https://github.com/git-disl/EllipticPlusPlus).
