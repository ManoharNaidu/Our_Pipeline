# Phase 1: PMP and BWGNN alone (YelpChi, AmazonVideo), 2026-11-28

All numbers: **test** set, threshold chosen on validation (`select_threshold`, 0.05–0.95, first best), metrics from
`our_pipeline.evaluate.compute_metrics`, **mean ± population std (ddof 0)** over 25 runs (5 seeds × 5 inits), our
graphs and `split.json` (ids asserted equal). GPU: NVIDIA A100-SXM4-40GB (all runs).

## (a) Table cells: our PMP / BWGNN, DeBERTa-v3 text features (`gnn_eval.py`)

| Dataset | Model | Config (from Exp1 val AUROC) | Macro-F1 | AUROC | AUPRC | distinct runs | GPU time | peak mem |
|---|---|---|---|---|---|---|---|---|
| YelpChi | PMP (cat) | L2, A3 | 55.36 ± 8.22 | 69.02 ± 6.14 | 22.16 ± 3.51 | 25 | 18.3 min | 7.8 GB |
| YelpChi | BWGNN | C2, B1 | 62.41 ± 0.71 | 70.45 ± 0.93 | 31.28 ± 1.16 | 25 | 5.5 min | 1.8 GB |
| AmazonVideo | PMP (cat) | L1, Y3 | 52.70 ± 3.90 | 68.49 ± 2.69 | 20.90 ± 1.42 | 12 | 3.0 min | 1.0 GB |
| AmazonVideo | BWGNN | C2, B1 | 60.61 ± 0.52 | 70.81 ± 0.72 | 26.54 ± 0.98 | 17 | 4.5 min | 1.1 GB |

## (b) Consistency check: FLAG-Reproduce code, `text` variant (MiniLM), same graphs and splits

| Dataset | Model | Macro-F1 | AUROC | AUPRC | GPU-held time |
|---|---|---|---|---|---|
| YelpChi | PMP | 56.38 ± 0.82 | 66.12 ± 0.39 | 21.58 ± 0.42 | 1.23 h |
| YelpChi | BWGNN | 56.21 ± 0.66 | 65.83 ± 0.25 | 21.46 ± 0.19 | 1.16 h |
| AmazonVideo | PMP | 57.92 ± 0.93 | 68.65 ± 0.72 | 22.11 ± 0.70 | 1.41 h |
| AmazonVideo | BWGNN | 57.07 ± 0.63 | 66.12 ± 0.96 | 20.95 ± 1.02 | 1.29 h |

(b) runs are CPU-bound (subgraph batching): GPU utilisation 2–9 %, < 1.3 GB. Our rescoring equals FLAG's own
Macro-F1 / AUROC in all 100 runs.

## Notes

- YelpChi PMP is unstable in our implementation (B16): ± 6.1 AUROC over 25 runs; the Exp1-selected config re-run gives
  val AUROC 72.86 vs 78.41 in the Exp1 manifest. The Ours PMP arm's YelpChi embeddings came from that config.
- AmazonVideo PMP's config has no dropout, so the seed axis is inert: 12 distinct runs of 25 (B17).
- The filled Instagram/Reddit/Amazon "alone" cells are FLAG-Reproduce's `baseline` variant (stored features), which is
  neither (a) nor (b); footnote needed in the final table. Filled FLAG cells report sample std (B14).
- Sample std for every cell is in `runs/gnn/*/summary.json` and `runs/flag_text/summary.json`.
