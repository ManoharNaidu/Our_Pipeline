# Exp1 arms against DGP reproduced and FLAG reproduced (final, 2026-11-20)

Decisions X10–X15 in [`2026-11-14-exp1-decisions.md`](2026-11-14-exp1-decisions.md). Compared **only** with the
published baselines DGP and FLAG, never with our own earlier pipeline runs (X11, X12). **Final:** all 12 YelpChi /
AmazonVideo arms × 5 seeds (60 runs, all on A100-SXM4-80GB, no failed jobs; queue ended 2026-11-20 16:30 UTC).
Full tables: `runs/compare/baselines.md` / `.json` (`experiments/gnn/compare_baselines.py`); the dashboard's
"Against DGP reproduced and FLAG reproduced" panel reads the same JSON.

Arms (one change against each other: which neighbours the K=1 summary uses): PMP-cat, PMP-merge, BWGNN neighbours
with DeBERTa text embeddings, and the same three with the review rating added to the GNN input ("+ rating", `_num`).
All arms: Gemma-2-9b-it, K=1, M=4, B=10, seeds 0–4.

Sources:
- **DGP reproduced:** the 25 DGP-Reproduce runs behind `docs/DGP_BASELINE.md` (HF `Manu2711/DGP_Reproduce`,
  `results/raw/`), copied to `runs/dgp_reference/raw/`. Their metrics match the doc exactly. They use the same graphs,
  splits and test nodes as the arms (asserted per run), so the comparison is paired. DGP uses Qwen3-8B with K=2, and the
  arms use Gemma-2-9b-it with K=1, so this compares two pipelines, not one change.
- **FLAG reproduced:** 25 runs (5 seeds × 5 inits) for each of 7 GNN backbones (HF `Manu2711/FLAG_Reproduce`,
  `results/main` + `main_gpu`). These are context only: FLAG has no predictions on our graphs. The aggregation
  reproduces the means in `docs/inventory/flag.md` exactly.

## Result

- **YelpChi: every arm beats DGP reproduced on every metric, on every seed.** All 18 tests are significant after Holm
  over the 36-test family (Holm ≤ 0.015). Gains: Macro-F1 +8.7 to +10.0, AUROC +5.9 to +7.0, AUPRC +23.3 to +25.9.
  The best arm is **PMP-cat** (Macro-F1 71.78, AUROC 85.34, AUPRC 56.95, against DGP 61.76 / 78.38 / 31.05).
- **AmazonVideo: the arms are level with DGP reproduced, slightly ahead on ranking metrics.** Five of six arms are
  above DGP on AUROC (+0.63 to +1.14, 4–5 of 5 seeds) and AUPRC (+0.65 to +2.54), but after Holm only **PMP-cat +
  rating, AUPRC +2.28** (CI [+0.83, +3.71], Holm 0.045) is significant. Macro-F1 is level (−0.78 to +0.44, all n.s.).
- **BWGNN + rating on AmazonVideo is the one arm below DGP:** Macro-F1 −3.67, AUROC −0.63, AUPRC −5.20, 0 of 5 seeds
  better; not significant after Holm (0.12, 0.91, 0.13).
- **The rating feature did not help.** On YelpChi each "+ rating" arm is at or slightly below its DeBERTa-only
  counterpart; on AmazonVideo it helps PMP-merge on AUPRC (+1.9) and hurts BWGNN (−4.1 Macro-F1, −6.3 AUPRC).
- **Against best FLAG:** on YelpChi (other graph, not comparable) every arm is within 0.6–1.7 AUROC of FLAG's best cell
  (85.98). On AmazonVideo FLAG's best cell (97.14 AUROC) uses numeric features on a much smaller graph and is not
  comparable. On the same-graph datasets (Instagram/Reddit, earlier arms) best FLAG is above every arm except
  BWGNN-C1's AUROC on Reddit.
- **Instagram / Reddit** (earlier arms, means only, from the 2026-11-14/15 runs): every arm is at or above DGP
  reproduced. On Instagram the arms are level with the FLAG 7-GNN mean on AUROC; on Reddit they are about 2–3.5 points
  above it.
- **FLAG on YelpChi / AmazonVideo is not comparable:** different graphs and splits (45,954 / 6,241 nodes, test 27,573 /
  1,202, against 67,395 / 37,126 nodes, test 13,479 / 7,424 here).

## Against the best FLAG result per dataset

Best FLAG = the best cell over every FLAG variant (zero-shot, fine-tuned, + features) × sampler (cosine, FLAG-MD) ×
7 GNN backbones (28 cells on Instagram/Reddit, 42 on YelpChi/AmazonVideo). Each cell is the mean ± std of its 25 runs.
The cell is picked on test, which gives FLAG its strongest number, so the comparison is conservative for the arms. The
cell validation AUROC would pick is listed too. There are no tests: FLAG has no per-node predictions on our graphs.

| Dataset | Best FLAG, AUROC cell | AUROC | Best FLAG, Macro-F1 cell | Macro-F1 | Validation-chosen cell (AUROC / F1) |
|---|---|---|---|---|---|
| Instagram (same graph) | FLAG · FLAG-MD · GAT | 60.98 ± 0.85 | FLAG fine-tuned · FLAG-MD · GAT | 54.50 ± 0.69 | FLAG · cosine · CARE-GNN (60.51 / 54.21) |
| Reddit (same graph) | FLAG · FLAG-MD · GAT | 64.92 ± 1.13 | FLAG · FLAG-MD · BWGNN | 55.17 ± 0.92 | FLAG fine-tuned · cosine · GAT (64.45 / 54.39) |
| YelpChi (*other graph*) | FLAG + features · FLAG-MD · PMP | 85.98 ± 0.36 | same cell | 72.60 ± 0.63 | same cell |
| AmazonVideo (*other graph*) | FLAG + features · FLAG-MD · GCN | 97.14 ± 0.29 | FLAG + features · cosine · GCN | 85.02 ± 1.12 | FLAG + features · FLAG-MD · PMP (97.11 / 84.67) |

| Dataset | Arm | Δ AUROC vs best FLAG | Δ Macro-F1 vs best FLAG |
|---|---|---|---|
| Instagram | PMP-L1 | −2.41 | −2.60 |
| | BWGNN-C1 | −1.94 | −2.62 |
| | DGP reproduced | −2.71 | −1.75 |
| Reddit | PMP-L1 | −0.60 | −1.55 |
| | BWGNN-C1 | **+0.90** | −0.86 |
| | DGP reproduced | −2.66 | −1.56 |
| YelpChi (not comparable) | PMP-cat | −0.64 | −0.82 |
| | PMP-merge | −0.75 | −1.03 |
| | BWGNN | −1.31 | −1.16 |
| | PMP-cat + rating | −1.74 | −2.12 |
| | PMP-merge + rating | −0.90 | −1.00 |
| | BWGNN + rating | −0.83 | −2.04 |
| | DGP reproduced | −7.60 | −10.84 |
| AmazonVideo (not comparable) | best arm (PMP-cat + rating / BWGNN) | −20.93 | −19.42 |
| | worst arm (BWGNN + rating) | −22.70 | −23.53 |
| | DGP reproduced | −22.07 | −19.86 |

- On the two datasets where FLAG shares our graph, the best FLAG cell is **above** every arm on Instagram (AUROC by
  about 2 points) and above every arm on Reddit except BWGNN-C1's AUROC (+0.90). It is also above DGP reproduced on
  both datasets.
- Picking the best of 28 cells on test favours FLAG. The validation-chosen cells are 0.5 lower on AUROC (60.51 and
  64.45), and against those BWGNN-C1 is still below on Instagram (−1.47) and above on Reddit (+1.37).
- YelpChi/AmazonVideo: FLAG's best cells use numeric node features on smaller graphs (AmazonVideo: 6,241 nodes, 1,202
  test nodes), so the gaps are not evidence either way. The "+ rating" arms are the closest Exp1 counterpart to FLAG
  "+ features", and they did not close the gap.

## Test metrics (%)

Mean ± population std over 5 seeds. FLAG rows: mean of 7 GNN backbones, 25 runs each.

| Dataset | Method | Seeds | Macro-F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| YelpChi | DGP reproduced | 5 | 61.76 ± 1.86 | 78.38 ± 0.88 | 31.05 ± 1.31 |
|  | PMP-cat | 5 | 71.78 ± 0.22 | 85.34 ± 0.31 | 56.95 ± 0.64 |
|  | PMP-merge | 5 | 71.57 ± 0.66 | 85.23 ± 0.29 | 56.66 ± 1.27 |
|  | BWGNN | 5 | 71.44 ± 1.15 | 84.67 ± 1.67 | 56.00 ± 2.68 |
|  | PMP-cat + rating | 5 | 70.48 ± 0.46 | 84.24 ± 1.11 | 54.32 ± 3.25 |
|  | PMP-merge + rating | 5 | 71.60 ± 0.97 | 85.08 ± 0.44 | 55.54 ± 3.07 |
|  | BWGNN + rating | 5 | 70.56 ± 1.08 | 85.15 ± 0.58 | 54.88 ± 4.16 |
| | *FLAG cosine, 7-GNN mean (other graph)* | 25 each | 59.03 | 68.15 (best GCN 69.36) | n/a |
| | *FLAG + features, 7-GNN mean (other graph)* | 25 each | 67.06 | 79.02 (best PMP 85.97) | n/a |
| AmazonVideo | DGP reproduced | 5 | 65.16 ± 0.52 | 75.07 ± 0.50 | 32.33 ± 0.65 |
|  | PMP-cat | 5 | 64.88 ± 1.53 | 76.12 ± 0.19 | 34.61 ± 0.76 |
|  | PMP-merge | 5 | 64.39 ± 0.95 | 76.01 ± 0.43 | 32.98 ± 1.41 |
|  | BWGNN | 5 | 65.60 ± 0.55 | 75.71 ± 0.56 | 33.39 ± 0.57 |
|  | PMP-cat + rating | 5 | 65.14 ± 0.80 | 76.21 ± 0.33 | 34.61 ± 0.40 |
|  | PMP-merge + rating | 5 | 65.43 ± 0.45 | 75.76 ± 0.21 | 34.87 ± 0.51 |
|  | BWGNN + rating | 5 | 61.49 ± 1.17 | 74.44 ± 0.64 | 27.13 ± 2.13 |
| | *FLAG cosine, 7-GNN mean (other graph)* | 25 each | 66.25 | 81.35 (best PMP 85.23) | n/a |
| | *FLAG + features, 7-GNN mean (other graph)* | 25 each | 81.09 | 94.36 (best PMP 96.64) | n/a |
| Instagram | DGP reproduced | 5 | 52.75 ± 2.10 | 58.27 ± 2.64 | 12.46 ± 1.08 |
| | PMP-L1 | 5 | 51.90 ± 0.72 | 58.57 ± 1.14 | 13.65 ± 0.75 |
| | BWGNN-C1 | 5 | 51.88 ± 2.66 | 59.04 ± 0.68 | 14.01 ± 0.88 |
| | FLAG cosine, 7-GNN mean (same graph) | 25 each | 53.41 | 59.01 (best CARE-GNN 60.51) | n/a |
| | GNN baseline, 7-GNN mean (same graph) | 25 each | 50.96 | 53.02 (best BWGNN 54.69) | n/a |
| Reddit | DGP reproduced | 5 | 53.61 ± 1.01 | 62.26 ± 1.52 | 12.92 ± 0.81 |
| | PMP-L1 | 5 | 53.62 ± 2.77 | 64.32 ± 1.80 | 14.56 ± 0.94 |
| | BWGNN-C1 | 5 | 54.31 ± 1.58 | 65.82 ± 1.33 | 15.20 ± 0.74 |
| | FLAG cosine, 7-GNN mean (same graph) | 25 each | 53.66 | 62.25 (best GAT 64.78) | n/a |
| | GNN baseline, 7-GNN mean (same graph) | 25 each | 50.26 | 55.00 (best BWGNN 59.70) | n/a |

Instagram / Reddit rows are the earlier arms (PMP-L1, BWGNN-C1; 2026-11-14/15 runs).

## Paired tests against DGP reproduced (Holm over all 36 tests)

Δ = arm − DGP reproduced over paired seeds; CI = paired bootstrap 95% over test nodes; p = paired t over seeds.

| Dataset | Arm | Metric | Δ (seeds better) | 95% CI | p | Holm |
|---|---|---|---|---|---|---|
| YelpChi | PMP-cat | Macro-F1 | +10.02 (5/5) | [+8.99, +11.07] | 0.0003 | **0.0061** |
|  |  | AUROC | +6.96 (5/5) | [+6.11, +7.84] | 0.0002 | **0.0043** |
|  |  | AUPRC | +25.91 (5/5) | [+23.75, +27.99] | <0.0001 | **<0.0001** |
|  | PMP-merge | Macro-F1 | +9.81 (5/5) | [+8.76, +10.86] | 0.0003 | **0.0061** |
|  |  | AUROC | +6.86 (5/5) | [+6.05, +7.70] | 0.0001 | **0.0019** |
|  |  | AUPRC | +25.61 (5/5) | [+23.51, +27.58] | <0.0001 | **<0.0001** |
|  | BWGNN | Macro-F1 | +9.68 (5/5) | [+8.63, +10.71] | 0.0001 | **0.0017** |
|  |  | AUROC | +6.29 (5/5) | [+5.44, +7.14] | 0.0003 | **0.0060** |
|  |  | AUPRC | +24.96 (5/5) | [+22.88, +26.98] | <0.0001 | **0.0005** |
|  | PMP-cat + rating | Macro-F1 | +8.71 (5/5) | [+7.67, +9.78] | 0.0005 | **0.0105** |
|  |  | AUROC | +5.86 (5/5) | [+5.02, +6.77] | 0.0001 | **0.0035** |
|  |  | AUPRC | +23.27 (5/5) | [+21.17, +25.40] | 0.0001 | **0.0031** |
|  | PMP-merge + rating | Macro-F1 | +9.83 (5/5) | [+8.74, +10.89] | 0.0001 | **0.0034** |
|  |  | AUROC | +6.71 (5/5) | [+5.92, +7.55] | 0.0001 | **0.0019** |
|  |  | AUPRC | +24.49 (5/5) | [+22.42, +26.45] | <0.0001 | **0.0006** |
|  | BWGNN + rating | Macro-F1 | +8.80 (5/5) | [+7.61, +9.97] | 0.0008 | **0.0148** |
|  |  | AUROC | +6.77 (5/5) | [+5.99, +7.62] | <0.0001 | **0.0005** |
|  |  | AUPRC | +23.83 (5/5) | [+21.77, +25.74] | 0.0001 | **0.0028** |
| AmazonVideo | PMP-cat | Macro-F1 | −0.28 (3/5) | [−1.02, +0.40] | 0.7215 | 1.0000 |
|  |  | AUROC | +1.05 (5/5) | [+0.34, +1.79] | 0.0158 | 0.2058 |
|  |  | AUPRC | +2.28 (5/5) | [+0.99, +3.53] | 0.0039 | 0.0660 |
|  | PMP-merge | Macro-F1 | −0.78 (2/5) | [−1.42, −0.13] | 0.3092 | 1.0000 |
|  |  | AUROC | +0.94 (5/5) | [+0.19, +1.74] | 0.0493 | 0.5419 |
|  |  | AUPRC | +0.65 (4/5) | [−0.80, +1.98] | 0.4457 | 1.0000 |
|  | BWGNN | Macro-F1 | +0.44 (4/5) | [−0.26, +1.12] | 0.3333 | 1.0000 |
|  |  | AUROC | +0.63 (4/5) | [−0.16, +1.49] | 0.2300 | 1.0000 |
|  |  | AUPRC | +1.06 (5/5) | [−0.30, +2.48] | 0.0750 | 0.7501 |
|  | PMP-cat + rating | Macro-F1 | −0.02 (3/5) | [−0.66, +0.57] | 0.9712 | 1.0000 |
|  |  | AUROC | +1.14 (5/5) | [+0.43, +1.87] | 0.0218 | 0.2613 |
|  |  | AUPRC | +2.28 (5/5) | [+0.83, +3.71] | 0.0025 | **0.0446** |
|  | PMP-merge + rating | Macro-F1 | +0.27 (4/5) | [−0.43, +0.92] | 0.3112 | 1.0000 |
|  |  | AUROC | +0.69 (4/5) | [−0.08, +1.46] | 0.1091 | 0.9130 |
|  |  | AUPRC | +2.54 (5/5) | [+0.96, +4.05] | 0.0068 | 0.1095 |
|  | BWGNN + rating | Macro-F1 | −3.67 (0/5) | [−4.68, −2.63] | 0.0079 | 0.1184 |
|  |  | AUROC | −0.63 (0/5) | [−1.78, +0.49] | 0.1014 | 0.9130 |
|  |  | AUPRC | −5.20 (0/5) | [−7.09, −3.41] | 0.0094 | 0.1313 |

36 tests (6 arms × 3 metrics × 2 datasets), all arms with 5 seeds. Holm < 0.05 in bold. YelpChi: 18/18 significant. AmazonVideo: 1/18 (PMP-cat + rating, AUPRC). The test code was checked by reproducing the stored DGP comparison in `docs/RESULTS.md` exactly.

## Caveats

- DGP reproduced uses Qwen3-8B with K=2 and the arms use Gemma-2-9b-it with K=1, so a Δ is a pipeline difference, not
  the effect of the neighbour choice alone.
- Instagram and Reddit Exp1 runs (`predictions.csv`) are not on this instance or on HF `Manu2711/Our_Pipeline`, only
  their reports, so those datasets have no paired test. The means come from `2026-11-15-exp1-reddit-report.md`.
- The FLAG std is the spread across backbone means, and the FLAG runs vary only batch order and init on one split.
- Best FLAG is picked on test over 28–42 cells, which favours FLAG.
- Seeds vary the classifier only; the summaries and GNN embeddings of an arm are shared by its 5 seeds, so the seed
  spread understates the variance of the whole pipeline. The bootstrap CI over test nodes covers the test-sample part.

## Cost: tokens and time per framework

From `runs/compare/costs.json` (`experiments/gnn/collect_costs.py`, final run after all 60 seeds). Compute hours for **one
reported result**: GNN-swap arm and DGP = LLM summary generation + GNN + 5 training seeds (train + val/test
inference). Best FLAG = its text generation for the cell's sampler + the cell's 25 GNN runs. GNN-swap arm values are
the mean per arm: each arm's own summary requests and generated tokens, counted exactly. An arm's generation time is
its requests at the measured all-arm throughput (9.1 summaries/s on YelpChi, 8.4 on AmazonVideo). Training time is
the mean over all 6 arms of each dataset (5 seeds each, all on A100-80GB).

| Dataset | Framework | LLM · engine | Generation requests | Generated tokens | Classifier prompt tokens / node | Generation | GNN | Training + eval per seed | **Total, one result** |
|---|---|---|---|---|---|---|---|---|---|
| YelpChi | GNN-swap arm | Gemma-2-9B · HF | 99.5k | 1.56M | 268 | 3.02 h | 2.6 min | 1.41 h | **10.10 h** |
| | DGP reproduced | Qwen3-8B · HF | 222.3k | 8.72M | 792 | 5.88 h (est.) | – | 3.95 h* | **25.6 h** |
| | Best FLAG (*other graph*) | Gemma-2-9B · vLLM | 91.9k | 15.03M | no LLM classifier | 1.59 h | 2.03 h (25 runs, GPU) | 4.9 min per run | **3.61 h** |
| AmazonVideo | GNN-swap arm | Gemma-2-9B · HF | 65.3k | 1.03M | 222 | 2.15 h | 1.4 min | 1.21 h | **8.25 h** |
| | DGP reproduced | Qwen3-8B · HF | 155.6k | 5.46M | 782 | 4.10 h (measured) | – | 1.07 h | **9.43 h** |
| | Best FLAG (*other graph*) | Gemma-2-9B · vLLM | 12.5k | 1.21M | no LLM classifier | 0.13 h | 5.0 min (25 runs, CPU) | 0.2 min per run | **0.22 h** |
| Instagram | DGP reproduced | Qwen3-8B · HF | not recorded | not recorded | 135 | not recorded | – | 0.14 h | **≥ 0.68 h** |
| | Best FLAG | Gemma-2-9B · vLLM | 15.9k | 1.06M | no LLM classifier | 0.65 h | 0.23 h (25 runs, CPU) | 0.6 min per run | **0.89 h** |
| Reddit | DGP reproduced | Qwen3-8B · HF | not recorded | not recorded | 255 | not recorded | – | 0.65 h | **≥ 3.23 h** |
| | Best FLAG | Gemma-2-9B · vLLM | 36.8k | 3.74M | no LLM classifier | 0.46 h | 0.40 h (25 runs, CPU) | 1.0 min per run | **0.86 h** |

All six YelpChi arms together: 316.5k summary requests, 4.87M generated tokens, 9.62 GPU-h of generation, and 0.26 h of
GNN grids. AmazonVideo: 217.0k, 3.45M, 7.15 h, 0.14 h. *DGP YelpChi seeds often shared a GPU with another run
(DGP-Reproduce README), which inflates its per-seed time.

What it shows:
- **Against DGP:** a GNN-swap arm needs fewer than half of DGP's summary requests (K=1 against K=2), about 5–6× fewer
  generated tokens, and about 3× shorter classifier prompts (268 vs 792 on YelpChi, 222 vs 782 on AmazonVideo). The
  tokenizers differ, so the prompt figure is approximate. One AmazonVideo result costs 8.3 h against DGP's 9.4 h. On
  YelpChi it is 10.1 h against about 25.6 h, but DGP's YelpChi figure includes an estimated generation time and
  GPU-sharing.
- **Against FLAG:** FLAG is far cheaper in compute: 0.2–3.6 h per result, because its classifier is a small GNN with no
  LLM fine-tuning. It also generates text with vLLM, which is much faster per token than HF `generate`. FLAG produces
  the most tokens on YelpChi (15.0M), because it writes discriminative and residual text for every subgraph.
- The GNN step of the swap is negligible: 1–3 minutes per arm.

Caveats: token counts use each framework's own tokenizer. Generation input tokens are not recorded by any of the three.
The FLAG text-encoder step is not timed in its records. Several FLAG GNN runs ran on CPU, so totals are compute hours,
not GPU-hours only. The GNN-swap arms on Instagram/Reddit (2026-11-15) have no stored manifests here, so their cost is
not shown.
