# DGP experiments inventory

Checked 2026-11-05, read-only. Paths are relative to `DGP-Reproduce/` unless they start with `Reports/rebuild/` (shortened below to `main` = `DGP-report-main.md`, `app` = `DGP-report-appendix.md`). All metrics are test set, percent, mean ± population std (ddof=0, README.md:330). In the table, the results file is under `results/aggregated/`.

## 1. Results table

Prompt tokens = `token_usage.mean_final_prompt_tokens` / `max_prompt_length` in the same file. Tokens are counted with each classifier's tokenizer (README.md:614-619). All rows are AmazonVideo except E16 and E19 YelpChi.

| Exp (report no.) | Arm | Config | Results file | Seeds | Macro-F1 | AUROC | AUPRC | Prompt tokens mean / max |
|---|---|---|---|---|---|---|---|---|
| (Sept. baseline) | DGP main config, torch 2.11 | `configs/experiments/dgp_amazon.yaml` | `dgp_amazonvideo_seed0.json` | 5 | 65.16 ± 0.52 | 75.07 ± 0.50 | 32.33 ± 0.65 | 781.5 / 1902 |
| R0 (from E8) | Reference on torch 2.14 | `configs/experiments/disc_resid/R0_baseline.yaml` | `dr_R0.json` | 5 | 64.74 ± 0.45 | 74.97 ± 0.51 | 32.37 ± 0.57 | 781.5 / 1902 |
| E1 | Parity, seed 0 | `configs/experiments/dgp_amazon.yaml (hash f12e6c750d)` | `parity_dgp.json` | 1 | 65.43 ± 0.00 | 75.15 ± 0.00 | 32.54 ± 0.00 | 781.5 / 1902 |
| E2 | B | `configs/experiments/ext/armB_disc_neighbors.yaml` | `ext_armB.json` | 5 | 65.55 ± 0.22 | 75.12 ± 0.28 | 33.04 ± 0.45 | 680.6 / 1742 |
| E2 | C | `configs/experiments/ext/armC_disc_target.yaml` | `ext_armC.json` | 5 | 65.23 ± 0.64 | 74.59 ± 0.38 | 31.80 ± 0.66 | 805.7 / 1938 |
| E2 | B+C | `configs/experiments/ext/armBC_disc_both.yaml` | `ext_armBC.json` | 5 | 65.63 ± 0.34 | 74.87 ± 0.26 | 33.32 ± 0.47 | 704.7 / 1768 |
| E2 | D (control) | `configs/experiments/ext/armD_resid_prompt.yaml` | `ext_armD.json` | 5 | 64.64 ± 0.94 | 75.10 ± 0.46 | 31.62 ± 0.48 | 799.3 / 1930 |
| E2 | armE1 | `configs/experiments/ext/armE1_resid_aux.yaml` | `ext_armE1.json` | 5 | 64.78 ± 1.61 | 74.97 ± 0.31 | 32.19 ± 0.37 | 781.5 / 1902 |
| E2 | armE2 | `configs/experiments/ext/armE2_disc_resid_aux.yaml` | `ext_armE2.json` | 5 | 64.06 ± 2.30 | 74.64 ± 0.54 | 31.72 ± 0.94 | 805.7 / 1938 |
| E3 | K=1 | `configs/experiments/ext/K1.yaml` | `ext_K1.json` | 5 | 65.02 ± 0.69 | 74.89 ± 0.20 | 32.40 ± 0.62 | 280.8 / 1251 |
| E3 | K=3 | `configs/experiments/ext/K3.yaml` | `ext_K3.json` | 5 | 65.38 ± 0.26 | 75.16 ± 0.40 | 32.32 ± 0.75 | 2357.6 / 3852 |
| E8 | R1 | `configs/experiments/disc_resid/R1_disc.yaml` | `dr_R1.json` | 5 | 64.79 ± 1.30 | 75.18 ± 0.56 | 32.42 ± 1.17 | 815.2 / 1981 |
| E8 | R1b | `configs/experiments/disc_resid/R1b_disc_nv.yaml` | `dr_R1b.json` | 5 | 65.33 ± 0.78 | 75.42 ± 0.58 | 32.41 ± 0.80 | 811.2 / 1981 |
| E8 | R2 | `configs/experiments/disc_resid/R2_disc_resid_aux.yaml` | `dr_R2.json` | 5 | 64.28 ± 2.60 | 75.23 ± 0.47 | 32.52 ± 0.96 | 815.2 / 1981 |
| E8 | R2b | `configs/experiments/disc_resid/R2b_disc_nv_resid_aux.yaml` | `dr_R2b.json` | 5 | 64.78 ± 1.44 | 75.24 ± 0.51 | 32.37 ± 0.79 | 811.2 / 1981 |
| E10 | F0 | `configs/experiments/flagarch/F0_baseline.yaml` | `fa_F0.json` | 5 | 65.10 ± 0.36 | 74.92 ± 0.49 | 32.28 ± 0.58 | 781.5 / 1902 |
| E11 (§22 Exp 1) | G0 | `configs/experiments/gemma_swap/G0.yaml` | `gs_G0.json` | 5 | 65.04 ± 1.01 | 76.38 ± 0.34 | 34.31 ± 1.00 | 540.0 / 1598 |
| E11 (§22 Exp 1) | G1 | `configs/experiments/gemma_swap/G1.yaml` | `gs_G1.json` | 5 | 65.65 ± 1.41 | 76.00 ± 0.27 | 34.30 ± 0.61 | 570.7 / 1637 |
| E11 (§22 Exp 1) | G1b | `configs/experiments/gemma_swap/G1b.yaml` | `gs_G1b.json` | 5 | 65.60 ± 1.60 | 75.82 ± 0.28 | 34.52 ± 0.38 | 567.1 / 1623 |
| E11 (§22 Exp 1) | G2 | `configs/experiments/gemma_swap/G2.yaml` | `gs_G2.json` | 5 | 65.43 ± 0.95 | 76.35 ± 0.58 | 34.20 ± 1.82 | 570.7 / 1637 |
| E11 (§22 Exp 1) | G2b | `configs/experiments/gemma_swap/G2b.yaml` | `gs_G2b.json` | 5 | 65.97 ± 0.83 | 75.98 ± 0.35 | 34.24 ± 0.38 | 567.1 / 1623 |
| E12 (§22 Exp 2) | S0 | `configs/experiments/zs_qwen/S0.yaml` | `zs_S0.json` | 5 | 65.68 ± 0.53 | 75.52 ± 0.14 | 32.76 ± 0.44 | 930.5 / 2051 |
| E12 (§22 Exp 2) | S1 | `configs/experiments/zs_qwen/S1.yaml` | `zs_S1.json` | 5 | 65.75 ± 0.42 | 75.44 ± 0.67 | 33.02 ± 0.72 | 969.2 / 2135 |
| E12 (§22 Exp 2) | S1b | `configs/experiments/zs_qwen/S1b.yaml` | `zs_S1b.json` | 5 | 65.28 ± 0.47 | 75.68 ± 0.12 | 32.72 ± 0.55 | 965.3 / 2135 |
| E12 (§22 Exp 2) | S2 | `configs/experiments/zs_qwen/S2.yaml` | `zs_S2.json` | 5 | 65.07 ± 1.54 | 75.49 ± 0.28 | 33.10 ± 0.83 | 969.2 / 2135 |
| E12 (§22 Exp 2) | S2b | `configs/experiments/zs_qwen/S2b.yaml` | `zs_S2b.json` | 5 | 65.14 ± 1.03 | 75.68 ± 0.15 | 32.95 ± 0.51 | 965.3 / 2135 |
| E12 | par_R0, seed 0 | `configs/experiments/zs_qwen/P_R0_parity.yaml` | `par_R0.json` | 1 | 65.37 ± 0.00 | 75.09 ± 0.00 | 32.83 ± 0.00 | 781.5 / 1902 |
| E13 (§22 Exp 3) | GS0 | `configs/experiments/zs_gemma/GS0.yaml` | `zs_GS0.json` | 5 | 65.30 ± 0.72 | 75.37 ± 0.34 | 32.92 ± 1.40 | 706.0 / 1764 |
| E13 (§22 Exp 3) | GS1 | `configs/experiments/zs_gemma/GS1.yaml` | `zs_GS1.json` | 5 | 64.91 ± 1.42 | 75.04 ± 0.39 | 32.30 ± 1.14 | 745.7 / 1812 |
| E13 (§22 Exp 3) | GS1b | `configs/experiments/zs_gemma/GS1b.yaml` | `zs_GS1b.json` | 5 | 65.38 ± 1.01 | 75.34 ± 0.32 | 33.12 ± 0.70 | 742.1 / 1798 |
| E13 (§22 Exp 3) | GS2 | `configs/experiments/zs_gemma/GS2.yaml` | `zs_GS2.json` | 5 | 64.24 ± 1.21 | 75.13 ± 0.72 | 31.92 ± 0.82 | 745.7 / 1812 |
| E13 (§22 Exp 3) | GS2b | `configs/experiments/zs_gemma/GS2b.yaml` | `zs_GS2b.json` | 5 | 64.64 ± 0.40 | 75.01 ± 0.49 | 32.24 ± 0.68 | 742.1 / 1798 |
| E14 (§22 Exp 4) | X0 | `configs/experiments/gemma_swap/X0.yaml` | `gs_X0.json` | 5 | 65.30 ± 0.51 | 75.37 ± 0.35 | 32.86 ± 0.37 | 521.4 / 1585 |
| E14 | par2_R0, seed 0 | `configs/experiments/disc_resid/R0_baseline.yaml (hash a1e63bf98c)` | `par2_R0.json` | 1 | 65.29 ± 0.00 | 75.10 ± 0.00 | 32.59 ± 0.00 | 781.5 / 1902 |
| E15 | T0 | `configs/experiments/controls/T0_llm_target_only.yaml` | `ctl_T0.json` | 5 | 63.35 ± 2.84 | 73.29 ± 0.36 | 30.54 ± 0.60 | 121.3 / 1034 |
| E16 | DGP YelpChi | `configs/experiments/dgp_yelp.yaml` | `dgp_yelpchi.json` | 5 | 61.76 ± 1.86 | 78.38 ± 0.88 | 31.05 ± 1.31 | 792.1 / 1845 |
| E17 | w/o MDK | `configs/experiments/controls/A1_without_mdk.yaml` | `ctl_noMDK.json` | 5 | 65.28 ± 0.80 | 74.61 ± 0.54 | 32.51 ± 0.61 | 762.4 / 1845 |
| E18 (§22 Exp 4) | QG0 | `configs/experiments/gemma_swap/QG0.yaml` | `gs_QG0.json` | 5 | 64.70 ± 1.35 | 76.18 ± 0.34 | 33.74 ± 0.44 | 798.7 / 1918 |
| E19 (§23) | YelpChi, loss_es2 only | `configs/experiments/sel/S1_yelp.yaml` | `sel_yelpchi.json` | 5 | 63.12 ± 0.38 | 78.76 ± 0.35 | 31.62 ± 0.46 | 792.1 / 1845 |
| E19 (§23) | AmazonVideo seed 0, loss_es2 | `configs/experiments/sel/S1_amazon.yaml` | `sel_amazonvideo.json` | 1 | 65.38 ± 0.00 | 75.04 ± 0.00 | 32.54 ± 0.00 | 781.5 / 1902 |

Rows that are not in `results/aggregated/`:

| Exp | Arm | Config | Results file | Macro-F1 | AUROC | AUPRC | Prompt tokens |
|---|---|---|---|---|---|---|---|
| E19 | YelpChi `auroc_all` (kept 7, 4, 5, 4, 4) | `configs/experiments/sel/S1_yelp.yaml` | `results/sel/e19.md:10` | 67.30 ± 2.97 | 82.00 ± 2.35 | 44.58 ± 5.49 | 792.1 / 1845 (same prompts as `sel_yelpchi.json`) |
| E19 | YelpChi `auroc_es2` (kept 4, 4, 1, 4, 4) | same | `results/sel/e19.md:11` | 65.29 ± 5.73 | 81.72 ± 2.48 | 41.82 ± 8.49 | same |
| E19 | YelpChi `auroc_es3` (kept 7, 4, 5, 4, 4) | same | `results/sel/e19.md:12` | 67.30 ± 2.97 | 82.00 ± 2.35 | 44.58 ± 5.49 | same |
| E15 | MLP AmazonVideo | no yaml found under `configs/` | `results/raw/mlp_amazonvideo_seed{0..4}_3cc7104faa/metrics.json` (computed here; README.md:344) | 59.83 ± 0.50 | 68.33 ± 0.51 | 25.11 ± 1.09 | n/a |
| E16 | MLP YelpChi | no yaml found under `configs/` | `results/raw/mlp_yelpchi_seed{0..4}_514f5bb03c/metrics.json` (computed here; README.md:351) | 63.64 ± 0.43 | 74.66 ± 0.71 | 33.67 ± 1.01 | n/a |

Experiments with no classifier metrics:

| Exp | What | Where (per README) |
|---|---|---|
| E4 | LLM-free neighbour analysis | `analysis/out/neighbor_analysis.{json,csv}` (README.md:423); not opened |
| E5 | DGP vs FLAG-MD operator check | `analysis/MDK_COMPARISON.md` (README.md:470); not opened |
| E6 | dr pilots, 200 reviews | `prompts/dgp/PROVENANCE_DR.md` (README.md:477-478); not opened |
| E7 | dr text generation and diagnostics | `results/disc_resid/text_diagnostics.md` (README.md:500); not opened |
| E9 | Neighbours at K = 1, 2, 3 vs K = 3 | `analysis/out/neighbors_k123/` (README.md:510-512); not opened |
| E10 F1 | All 5 runs failed: 4,143 tokens over `max_seq_len` 4,096 | `configs/experiments/flagarch/F1_disc.yaml`; README.md:540; no aggregate exists |
| E20 | YelpChi lr sweep, dropped before start | `configs/experiments/sel/S2Y_lr1e5.yaml`, `S2Y_lr3e5.yaml`; README.md:669 |

Notes:
- `aggregated/sel_yelpchi.json` and `sel_amazonvideo.json` hold the paper rule only. The 82.00 result exists in `results/sel/e19.md`, `results/sel/e19.json` and each run's `selection` block (`results/raw/sel_yelpchi_seed*/metrics.json`).
- `sel_amazonvideo.json` has `seeds: [0]`.
- YelpChi MLP: README.md:354-356 explains why `results/tables/` shows 74.58 / 33.58 instead of the training-time 74.66 / 33.67.

## 2. E-number mapping (report vs README)

The README has no numbered E1–E10 list. It uses arm names and section numbers; the report (`main:215-236`) numbers experiments.

| Report | README location | Run prefix |
|---|---|---|
| E1 | §17, "the parity run" (README.md:441-442); D8 (README.md:789) | `parity_dgp` |
| E2 | §17 arms B, C, B+C, D, E1, E2 (README.md:378-387) | `ext_arm*` |
| E3 | §17 arms K1, K3 | `ext_K1`, `ext_K3` |
| E4 | §17 neighbour analysis (README.md:423) | none |
| E5 | §18 | none |
| E6, E7, E8 | §19 | `dr_*` |
| E9 | §20 | none |
| E10 | §21 | `fa_F0` |
| E11, E12, E13 | §22 Exp 1, 2, 3 (cells G, S, GS) | `gs_G*`, `zs_S*`, `zs_GS*` |
| E14 | §22 Exp 4, X0 (README.md:657-658) | `gs_X0`, `par2_R0` |
| E15 | §13 `ctl_T0` | `ctl_T0` |
| E16 | §11, §16 YelpReviews (README.md:350) | `dgp_yelpchi`, `mlp_yelpchi` |
| E17 | §14 w/o MDK | `ctl_noMDK` |
| E18 | §22 Exp 4, QG0 (README.md:657-658) | `gs_QG0` |
| E19 | §23, stage S1 | `sel_*` |
| E20 | §23, stage S2-Y, dropped | none |

Name collisions:
- README arms E1 and E2 (README.md:386-387, 418) are both inside report E2. They are not report E1 or E2. `results/stats/all_comparisons.md:21-26` calls them "arm E1" and "arm E2" under heading E2.
- Stage S1 of the search (README.md:668) is not zero-shot arm S1 (`zs_S1`).
- R0 is `dr_R0`, not the September baseline. E2 and E3 compare against September (`results/stats/all_comparisons.md:9-37`).

## 3. Claim checks

**E3: prompt tokens 782 → 281, AUROC −0.18, not significant (K=1 vs K=2): VERIFIED**
- Tokens 781.5 → 280.8: `results/aggregated/dgp_amazonvideo_seed0.json`, `ext_K1.json`; README.md:394-395.
- AUROC −0.18 (2/5 seeds), p 0.3734, Holm 1.0000, CI [−0.68, +0.32]: `results/stats/all_comparisons.md:33`.
- Caveat: K=2 here is the September baseline on another stack (`main:2287`, D2).

**E11: Gemma prompts 31% shorter; AUPRC +1.68 to +2.10, AUROC +0.40 to +1.41 in all 5 arms: VERIFIED, with limits**
- 540.0 vs 781.5 tokens is 30.9% for G0 only (`gs_G0.json`, `dr_R0.json`; `main:1111`). G1 and G1b are 30.0% and 30.1% (computed from aggregates).
- Ranges match `results/gemma_swap/exp1.md:9-13`, README.md:580-581.
- G1b's AUROC CI includes 0, [−0.28, +1.08] (`exp1.md:11`). G2's AUPRC gain is 4/5 seeds (`exp1.md:12`).
- Seed-level: only G0 AUROC, G1b AUPRC and G2b AUPRC survive family Holm; none survives global Holm (`results/stats/all_comparisons.md:69,76,82`; README.md:757).
- Token counts use different tokenizers, so 31% mixes text and tokenizer. Same Gemma text in Qwen tokens is 521 (README.md:644); Qwen text in Gemma tokens is 798.7 (`gs_QG0.json`).

**E19 YelpChi: AUROC +3.24, AUPRC +12.96, Macro-F1 +4.18; p 0.009–0.049, none surviving Holm; AUPRC std 0.46 → 5.49: VERIFIED**
- `results/sel/e19.md:17`: Macro-F1 p 0.037, AUROC p 0.049, AUPRC p 0.009; family Holm 0.260, 0.260, 0.079.
- Global Holm 1.0000, 1.0000, 0.8967: `results/stats/all_comparisons.md:183-185`.
- Std: `results/sel/e19.md:9-10`.
- The p range applies to `auroc_all` and `auroc_es3`. `auroc_es2` has p 0.072–0.472 (`e19.md:18`).

**E2, E13, E17: alternatives did not beat MDK ranking, top-M=4, metapaths, numeric summary, original short prompt, LoRA settings: CONTRADICTED as stated**

What each is:
- E2: FLAG's discriminative and residual text plus residual loss inside DGP (`main:312`, README.md:378-387).
- E13: structured zero-shot classification prompt with Gemma, vs the original prompt (`main:1223-1239`).
- E17: w/o MDK ablation, M = 4 random neighbours (`main:1750`, README.md:290-291).

| Claimed item | Tested in E2/E13/E17? | Finding | Verdict |
|---|---|---|---|
| MDK ranking | E17 | R0 − noMDK −0.53 / +0.36 / −0.14 (F1 / AUROC / AUPRC); p 0.27, 0.07, 0.18 (`results/stats/all_comparisons.md:164-166`). Random has higher mean F1 and AUPRC. It did not significantly beat MDK, and MDK did not beat random. | Partly verified; a null, not an MDK win |
| Top-M = 4 | No; E17 keeps M = 4 | M sweep not run (README.md:670) | NOT FOUND |
| Metapaths | No; only E3 varies depth K | No ablation of metapaths in `results/raw/` | NOT FOUND |
| Numeric summary | No | w/o NumSumm not run on GPU (README.md:288, 804; `main:205`). Config exists: `configs/experiments/ablations/without_numeric_summarization.yaml`; no run folder. | NOT FOUND |
| Original short prompt | E13 | Original beats zero-shot with Gemma: AUPRC −1.39 to −2.29 (`results/gemma_swap/exp3.md:9-13`). Original is shorter, 540 vs 706 tokens (`gs_G0.json`, `zs_GS0.json`). | VERIFIED for Gemma only; E12 shows no measurable harm for Qwen (README.md:584) |
| LoRA settings | No | Rank × lr grid not run (README.md:670); E11 kept the same settings (`main:1041`) | NOT FOUND |

E2 also has means above baseline: arm B+C AUPRC +0.99 (5/5, p 0.0048, Holm family 0.0859) and arm B +0.71 (`results/stats/all_comparisons.md:11,17`). They do not survive Holm, against a different-stack baseline.

**E13: negative model × prompt interaction: VERIFIED**
- AUPRC negative on 25 of 25 paired seeds: `results/gemma_swap/exp3.md:40-44`; README.md:587; `main:1300`.
- AUROC 24 of 25 negative (arm 1b has 1/5 positive). Macro-F1 mean negative in every arm, but 6 of 25 seeds positive (`exp3.md:40-44`).
- No significance test for the interaction appears in E13's section of `results/stats/all_comparisons.md:104-122`.

**AmazonVideo bar 76.38 / 34.52 / 65.97: numbers VERIFIED, "one arm" CONTRADICTED**

It is a per-metric best across three arms:
| Metric | Value | Arm | That arm's other metrics (AUROC / AUPRC / Macro-F1) | File |
|---|---|---|---|---|
| AUROC | 76.38 | G0 | 76.38 / 34.31 / 65.04 | `gs_G0.json`; README.md:629 |
| AUPRC | 34.52 | G1b | 75.82 / 34.52 / 65.60 | `gs_G1b.json` |
| Macro-F1 | 65.97 | G2b | 75.98 / 34.24 / 65.97 | `gs_G2b.json` |

`main:2247-2248` names the same three arms separately. Each is the maximum over all aggregates in section 1. No single arm reaches all three.

**YelpChi bar 82.00 / 44.58 / 67.30: VERIFIED**
- `results/sel/e19.md:10` (`auroc_all`), Qwen3-8B per `e19.md:3`. Recomputed from `results/raw/sel_yelpchi_seed*/metrics.json`: same means and stds.
- It is a recorded deviation, not the reproduction result (README.md:352, 700-701, 734; D14 at README.md:795).
- Seed 0 is worse than the paper rule: AUROC 77.90 vs 78.77 (`app:816`).

**YelpChi paper-rule 78.38 / 31.05 / 61.76 vs 78.76 / 31.62 / 63.12: both VERIFIED, two different runs**

| | E16 `dgp_yelpchi` | E19 `sel_yelpchi` |
|---|---|---|
| Metrics | 78.38 / 31.05 / 61.76 | 78.76 / 31.62 / 63.12 |
| File | `results/aggregated/dgp_yelpchi.json`; `results/tables/main_results.md:6` | `results/aggregated/sel_yelpchi.json`; `results/sel/e19.md:9` |
| Config | `configs/experiments/dgp_yelp.yaml`, hash dc86f96483 | `configs/experiments/sel/S1_yelp.yaml`, hash c05d587d83 |
| Kept epochs | 3, 1, 2, 3, 2 (`e19.md:25-29`) | 3, 2, 2, 3, 2 |
| Commit | 23e2e4b (seed 0 manifest) | 936069f (seed 0 manifest) |
| Stack | torch 2.14.1+cu130 (seed 0 manifest) | same |

- README.md:730-731 and `e19.md:31` report drift of +0.38 AUROC, +0.57 AUPRC. Neither gives Macro-F1 drift, which is +1.36 (63.12 − 61.76); seed 1 moved 58.45 → 62.94 (`results/raw/dgp_yelpchi_seed1_*/metrics.json`, `sel_yelpchi_seed1_*/metrics.json`).
- The published table uses E16 (`results/tables/main_results.md:6`). README.md:734 says "paper-rule numbers remain the reproduction result" without saying which run.
- Cause of the seed 1 epoch change: not stated in any file opened.

**E19 AmazonVideo, one seed finished and every rule kept epoch 2: VERIFIED for seed 0 only**

| Raw folder | Contents | State |
|---|---|---|
| `sel_amazonvideo_seed0_fe71119705` | `metrics.json`, `predictions.csv`, `predictions_epoch2.csv`, manifest, log | Finished; all rules epoch 2; 65.38 / 75.04 / 32.54 (`results/sel/e19.md:37-40`) |
| `sel_amazonvideo_seed1_fe71119705` | `training_log.jsonl` (10 epochs), `predictions_epoch1.csv`; no `metrics.json` | Killed in the second test pass (`results/sel/status.jsonl:29-30`) |
| `sel_amazonvideo_seed4_fe71119705` | `training_log.jsonl` only, 2 epochs | Ran 04:07:59 → 05:15:38Z, then interrupted (`status.jsonl:26-27`) |

- Seed 1 rules disagree: paper rule epoch 2, AUROC rules epoch 1 (`e19.md:45`, `app:822-823`; val AUROC 77.76 vs 77.69 in its `training_log.jsonl`). "Every rule" holds only because seed 1 has no paired result.
- CONTRADICTED detail on seed 4: its log has 2 completed epochs. README.md:711,733 says stopped "in epoch 1"; `e19.md:3` says seeds 2-4 were not run; `status.jsonl:28` and `main:1964` say cancelled or stopped at start.

**Noise floor / parity tolerance: NOT FOUND as a recorded value**

A search for "noise floor" and "tolerance" finds no stack-parity threshold. The only tolerance rule compares with the paper: MATCH / CLOSE (2 pp) / DEVIATES (`scripts/compare_with_paper.py:5-8`). Nearest statements:
- "Run-to-run noise is about half a point of Macro-F1" (`main:168`).
- "up to 0.58 pp Macro-F1 and about 0.1 pp AUROC/AUPRC"; below about one point not to be read as effects (`main:2240-2242`).
- Par_R0 Δ +0.58 / −0.04 / +0.05 (`results/gemma_swap/exp2.md:28`); par2_R0 Δ +0.51 / −0.03 / −0.19 (`results/gemma_swap/exp4.md:38-40`).

Stored R0 seed 0: `results/raw/dr_R0_seed0_a1e63bf98c/metrics.json`: Macro-F1 64.7835, AUROC 75.1323, AUPRC 32.7763, best epoch 2, threshold 0.3.

All stored same-configuration AmazonVideo seed-0 runs (Δ vs R0 computed here; stack from each `run_manifest.json`):

| Run folder under `results/raw/` | Stack | Threshold | Macro-F1 | AUROC | AUPRC | Δ vs R0 |
|---|---|---|---|---|---|---|
| `dr_R0_seed0_a1e63bf98c` | torch 2.14.0+cu130 | 0.30 | 64.7835 | 75.1323 | 32.7763 | — |
| `dgp_amazonvideo_seed0_seed0_f12e6c750d` | 2.11.0+cu128, transformers 5.17.0 | 0.20 | 65.7031 | 75.1267 | 32.7843 | +0.92 / −0.01 / +0.01 |
| `parity_dgp_seed0_f12e6c750d` | 2.14.0+cu130 | 0.30 | 65.4258 | 75.1470 | 32.5376 | +0.64 / +0.01 / −0.24 |
| `fa_F0_seed0_656d5a2caf` | 2.11.0+cu128, transformers 5.19.0 | 0.25 | 65.6546 | 75.1179 | 32.8798 | +0.87 / −0.01 / +0.10 |
| `par_R0_seed0_4e4a94de3a` | 2.14.1+cu132 | 0.30 | 65.3679 | 75.0925 | 32.8253 | +0.58 / −0.04 / +0.05 |
| `par2_R0_seed0_a1e63bf98c` | 2.14.1+cu130 | 0.20 | 65.2944 | 75.1042 | 32.5875 | +0.51 / −0.03 / −0.19 |
| `sel_amazonvideo_seed0_fe71119705` | 2.14.1+cu130 | 0.25 | 65.3838 | 75.0354 | 32.5396 | +0.60 / −0.10 / −0.24 |

- Ranges across these 7 runs: Macro-F1 0.92, AUROC 0.11, AUPRC 0.34.
- E1 (parity − September): −0.28 / +0.02 / −0.25 (`app:338-339`; `main:217`).
- CONTRADICTED: `main:2240` "up to 0.58" and "about 0.1 pp AUROC/AUPRC" understates seed-level spread. Its "+0.36" for F0 (`main:168`) is a 5-seed mean vs R0 (`results/stats/all_comparisons.md:60`); seed 0 alone is +0.87.
- CONTRADICTED: "on this stack" (`main:2240`) and "same stack" (`main:925`). All five `fa_F0` manifests record torch 2.11.0+cu128; R0 used 2.14.0+cu130; par_R0 used 2.14.1+cu132 (also `configs/experiments/zs_qwen/P_R0_parity.yaml:1-2`).
- dr_R0 seed 0 has the lowest Macro-F1 of the seven runs, so every Δ vs R0 is positive on that metric.

**Epoch rule: `auroc_es3` and `auroc_all` give the same YelpChi numbers: VERIFIED**
- Same epochs and metrics: `results/sel/e19.md:10,12,17,19`; `results/stats/all_comparisons.md:183-185,189-191`; `main:2068`; `app:816-820`.
- Per-seed test metrics in `results/raw/sel_yelpchi_seed*/metrics.json` compare exactly equal.
- `auroc_es2` differs: seed 2 keeps epoch 1 (`e19.md:11`, `app:818`).

## 4. Minor discrepancy

- Seed 4 best-val-AUROC test AUROC is 84.1253 in `results/raw/sel_yelpchi_seed4_c05d587d83/metrics.json`, which rounds to 84.13 (`app:820`). README.md:727 and `main:2071` print 84.12.
