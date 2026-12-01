# Phase 1 questions

Sources are in `docs/inventory/`. Each question gives a recommended default.

## A. Decisions that change the results

1. **Epoch rule was chosen after seeing test scores.** E19 scored the test set at every rule's epoch, and `auroc_es3` was picked from that table (`dgp_pipeline.md`, leakage risk 1; `DGP-Reproduce/results/sel/e19.md`). On YelpChi, DGP+ is therefore not an independent test of this rule, even though each run picks its epoch on validation only.
   Recommend: keep the rule, state this in the README as a limitation, and treat AmazonVideo and the three extension datasets as the clean test of it.

2. **AmazonVideo bar is not one arm.** 76.38 / 34.52 / 65.97 takes AUROC from G0, AUPRC from G1b and Macro-F1 from G2b (`dgp_experiments.md`). No single run gives these numbers, so a paired test against it is impossible, and it is optimistically picked.
   Recommend: bar = G0, 76.38 / 34.31 / 65.04, the arm DGP+ actually uses. Show the per-metric best as context only.

3. **YelpChi paper-rule number has two versions.** 78.38 / 31.05 / 61.76 is E16 `dgp_yelpchi`; 78.76 / 31.62 / 63.12 is E19 `sel_yelpchi` (`dgp_experiments.md`).
   Recommend: use E16 as the reproduction result, as your brief does, and note E19 as drift.

4. **"Unchanged" evidence is weaker than the brief says.** E2 is FLAG text and residual loss, E13 is the zero-shot prompt on Gemma only, E17 is random neighbours. Top-M, numeric summary and LoRA settings were never tested there; metapaths were not tested in these three, and MDK did not beat random neighbours in E17 (`dgp_experiments.md`).
   Recommend: keep those settings as "inherited from the reproduction, not validated", and correct the DESIGN.md table.

5. **No noise floor is recorded**, and your parity check depends on one. Nearest evidence: across 7 same-config seed-0 runs the spread is Macro-F1 0.92, AUROC 0.11, AUPRC 0.34 (`dgp_experiments.md`). Stored R0 seed 0 is 64.78 / 75.13 / 32.78 (Macro-F1 / AUROC / AUPRC).
   Recommend: use those three spreads as the parity tolerance.

## B. Running order

6. **Training before `Our_Pipeline` exists.** You asked me to start Phase 4 now. Step 1 ran on the DGP-Reproduce code. Step 2 can too: the working copy already has `selection_rules`. Rough cost is 13+ hours on 8 GPUs (20 runs, from Qwen 10-epoch runtimes; Gemma not measured, and those runs may have shared a GPU).
   Recommend: start step 2 on the DGP-Reproduce code now, then confirm the new code against it with the parity check. The alternative is waiting for Phases 2 and 3.

7. **DESIGN.md gate.** Your brief says no coding until it is approved. If you say yes to question 6, are the runs allowed before that approval?
   Recommend: yes for runs using existing code only; Phase 3 code still waits for approval.

## C. Extension datasets (Phase 4b)

8. **Graphs already exist; the brief says they don't.** Reddit, Instagram and Amazon Musical have processed graphs and configs (`caches_data.md`), with no summaries, trimming, prompts or runs. Reddit and Instagram have one relation each; Amazon has three.
   Recommend: reuse them, verify them against FLAG, and skip rebuilding. Phase 4b step 2 becomes a check.

9. **Amazon numeric features are off** in the existing DGP form, and FLAG's GNNs use a collapsed graph (`flag.md`). The FLAG comparison on `flag_feat` is therefore not fair.
   Recommend: keep numeric features off and compare only against FLAG's text results, with a note.

10. **Amazon instruments split check is incomplete.** Sizes and the source file checksum match FLAG, but element-wise equality is unverified (`flag.md`).
    Recommend: I verify it before any run. No input needed unless you object.

## D. Publishing

11. **Licence for `Our_Pipeline`?** DGP-Reproduce has no LICENSE file.
    Recommend: MIT, if you have no other preference.

12. **What must stay out of the public code** (`dgp_pipeline.md`): FLAG-derived prompts (not needed for G0), unlicensed `methods/` folders, and datasets. Reddit and Instagram must not be re-hosted; YelpChi comes from an unofficial mirror. The README warns the public Hugging Face FLAG copy contains four unlicensed `methods/` folders (`flag.md`). Gemma's licence was not checked here.
    Recommend: publish code and configs only, with instructions for fetching data. Do you want to deal with the Hugging Face copy?

## E. For information (no answer needed)

- `Our_Pipeline` uses torch 2.14.1+cu130. R0 used 2.14.0+cu130 and G0 used 2.14.1+cu132 (`dgp_experiments.md`), so past runs did not all share one stack either.
- Inconsistencies in the old docs, 11 in `dgp_pipeline.md` and 5 in `dgp_experiments.md`, do not block anything. For example, the E19 AmazonVideo seed 4 stop point is described differently across files.
- `Experiments` stays excluded (your instruction). No number so far has needed it.
