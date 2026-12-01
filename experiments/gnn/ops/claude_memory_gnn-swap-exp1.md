---
name: gnn-swap-exp1
description: "Our_Pipeline GNN-swap experiment (PMP/BWGNN neighbour selection): status, user decisions, data sources"
metadata:
  node_type: memory
  type: project
  originSessionId: e3170edf-4a06-4d67-bcaa-29f0b43351e0
  modified: 2026-11-19T23:34:20.442Z
---

Experiment 1 in /workspace/Our_Pipeline/experiments/gnn: Ours K=1 with diffusion neighbour selection replaced by cosine
on PMP / BWGNN embeddings. Instagram + Reddit done 2026-11-14/15 (no gain). Extension (2026-11-19): YelpChi + AmazonVideo,
12 arms = PMP-cat, PMP-merge, BWGNN-merge × (DeBERTa, DeBERTa + z-scored rating `_num`). Staged: report these first, then
ask about Amazon Instruments (`amazon_musical`). Decisions X1–X9 in experiments/gnn/2026-11-14-exp1-decisions.md.

Back up to HF dataset repo Manu2711/Our_Pipeline with **no checkpoints**. Repo names have no "d" (FLAG_Reproduce, DGP_Reproduce).

**Why:** user wants all 5 datasets covered with both GNNs. **How to apply:** keep the one-change design (G4) and the
validation-AUROC variant rule (G1/BW4); log new decisions in the decisions file. After all 60 seeds finish, follow step 4 of
RESUME_HERE.md (compare_baselines.py vs DGP/FLAG only, report, HF push), then ask about stage 2.


2026-11-20: the user asked to also compare against DGP reproduced and FLAG reproduced. This reverses decision E4 and is logged as X10.
`experiments/gnn/compare_baselines.py` does the comparison (DGP runs in runs/dgp_reference/raw, FLAG JSONs in work/flag_reference).
The user wrote "DGP_Reproduced"/"FLAG_Reproduced", but the real repos have no "d".
2026-11-20 (X11): the user said "do not compare with original Our_Pipeline results". The dashboard and the DGP/FLAG report now use DGP reproduced
as the reference (FLAG = context only) and leave out Ours K=1. **How to apply:** don't put Ours K=1 deltas back on the dashboard or in
reports unless the user asks. Confirmed by the user 2026-11-20 (X12): never compare with our own pipeline, because only DGP and FLAG are published methods. X8 is dropped.
2026-11-20 (X13, X14): the user wants FLAG compared as the **best FLAG cell per dataset** (best over variant × sampler × backbone),
and a **tokens + time** comparison per framework in the final report and on the dashboard (collect_costs.py → costs.json).

**Status 2026-11-20:** all 60 seeds done (X15), final report `experiments/gnn/2026-11-20-exp1-vs-dgp-flag.md`, pushed to HF
(commit 8e47b78, no checkpoints). Next: user decides on stage 2 (Amazon Instruments).

**Stage 2 (user, 2026-11-20):** run Amazon Instruments (`amazon_musical`) with the same 6 arms on a DIFFERENT instance.
Steps and rules are in the repo's CLAUDE.md ("Current task"). `_num` arms use the 25 CARE-GNN Amazon.mat features.

**2026-11-28 (X18):** repo restructured: single package `our_pipeline/` at the repo root (GNN encoders in
`our_pipeline/gnn/`), legacy code deleted, stage-1 LoRA adapters moved to HF only. The user said: don't start or resume
anything (queues, training, grids) unless they ask. See [[no-runs-without-ask]].
