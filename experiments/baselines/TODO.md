# Baselines to-do list

## User-run (outside this instance)

- [x] **DGP Reddit generation cost (gap 1), on an 80 GB GPU** — pilot done 2026-11-30 06:14 UTC on A100-80GB (B40, B43): 2.36 GPU-h estimated, `runs/dgp_gen_pilot/reddit/pilot.json` on HF; `collect_costs.py` now reads it (B66); `count_prompt_tokens.py dgp` for the Reddit metapath tokens is still open (needs DGP code + Qwen3-8B, deleted in B51).
  On A100-40GB the pilot ran out of GPU memory at DGP's batch size of 16 (after 320 of 500 node summaries, `logs/phase2/dgp_gen_pilot_reddit.log`).
  Per the rules, don't shrink the batch.
  1. Set up Our_Pipeline (see `CLAUDE.md`, "Setting up the new instance").
     Also fetch `references/dgp_reproduce/` (DGP code) and Qwen3-8B (`Qwen/Qwen3-8B`, revision `b968826d`, 16 GB).
     Also fetch DeBERTa (revision `8ccc9b6f…`), `data/processed/reddit/` and `runs/dgp_reference/raw/repro_reddit_seed0_e9acb52042/`.
  2. `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/baselines/dgp_gen_pilot.py --dataset reddit`
     The script asserts the config and the graph counts against the reference run.
     It writes `experiments/baselines/runs/dgp_gen_pilot/reddit/pilot.json`.
  3. Record the GPU (A100-80GB matches DGP's original setting; no 0.52 calibration needed if it's the same GPU).
  4. Then run `count_prompt_tokens.py dgp` (it fills the Reddit metapath tokens from the pilot) and `collect_costs.py`.
     Upload `runs/dgp_gen_pilot/reddit/pilot.json` (not the `cache/` folder) to HF under `experiments/baselines/`.

## Ours prompt-token counts (B67; paused 2026-12-01 14:10 UTC, resume first)

- [x] Amazon Instruments Part A + Part B; YelpChi/AmazonVideo Part B split by arm (`costs/prompt_tokens_ours_extra.json`, `costs/prompt_tokens_ours_classifier.json`; these hold Amazon Instruments / YelpChi / AmazonVideo only, Instagram and Reddit listed as missing).
- [x] Instagram (both arms) regenerated: GNN embeddings, trims, node + meta-path summaries, prompts.
- [x] (superseded 2026-12-02, B68: the old instance's stores were lost; Instagram + Reddit regenerated from scratch, queues `queue_regen2_{ig,rd}`) **Resume the Reddit summaries** (43/72 jobs done; Reddit nodes 11,376 / 13,853, meta-paths not started; ≈ 45 min on 2 GPUs). Same command; finished jobs are skipped via `done/` markers:
  `cd Our_Pipeline && HF_HUB_OFFLINE=1 nohup .venv/bin/python scripts/run_queue.py experiments/gnn/configs/instagram_pmp_l1.yaml experiments/gnn/configs/instagram_bwgnn_c1.yaml experiments/gnn/configs/reddit_pmp_l1.yaml experiments/gnn/configs/reddit_bwgnn_c1.yaml --gpus 0 1 --only summaries --out experiments/gnn/runs/queue_regen_ig_rd >> experiments/gnn/runs/logs/queue_regen_ig_rd.log 2>&1 &`
  Check first that `experiments/gnn/runs/embeddings/{instagram,reddit}_{pmp_l1,bwgnn_c1}/embeddings.npy` and `runs/cache/` survived the stop (they are not on HF). To stop it: kill the PIDs from `ps`, never `pkill -f` / `pgrep -f` with a pattern that is also in your own command (it killed the shell again on 2026-12-01).
- [x] (done 2026-12-02 00:12 UTC, B68; merged files + `*.ig_rd_20261202.json` / `*.partial_20261201.json`) Then recount everything: move the two JSONs aside (the scripts refuse to overwrite), e.g. to `costs/prompt_tokens_ours_{extra,classifier}.partial_20261201.json`, and run on CPU:
  `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python experiments/baselines/count_prompt_tokens_ours_extra.py ours` and
  `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python experiments/baselines/count_prompt_tokens_ours_classifier.py` (≈ 5 min).
  Instagram/Reddit have no run manifests on this instance, so their Part B `manifest_check` will say so; label them "regenerated run".
- [ ] Add the numbers to `COSTS.md` / `RESULTS.md` (per-arm classifier figures replace the single 268 / 222), push to HF.

## Pending on this instance

- [x] **Phase 5 finished 2026-11-30 06:27 UTC (46/46 jobs, B38), backed up to HF (commit 12720a05)**: queue `experiments/gnn/runs/queue_stage2_80gb`, log `experiments/gnn/runs/logs/queue_stage2_80gb.log`, dashboard on port 10100. The DGP Reddit pilot was started early on the idle GPU 1 at 2026-11-30 06:04 UTC (B40; log `logs/phase5/dgp_pilot_reddit_80gb.log`). Then do steps 4–5 below and the Reddit steps 3–4 above.

- [x] **Phase 5 moved to the user's 80 GB instance (B36, B37); done there (B38).** Done here: DeBERTa cache, GNN encoders, arm configs (B35). Not done: node/metapath summaries, 5 training seeds × 2 arms. Steps are in the section "Phase 5 on the 80 GB instance" below.
- [x] Phase 6 compiled 2026-12-01 (B66): `RESULTS.md` / `results.json` via `compile_results.py`.
- [x] Phase 4 GraphGPT **cancelled** (B34): ≈ 450+ GPU-h (stage 1 graph matching alone ≈ 350) against the 1-day budget. Cells stay empty with that footnote.
- [x] Phase 3 InstructGLM **cancelled** (B33): ≥ 670 GPU-h even with classification prompts only, against a 1-day (96 GPU-h) budget. Cells stay empty with that footnote.
- [x] Phase 2 done 2026-11-29 (B30): 4 FLAG cells in `PHASE2_REPORT.md`, costs in `COSTS.md`, backed up to HF.
  Then merge the shards, run `encode_llm_text`, run 4 cells × 25 GNN runs, run `flag_rescore.py` and write the report.

## Graph-LLM extras (LLaGA, GraphAdapter, GraphText; started 2026-11-30, B42–B50)

Budget 48 GPU-h on 2 × A100-80GB (43 usable); **deadline ≈ 06:00 UTC 2026-12-01** (1 day from the task start, B53). Plan: `PLAN_GRAPH_LLM_EXTRAS.md`. Outputs `runs/{llaga,graphadapter,graphtext}/<dataset>/seed<s>/`.

- [ ] **After the LLaGA queue ends: delete Vicuna-7B-v1.5-16k from the HF cache (B51)**, before GraphAdapter's big datasets.
- [x] **LLaGA** 25/25 done 11:52 UTC 2026-11-30 (B49, B55 NaN re-score, B56 host crash). Still to do: `LLAGA_REPORT.md`, costs, HF backup of runs (done 22:45 UTC).
- [ ] **GraphAdapter** (user, B50): Llama-2-13B (downloading; Qwen3-8B deleted for disk, B51), texts capped at 1,024 tokens, **YelpChi skipped** (token states ≈ 136 GB > disk). To do: free disk for the 13B token states (see open question), adapter `adapters/graphadapter_adapter.py`, patch (our split, our datasets/prompts, single-copy storage, fine-tune scores saved at the best-val epoch), Instagram pilot, then Reddit / AmazonVideo / Amazon Instruments one at a time, 5 fine-tune seeds each (pre-train once per dataset, as the official script).
- [x] **GraphText skipped** (user, B53): ≈ 25–30 GPU-h would not fit the 1-day deadline (≈ 06:00 UTC 2026-12-01); cells empty with that reason.
- [x] `RESULTS_GRAPH_LLM_EXTRAS.md` / `.json`, `LLAGA_REPORT.md`, `GRAPHADAPTER_REPORT.md`, costs (B66).

## Phase 5 on the 80 GB instance (user runs it; B36, B37)

Ours K=1 (Gemma-2-9b-it writer + LoRA classifier, seeds 0–4) with one change: neighbours by cosine on the GNN embeddings.
Two arms: `amazon_musical_pmp_cat` (PMP-cat depth 2) and `amazon_musical_bwgnn` (BWGNN C1). Estimate 40–60 GPU-h on A100-80GB.

**Two things that matter (B37):**
- **Use the GNN embeddings from HF; do not retrain them.** A retrain on another GPU gives slightly different embeddings
  (CUDA nondeterminism, B16), which would change the neighbours picked and the run hashes. Expected sha256:
  `amazon_musical_pmp_cat_l2/embeddings.npy` = `fe23cfeb66d2eec003ae8611c000f0a99838cdef2db9c149ca45ad7aca4881ae`,
  `amazon_musical_bwgnn_c1/embeddings.npy` = `713ad8ed3c04664f1c744b1076ab60f7b5560d2d3042fbdc74d9667bad009b40`.
- **Start from a new queue folder, `experiments/gnn/runs/queue_stage2_80gb`; do not reuse `queue_stage2`.** The old
  folder has a "trim done" marker whose trim files stayed on the 40 GB instance (`runs/cache`, not on HF), so the queue
  would skip a step it needs. Rebuilding the trims takes minutes.

1. Set up per the repo `CLAUDE.md` ("Setting up the new instance", steps 1–3), then pull the Phase 5 inputs:
   `.venv/bin/hf download Manu2711/Our_Pipeline --repo-type dataset --local-dir . --include "experiments/gnn/*" "experiments/baselines/*" "data/processed/amazon_musical/*"`
   The download includes the 4 GNN embedding files under `experiments/gnn/runs/embeddings/amazon_musical_*/`.
2. Check the embeddings are the exact files the configs were chosen with. **Do not retrain them**, because CUDA nondeterminism makes a retrain differ (B16):
   `sha256sum experiments/gnn/runs/embeddings/amazon_musical_{pmp_cat_l2,bwgnn_c1}/embeddings.npy`
   - expected `fe23cfeb66d2eec003ae8611c000f0a99838cdef2db9c149ca45ad7aca4881ae` (pmp_cat_l2)
   - expected `713ad8ed3c04664f1c744b1076ab60f7b5560d2d3042fbdc74d9667bad009b40` (bwgnn_c1)
3. Start from a clean queue folder, `queue_stage2_80gb` (new; the old `queue_stage2` has a trim marker whose cache is not on HF):
   `HF_HUB_OFFLINE=1 nohup .venv/bin/python scripts/run_queue.py experiments/gnn/configs/amazon_musical_pmp_cat.yaml experiments/gnn/configs/amazon_musical_bwgnn.yaml --gpus <ids> --out experiments/gnn/runs/queue_stage2_80gb >> experiments/gnn/runs/logs/queue_stage2_80gb.log 2>&1 &`
   - Same recipe: no batch or prompt changes. If it still runs out of memory on 80 GB, stop and log it.
   - All seeds of both arms on one GPU type. Record the GPU, peak memory and time.
4. Afterwards, upload `experiments/gnn/runs/results/raw/*amazon_musical*`, the queue folder and the logs to HF. Upload no checkpoints unless the backup rule says so (CLAUDE.md, X18).
5. Back on this instance (or anywhere): rescore with `our_pipeline.evaluate` (test Macro-F1 at the validation threshold, AUROC, AUPRC, mean ± population std over seeds 0–4), add the costs to `collect_costs.py`, then Phase 6.


- [ ] **GraphAdapter** (B57): instagram done 22:30 UTC; reddit (GPU1) running; amazonvideo → amazon_musical via `graphadapter_queue.sh` (disk-gated). ETA ≈ 04:50 UTC 12-01.
- [ ] **After GraphAdapter + reports + HF push: delete group B (B58)**: Llama-2-13b-hf (dir + its blobs), graphadapter_official intermediates, graphadapter_venv, llaga_venv, llaga_official/dataset, llaga_ckpt.
- [x] **GraphAdapter YelpChi** (user, B62): done 08:57 UTC 2026-12-01 (B65).
- [x] (done 07:30 UTC, B64) When AmazonVideo + Amazon Instruments are done (≈ 05:20): push to HF; copy the FLAG-Reproduce files Phase 6 reads (`collect_costs.py`, `count_prompt_tokens.py`, `measure_encoders.py`) into `Our_Pipeline/references/` and repoint the scripts; then delete FLAG-Reproduce and LLaGA (`llaga_official`, `llaga_venv`, `llaga_ckpt`). Keep GraphAdapter code, venv and Llama-2-13B (B62).
- [x] After YelpChi: pushed (B65).
