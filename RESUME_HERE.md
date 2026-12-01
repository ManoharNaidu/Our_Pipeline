# RESUME HERE: moving Exp1 (GNN swap) to a new instance

Written 2026-11-19 22:45 UTC, when the queue was stopped by hand on the old instance (4× A100-80GB, Vast PyTorch image)
so the user could move to a cheaper instance. **Claude on the new instance: read this file top to bottom, then follow
"What to do".** The project background and every decision are in `experiments/gnn/2026-11-14-exp1-decisions.md`
(X1–X9 cover this extension). `experiments/gnn/ops/claude_memory_gnn-swap-exp1.md` is the memory note from the old
session; copy it to the new memory folder.

## The experiment in one paragraph
Exp1 = Ours K=1 (Gemma-2-9b-it rev 11c9b309…, K=1, M=4, B=10, seeds 0–4, auroc_es3) with **one change**: neighbours
are ranked by cosine on GNN embeddings (`method.selection: embedding_cosine`) instead of Markov diffusion. Instagram and
Reddit are finished (no gain). This extension runs YelpChi and AmazonVideo, 6 arms each = 12 arms:
PMP-cat, PMP-merge, BWGNN (merge), each with DeBERTa features and with DeBERTa + z-scored `rating` (`_num`).
GNN depth per family was picked on GNN validation AUROC (ties → lower depth). Configs are in `experiments/gnn/configs/`.
The user's choices: PMP cat **and** merge, BWGNN merge, numeric arms where numeric attributes exist, staging
(YelpChi + AmazonVideo first, then report, then decide about Amazon Instruments), back up to HF `Manu2711/Our_Pipeline`
(no checkpoints).

## State when stopped
* All trims, node summaries, metapath summaries and prompts are **done for all 12 arms**. Only training is left.
* Queue: 227 of 276 jobs done. Training seeds done (test AUROC, Δ vs Ours K=1 on the same seeds):
  * amazonvideo_pmp_cat 5/5: 76.12 ± 0.19 (Δ −0.43); yelpchi_pmp_cat 5/5: 85.34 ± 0.31 (Δ +0.04);
    amazonvideo_pmp_merge 1/5 (seed 0: 75.22, Δ −1.15). Not yet tested for significance.
* **49 training seeds left**: amazonvideo_pmp_merge s1–s4 (killed mid-run, restart from epoch 1, which is how the code
  handles a stopped run), then all 5 seeds of the other 9 arms. On an A100-80GB a seed took ~72 min (AmazonVideo) and
  ~81 min (YelpChi): ≈ 63 GPU-hours. Slower GPUs take proportionally longer.
* Reference Ours K=1 runs are already in `runs/results/raw/` (`yelpchi_seed*_4afef09209`, `amazonvideo_seed*_4648fba6ae`),
  copied from HF `Manu2711/DGP-Plus` and identical in config to the current ones.

## What the user must copy from the old instance
Copy these two folders to the **same paths** (configs use relative paths and the run-folder hashes must not change):

| Path | Size | Needed? |
|---|---|---|
| `/workspace/Our_Pipeline/` | 7.1 GB (5.6 GB is `.venv`) | yes; `.venv` optional (see below) |
| `/workspace/.hf_home/` | 18 GB (Gemma-2-9b-it, DeBERTa-v3-base, HF dataset snapshots) | yes, or re-download (~20 GB, needs an HF token with Gemma access) |

Inside the repo the irreplaceable parts are `experiments/gnn/runs/` (embeddings, queue done/ markers and logs, finished
results), `runs/cache/` (trims, summaries: roughly 10 GPU-hours of Gemma generation), `runs/results/raw/` (reference runs) and
`data/processed/`. `.venv/bin/python` links to `/venv/main/bin/python3.12` from the Vast PyTorch image: on the same
image the copied `.venv` works; otherwise the resume script rebuilds it with `setup.sh`.

## New instance requirements
* GPU with **≥ 32 GB** (training peaks at 22.5 GB allocated, ~31–35 GB as seen in nvidia-smi), bf16-capable (Ampere or
  newer): e.g. A100-40GB, A6000/A40 48GB, L40S, RTX 6000 Ada. A 24 GB card is **not** enough.
* Driver supporting CUDA ≥ 13.0 (the env uses torch 2.14.1+cu130), or let `setup.sh` pick a TORCH_INDEX that matches.
* ~40 GB free disk.
* **Hardware caveat for the report:** finished seeds ran on A100-80GB. bf16 kernels differ slightly across GPU
  models, so mixing GPU types within one arm is a (small) confound. Every `run_manifest.json` records the GPU. Say so in
  the report. If the user wants it strictly clean, rerun whole arms on one GPU type, but don't do that without asking.

## What to do (Claude on the new instance)
1. `bash /workspace/Our_Pipeline/experiments/gnn/resume_on_new_instance.sh --check`. This checks the location, the
   environment, the GPUs, the offline models and the state of all 12 arms, and starts nothing. Fix whatever it reports.
2. Ask the user which GPUs to use if not all of them, then run
   `GPUS="0 1 ..." DASH_PORT=<free normal port> bash /workspace/Our_Pipeline/experiments/gnn/resume_on_new_instance.sh`.
   It restarts `scripts/run_queue.py` with the same 12 configs in the same order; done jobs are skipped.
   For the dashboard pick a free port with `vast-capabilities | jq '.instance.open_ports[]|select(.in_use==false)'`
   (Caddy-authed, `?token=$OPEN_BUTTON_TOKEN`); without DASH_PORT it can be run on 127.0.0.1:17100 for SSH forwarding.
3. Monitor: `experiments/gnn/runs/queue/status.jsonl`, `nvidia-smi`, the dashboard (it has whole-queue and per-arm ETAs).
   Retries: a job is retried twice, then `gave_up`; read its log in `experiments/gnn/runs/queue/logs/`.
4. **DONE 2026-11-20 (X15):** all 60 seeds finished, final report written, pushed to HF. Remaining: ask the user
   about stage 2. The original step for reference — when all 60 seeds are done:
   * **Compare only with the published baselines DGP and FLAG, never with our own pipeline runs (Ours K=1 etc.)**
     (user, 2026-11-20; X11, X12; supersedes X8). Run `experiments/gnn/compare_baselines.py --markdown
     experiments/gnn/runs/compare/baselines.md --json experiments/gnn/runs/compare/baselines.json`: paired tests
     against DGP reproduced (Holm over all 36 tests), with FLAG reproduced as context. The dashboard reads the newest
     `baselines*.json`.
   * Rerun `experiments/gnn/collect_costs.py` (tokens and time per framework, X14; the dashboard's cost panel reads its
     `runs/compare/costs.json`).
   * Update `experiments/gnn/2026-11-20-exp1-vs-dgp-flag.md` into the final report (paired bootstrap CIs, paired t over
     seeds, Holm; FLAG YelpChi/AmazonVideo not comparable; all seeds on A100-80GB), and append the outcome to the
     decisions log.
   * Push to HF `Manu2711/Our_Pipeline` **without checkpoints** (`experiments/gnn/runs/results/checkpoints` excluded):
     embeddings, results/raw, queue logs and status, compare outputs, code, configs, report, decisions.
   * Then ask the user whether to run stage 2 (Amazon Instruments, `amazon_musical`; FLAG's Amazon.mat may give
     numeric features).

## Useful facts
* HF repos are `Manu2711/DGP_Reproduce`, `Manu2711/FLAG_Reproduce` (no "d"), `Manu2711/DGP-Plus`, `Manu2711/Our_Pipeline`.
* Run with `HF_HUB_OFFLINE=1`; the models are pinned by revision in the configs.
* Don't `pkill -f` a pattern that also matches your own shell command (that killed the shell once).
* The dashboard is read-only: `experiments/gnn/dashboard_ext.py` + `.html`; service files are in `experiments/gnn/ops/`.
