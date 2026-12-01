# Our_Pipeline: agent notes

## Current task (2026-11-20): Exp1 stage 2, Amazon Instruments, 6 arms, on a NEW instance

Stage 1 (YelpChi + AmazonVideo, 12 arms × 5 seeds) is **finished** and backed up (decision X15; final report
`experiments/gnn/2026-11-20-exp1-vs-dgp-flag.md`). The user decided to run **Amazon Instruments (`amazon_musical`)
with the same 6 arms on a different instance**:
PMP-cat, PMP-merge, BWGNN (merge), each with DeBERTa features only and with DeBERTa + numeric features (`_num`).
Same design as stage 1: Ours K=1 (Gemma-2-9b-it, K=1, M=4, B=10, seeds 0–4) with one change, neighbours ranked by cosine
on the arm's GNN embeddings (`method.selection: embedding_cosine`). Background and every decision:
`experiments/gnn/2026-11-14-exp1-decisions.md` (log new ones as X16, X17, …).

### Standing rules from the user (apply on every instance)
- Compare **only with the published baselines DGP reproduced and FLAG reproduced**, never with our own pipeline
  (Ours K=1/K=2) (X11, X12). For FLAG, compare against the **best FLAG cell per dataset** (best of variant × sampler ×
  7 backbones, picked on test, validation-chosen cell shown too) (X13).
- Report **tokens used and time taken per framework** (X14; `experiments/gnn/collect_costs.py`), in the report and on
  the dashboard (with figures).
- Back up to the HF dataset repo `Manu2711/Our_Pipeline`. LoRA checkpoints (`experiments/gnn/runs/results/checkpoints`)
  are kept **on HF, not locally** (user, 2026-11-28, X18): upload them, verify sizes, then delete the local copy. The HF
  repo drops files matching `.gitignore` patterns (`*.safetensors`, `*.npy`), so add a `!` exception for anything that
  must be stored (the stage-1 adapters have one) and push `.gitignore` in the same commit.
- Run pipeline jobs with `HF_HUB_OFFLINE=1` (models are pinned by revision in the configs).
- All seeds of an arm on one GPU type; ask before rerunning whole arms on another GPU type. Record GPU in the report.
- Don't `pkill -f` a pattern that also matches your own shell command (it killed the shell once).
- **One folder, one package (X17, X18):** all code lives in this repo folder; the framework is the single package
  `our_pipeline/` at the repo root (no `src/`, no `dgp_pipeline/`; don't recreate them). The Exp1 GNN encoders are
  `our_pipeline/gnn/{pmp,bwgnn}.py`; all tests are in `tests/`. Reference code from other projects goes in
  `references/` (never imported); downloads in `references/hf/`. No `work/` or `tools/` folder.
- **Don't start or resume any queue, training or GNN grid unless the user says so** (user, 2026-11-28).
- HF repos have no "d": `Manu2711/DGP_Reproduce`, `Manu2711/FLAG_Reproduce`, `Manu2711/DGP-Plus`, `Manu2711/Our_Pipeline`.

### Setting up the new instance
1. Code + env: `mkdir -p Our_Pipeline && cd Our_Pipeline && curl -fsSLO
   https://huggingface.co/datasets/Manu2711/Our_Pipeline/resolve/main/setup.sh && bash setup.sh --models`
   (needs an HF token with access to the gated Gemma-2-9b-it: `hf auth login` or `HF_TOKEN`). The folder can be anywhere
   (since X17 every path is relative to the repo root); run commands from the repo root.
2. Pull the Exp1 code/results and the stage-2 inputs from HF (everything is there since 2026-11-20):
   `.venv/bin/hf download Manu2711/Our_Pipeline --repo-type dataset --local-dir . --include "experiments/gnn/*"
   "data/processed/amazon_musical/*" "runs/dgp_reference/raw/repro_amazon_musical*"
   --exclude "experiments/gnn/runs/embeddings/*"` (stage-1 embeddings are **not** on HF: the `*.npy` rule filtered them).
   Also `compare_baselines.py` / `collect_costs.py` need two downloads under `references/hf/` (git-ignored, not pushed):
   `Manu2711/FLAG_Reproduce` (`results/main`, `results/main_gpu`, `cache/llm/*.manifest.json`, `data/benchmark`) to
   `references/hf/FLAG-Reproduce/`, and `Manu2711/DGP_Reproduce` (`results/token_usage`, `datasets/cache` summary
   stores, docs) to `references/hf/DGP-Reproduce/`.
3. Copy `experiments/gnn/ops/claude_memory_*.md` into the new Claude memory folder.
4. GPU: **≥ 40 GB, prefer 80 GB**, bf16 (Ampere+). Amazon Instruments prompts are long (mean 1,114 tokens, max 1,792,
   against ~270 on YelpChi), so training memory is higher than stage 1's 22.5 GB peak; check the first seed.

### What to do (in order)
1. **Numeric features (needed for the 3 `_num` arms).** `data/processed/amazon_musical` has **no** numeric attributes
   (`graph.json: numeric_names: []`, `numeric.npy` empty). Use the **25 handcrafted CARE-GNN `Amazon.mat` user
   features**: they are the node features (`x`, "CANONICAL") of FLAG-Reproduce `datasets/processed/amazon/flag_dataset.pt`
   (HF `Manu2711/FLAG_Reproduce`), the file our graph was converted from (`graph.json: flag_sha256 069e1d6a…`), so the
   node order is the same. **Verify before use**: 11,944 nodes, labels identical to `labels.npy`, per-relation edges
   identical to `relation_*.npz`. **Do not overwrite `data/processed/amazon_musical/numeric.npy`**: `pipeline.py:_diffusion_features`
   joins `graph.numeric` to the text embeddings for Markov-diffusion selection, so it would silently change any
   diffusion-based run on this dataset (run hashes depend on the config only and would not notice); instead add a
   `--numeric-file` option to `experiments/gnn/train_gnn.py` (z-score with train-node statistics, as `append_numeric`)
   and pass it from `run_gnn_grid.sh` for `amazon_musical`. Name these arms "+ features" (not "+ rating") in tables.
   Log the choice as a decision. Tell the user if the verification fails, and ask before using another source.
2. **GNN grid:** `bash experiments/gnn/run_gnn_grid.sh amazon_musical <gpu>` (PMP cat/merge × layers 1/2, BWGNN × C 1/2,
   with and without numeric features; minutes on one GPU). Then `python experiments/gnn/make_arm_configs.py amazon_musical`
   picks depth per family on GNN **validation** AUROC (ties → lower depth) and writes
   `experiments/gnn/configs/amazon_musical_{pmp_cat,pmp_merge,bwgnn}{,_num}.yaml`. Never read test metrics here.
3. **Queue** (use a separate queue folder so stage-1 status stays intact):
   `HF_HUB_OFFLINE=1 nohup .venv/bin/python scripts/run_queue.py experiments/gnn/configs/amazon_musical_*.yaml
   --gpus 0 1 2 3 --out experiments/gnn/runs/queue_stage2 >> experiments/gnn/runs/logs/queue_stage2.log 2>&1 &`.
   Cost estimate: ~22 GPU-h per arm (X1), so **~130 GPU-h for 6 arms** (~1.5 days on 4 GPUs). Measure the first
   seeds and give the user an ETA.
4. **Dashboard:** `DASH_PORT=<free normal port> bash experiments/gnn/ops/install_dashboard.sh` (supervisor + Caddy;
   `?token=$OPEN_BUTTON_TOKEN`), with `dashboard_ext.py --arms "amazon_musical_*"` and pointed at
   `runs/queue_stage2` (add an option if the queue path is hard-coded).
5. **When all 30 seeds finish:**
   - `compare_baselines.py`: add the 6 amazon_musical arms to `DEFAULT_ARMS` (or pass `--arm`); `DGP_RUNS` already has
     `amazon_musical: repro_amazon_musical_seed*_8518c483c6` (DGP reproduced: Macro-F1 86.25, AUROC 97.02, AUPRC 80.27 —
     a strong reference). Add `amazon_musical` to `FLAG_DATASET` (FLAG name `amazon_text`) and `FLAG_SAME_GRAPH`:
     FLAG's amazon_text has the same 11,944 nodes and the same split sizes (2,591 / 864 / 5,184), so check whether the
     test node ids are identical before calling it "same graph". FLAG's amazon_text per-run results (1,925 JSONs in
     `results/main` + `results/main_gpu`) and `datasets/processed/amazon/flag_dataset.pt` were downloaded from HF
     FLAG_Reproduce to `references/hf/FLAG-Reproduce/` on 2026-11-28. Holm over the amazon_musical tests.
   - `collect_costs.py`: add `amazon_musical` (DGP caches / token usage if DGP_Reproduce recorded them).
   - Write `experiments/gnn/<date>-exp1-amazon-instruments.md` in the same format as the stage-1 report (paired
     bootstrap CIs, paired t over seeds, Holm, best FLAG, cost section), log the outcome, push to HF (checkpoints too, per the backup rule).

### Stage-1 instance notes (historical)
Stage 1 finished 2026-11-20 16:30 UTC (60/60 seeds, all A100-SXM4-80GB). Its resume script and `RESUME_HERE.md` were
removed in X18; they are in the HF history before commit 08eb041 if ever needed.
