# GraphAdapter report (graph-LLM extras), 2026-12-01

**Method:** GraphAdapter (Huang et al., WWW 2024). Official code `github.com/zjunet/GraphAdapter` @ `012c8a6c` (no licence file), at `/workspace/ext/graphadapter_official` (kept, B62). The patch is `patches/graphadapter_01_ours_split_scores_single_copy.diff` and contains every change below.

**Base LLM:** `meta-llama/Llama-2-13b-hf` @ `5c31dfb6`, frozen. The user chose 13B, as in the paper and official code (B50).

**Environment:** `/workspace/ext/graphadapter_venv`, torch 1.13.1+cu117, PyG 2.3.1, transformers 4.31.0 (setup: `envs/setup_graphadapter_env.sh`). GPU: NVIDIA A100-SXM4-80GB.

## Results (test, mean ± population std over seeds 0–4)

| Dataset | Macro-F1 | AUROC | AUPRC | Runs | GPU-h |
|---|---|---|---|---:|---:|
| YelpChi | 61.01 ± 0.21 | 72.29 ± 0.20 | 29.23 ± 0.45 | 5 | 6.79 |
| AmazonVideo | 63.35 ± 0.73 | 76.07 ± 0.52 | 30.08 ± 0.86 | 5 | 2.71 |
| Instagram | 52.51 ± 1.44 | 60.38 ± 0.90 | 14.74 ± 1.27 | 5 | 0.28 |
| Reddit | 53.64 ± 0.24 | 64.41 ± 0.53 | 13.39 ± 0.27 | 5 | 1.96 |
| Amazon Instruments | 84.71 ± 0.17 | 96.38 ± 0.06 | 78.85 ± 0.24 | 5 | 2.65 |

All cells use our graphs and `split.json` (masks asserted in the adapter and ids again at scoring). The threshold is chosen on validation (0.05–0.95, first best). Metrics come from `our_pipeline.evaluate`.

## Recipe (official README and scripts)

1. **`preprocess.py --type pretrain`:** Llama-2-13B hidden states of every token of every node text (fp16, batch 2).
2. **`preprocess.py --type prompt`:** prompt embeddings (template + text + question, last token).
3. **`pretrain.py`:** GraphSAGE adapter, 64/64 hidden, lr 5e-4, batch 32, 15 epochs. It runs once per dataset and its time is shared by the seeds.
4. **`finetune.py --metric roc --step 14`:** seeds 0–4 with the official full-batch fine-tuning. Scores are taken at the best-validation-AUROC epoch.

## Deviations from the published recipe

- **Text cap:** node texts capped at 1,024 Llama-2 tokens (user, B50). The official code has no cap, and one Amazon Instruments text has 360,482 tokens.

  | Dataset | Nodes over the cap | Tokens after the cap |
  |---|---:|---:|
  | Instagram | 0 | 0.47M |
  | Reddit | 314 | 3.72M |
  | AmazonVideo | 402 | 4.62M |
  | Amazon Instruments | 2,657 | 5.01M |
  | YelpChi | 332 | 13.22M |
- **torch version:** 1.13.1 instead of 1.10.2, because PyG 2.3.1 does not import on 1.10.2 (environment only, B48).
- **Fine-tune checkpoint:** `--step 14`, the last of the 15 pre-training epochs. The README pre-trains 15 epochs (0–14), while `finetune.py` defaults to step 20, which never exists (B50).
- **Empty texts (B61, B63):** 3,305 Amazon Instruments nodes and 73 Instagram nodes have empty text. Batches with no tokens at all are skipped in preprocessing and in the pre-training loops; their loss contribution is 0. Without this, the official code crashes on Amazon Instruments.
- **Storage only, no effect on numbers:**
  - The h5 token states are converted to npy as a single copy.
  - AmazonVideo, Amazon Instruments and YelpChi keep their token states in RAM (`/dev/shm`, B59, B62).
  - YelpChi's token states are split over disk and RAM (B62).
  - Each dataset's token states are deleted as soon as pre-training has loaded them (B62).

## Incidents (none affect the results)

| Decision | What happened | Fix |
|---|---|---|
| B57 | The official loader cannot read pickled `x_text.npy` | Rewritten as a unicode array; texts verified identical |
| B58 | Deleting Llama-2-7B removed the 13B's shared `tokenizer.model` | Re-downloaded at the pinned revision; verified |
| B60 | Editing the run script while Reddit ran crashed it after pre-training | Fine-tuning rerun; pre-training kept |
| B62 | Amazon Instruments failed on a full disk | Restarted with its token states in RAM |
| B63 | Amazon Instruments pre-training crashed on an all-empty evaluation batch | Fixed and restarted |

The two Amazon Instruments failures left GPU 1 idle for about 3.5 h before they were noticed.

**YelpChi:** first skipped for disk (B50), then added by the user (B62); it finished 2026-12-01 08:57 UTC.

## Cost

| Dataset | Preprocess (s) | Prompt (s) | Pre-train (s) | Fine-tune per seed (s) |
|---|---:|---:|---:|---:|
| Instagram | 207 | 203 | 550 | 8 |
| Reddit | 1,128 | 1,117 | 4,768 | 10 |
| AmazonVideo | 1,653 | 1,606 | 6,289 | 40 |
| Amazon Instruments | 1,450 | 1,373 | 6,574 | 31 |
| YelpChi | 3,763 | 3,744 | 16,615 | 64 |

The total is 14.4 GPU-h for 25 runs; each run carries 1/5 of its dataset's shared stages. Failed attempts are listed in `COSTS.md`. Peak GPU memory (sampled) is 28 GB for most datasets and 67–74 GB during Reddit and Amazon Instruments preprocessing.

## Per seed

| Dataset | Seed | Val threshold | Test Macro-F1 | Test AUROC | Test AUPRC | GPU-h | Peak GPU mem (sampled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YelpChi | 0 | 0.30 | 61.06 | 72.11 | 28.83 | 1.358 | 28.4 GB |
| YelpChi | 1 | 0.25 | 61.05 | 72.44 | 29.87 | 1.358 | 28.4 GB |
| YelpChi | 2 | 0.25 | 61.28 | 72.60 | 29.68 | 1.357 | 28.4 GB |
| YelpChi | 3 | 0.35 | 60.62 | 72.09 | 28.87 | 1.358 | 28.4 GB |
| YelpChi | 4 | 0.30 | 61.05 | 72.19 | 28.93 | 1.358 | 28.4 GB |
| AmazonVideo | 0 | 0.20 | 61.92 | 75.05 | 28.37 | 0.542 | 28.4 GB |
| AmazonVideo | 1 | 0.20 | 63.63 | 76.25 | 30.55 | 0.541 | 28.4 GB |
| AmazonVideo | 2 | 0.20 | 63.93 | 76.30 | 30.36 | 0.542 | 28.4 GB |
| AmazonVideo | 3 | 0.25 | 63.63 | 76.46 | 30.65 | 0.541 | 28.4 GB |
| AmazonVideo | 4 | 0.25 | 63.65 | 76.30 | 30.48 | 0.541 | 28.4 GB |
| Instagram | 0 | 0.15 | 52.96 | 60.72 | 16.39 | 0.056 | 28.2 GB |
| Instagram | 1 | 0.15 | 52.72 | 60.16 | 14.19 | 0.056 | 28.2 GB |
| Instagram | 2 | 0.45 | 50.03 | 58.75 | 12.62 | 0.056 | 28.2 GB |
| Instagram | 3 | 0.15 | 52.33 | 61.40 | 15.40 | 0.056 | 28.2 GB |
| Instagram | 4 | 0.15 | 54.48 | 60.85 | 15.11 | 0.056 | 28.2 GB |
| Reddit | 0 | 0.20 | 53.83 | 64.28 | 13.24 | 0.392 | 74.1 GB |
| Reddit | 1 | 0.20 | 53.57 | 64.76 | 13.66 | 0.392 | 74.1 GB |
| Reddit | 2 | 0.15 | 53.98 | 65.21 | 13.76 | 0.393 | 74.1 GB |
| Reddit | 3 | 0.15 | 53.42 | 64.08 | 13.23 | 0.392 | 74.1 GB |
| Reddit | 4 | 0.15 | 53.37 | 63.71 | 13.05 | 0.392 | 74.1 GB |
| Amazon Instruments | 0 | 0.40 | 84.93 | 96.38 | 79.21 | 0.531 | 67.5 GB |
| Amazon Instruments | 1 | 0.40 | 84.42 | 96.46 | 78.94 | 0.531 | 67.5 GB |
| Amazon Instruments | 2 | 0.25 | 84.64 | 96.41 | 78.89 | 0.531 | 67.5 GB |
| Amazon Instruments | 3 | 0.35 | 84.76 | 96.29 | 78.51 | 0.531 | 67.5 GB |
| Amazon Instruments | 4 | 0.30 | 84.80 | 96.33 | 78.70 | 0.531 | 67.5 GB |

## Files

- Runs: `runs/graphadapter/<dataset>/`, holding stage logs, `.stage_*` timings, `seed<s>/{metrics.json,run_manifest.json,scores_*.npy,ids_*.npy,finetune.log}` and failed-attempt logs (`*.fail_*`).
- Code:
  - `adapters/graphadapter_adapter.py`
  - `graphadapter_run.sh`, `graphadapter_run_split.sh`
  - `graphadapter_queue.sh`
  - `ga_free_tokens_after_load.sh`
  - `graphadapter_score.py`
- Decisions: B48, B50, B57–B65.
