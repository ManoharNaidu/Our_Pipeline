# LLaGA report (graph-LLM extras), 2026-12-01

**Method:** LLaGA (Chen et al., ICML 2024). Official code `github.com/VITA-Group/LLaGA` @ `288240f1` (Apache-2.0), at `/workspace/ext/llaga_official`; it was deleted after the runs at the user's request (B64). The patches are in `patches/llaga_01_ours_datasets_nc_logit.diff` and `patches/llaga_02_bf16_nan_rescore.diff`.

**Base LLM:** `lmsys/vicuna-7b-v1.5-16k` @ `c8df3ca4`, frozen; only the linear projector is trained.

**Environment:** `/workspace/ext/llaga_venv`, torch 2.1.0+cu118, transformers 4.31.0, flash-attn 2.5.6 (setup: `envs/setup_llaga_env.sh`). GPU: NVIDIA A100-SXM4-80GB, one run per GPU.

## Results (test, mean ± population std over seeds 0–4)

| Dataset | Macro-F1 | AUROC | AUPRC | Runs | GPU-h |
|---|---|---|---|---:|---:|
| YelpChi | 48.01 ± 2.17 | 60.12 ± 1.32 | 18.55 ± 0.91 | 5 | 1.08 |
| AmazonVideo | 55.00 ± 3.06 | 66.71 ± 0.31 | 18.40 ± 0.23 | 5 | 1.47 |
| Instagram | 51.82 ± 1.63 | 55.54 ± 2.63 | 11.54 ± 0.77 | 5 | 0.61 |
| Reddit | 56.95 ± 0.95 | 65.93 ± 0.72 | 18.09 ± 1.36 | 5 | 1.58 |
| Amazon Instruments | 60.74 ± 0.49 | 69.88 ± 1.73 | 25.45 ± 1.74 | 5 | 1.60 |

All cells use our graphs and `split.json` (ids asserted in the adapter and again at scoring). The threshold is chosen on validation (0.05–0.95, first best). Metrics come from `our_pipeline.evaluate`.

## Recipe (official `scripts/train.sh`, "vicuna" setting)

| Setting | Value |
|---|---|
| Template | ND: 2 hops × 10 sampled neighbours, Laplacian structure embedding |
| Projector | linear |
| Training | 1 epoch, lr 2e-3, cosine schedule, warmup 0.03, weight decay 0 |
| Precision | bf16 + tf32 |
| Batch | per-device 16, max length 4,096, gradient checkpointing |
| Seeds | the HF trainer `--seed` (projector init and data order) |
| Neighbour sampling | seed 0, fixed across training seeds |

**Scoring:** the official `eval/eval_pretrain_logit.py` reads the next-token logits for "yes" and "no", and P(fraud) = softmax([yes, no])[yes]. The prompt is: "Given a node-centered graph: <graph>, each node represents <node description>. <dataset question> Please answer yes or no." (B45, B46.)

## Deviations from the published recipe

- **Node features:** DeBERTa-v3 node features (the pipeline cache) instead of the paper's SimTeG/SBERT. LLaGA accepts any embedding type; a one-line patch maps `deberta` to width 768 (B45, B47).
- **Task:** binary node classification with our yes/no question, scored by first-token logits rather than generated text.
- **Instagram seed 2 (B55):** the official fp16 evaluation overflowed to NaN on 35 of 7,152 rows. Only those rows were re-scored in bf16 (the training precision) with the same checkpoint; the fp16 answers are kept as `answers_*.fp16.jsonl`.

## Runtime notes

- **CPU-thread cap (B54):** `OMP_NUM_THREADS=8` was added after the first runs were CPU-bound. So the seed-0 runs of Instagram, Amazon Instruments, AmazonVideo and Reddit ran uncapped, and their GPU-h are higher than the later seeds'.
- **Host crash (B56):** at about 09:54 UTC on 2026-11-30, a CUDA launch failure and host reboot stopped the queue.
  - YelpChi seed 3 resumed its evaluation from row 3,621; its GPU-h under-counts.
  - AmazonVideo seed 4 was retrained from scratch.
- **Total:** 6.3 GPU-h for 25 runs. Peak GPU memory is about 30 GB (sampled whole-GPU memory).

## Per seed

| Dataset | Seed | Val threshold | Test Macro-F1 | Test AUROC | Test AUPRC | GPU-h | Peak GPU mem (sampled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YelpChi | 0 | 0.15 | 46.77 | 58.91 | 17.66 | 0.461 | 30.2 GB |
| YelpChi | 1 | 0.20 | 47.23 | 59.16 | 17.86 | 0.176 | 30.2 GB |
| YelpChi | 2 | 0.15 | 46.98 | 62.60 | 20.19 | 0.176 | 30.2 GB |
| YelpChi | 3 | 0.30 | 46.71 | 60.25 | 18.79 | 0.094 | 13.4 GB |
| YelpChi | 4 | 0.15 | 52.33 | 59.66 | 18.24 | 0.174 | 30.2 GB |
| AmazonVideo | 0 | 0.15 | 56.42 | 66.84 | 18.46 | 0.984 | 30.2 GB |
| AmazonVideo | 1 | 0.10 | 48.95 | 67.14 | 18.74 | 0.122 | 30.2 GB |
| AmazonVideo | 2 | 0.15 | 55.71 | 66.52 | 18.17 | 0.123 | 30.2 GB |
| AmazonVideo | 3 | 0.15 | 56.61 | 66.21 | 18.14 | 0.122 | 30.2 GB |
| AmazonVideo | 4 | 0.15 | 57.30 | 66.83 | 18.49 | 0.121 | 30.2 GB |
| Instagram | 0 | 0.15 | 52.05 | 56.70 | 11.35 | 0.228 | 29.9 GB |
| Instagram | 1 | 0.15 | 51.18 | 56.19 | 11.14 | 0.092 | 29.9 GB |
| Instagram | 2 | 0.10 | 49.20 | 50.35 | 10.77 | 0.102 | 29.9 GB |
| Instagram | 3 | 0.20 | 52.52 | 57.05 | 11.47 | 0.092 | 29.9 GB |
| Instagram | 4 | 0.10 | 54.16 | 57.41 | 13.00 | 0.094 | 29.9 GB |
| Reddit | 0 | 0.15 | 56.74 | 65.20 | 18.01 | 0.851 | 30.0 GB |
| Reddit | 1 | 0.15 | 58.01 | 66.37 | 20.60 | 0.194 | 30.0 GB |
| Reddit | 2 | 0.10 | 57.95 | 66.65 | 18.06 | 0.180 | 30.0 GB |
| Reddit | 3 | 0.15 | 55.49 | 64.92 | 16.69 | 0.181 | 30.0 GB |
| Reddit | 4 | 0.10 | 56.53 | 66.52 | 17.10 | 0.179 | 30.0 GB |
| Amazon Instruments | 0 | 0.20 | 60.51 | 73.02 | 28.76 | 0.927 | 30.3 GB |
| Amazon Instruments | 1 | 0.15 | 60.85 | 68.37 | 23.99 | 0.309 | 30.3 GB |
| Amazon Instruments | 2 | 0.20 | 59.93 | 68.65 | 24.41 | 0.121 | 30.3 GB |
| Amazon Instruments | 3 | 0.15 | 61.35 | 70.49 | 25.65 | 0.122 | 30.3 GB |
| Amazon Instruments | 4 | 0.20 | 61.06 | 68.90 | 24.45 | 0.121 | 30.3 GB |

## Files

- Runs: `runs/llaga/<dataset>/seed<s>/`, holding `metrics.json`, `run_manifest.json`, `answers_{val,test}.jsonl`, `scores_*.npy`, logs and `gpu_mem_mb.txt`.
- Code: `adapters/llaga_adapter.py`, `llaga_run.sh`, `llaga_queue.sh`, `llaga_score.py`, `llaga_nan_rescore.sh`.
- Queue log: `logs/llaga/queue.log`.
- Decisions: B44–B47, B49, B54–B56, B64.
