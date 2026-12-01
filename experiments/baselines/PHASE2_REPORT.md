# Phase 2: FLAG (LLM-enhanced PMP / BWGNN) on YelpChi and AmazonVideo, 2026-11-29

FLAG-Reproduce code, unchanged recipe (`variant flag`: raw-text branch + Gemma-2-9b-it discriminative/residual text,
attention-fused), on **our graphs and `split.json`** (ids asserted equal; B21). All numbers: **test** set, threshold
chosen on validation (`validation_swept`), rescored with `our_pipeline.evaluate` (`flag_rescore.py`), **mean ± population
std (ddof 0)** over 25 runs (5 seeds × 5 inits). Our rescoring equals FLAG's own Macro-F1 / AUROC in all 100 runs.
GPU: NVIDIA A100-SXM4-40GB for every generation shard and every training run.

## Table cells

| Dataset | Model | Macro-F1 | AUROC | AUPRC | runs |
|---|---|---|---|---|---|
| YelpChi | FLAG-PMP | 56.74 ± 0.66 | 65.99 ± 1.06 | 21.97 ± 0.73 | 25 |
| YelpChi | FLAG-BWGNN | 56.48 ± 0.62 | 65.82 ± 0.26 | 21.76 ± 0.19 | 25 |
| AmazonVideo | FLAG-PMP | 58.85 ± 0.73 | 69.50 ± 0.86 | 23.38 ± 0.97 | 25 |
| AmazonVideo | FLAG-BWGNN | 59.77 ± 0.71 | 70.15 ± 0.75 | 24.25 ± 0.87 | 25 |

## Compared with Phase 1

| Dataset | Model | Phase 1(a) ours, DeBERTa (F1 / AUROC) | Phase 1(b) FLAG `text` (F1 / AUROC) | Phase 2 FLAG `flag` (F1 / AUROC) |
|---|---|---|---|---|
| YelpChi | PMP | 55.36 / 69.02 | 56.38 / 66.12 | 56.74 / 65.99 |
| YelpChi | BWGNN | 62.41 / 70.45 | 56.21 / 65.83 | 56.48 / 65.82 |
| AmazonVideo | PMP | 52.70 / 68.49 | 57.92 / 68.65 | 58.85 / 69.50 |
| AmazonVideo | BWGNN | 60.61 / 70.81 | 57.07 / 66.12 | 59.77 / 70.15 |

The LLM text adds little over FLAG's own text-only variant on YelpChi (+0.3 F1, ±0 AUROC) and more on AmazonVideo
(+0.9 to +2.7 F1, +0.9 to +4.0 AUROC). Neither FLAG cell beats our BWGNN alone (Phase 1(a)) on either dataset.

## Cost (measured; full table in `COSTS.md`)

| Dataset | LLM requests (×2 kinds) | Input tokens | Generated tokens | Generation GPU-h | Training (50 runs) |
|---|---:|---:|---:|---:|---:|
| YelpChi | 67,395 | 255.9 M | 28.0 M | 20.64 (+ 20.65 lost, B26) | 2.20 h |
| AmazonVideo | 37,126 | 81.7 M | 13.4 M | 6.02 | 2.05 h |

- Generation: Gemma-2-9b-it (google/gemma-2-9b-it @11c9b309, bf16), vLLM 0.80 GPU-memory utilisation (≈ 32 GB pre-allocated), 4 shards in parallel. 0 context
  overflows. Outputs that reached the 550-token cap: YelpChi 89 / 239, AmazonVideo 5 / 37 (discriminative / residual).
- Training is CPU-bound (subgraph batching); peak `torch` allocated GPU memory ≤ 67 MB per run.
- The YelpChi rerun gave the same token counts as the lost first run (greedy decoding, deterministic).

## Incidents (no effect on the numbers)

- **B26:** the first YelpChi generation (20.65 GPU-h) was lost because FLAG's sharded writer does not create
  `cache/llm/`. The user approved the rerun.
- **B28:** the first AmazonVideo encoding used the wrong venv and failed; it was rerun with `.venv-vllm` as in Phase 1.
  About 5 h of wall-clock was lost and no results were affected.
- **B29:** training was split into one process per model × seed on 4 GPUs. The two runs that were stopped mid-way left
  no files and were rerun from scratch.
