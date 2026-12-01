# Baselines plan: fill the blank cells of the results table

Status: **approved by the user ("Proceed", 2026-11-28)**; Phase 0 in progress. Q1–Q6 below still open; each is asked again at the phase that needs it.

## 0. Facts checked so far (read-only)

| Item | Finding |
|---|---|
| Hardware | 4× NVIDIA A100-SXM4-40GB, driver 580.178.04 (CUDA 13.0), 128 CPUs, 251 GB RAM, 244 GB free disk. `/workspace` is **not** a volume: nothing survives destroy, so HF backup after every phase matters. |
| Our_Pipeline | Restructured on 2026-11-28 (X18). The task prompt's paths map as: `src/our_pipeline/` → `our_pipeline/`; `experiments/gnn/gnn_embed.py` → `our_pipeline/gnn/pmp.py`; `bwgnn_embed.py` → `our_pipeline/gnn/bwgnn.py`; `experiments/gnn/tests` → `tests/test_gnn_*.py`; `RESUME_HERE.md` removed. `.venv` works (torch 2.14.1+cu130, transformers 5.19.0, peft 0.21.2); 93 tests collect. |
| Data | All five `data/processed/<name>/` match `configs/datasets/*.yaml` exactly (nodes / edges / frauds): yelpchi 67,395 / 17,486,608 / 8,919; amazonvideo 37,126 / 9,883,406 / 4,379; instagram 7,946 / 76,058 / 722; reddit 18,389 / 42,824 / 1,672; amazon_musical 11,944 / 9,557,648 / 821 (3,305 unlabelled). Split sizes (train/val/test): 1,348/1,348/13,479; 1,299/1,299/7,425; 794/794/6,358; 1,839/1,839/14,711; 2,591/864/5,184. |
| Models cached | gemma-2-9b-it @11c9b309, Qwen3-8B @b968826d, deberta-v3-base @8ccc9b6f. |
| FLAG-Reproduce | Code only (17 MB) at `/workspace/FLAG-Reproduce`. Protocol (`configs/experiments/flag_reproduction.yaml`, main-run report): 5 seeds × 5 inits; 5 epochs, lr 0.01, hidden 32, dropout 0.5, accumulation 10; LLM Gemma-2-9b-it bf16 via **vLLM**, 550 new tokens, 1,200 chars/node; text encoder all-MiniLM-L6-v2; sampler 2 hops, top-10 (Reddit/Instagram), **top-3** (Amazon/YelpChi); threshold `validation_swept` = `linspace(0.05, 0.95, 19)` (same grid as ours); report uses **sample** std. FLAG needs two LLM caches per sampler (discriminative + residual). |
| Filled GNN cells | FLAG-Reproduce `baseline` variant uses **stored** features: GLBench's 4096-d Llama-2-derived features (Reddit, Instagram), CARE-GNN's 25 engineered features (Amazon). See open question Q1. |
| Ours timing | Stage-1 Ours seeds: median 1.31 h (YelpChi), 1.25 h (AmazonVideo) on A100-80GB, GPU peak 22.4 GB. |
| InstructGLM (official) | https://github.com/agiresearch/InstructGLM @ `dd2dd5ec` (2024-02-01), Apache-2.0. Llama-7B (v1, HF-converted) + LoRA (r 16) or Flan-T5. Node features enter as extra tokens through an MLP (GIANT 768 → 4096). Arxiv/Cora/PubMed only. Generates the label as text. Stack: torch 1.13.1, transformers 4.28, peft 0.3, dgl 1.1, PyG 2.3. |
| InstructGLM (GLBench) | `FLAG-Reproduce/methods/glbench/models/predictor/InstructGLM`: same code on **Llama-2-7b-hf**, with **Instagram and Reddit** variants already written (`llama_{instagram,reddit}_src`); recipe 40 epochs, link + classification losses, lr 8e-5, LoRA r 16 on q/k/v/o + lm_head. |
| GraphGPT (official) | https://github.com/HKUDS/GraphGPT @ `db25a66f` (2024-06-25), Apache-2.0. **Vicuna-7B-v1.5** (~13.5 GB) + graph transformer pre-trained by text-graph grounding (`Jiabin99/Arxiv-PubMed-GraphCLIP-GT`, small). Stage 1: graph-matching self-supervised tuning (projector only); stage 2: task instruction tuning. Generates text. Lightweight scripts fit 2× 24 GB GPUs. Stack: torch 2.1.0+cu118, PyG + pyg-lib, flash-attn, deepspeed 0.10, transformers 4.31. |

## 1. Phase 0 (rest): setup, no training

1. `cd /workspace/Our_Pipeline && .venv/bin/python -m pytest -q` (all tests now live in `tests/`).
2. FLAG-Reproduce venv: `uv venv /workspace/FLAG-Reproduce/.venv --python 3.12 && uv pip install -e .` plus its GPU
   extras (`scripts/setup/install_gpu.sh`, read first); a **separate** vLLM venv for generation (`run_vllm_llm.sh`).
   Run `pytest tests/unit`. Download all-MiniLM-L6-v2 (~90 MB).
3. InstructGLM: clone the official repo to `/workspace/ext/instructglm` (pinned `dd2dd5ec`); Python 3.10 venv with its
   `requirements.txt` (torch 1.13.1+cu117 runs on this driver). Copy GLBench's `llama_{instagram,reddit}_src` beside
   it as the reference for non-citation datasets. Smoke test: its Cora example for a few steps (needs the base LLM, Q3).
4. GraphGPT: clone to `/workspace/ext/graphgpt` (pinned `db25a66f`); Python 3.10 venv, torch 2.1.0+cu118 + PyG wheels
   + its requirements (flash-attn from a prebuilt wheel). Smoke test: `tune_script_light` stage 1 on its own sample
   graph data for a few steps (needs Vicuna-7B-v1.5 + GraphCLIP-GT, Q4).
5. All downloads stay under `/workspace/.hf_home` or `/workspace/ext/`; no external dependency goes into the
   Our_Pipeline or FLAG-Reproduce venvs.

## 2. Phase 1: PMP and BWGNN alone (YelpChi, AmazonVideo)

- New `experiments/baselines/gnn_eval.py`: loads our graph and split (asserts ids equal `split.json`), DeBERTa text
  embeddings from the pipeline cache (`runs/cache/embeddings`, same file the arms used; checked by SHA), trains with
  `our_pipeline.gnn.pmp` (relation mode `cat`) / `our_pipeline.gnn.bwgnn` (`merge`).
- Model selection (validation AUROC only): reuse the embedding-grid manifests in `experiments/gnn/runs/embeddings/
  {ds}_pmp_cat_l{1,2}`, `{ds}_bwgnn_c{1,2}` (same rule as `make_arm_configs.py`: best depth, ties → lower; chosen grid
  config inside). No new selection run is needed for YelpChi/AmazonVideo.
- Runs: 5 seeds × 5 inits = 25 per cell (seed = data order / dropout, init = weight init, as FLAG-Reproduce).
- Scoring: logits on all nodes → `select_threshold` on validation → `compute_metrics` on test; AUPRC too.
- Output: `experiments/baselines/runs/gnn/<dataset>_<model>/seed<s>_init<i>/{metrics.json,predictions.csv,manifest.json}`.
- Consistency check: the same script on Instagram, Reddit, Amazon Instruments, shown next to the filled FLAG-Reproduce
  numbers (separate table).
- Cost: ~1 GPU-h total.

## 3. Phase 2: FLAG (PMP) and FLAG (BWGNN) (YelpChi, AmazonVideo)

- Adapter `experiments/baselines/adapters/flag_adapter.py`: our graph → flagbench payload (`graph.pt` as in
  `data/benchmark/flag_*_text/`), with our split; relations collapsed to one homogeneous edge set, as flagbench does
  for amazon_text / yelpchi_text (union, duplicates removed, no self loops); text = our `texts.jsonl`. Checks after
  conversion: node count, edge count of the union, split ids identical, labels identical.
- Prompts: YelpChi → `prompts/yelpchi_text` (review nodes). AmazonVideo: our nodes are **reviews** (FLAG's own Amazon
  Video build used user nodes), so use the review-level YelpChi prompt structure, reworded for Amazon Video; logged.
- Sampler: FLAG cosine, 2 hops, **top_k 3** (FLAG's review-dataset value). Variant `flag` (zero-shot LLM, D-001).
- LLM: Gemma-2-9b-it bf16 via vLLM, 550 new tokens, 1,200 chars, 4 GPUs data-parallel. Both caches (discriminative,
  residual) generated once and reused by both backbones.
- Estimate: FLAG's YelpChi (45,954 nodes) took ~8,000 s/GPU for both caches on 4 GPUs. Scaling by node count:
  **YelpChi ~13 GPU-h, AmazonVideo ~7 GPU-h (~5 h wall-clock on 4 GPUs)**. I will measure on 500 nodes first and
  ask before the full run (over 8 GPU-h).
- GNN training: 2 datasets × 2 backbones × 25 runs, minutes each.
- Output: `experiments/baselines/runs/flag/<dataset>_<backbone>/...` (per-run JSON plus our-evaluate rescoring).

## 4. Phase 3: InstructGLM (5 datasets) — CANCELLED 2026-11-29 (B33: over the 1-day budget)

- Code: official repo; the dataset pipeline follows GLBench's Instagram/Reddit variants (they already do binary-ish
  social datasets with Llama-2). Adapter `experiments/baselines/adapters/instructglm_adapter.py` writes the
  `Dataset.py` inputs: node texts, neighbour lists (1-hop and 2-hop, relations collapsed; for multi-relation graphs
  the neighbour lists are sampled as in InstructGLM's own structure prompts), node embeddings for the node tokens
  (DeBERTa-v3, 768-d, in place of GIANT), labels mapped to "Yes"/"No", and our split.
- Task: the dataset's question; prompts = InstructGLM's classification templates with neighbour descriptions.
- Scoring: patch the eval step to read the first-token Yes/No logits (as DGP/Ours) instead of greedy generation;
  patch kept as `experiments/baselines/patches/instructglm_first_token.diff`.
- Caps: target text ≤ 1,024 tokens, max sequence 4,096 (overrides the recipe's 512/2,048); logged.
- 4 epochs (paper); keep the epoch with the best validation AUROC, patience 3 (B31); seeds 0–4. Backbone Llama-v1-7b (B31).
- Estimate (not measured): the 40-epoch GLBench recipe with link + classification losses is ~4–10× an Ours seed,
  so **~5–13 GPU-h per seed, ~130–330 GPU-h for 25 runs**. Measure one epoch on Instagram first and ask.

## 5. Phase 4: GraphGPT (5 datasets) — CANCELLED 2026-11-29 (B34: over the 1-day budget)

- Official recipe per dataset: (a) text-graph grounding pre-training of the graph transformer on our graph and texts
  (`text-graph-grounding/`), or reuse the released Arxiv-PubMed GT (Q4); (b) stage 1 graph matching on our graph
  (self-supervised, all nodes); (c) stage 2 instruction tuning on our train nodes with the dataset question; (d) eval.
- Adapter `experiments/baselines/adapters/graphgpt_adapter.py`: our graph → PyG `Data` (collapsed edges, DeBERTa node
  features), instruction JSONs for stage 1 (graph matching) and stage 2 (Yes/No question per node, subgraph ids), and
  the eval JSON; split asserted.
- Scoring: patch eval to read first-token Yes/No logits; if the graph-token path prevents it, map generated Yes/No to
  scores and tell the user (AUROC would then be from hard labels).
- Estimate (not measured): ~4–8 GPU-h per dataset-seed → **~100–200 GPU-h**. Measure one seed on Instagram first and ask.

## 6. Phase 5: Ours (PMP-cat, BWGNN) on Amazon Instruments — MOVED to the user's 80 GB instance (B36 OOM on A100-40GB, B37)

Status: steps 1 done (B35: PMP-cat depth 2, BWGNN C1); step 2 stopped by an OOM in the Gemma-2 node-summary writer
(B36). The user runs it on an 80 GB instance (B37); steps in TODO.md.


1. `CUDA_VISIBLE_DEVICES=<g> .venv/bin/python experiments/gnn/train_gnn.py ...` for `pmp_cat_l{1,2}` and
   `bwgnn_c{1,2}` only (the corresponding lines of `run_gnn_grid.sh`; amazon_musical has no numeric attributes, so
   no `_num` variants exist), then `make_arm_configs.py amazon_musical` (validation AUROC) and keep only the two
   configs the table needs.
2. Queue `amazon_musical_pmp_cat.yaml` + `amazon_musical_bwgnn.yaml` with `--out experiments/gnn/runs/queue_stage2`.
3. Memory: first seed's peak checked against 40 GB (stage-1 peak 22.4 GB with ~270-token prompts; Amazon prompts
   ~1,114 mean / 1,792 max). Stop on OOM.
4. Estimate: node and metapath summaries for the new neighbour sets plus 5 training seeds, about **20–30 GPU-h per arm,
   40–60 GPU-h total** (~12–15 h on 4 GPUs). Measured ETA after the first seed.

## 7. Phase 6: compile

`experiments/baselines/RESULTS.md` + `results.json` (Macro-F1 / AUROC / AUPRC, mean ± population std, runs, GPU,
GPU-h, prompt tokens, source folder), the Phase 1 consistency table, recipe deviations marked; push to HF.

## 8. Totals

| Phase | GPU-h (estimate) | Downloads |
|---|---:|---|
| 1 GNN | ~1 | none |
| 2 FLAG | ~20 + minutes | MiniLM 90 MB, vLLM venv ~8 GB |
| 3 InstructGLM | 130–330 | base LLM ~13.5 GB, venv ~6 GB |
| 4 GraphGPT | 100–200 | Vicuna-7B-v1.5 ~13.5 GB, GT + data < 1 GB, venv ~8 GB |
| 5 Ours | 40–60 | none |
| **Total** | **~290–610 (3–6.5 days on 4 GPUs)** | ~45 GB |

## 9. Open questions (need answers before the phases that use them)

- **Q1 (Phase 1).** The filled "PMP/BWGNN alone" cells (Instagram, Reddit, Amazon) are FLAG-Reproduce's `baseline`
  variant: upstream PMP/BWGNN code, hidden 32, 5 epochs, **stored features** (GLBench 4096-d Llama-2 features; CARE-GNN
  25 engineered features on Amazon). The task says Phase 1 uses **our** PMP/BWGNN with **DeBERTa text** features. Same
  row, different implementation and inputs. Options: (a) as written (our implementation, DeBERTa); (b) FLAG-Reproduce's
  `text` variant (upstream code, MiniLM text) on our YelpChi/AmazonVideo, matching the FLAG cells' code; (c) both,
  with (a) in the table.
- **Q2 (all).** Filled FLAG cells report sample std (ddof 1); rule 2 says population std. Report new cells with ddof 0
  and add a footnote, or also give ddof 1 for the FLAG rows?
- **Q3 (Phase 3).** InstructGLM base LLM: (a) Llama-2-7b-hf (GLBench's choice, closest to the paper's Llama-7B v1, which
  has no official HF release; gated, ~13.5 GB); (b) Gemma-2-9b-it like Ours (needs porting the custom
  `modeling_llama.py` node-token path to Gemma-2: a larger patch and a recipe change).
- **Q4 (Phase 4).** GraphGPT: Vicuna-7B-v1.5 as in the paper (~13.5 GB), and the graph transformer either (a)
  pre-trained per dataset with text-graph grounding (official recipe, extra cost) or (b) the released Arxiv-PubMed GT
  (cheaper, domain mismatch).
- **Q5 (Phases 3–4).** Epoch selection: the recipes train a fixed number of epochs. Pick the epoch on validation AUROC
  (like Ours) or validation loss (like DGP)?
- **Q6 (Phase 3).** The InstructGLM recipe is 40 epochs; at ~5–13 GPU-h/seed that is the biggest cost. Keep it, or
  cap epochs with validation early stopping (a recipe change)?
