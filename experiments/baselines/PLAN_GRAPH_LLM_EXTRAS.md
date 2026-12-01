# Plan: LLaGA, GraphAdapter, GraphText (graph-based LLM extras)

Status: **DRAFT before pilots** (2026-11-30). The pilot numbers (time, peak memory, projected GPU-h) are filled in
after step 1; the run/skip decisions below then follow the budget rule automatically.

## Budget and hardware

- 2 × NVIDIA A100-SXM4-80GB on this instance; 87 GB of disk free (after B41).
- Budget: 24 h wall-clock on 2 GPUs = **48 GPU-h** for all three methods. Keep ≥ 10 % spare, so **43 GPU-h usable**.
- The clock starts when both GPUs are free of the earlier work: Phase 5 ends about 06:30 UTC and the DGP Reddit pilot about 07:00.
  The Phase 5 wrap-up (HF backup, report) runs on CPU and does not use the budget.
- Priority: LLaGA → GraphAdapter → GraphText. A method only starts if its projected full cost fits what is left.
  If it doesn't fit: (a) fewer seeds (min 3), (b) drop the most expensive dataset, (c) skip. Never cut the recipe.

## Shared setup (all three)

- Data: `Our_Pipeline/data/processed/<name>/` for yelpchi, amazonvideo, instagram, reddit, amazon_musical.
  Only amazon_musical is on this instance; the other four are downloaded from HF (226 MB in total) and checked against `graph.json`.
- Labelled split sizes (train/val/test): YelpChi 1,348/1,348/13,479; AmazonVideo 1,299/1,299/7,425; Instagram 794/794/6,358;
  Reddit 1,839/1,839/14,711; Amazon Instruments 2,591/864/5,184. Every adapter asserts its ids equal `split.json`.
- Graph: relations collapsed to one homogeneous graph by union, duplicates removed, as in the FLAG adapter (B18).
- Question: the dataset's own yes/no question, the same as the DGP / Ours rows.
- Scoring: a per-node P(yes) for val and test → `our_pipeline.evaluate` (`select_threshold` 0.05–0.95 on val, then
  test Macro-F1, AUROC, AUPRC); mean ± population std over seeds 0–4.
- Code: the GLBench copies in `FLAG-Reproduce/methods/glbench/models/predictor/{LLaGA,GraphAdapter,GraphText}`.
  Each is diffed against its official repo, and the official code wins if the copy is stale.
  Each method gets its own venv under `/workspace/ext/<method>/` (not the Our_Pipeline / FLAG venvs).
  Adapters live in `experiments/baselines/adapters/`, patches in `experiments/baselines/patches/`, outputs in `runs/<method>/<dataset>/seed<s>/`.
- Every run writes a manifest: GPU, torch/CUDA, runtime, peak memory, ids hash.

## 1. LLaGA (Chen et al., ICML 2024)

- Official code: github.com/VITA-Group/LLaGA (the arXiv version points to github.com/ChenRunjin/LLaGA); GLBench copy in FLAG-Reproduce.
- Recipe (README + `scripts/train.sh`): the LLM is **frozen**; only the graph projector is trained (`tune_mm_mlp_adapter`, linear projector).
  Neighbourhood-detail template "ND" (2 hops, 10 sampled neighbours), 1 epoch, lr 2e-3, cosine schedule, bf16, max length 4,096.
- Base LLM: **`lmsys/vicuna-7b-v1.5-16k`** (official README; the GLBench script uses Llama-2-7b instead).
  13.5 GB, access OK, revision `c8df3ca4`. It's a new download: the plain vicuna-7b-v1.5 deleted in B41 is a different model.
- Node features: DeBERTaV3 text embeddings from the pipeline (the same as the GNN rows). LLaGA takes any embedding
  (`pretrained_embedding_type`) and does not need its own encoder. Logged as a deviation from the paper's SimTeG/SBERT.
- Scores: the first-token Yes/No logits (the copy already has `eval/eval_pretrain_logit.py` that reads yes/no logits) → softmax → P(yes).
- Adapter: our graph + split + DeBERTa embeddings → LLaGA's `processed_data.pt` and the sampled-neighbour / instruction jsonl files.
- Pre-pilot guess: about 0.2–0.5 GPU-h per run (frozen 7B, about 1–2.6k training prompts, about 8–17k val+test prompts),
  so **5–12 GPU-h** for 25 runs. To be measured.

## 2. GraphAdapter (Huang et al., WWW 2024)

- Official code: github.com/zjunet/GraphAdapter; GLBench copy in FLAG-Reproduce (`run.sh`).
- Recipe: Llama-2 is **frozen**. Steps:
  1. `preprocess.py --type pretrain`: Llama-2 token embeddings of every node's text (max length 1,024).
  2. `pretrain.py`: a GraphSAGE adapter (2 layers, hidden 64) is pre-trained with Llama-2's LM head on next-token prediction, 15 epochs.
  3. `preprocess.py --type prompt`: prompt embeddings.
  4. `finetune.py`: classification head, which outputs class probabilities, so P(yes) is available directly.
- Base LLM: **`meta-llama/Llama-2-7b-hf`** (13.5 GB). **Your HF token currently has no access (403, gated)**; see the questions.
- Encoder: the method requires its own (Llama-2 hidden states), so DeBERTa is not used. Logged.
- Seeds: the official script pre-trains once per dataset and seeds the fine-tune. Plan: pre-train once per dataset,
  fine-tune seeds 0–4, logged as following the official script.
- Risks:
  - Disk. The token-level embeddings are large (the README says 300 GB for Arxiv at 169k nodes). YelpChi (67k nodes)
    could need tens of GB, so datasets are preprocessed one at a time and their temporary embedding files are deleted after the fine-tunes.
  - Prompt template: the dataset prompts in `prompt_config.py` are written per dataset, so I add ours with the same yes/no question.
- Pre-pilot guess: preprocessing about 0.3–1 GPU-h per dataset (Llama-2 forward over all nodes), pre-training about 1–3 GPU-h,
  fine-tunes minutes, so **10–20 GPU-h**. To be measured.

## 3. GraphText (Zhao et al., 2023)

- Official code: github.com/AndyJZhao/GraphText; GLBench copy in FLAG-Reproduce. Docker is recommended, but I can't run
  Docker here, so it gets a venv instead (versions from the Dockerfile).
- Recipe: a graph-syntax tree of each node's neighbourhood is turned into text, then instruction fine-tuned (`run_sft.py`,
  DeepSpeed). The original LLM weights are frozen (`frozen_ori_llm_parameters`), with LoRA off (`lora.r=-1`). Batch 16, max length 1,024.
- Base LLM: `llama2-7b-hf`, the same gated repo as GraphAdapter.
- Open point: training length. The GLBench `run.sh` uses `total_steps=10000` (Cora); the official `configs/exp/sft.yaml`
  default is 700. I'll use what the official repo documents for node classification and log it. 10,000 steps × 25 runs is very
  likely over budget, and the budget rule then decides (fewer seeds or datasets, or skip).
- Scores: GraphText generates a short answer. I'll try to read first-token Yes/No logits; if the code only gives text, I map
  Yes/No to a 0/1 score and say so (AUROC from hard labels).
- Pre-pilot guess: **highly uncertain**, from about 20 GPU-h (700 steps) to over 200 GPU-h (10,000 steps) for 25 runs.

## Steps

0. Setup (no training): fetch the four missing datasets; three venvs; download Vicuna-7B-v1.5-16k, and Llama-2-7b once access exists;
   diff each GLBench copy against the official repo, then run each method's own smoke test.
1. Pilots on Instagram, seed 0 (one epoch / stage each); fill this file with measured time, memory and projections; decide
   seeds/datasets per the budget rule, then run.
2. Full runs, LLaGA → GraphAdapter → GraphText, one job per GPU. Then `LLAGA_REPORT.md`, `GRAPHADAPTER_REPORT.md`, `GRAPHTEXT_REPORT.md`,
   costs in `collect_costs.py` / `COSTS.md`, and an HF backup after each method.
3. Compile `RESULTS_GRAPH_LLM_EXTRAS.md` / `.json`, then push to HF.

Decision numbering continues at **B42** (B38–B41 already used by Phase 5 work on this instance).


## Outcome (2026-12-01, B65–B66)

| Method | Datasets | Runs | GPU-h used | Status |
|---|---|---:|---:|---|
| LLaGA | 5 | 25 | 6.3 | done 2026-11-30 11:52 UTC |
| GraphAdapter (Llama-2-13B) | 5 (YelpChi added by the user, B62) | 25 | 14.4 | done 2026-12-01 08:57 UTC |
| GraphText | — | 0 | 0 | skipped (B53) |

The total is 20.7 GPU-h of the 48 budget (failed attempts excluded; listed in `COSTS.md`). YelpChi finished about 3 h after the 06:00 UTC deadline, with the user's approval (B62). Results: `RESULTS_GRAPH_LLM_EXTRAS.md`; reports: `LLAGA_REPORT.md`, `GRAPHADAPTER_REPORT.md`.
