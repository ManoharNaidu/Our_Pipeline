# DGP-Reproduce pipeline inventory

Repo: `/home/Ubuntu/Desktop/MajorProject/DGP-Reproduce`. Read-only; nothing in it was changed. All paths below are relative to that repo; `file:N` = line N. `S:` = `src/dgp_repro/`.
Not opened: `checkpoints/`, `.venv`, `datasets/cache/`, any top-level `Experiments`. Repo has no `.git` directory, so commits come only from run manifests. Run-based facts come from `results/raw/gs_G0_seed0_dd0b80a7a2/` ("G0 manifest"), `results/raw/dr_R0_seed0_a1e63bf98c/` and `results/raw/sel_yelpchi_seed0_c05d587d83/` ("sel manifest").

End-to-end entry points: `scripts/prepare_data.py` -> `scripts/build_mdk.py` (`until="mdk"`, `:21`) -> `scripts/generate_summaries.py` (`:26`) -> `scripts/train.py` (`:24`) -> `scripts/evaluate.py`. Orchestration: `S:experiment.py` and `S:pipeline.py`. Config inheritance: `S:config.py:43-60`; defaults in `configs/models/dgp.yaml`.

## 1. Data prep

| Item | What | Where |
|---|---|---|
| Registry | `build_graph` handles amazonvideo, yelpchi, synthetic, proprietary (raises); anything else raises "unknown dataset" | `S:data/__init__.py:19-34` |
| Container | `HeteroGraph`: one CSR per relation, texts, numeric, labels (1/0/-1) | `S:data/graph.py:19-28` |
| On-disk format | `relation_<R>.npz`, `numeric.npy`, `labels.npy`, `texts.jsonl`, `graph.json`, plus `split.json` | `S:data/graph.py:71-83`, `S:data/__init__.py:55` |
| Relations | Shared key, `A = B B^T`, diagonal removed, binary | `S:data/relations.py:32-39` |
| CLI | Build, check against `expected`, refuse on mismatch unless `--allow-mismatch`, save, delete old split, re-create split; `--probe` compares relation definitions | `scripts/prepare_data.py:42-72`, `:21-39` |

Datasets:

| Dataset | Built by | Label | Relations | Numeric | Nodes / edges / positives | Split tr/va/te |
|---|---|---|---|---|---|---|
| amazonvideo | `S:data/amazon.py:114-128` | votes>=1 and helpful ratio <0.5 = 1; zero votes = 0 (`:81-88`, config `zero_vote_label: benign`) | RUR, RPR, RSR = same rating+week, no product scope, Saturday weeks (`:91-100`, `configs/datasets/amazonvideo.yaml:15-19`) | rating only; vote counts excluded (`:29-30`, `:122`) | 37,126 / 9,883,406 / 4,379 (`yaml:33-37`) | 1299/1299/7425 (`yaml:40`) |
| yelpchi | `S:data/yelpchi.py:90-102` from canonical `reviews.jsonl` (`:13-14`) | label field; -1 in source -> 1 (`scripts/convert_yelpchi_mirror.py:43`) | RUR; RSR, RTR scoped to product (`:67-75`, `configs/datasets/yelpchi.yaml:15-20`) | rating | 67,395 / 17,486,608 / 8,919 (`yaml:27-31`) | 1348/1348/13479 (`yaml:34`) |
| reddit | `scripts/convert_flag_datasets.py:63-74`, `:91` | FLAG's | URU | none | 18,389 / 42,824 / 1,672 (`configs/datasets/reddit.yaml:14-18`) | 1839/1839/14711 (`:21`) |
| instagram | same, `:91` | FLAG's | UFU | none | 7,946 / 76,058 / 722 (`configs/datasets/instagram.yaml:15-18`) | 794/794/6358 (`:21`) |
| amazon_musical | `scripts/convert_flag_datasets.py:77-87` | CARE-GNN; unlabelled users = -1 (`:81`) | UPU, USU, UVU | none | 11,944 / 9,557,648 / 821 (`configs/datasets/amazon_musical.yaml:16-20`) | 2591/864/5184 (`:23`) |

- FLAG conversions need a sibling `../FLAG-Reproduce` and its `flagbench` package, `scripts/convert_flag_datasets.py:29-34`, run in FLAG's environment (`:3-7`).
- Yelp mirror: unofficial; row join evidence is statistical, not proof; dates did not reproduce CARE-GNN's same-month relation (412,824 vs 1,147,232), `scripts/convert_yelpchi_mirror.py:6-10`, `:17`.
- Targets = train+val+test only (`S:data/splits.py:40-41`); other nodes appear only as neighbours.

Split logic (`S:data/splits.py:64-84`):
- Pool = labelled nodes (`:66`). `default_rng(seed)` permutes each class once (`:71-73`).
- Drawn in order test, val, train; each stratified with largest-remainder rounding (`:54-61`, `:76-83`).
- One fixed split: `seed: 0` for both paper datasets (`amazonvideo.yaml:41`, `yelpchi.yaml:35`); training seeds never change it (`splits.py:11`).
- `load_split` reuses `split.json`, else creates it (`S:data/__init__.py:54-61`). FLAG datasets write FLAG's indices directly (`convert_flag_datasets.py:56`).

## 2. Metapaths

- Enumeration: every relation sequence of length 1..K, shortest first, repeats allowed, `S:mdk/adjacency.py:26-34`. Count = R + ... + R^K (`:9-11`).
- Relation order comes from `dataset.graph.relations`, else graph order, `S:pipeline.py:144-145`.
- Names: `"-".join(path)`, e.g. `RUR-RPR`, used in prompts and cache keys, `S:mdk/adjacency.py:37-39`.
- K: `dgp.K: 2`, grid {1,2,3}, `configs/models/dgp.yaml:7`, `:77`. Sweeps: `configs/experiments/ext/K1.yaml`, `K3.yaml`.
- G0 metapaths (12): RUR, RPR, RSR, RUR-RUR, RUR-RPR, RUR-RSR, RPR-RUR, RPR-RPR, RPR-RSR, RSR-RUR, RSR-RPR, RSR-RSR (G0 manifest `prompt_metadata.metapaths`).
- The same K sets both hop length (`S:pipeline.py:145`) and diffusion steps (`S:pipeline.py:172`, `S:mdk/diffusion.py:119`). A public package should keep this visible or split it deliberately.

## 3. MDK trimming

| Step | Code | Where |
|---|---|---|
| Neighbours N_P(v) | Rows of A_P for targets, chunks of 2048, target removed from its own set | `S:mdk/adjacency.py:77-101` |
| Features X | DeBERTaV3 mean-pooled over non-padding tokens, max_length 512, float32, concat numeric, no scaling | `S:embeddings/text.py:59-78`, `:91-107`; `configs/models/dgp.yaml:17-18`, `:33-36` |
| Transition | T = D^-1 A_P; applied as a sparse chain, A_P never formed in weighted mode; zero-degree rows stay zero | `S:mdk/diffusion.py:70-103`, `:48-53` |
| Operator (default `paper_eq6`) | (1/K) sum_{k=0..K} T^k; variants `mean_k0`, `walk_only` | `S:mdk/diffusion.py:35-45`, `configs/models/dgp.yaml:15` |
| Embedding | H = Z X iteratively | `S:mdk/diffusion.py:106-122` |
| Distance | L2 between diffused embeddings of target and candidate | `S:mdk/distance.py:16-22` |
| Top-M | `lexsort` by distance, tie-break node id; keeps all if fewer than M | `S:mdk/trimming.py:28-34` |
| Per-path driver | `trim_metapath`, records sizes, raw tokens, stats | `S:mdk/trimming.py:59-106` |
| w/o MDK | M random neighbours, seeded (`mdk.random_seed: 0`) | `S:mdk/trimming.py:37-42`, `configs/models/dgp.yaml:19` |
| Adjacency mode | `weighted` (path counts, default) or `binary` (needs A_P built) | `S:mdk/diffusion.py:17-21`, `configs/models/dgp.yaml:16` |
| Cache | `datasets/cache/mdk/<key>/<metapath>.npz`; key fields at `S:pipeline.py:156-162`; save/load `:105-124` | `S:pipeline.py:163-178` |

- M: `dgp.M: 4`, grid {2,4,8,16}, `configs/models/dgp.yaml:8`, `:78`.
- The MDK key contains the token counter name (`S:pipeline.py:162`), so Gemma and Qwen get different keys despite identical neighbours (`results/gemma_swap/checks/mdk_identity.md:3`). Raw-token counts differ, neighbours do not (`:7-18`).
- Tests: `tests/unit/test_mdk.py` (15 test functions; operator equivalence `:143`, `:150`).

## 4. Summarisation

| Level | What | Where |
|---|---|---|
| Node s_u | Each trimmed neighbour once, from raw text; target nodes never summarised | `S:summarization/pipeline.py:6-7`, `:56-63`; `S:pipeline.py:202-208` |
| Metapath S_P(v) | Node summaries of trimmed neighbours joined by `\n`, closest first, summarised per (target, metapath) | `S:summarization/pipeline.py:22`, `:71-72`, `:75-86`; `S:pipeline.py:225-243` |
| Template | Task-agnostic by default; both levels use the same instruction | `S:summarization/base.py:96-99`, `configs/models/dgp.yaml:28-30`, `prompts/dgp/node_summary.txt`, `metapath_summary.txt` |
| Budgets | `B_node: 10`, `B_meta: 10`, grid {10,20,40,80}; generation cap `4*B+16` unless `enforce_budget` | `configs/models/dgp.yaml:9-10`, `:43-45`, `S:summarization/qwen.py:43-46` |
| Decoding | Frozen model, greedy, bf16 on GPU, left padding, `enable_thinking=False`; input over `max_input_tokens` (4096) raises rather than truncates | `S:summarization/qwen.py:29-35`, `:38-41`, `:74-82`; `configs/models/dgp.yaml:46` |
| Numeric a_P(v) | Mean of trimmed neighbours' numeric vectors, target excluded, None if empty; rounded only in the prompt (2 decimals) | `S:summarization/numeric.py:16-21`; `S:prompts/builder.py:38-39`; `configs/models/dgp.yaml:11` |
| Shards | `DGP_GEN_SHARD=i/n`; slice by sha1 of key; only text stages allowed; MDK must exist first | `S:summarization/pipeline.py:25-38`; `S:pipeline.py:135-137`, `:168-170` |
| Backends | `qwen` (any HF chat model), `cached`, `mock` | `S:summarization/base.py:84-93` |
| Cached-only | `name` = writer's model id, so keys match; any miss raises; `complete` too | `S:summarization/base.py:64-81`; test `tests/unit/test_cached_summarizer.py` |
| source_mdk_cache | Cached backend only; reads the writer's MDK key for metapath store | `S:pipeline.py:231-235`; `configs/experiments/gemma_swap/X0.yaml:13`, `QG0.yaml:13` |
| Target texts (extension) | Optional disc/resid text per target | `S:pipeline.py:312-331` |

TextStore (`S:utils/cache.py:46-87`):
- Append-only JSONL at `datasets/cache/<stage>/<key>/summaries.jsonl`, rows `{key, text, generated_tokens}` (`S:summarization/pipeline.py:51`).
- One `O_APPEND` write per batch for shard safety (`:73-84`). Half-written lines are skipped on load (`:57-60`). Later duplicates overwrite in memory (`:61`).
- Entry keys: node = `str(u)` (`S:summarization/pipeline.py:59`); metapath = `{target}|{metapath}|{sha1(neighbour ids)[:12]}` (`:66-68`).
- Store keys = first 16 hex of sha1 of sorted JSON metadata (`S:utils/cache.py:24-26`).
  - node_summaries: dataset, summarizer, prompt_version, template, B_node (`S:pipeline.py:204-205`).
  - metapath_summaries: dataset, summarizer, prompt_version, node_template, template, node_summary, B_node, B_meta, mdk_cache (`S:pipeline.py:236-239`).
  - target text: as node, plus role, optional truncate_chars (`S:pipeline.py:316-320`).
- Gaps in keys: template content, model revision and decoding settings are absent. `S:summarization/base.py:67` says keys hold the summarizer name, not loading options. A template edit without a `VERSION` bump reuses stale text.
- Store size can exceed need: Qwen node store count 36,261 vs 35,747 expected (`results/gemma_swap/checks/text_checks.md` table, column format `scripts/gs_checks.py:130`). Cause not verified.

## 5. Prompts

- Arm G0 = experiment `gs_G0`: `configs/experiments/gemma_swap/G0.yaml:2-5` -> `disc_resid/R0_baseline.yaml` -> `dgp_amazon.yaml` -> `configs/models/dgp.yaml`, plus overlay `_gemma.yaml`.
- Final template for G0 = `prompts/dgp/final_prompt.txt`: no arm sets `templates` (G0 manifest `config.templates` = None), so `S:pipeline.py:264-265` passes None and `S:prompts/builder.py:34`, `:63` load the default.
- `final_prompt.txt` contents: `Target: {target_text}` / `Metapaths:` / `{metapath_blocks}` / `Question: {question}` (`:1-4`). Field labels are from paper Figure 3, layout reconstructed (`prompts/dgp/PROVENANCE.md:15`).
- Block format: `- RTR-RSR: <summary> (neighbor mean: rating=1.67)`; empty set = `- RSR: no neighbors` (`S:prompts/builder.py:42-54`, `PROVENANCE.md:20`, `:26`).
- Question: `dataset.task.question`, default "Is this fraud?" (`S:pipeline.py:258`, `configs/datasets/amazonvideo.yaml:45`).
- `prompt_version` = contents of `prompts/dgp/VERSION` = `v1-reconstruction` (`S:summarization/base.py:18-19`, `prompts/dgp/VERSION:1`). Recorded in `prompt_metadata` (G0 manifest).
- Target truncation:
  - Final prompt: first `dgp.max_target_tokens` (1024) tokens of raw text, decoded back (`configs/models/dgp.yaml:12`, `S:experiment.py:58-61`, `S:models/qwen_classifier.py:33-40`, applied `S:pipeline.py:267`). Uses the classifier's tokenizer; skipped for mock.
  - G0: 94 of 10,023 targets truncated; mean prompt 540 tokens, max 1,598 (`results/token_usage/token_usage_gs_G0.json`).
  - `classifier.max_seq_len: 4096` raises, never cuts (`S:models/qwen_classifier.py:92-95`, `configs/models/dgp.yaml:53`).
  - Extension target text: `truncate_chars` 1200 (`S:pipeline.py:318-321`, `configs/experiments/disc_resid/R1_disc.yaml:8`).
- Other final templates: `zs_final.txt` (S0, GS0; `configs/experiments/zs_qwen/S0.yaml:7`) hard-codes "Amazon Instant Video" (`prompts/dgp/zs_final.txt:2`); `dr_final_disc.txt` (R1 family); `final_prompt_disc*.txt`, `final_prompt_resid.txt` (ext).
- Target-only prompt removes the metapath section by exact string match (`S:prompts/builder.py:23`, `:68`). That string is not in `zs_final.txt`, so target-only + zs would leave an empty section (read from code, not run).
- `relation_labels` in dataset configs is unused: no reference in `src`, `scripts` or `tests` by grep, though `configs/datasets/amazonvideo.yaml:27` says they are used in prompts. Prompts show acronyms.

## 6. Classifier and readout

| Item | Value | Where |
|---|---|---|
| Class | `QwenFraudClassifier`; model-agnostic by `model_id` | `S:models/qwen_classifier.py:43-74`; `configs/experiments/gemma_swap/_gemma.yaml:2` |
| Base | `Qwen/Qwen3-8B` default; G0: `google/gemma-2-9b-it` rev `11c9b309...` | `configs/models/dgp.yaml:49-50`; `_gemma.yaml:14-15` |
| Precision | `canonical` = bf16; `memory_optimized` = 4-bit NF4 | `S:models/qwen_classifier.py:56-65` |
| Attention | Optional `attn_implementation`; Gemma uses `eager` for classifier and writer | `S:models/qwen_classifier.py:54-55`, `S:summarization/qwen.py:31`, `_gemma.yaml:8`, `:16` |
| Memory guard | `max_batch_tokens_sq: 67108864` for eager writer | `_gemma.yaml:12`, `S:summarization/qwen.py:48-66` |
| LoRA | r=8, alpha=16, dropout=0.05, targets q/k/v/o_proj, bias none, CAUSAL_LM; fails if a target is missing | `configs/models/dgp.yaml:54-59`, `S:models/qwen_classifier.py:77-87` |
| Gradient checkpointing | on | `configs/models/dgp.yaml:52`, `S:models/qwen_classifier.py:69-71` |
| Rendering | Single user turn, generation prompt, `enable_thinking=False`, no system message; `add_special_tokens=False` | `S:models/qwen_classifier.py:27-30`, `:91`; `prompts/dgp/PROVENANCE.md:30-34` |
| Label tokens | Resolved at run time; each must be one token, round-trip, and tokenize as one appended token after a rendered prompt; else `LabelTokenizationError` | `S:models/label_tokens.py:32-68`, `S:models/qwen_classifier.py:73-74` |
| Recorded ids | Qwen Yes 9454, No 2753 (sel manifest); Gemma Yes 3553, No 1294 (G0 manifest); `boundary_checked` True | `label_tokens` in manifests |
| Answer position | Left padding, `logits_to_keep=1`, `logits[:, -1, :]` | `S:models/qwen_classifier.py:51`, `:89-98` |
| Loss (Eq. 13) | Cross-entropy over FULL vocabulary to Yes/No token | `S:models/readout.py:25-27` |
| Probability (Eq. 14) | Softmax over only Yes and No logits | `S:models/readout.py:30-33` |
| Adapter state | Trainable params to CPU for epoch checkpoints | `S:models/qwen_classifier.py:120-127` |
| Mock | `MockLLM` for CPU path | `S:models/mock_llm.py:35-66` |

- Risk: the summarizer tokenizes with default special tokens (`S:summarization/qwen.py:73`), unlike the classifier (`S:models/qwen_classifier.py:91`). If Gemma's chat template already holds BOS, G0's writer input has a second BOS. Harmlessness for Qwen and BOS behaviour for Gemma: not verified.
- `gather_last_logits` is used only by tests (`S:models/readout.py:36`, `tests/unit/test_pipeline_parts.py:83`). `residual_uniform_loss`, `orthogonality_loss` are extension only (`S:models/readout.py:43-53`).

## 7. Trainer

`S:training/trainer.py`, called from `S:experiment.py:128-129` with train and val data only.

- Loop (`:144-177`): AdamW, seeded per-epoch permutation (`:126`, `:146`), batch 4, up to 10 epochs, grad clip 1.0, weight decay 0, accumulation 1, lr 1e-4 (`configs/models/dgp.yaml:62-69`).
- Each epoch: val loss and probabilities from one pass (`:171`, `:105-118`), `compute_metrics` at threshold 0.5 (`:172`), append to `training_log.jsonl` (`:175-177`).
- Legacy mode (`selection_rules` unset): keep lowest val loss; stop after 2 non-improving epochs (`:190-197`, `configs/models/dgp.yaml:66`).
- Multi-rule mode (`training.selection_rules` set): never stops early; every rule tracked on one trajectory (`:134`, `:179-188`).

| Rule | Parsed | Behaviour | Where |
|---|---|---|---|
| loss_es2 | val_loss, patience 2 | Best epoch up to simulated stop; paper rule as reconstructed | `:45-51`, `:54-70` |
| auroc_all | val_auroc, no patience | Best over all epochs run | same |
| auroc_es2 | val_auroc, patience 2 | Simulated stop | same |
| auroc_es3 | val_auroc, patience 3 | Simulated stop | same |

- Configured: `configs/experiments/sel/S1_yelp.yaml:8-9`, `S1_amazon.yaml:10-11`, `primary_rule: loss_es2`. Default primary = first rule (`trainer.py:201`).
- After training: states kept in memory only for epochs some rule currently keeps (`:182-187`); primary state restored (`:199-208`). Test: `tests/unit/test_selection_rules.py`.

`metrics.json` (`S:experiment.py:169-176`; example keys from sel manifest run):
- `seed`, `best_epoch`, `val`, `test`. Each split: `macro_f1`, `auroc`, `auprc`, `macro_f1_at_0.5`, `threshold`.
- Multi-rule adds `primary_rule` and `selection`: `{rule: {epoch, val, test}}` (`:163`, `:171-173`). Top-level `val`/`test` = primary rule; example: top-level test AUROC 78.77 equals `selection.loss_es2`.

Per-rule predictions:
- One test pass per distinct kept epoch (`S:experiment.py:157-162`); `predictions_epoch<e>.csv` for each, `predictions.csv` for primary (`:175`). Example: epochs 3, 4, 7 for rules 3, 7, 4, 7 in `results/raw/sel_yelpchi_seed0_c05d587d83/`.
- Only the primary adapter is saved, to `checkpoints/<run_id>` (`S:experiment.py:165`, `:186-187`).

## 8. Metrics and threshold

`S:metrics/classification.py`:
- AUROC = `roc_auc_score`; AUPRC = `average_precision_score`; both ×100; NaN if one class (`:52-62`).
- Threshold grid: `np.linspace(0.05, 0.95, 19)`, predict fraud if `p > t` (`:27`, `:37-39`). First best validation Macro-F1 wins; start value 0.5 (`:42-49`).
- `evaluate_split`: threshold from val, applied to val and test; adds `macro_f1_at_0.5` (`:65-73`). Grid rule mirrors ConsisGAD's evaluation (`:8-9`).
- Seed aggregate: mean and population std (ddof=0) (`:76-84`).
- Unlabelled -1 reaching evaluation raises (`:30-34`).

Evaluation code:
- `S:experiment.py:169-170` for per-run metrics; `:212-219` aggregates all finished seeds of one config hash to `results/aggregated/<experiment>.json`.
- `scripts/evaluate.py:27-34` recomputes from `predictions.csv` (6-decimal `p_fraud`, `S:experiment.py:149`) and writes `results/tables/main_results.*` (`:97-99`).
- `scripts/evaluate.py:83` groups by experiment/dataset/mode, not config hash, so reusing an experiment name mixes configs. `S:evaluation/reporting.py:66-84` holds the paper comparison.

## 9. Stats

Seed-level standard, `scripts/stats_standard.py`:
- Unit = seed; two-sided paired t, 95% t-interval, per metric of `metrics.json` `test` (`:9-11`, `:91-99`).
- Holm: family per experiment and global (`:65-71`, `:100-106`). Current output: 123 tests (`results/stats/all_comparisons.json`, `n_tests`).
- `exp@rule` reads `metrics.json["selection"][rule]["test"]` (`:74-81`). Comparisons listed `:33-61`. Wilcoxon deliberately unused (`:17`).
- Writes `results/stats/all_comparisons.{md,json}` (`:132-133`).

Bootstrap, separate per-study code:
- `scripts/dr_analysis.py:compare` (`:55-99`): paired over test reviews, `N_BOOT = 2000` (`:33`), `default_rng(0)` (`:78`), same indices for all seeds and both runs (`:80-85`), percentile CI of seed-averaged Δ, AUROC and AUPRC only (`:86`). Also McNemar exact (`:92-97`), paired t and Wilcoxon (`:69-70`).
- `scripts/sel_analysis.py:boot_ci` (`:47-60`): same design, `B = 2000` (`:28`), seed 0 (`:49`); Holm over 3 rules × 3 metrics (`:63-69`, `:105`, `:117`).
- Holm also in `scripts/x0_analysis.py:36`, imported by `ctl_analysis.py:23` and `qg0_analysis.py:26`. Same algorithm three times; a public package needs one.
- Run lookup: `runs(prefix)` matches the exact experiment name and keeps one run per seed (`scripts/dr_analysis.py:36-42`). Multiple config hashes for one name are not distinguished.

## 10. Run manifests and queues

Under `results/raw/<experiment>_seed<k>_<config_hash>/` (`S:experiment.py:107-108`; hash `:37-38`):

| File | Written at | Content |
|---|---|---|
| `metrics.json` | `S:experiment.py:176` | Section 7. Its presence skips the run (`:109-110`) |
| `predictions.csv`, `predictions_epoch<e>.csv` | `:143-149`, `:162`, `:175` | node, split, label, p_fraud for val and test |
| `training_log.jsonl` | `S:training/trainer.py:175-177` | Per-epoch records |
| `run_manifest.json` | `S:experiment.py:177-185`, `S:utils/provenance.py:66-79` | written, git_commit, environment, full config, run_id, experiment, seed, mode, device, runtime_seconds, train_seconds, best_epoch, rule_epochs (if any), label_tokens, peak_memory, prompt_metadata, dataset_summary, split_sizes, split_seed |

Elsewhere:
- `results/token_usage/token_usage_<exp>.{csv,json}` (`S:experiment.py:206`).
- `results/aggregated/<exp>.json` (`:217-219`).
- Prompts: `datasets/cache/prompts/<exp>_<hash>.jsonl` (`scripts/generate_summaries.py:33-37`).
- Cache `metadata.json` sidecars (`S:utils/cache.py:36-40`).

Provenance limits: sampled commits end in `-dirty` (G0, dr_R0, sel manifests). `S:utils/provenance.py:22` adds the suffix. So commit alone does not pin code.

Queues: shell or Python runners build prompts once, then call `scripts/train.py` per seed, usually in two GPU lanes, logging events to `results/<study>/status.jsonl` and relying on `metrics.json` skip (`scripts/ctl_queue.sh:15-32`, `sel_queue.sh:17-38`, `x0_queue.sh:30-41`); older `dr_queue.sh:8-14` uses `done/<job>` files; `scripts/gs_queue.py:1-20` adds GPU slots, shard jobs and a runtime gate. Hard-coded machine paths (`../envs/dgp-fa/bin/python`, `/workspace/...`, `/venv/main`) appear in them.

## Test-set leakage review

No direct label leak found in prompts, MDK or summaries. Code guards are stated at `S:pipeline.py:19-20`. The summarisation module takes only texts (`S:summarization/pipeline.py:9-10`, `:56-58`). `train()` receives no test data (`S:experiment.py:128-129`).

| # | Risk | Severity | Evidence |
|---|---|---|---|
| 1 | Selection rule picked after seeing test. E19 scores test at every rule's epoch; `auroc_all` shows +3.24 AUROC, +12.96 AUPRC against `loss_es2`. Adopting it from this table is test-set selection. Plan says no selection uses test; primary stays `loss_es2`. Later FLAG-dataset configs keep "paper stopping rule" | Highest; process risk | `S:experiment.py:155-163`, `results/sel/e19.md:9-19`, `research/hparam_search_plan.md:128-132`, `configs/experiments/flagdata/reddit.yaml:1-2` |
| 2 | Transductive text. All node texts are embedded; test and non-split nodes can be neighbours of train targets, so their summaries enter training prompts. No labels pass, but this is not an inductive setup | Document it | `S:pipeline.py:100`, `:202`; `S:mdk/adjacency.py:77-101` |
| 3 | No temporal split: random stratified split; neighbours can postdate the target | Document it | `S:data/splits.py:71-83`, `S:data/amazon.py:91-100` |
| 4 | Same val set picks epoch and threshold, so val metrics are optimistic; test is unaffected | Low | `S:training/trainer.py:171-173`, `S:metrics/classification.py:65-69`, plan `:50` |
| 5 | Stratification reads all labels including test; expected, fixes prevalence | Low | `S:data/splits.py:73` |
| 6 | Extension D lines carry class verdicts in 92.37% of Qwen lines (model-written from text, never from labels). Not in G0 | Exclude from package | `results/gemma_swap/checks/text_checks.md` table, `prompts/dgp/PROVENANCE_DR.md:11`, `:15-17` |
| 7 | Split drift: `load_split` silently redraws if `split.json` is missing, which would replace FLAG's split on FLAG datasets | Integrity, not leak | `S:data/__init__.py:54-61`, `configs/datasets/reddit.yaml:21` |

Leak control checked and sound: Amazon vote counts stay out of numeric and relations (`S:data/amazon.py:29-30`, `:94-99`, `:122`). Baselines' leakage: not verified.

## External dependencies and licences

Code and runtime:
- Declared: numpy, scipy, scikit-learn, pandas, pyyaml, matplotlib, torch; extras transformers>=4.56, tokenizers, peft, accelerate, sentencepiece, protobuf; dgl for baselines (`pyproject.toml:12-20`, `:25-35`). Lower bounds only.
- Used in runs: python 3.12.14, torch 2.14.0+cu130, transformers 5.19.0, peft 0.21.2, numpy 2.5.3, scipy 1.18.1, sklearn 1.9.1 (dr_R0 manifest).
- `bitsandbytes` only for `memory_optimized` (`environment/gpu.yml:25`). `torch_geometric`, `flagbench` only for FLAG conversion (`scripts/convert_flag_datasets.py:33-34`, `:65-66`).

Licences:

| Thing | Status | Evidence |
|---|---|---|
| This repo | No LICENSE file found by name at depth 3; no licence field in pyproject | `find` over repo; `pyproject.toml:5-10` |
| Qwen3-8B | Apache-2.0, not gated | `research/llm_provenance.md:185-187` |
| DeBERTa | MIT, not gated | `research/llm_provenance.md:683` |
| Gemma-2-9B-it | No licence note found in README, docs, research, configs; not verified | grep; used in `_gemma.yaml` |
| PMP, GAAP, BUPT-GAMMA/FLAG | No licence; do not redistribute | `scripts/fetch_baselines.py:7-8`, `:21-24`; `research/baseline_repositories.md:113` |
| ConsisGAD | MIT; adapter in `S:baselines/consisgad_adapter.py`; threshold grid mirrored in metrics | `scripts/fetch_baselines.py:20`, `S:metrics/classification.py:8-9` |
| Other baselines | MIT, Apache-2.0, or NOASSERTION by repo; fetched at pinned commits, not committed | `scripts/fetch_baselines.py:18-27`, `.gitignore` |
| FLAG-derived prompts | `dr_discriminative*`, `dr_residual`, `node_discriminative`, `node_residual`, `fa/*` adapt FLAG's unlicensed text. Keep out of a public package | `prompts/dgp/PROVENANCE_DR.md:6-10`, `PROVENANCE_EXT.md:2`, `PROVENANCE_FA.md:20-23` |
| YelpChi | No licence beyond generic copyright; email-gated; here from unofficial mirror | `research/dataset_provenance.md:60-62`, `scripts/convert_yelpchi_mirror.py:6` |
| Amazon reviews | Public download; licence for the 2014 file: not verified (2023 version states none) | `configs/datasets/amazonvideo.yaml:9`, `research/dataset_provenance.md:222` |
| Reddit, Instagram | Must not be re-hosted | `scripts/convert_flag_datasets.py:18` |
| Paper text | `*.pdf`, `research/*fulltext.txt` ignored as copyrighted; `.gitignore` marks them never redistributed | `.gitignore` (last block) |

## Contradictions found

1. YelpChi status: `S:data/yelpchi.py:5` "BLOCKED" and `configs/datasets/yelpchi.yaml:8` vs `docs/datasets.md:6` "Ready" and `yelpchi.yaml:2-4`.
2. Plan vs code: `research/hparam_search_plan.md:71`, `:123` say adapter saved every epoch and unselected ones deleted; code keeps epoch states in memory and saves only the primary adapter (`S:training/trainer.py:184`, `S:experiment.py:186-187`).
3. `S:experiment.py:44` says real runs count with the Qwen tokenizer; code uses the classifier's (`:49-50`), which is why Gemma changes the MDK key.
4. Threshold operator: `S:metrics/classification.py:38` uses `>`; `scripts/dr_analysis.py:92` uses `>=` for agreement and McNemar.
5. E19 stop point: `scripts/sel_analysis.py:1` and `scripts/stats_standard.py:57` say one AmazonVideo seed; `scripts/sel_finish.sh:2` says after seed 1. On disk only seed 0 has `metrics.json`; seed 1 and seed 4 are partial (`results/raw/sel_amazonvideo_seed*`).
6. Grid: `configs/models/dgp.yaml:3` calls K, M, B, LoRA, lr placeholders until `scripts/run_grid.py` selects. No `grid_*` table in `results/tables` and no grid run in `results/raw`; G0 uses those values (G0 manifest). E20 configs exist, but no `sel_yelp_lr*` run is in `results/raw`.
7. `configs/datasets/amazonvideo.yaml:27` says `relation_labels` are used in prompts; nothing reads them.
8. Environment: `environment/gpu.yml:1`, `:7` (python 3.11, CUDA 12.x) vs run stack in dr_R0 manifest (3.12.14, CUDA 13.0).
9. `.env.example:11` `DGP_DATA_ROOT`: no reference in `src`, `scripts`, `docs` or `README.md`.
10. `S:pipeline.py:132` docstring lists 3 stages; `STAGES` has 6 (`:44`). `scripts/stats_standard.py:1` says E2-E18; output covers E2-E19 (`:108`).
11. `scripts/sel_analysis.py:27` looks up `dgp_amazonvideo`, but those runs are named `dgp_amazonvideo_seed0_seed<k>_...` (`scripts/dr_analysis.py:7`), so exact-name `runs()` finds none for the AmazonVideo drift check (read from code, not run).
