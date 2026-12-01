# Inventory: caches, datasets, run costs (read-only)

Repo inspected: `/home/Ubuntu/Desktop/MajorProject/DGP-Reproduce` (below, paths are relative to it; `C/` = `datasets/cache/`, `RAW/` = `results/raw/`).
Cache rule kept: only `metadata.json`, `wc -l`, `du`, `ls` on caches. "Derived" = my arithmetic on the cited numbers.

## 1. Gemma text caches

All are AmazonVideo, `summarizer: google/gemma-2-9b-it`, git `6134bd23…-dirty`, created 2026-10-29. Source: `C/<store>/<key>/metadata.json`; lines from `wc -l C/<store>/<key>/summaries.jsonl`.

| store | key | template | B | mdk_cache | lines | G0? |
|---|---|---|---|---|---|---|
| node_summaries | `5f81238faa9ae208` | node_summary | B_node 10 | n/a | 35,747 | **yes** |
| metapath_summaries | `8253a4ca194f6da6` | metapath_summary (node_template node_summary) | B_node 10, B_meta 10 | `173d9d5c91e37c3f` | 119,829 | **yes** |
| node_summaries | `854cd8ca4ecf3ed8` | dr_discriminative (role target) | 40 | n/a | 10,023 | no |
| node_summaries | `c0a18d2b08a7f3a8` | dr_discriminative_nv (role target) | 40 | n/a | 10,023 | no |
| node_summaries | `1466aee76b389827` | dr_residual (role target) | 40 | n/a | 10,023 | no |

MDK cache: `C/mdk/173d9d5c91e37c3f` K=2, M=4, targets 10,023, counter `google/gemma-2-9b-it-tokenizer`, use_mdk true, split_seed 0, 12 `.npz` (`ls`). This is the only Gemma-counted MDK cache. Token counts: `C/token_counts/44fd03450937bf80` (37,126 nodes, Gemma tokenizer).

**E11 arm G0, AmazonVideo, K=2** = node `5f81238faa9ae208` + metapath `8253a4ca194f6da6` + MDK `173d9d5c91e37c3f`.
- E11 is "Gemma vs Qwen, 5 arms" (`README.md:757`); G0 is `configs/experiments/gemma_swap/G0.yaml` (R0 baseline + `_gemma.yaml`).
- Evidence: `logs/gemma_swap/e1_prompts_G0.log` lines 4-5 (35,747 nodes needed and cached; 119,829 metapath requests, all cached), equal to these two line counts, and these are the only Gemma node_summary/metapath stores. No file names the keys for G0 directly, so this is a match on metadata and counts.
- Prompts: `C/prompts/gs_G0_dd0b80a7a2.jsonl`, 10,023 lines.
- The B=40 target caches belong to the G1/G2 family: `configs/experiments/disc_resid/R1_disc.yaml`, `R1b_disc_nv.yaml`, `R2_disc_resid_aux.yaml` name those templates; `R0_baseline.yaml` names none.
- Neighbour selection is identical to Qwen's MDK `30447a444d0aa6e2`; only raw-token counts differ (`results/gemma_swap/checks/mdk_identity.md`).

**K=1 Gemma cache: none, on either dataset.** The only K=1 MDK in `C/mdk/` is `67de15edc8654e59` (AmazonVideo, Qwen counter); the only metapath store on it is Qwen `3e9ca191ca807f0b`. YelpChi has no Gemma cache of any kind in this repo and no K=1 MDK cache.

Live process (not inspected): `ps` shows 8 workers, started Nov 5 12:05, of `generate_summaries.py --dataset yelpchi --config configs/experiments/dgp_plus/yelp_gemma_k2.yaml --until metapath_summaries`. That config does not exist in DGP-Reproduce (`ls configs/experiments`), so a YelpChi Gemma K=2 cache may exist elsewhere; not verified.

## 2. Qwen caches

All `summarizer: Qwen/Qwen3-8B`. Source as in §1.

Node summaries:

| key | dataset | template | B_node | lines | created |
|---|---|---|---|---|---|
| `6d167c62839cd689` | amazonvideo | node_summary | 10 | 37,124 | 2026-09-15 |
| `ed182ac19c83ee3e` | amazonvideo | node_discriminative | 10 | 35,747 | 2026-10-12 |
| `b4e5fae66e519bf7` | amazonvideo | node_discriminative (target) | 40 | 10,023 | 2026-10-12 |
| `242d1150cee3f44f` | amazonvideo | node_residual (target) | 40 | 10,023 | 2026-10-12 |
| `90c8d634635cd431` | amazonvideo | dr_discriminative (target) | 40 | 10,023 | 2026-10-15 |
| `59195eacdb389ece` | amazonvideo | dr_discriminative_nv (target) | 40 | 10,023 | 2026-10-15 |
| `c01bc89836e0f299` | amazonvideo | dr_residual (target) | 40 | 10,023 | 2026-10-15 |
| `eab6055fbc8b8443` | **yelpchi** | node_summary | 10 | 60,013 | 2026-11-01 |

Metapath summaries (all B_meta 10):

| key | dataset | node text | mdk_cache (K) | lines | note |
|---|---|---|---|---|---|
| `b19e6c18ffa0f14f` | amazonvideo | node_summary B10 | `30447a444d0aa6e2` (2) | 119,829 | **Qwen counterpart of G0** (dr_R0; `configs/experiments/gemma_swap/QG0.yaml:5`) |
| `3e9ca191ca807f0b` | amazonvideo | node_summary B10 | `67de15edc8654e59` (**1**) | 29,978 | only K=1 store |
| `593321aeb5027b2a` | amazonvideo | node_summary B10 | `1c622db13f26ce5a` (3) | 389,631 | K=3; also 4 `shard*.jsonl.merged` |
| `13769e2ed26ec021` | amazonvideo | node_discriminative B10 | `30447a444d0aa6e2` (2) | 119,829 | |
| `ff6439140155a5bb` | amazonvideo | node_summary B10 | `b697e61d334368f3` (2, use_mdk **false**) | 119,829 | no-MDK control |
| `29a92727f44419e3` | amazonvideo | `fa_subgraph_text/88e5343469111730` | `30447a444d0aa6e2` (2) | 119,829 | FA discriminative |
| `1c6db5945064bfd9` | amazonvideo | `fa_subgraph_text/8e0cce06c303897b` | `30447a444d0aa6e2` (2) | **2,394** | FA residual; partial versus 119,829 |
| `e2e0bb54d3f7c08c` | **yelpchi** | node_summary B10 | `9eccbd140691683e` (2) | 162,296 | only YelpChi store |

- Qwen MDK: `30447a444d0aa6e2` K2, `67de15edc8654e59` K1, `1c622db13f26ce5a` K3, `b697e61d334368f3` K2 no-MDK (all AmazonVideo, 10,023 targets); `9eccbd140691683e` YelpChi K2, 16,175 targets.
- YelpChi: K=2 only. Needed counts match (`logs/controls/YELP_prompts.log`: 60,013 nodes, 162,296 requests, all cached). K=1: none.
- **reddit:** no summary, MDK or prompt cache. Only `C/token_counts/4d2a252be5f02a28` (18,389 nodes, Qwen tokenizer, `counts.npy` present) and `C/embeddings/7989f334634990b2`, which holds **metadata.json only, no `text_embeddings.npy`** (`ls`). `logs/flagdata/reddit_mdk.log` ends at `embedded 9024/18389`. Reuse looks safe: the code tests for the `.npy` file (`src/dgp_repro/pipeline.py:87,96`).
- **instagram, amazon_musical:** no cache of any kind (`find C -iname` on the names plus metadata listing of all stores).

## 3. Datasets

Source for counts: `datasets/processed/<d>/graph.json`, `labels.npy`, `split.json`, `relation_*.npz` (loaded with numpy/scipy). All relations are symmetric with empty diagonal. Fraud rates derived.

| dataset | nodes | edges | relation (nnz) | positives | rate | train/val/test | graph vs yaml `expected` |
|---|---|---|---|---|---|---|---|
| amazonvideo | 37,126 | 9,883,406 | RUR 358,898; RPR 3,299,498; RSR 6,225,010 | 4,379 | 11.79% | 1,299 / 1,299 / 7,425 | match |
| yelpchi | 67,395 | 17,486,608 | RUR 220,224; RSR 16,333,680; RTR 932,704 | 8,919 | 13.23% | 1,348 / 1,348 / 13,479 | match |
| reddit | 18,389 | 42,824 | URU 42,824 | 1,672 | 9.09% | 1,839 / 1,839 / 14,711 | match |
| instagram | 7,946 | 76,058 | UFU 76,058 | 722 | 9.09% | 794 / 794 / 6,358 | match |
| amazon_musical | 11,944 | 9,557,648 | UPU 351,216; USU 7,132,958; UVU 2,073,474 | 821 | 9.50% of 8,639 labelled | 2,591 / 864 / 5,184 | match |
| synthetic (DEBUG_ONLY) | 80 | 1,020 | RUR 414; RSR 274; RTR 332 | 23 | 29.1% of 79 labelled | 30 / 15 / 30 | yaml has no `expected`; split sizes match |

- Split-level fraud rates are stratified: train/val/test amazonvideo 11.78/11.78/11.80%, yelpchi 13.20/13.20/13.24%, reddit 9.08/9.08/9.10%, instagram 9.07/9.07/9.09%, amazon_musical 9.49/9.49/9.51%.
- `amazon_musical`: 3,305 nodes have label -1 (neighbours only), matching `scripts/convert_flag_datasets.py` header.
- Numeric features: 1 column (rating) on amazonvideo and yelpchi; 0 columns on the three FLAG datasets (`numeric.npy` shapes).
- `texts.jsonl` line count equals node count on all six (`wc`-equivalent count).
- `datasets/raw/` holds only `amazonvideo/reviews_Amazon_Instant_Video_5.json.gz` (9.1M) and `yelpchi/reviews.jsonl` (57M). The FLAG datasets have no raw files here; their sources are in `../FLAG-Reproduce` (`convert_flag_datasets.py`).

**Brief's claim is wrong as stated.** Reddit, Instagram and Amazon instruments do have DGP graphs: full `datasets/processed/{reddit,instagram,amazon_musical}/` (graph, labels, relations, numeric, split, texts), dataset yamls, and experiment configs. What is missing is every downstream artefact: no summaries, MDK, prompts or runs.

- `scripts/convert_flag_datasets.py`: converts FLAG-Reproduce benchmark graphs to DGP format, keeping FLAG's nodes, labels, text and splits. reddit/instagram use GLBench via `flagbench` (1:10 downsampling seed 0, stratified 10/10/80 split seed 0); amazon_musical uses FLAG's `flag_dataset.pt`. Writes zero-width numeric and `Split(..., 0)`. Requires FLAG's environment.
- `configs/experiments/flagdata/{reddit,instagram,amazon_musical}.yaml`: the DGP main config (Qwen3-8B, K=2, M=4, B=10 per their header comment) on each dataset, with `components.numeric_summary: false`; experiments `dgp_reddit`, `dgp_instagram`, `dgp_amazon_musical`.
- Runs: none. `ls results/raw` has no such run (196 entries); no `results/token_usage` file; `grep -rl` for the experiment names over `results logs configs` hits only the three yamls. Docs agree: `docs/datasets.md:119-120`, `README.md:802-803`.

## 4. Run manifests

Source: `RAW/<run>/run_manifest.json`. Seconds; memory in GB. Means and maxima computed over the listed seeds.

| experiment (run suffix) | seeds with manifest | runtime mean / max | train mean / max | GPU peak mean / max | CPU RSS mean / max | best_epoch by seed 0-4 |
|---|---|---|---|---|---|---|
| dgp_amazonvideo (`seed0_seed*_f12e6c750d`) | 5 | 3,834.4 / 4,756.6 | 2,880.3 / 3,801.9 | 19.68 / 19.69 (3 seeds; see note) | 5.40 / 5.42 | 2, 2, 1, 1, 3 |
| dgp_yelpchi (`dc86f96483`) | 5 | 14,205.8 / 17,296.1 | 9,668.9 / 12,187.8 | 19.34 / 19.34 | 5.21 / 5.22 | 3, 1, 2, 3, 2 |
| dr_R0 (`a1e63bf98c`) | 5 | 3,724.5 / 4,036.8 | 2,755.1 / 3,065.1 | 19.68 / 19.69 | 5.33 / 5.35 | 2, 2, 1, 1, 2 |
| gs_G0 (`dd0b80a7a2`) | 5 | 8,976.1 / 14,176.5 | 6,561.5 / 10,572.9 | 25.10 / 25.10 | 6.15 / 6.16 | 2, 2, 1, 1, 2 |
| sel_yelpchi (`c05d587d83`) | 5 | 22,850.7 / 26,259.3 | 15,057.2 / 16,943.7 | 19.34 / 19.34 | 5.21 / 5.22 | 3, 2, 2, 3, 2 |
| sel_amazonvideo (`fe71119705`) | **1 (seed 0)** | 15,375.3 / same | 13,569.8 / same | 19.68 | 5.03 | 2 |
| ext_K1 (`fa03b6d27f`) | 5 | 3,933.1 / 4,303.1 | 2,907.8 / 3,262.0 | 18.25 / 18.26 | 5.31 / 5.35 | 2, 2, 1, 1, 2 |

Per-seed runtime / train:

| experiment | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| dgp_amazonvideo | 3989.4 / 3034.2 | 3976.7 / 3024.4 | 3234.6 / 2278.5 | 3214.9 / 2262.7 | 4756.6 / 3801.9 |
| dgp_yelpchi | 17216.3 / 12187.8 | 12836.4 / 7577.7 | 14527.9 / 10053.3 | 17296.1 / 12172.2 | 9152.1 / 6353.6 |
| dr_R0 | 4026.6 / 3058.4 | 4036.8 / 3065.1 | 3263.7 / 2295.2 | 3264.9 / 2294.0 | 4030.6 / 3062.7 |
| gs_G0 | 4058.5 / 3070.0 | 14176.5 / 10572.9 | 7445.1 / 5195.1 | 9397.8 / 6612.3 | 9802.4 / 7357.3 |
| sel_yelpchi | 26259.3 / 16704.5 | 23398.8 / 16943.7 | 24296.4 / 14303.4 | 20243.7 / 13711.1 | 20055.2 / 13623.3 |
| sel_amazonvideo | 15375.3 / 13569.8 | none | not run | not run | none |
| ext_K1 | 4303.1 / 3231.8 | 4271.0 / 3214.3 | 3408.6 / 2440.7 | 3444.5 / 2390.1 | 4238.5 / 3262.0 |

Caveats:
- dgp_amazonvideo seeds 2 and 4 record `gpu_peak_gb: 0.0`, which is not real; the mean over all 5 would be 11.81. The table uses the 3 non-zero seeds.
- gs_G0 mean is inflated by GPU sharing. Seed 0 ran alone (4,058.5 s). `results/gemma_swap/status.jsonl` operator note: two Gemma runs sharing a GPU took 2.1-4.3 h per pair versus 68-81 min alone. Use seed 0, not the mean, as the unshared cost.
- dgp_yelpchi seeds also overlapped: `logs/controls/YELP_queue2.log` shows two concurrent jobs at most times.
- sel runs always train 10 epochs (`configs/experiments/sel/S1_*.yaml`; `training_log.jsonl` has 10 lines), so they are not comparable with early-stopped runs on runtime.
- sel_amazonvideo seed 1 has `predictions_epoch1.csv` and a 10-line training log but no manifest or metrics; seed 4 has a 2-line log. Stopped by owner (`results/sel/status.jsonl`).

Environment per experiment (`environment` block; all `NVIDIA A100-SXM4-80GB`, sklearn 1.9.1, scipy 1.18.1, dgl null):

| experiment | python | numpy | torch | transformers | peft | cuda | gpus | git |
|---|---|---|---|---|---|---|---|---|
| dgp_amazonvideo | 3.12.14 | 2.5.3 | 2.11.0+cu128 | 5.17.0 | 0.21.0 | 12.8 | 2 | 8f0d07cd |
| ext_K1 | 3.12.14 | 2.5.3 | 2.14.0+cu130 | 5.19.0 | 0.21.2 | 13.0 | 1 | 313784e1 |
| dr_R0 | 3.12.14 | 2.5.3 | 2.14.0+cu130 | 5.19.0 | 0.21.2 | 13.0 | 1 | 5b0de16c |
| gs_G0 | 3.12.15 | 2.5.4 | 2.14.1+cu132 | 5.19.0 | 0.21.2 | 13.2 | 1 | 6134bd23 |
| dgp_yelpchi | 3.12.15 | 2.5.4 | 2.14.1+cu130 | 5.19.0 | 0.21.2 | 13.0 | 1 | 23e2e4b5 |
| sel_yelpchi | as dgp_yelpchi | | | | | | | 936069f7 (s0-3), 1079094a (s4) |
| sel_amazonvideo s0 | as dgp_yelpchi | | | | | | | 936069f7 |

Platforms differ too: kernels 5.15.0-119-generic (dgp_amazonvideo), 5.15.0-1090-nvidia (ext_K1), 6.8.0-124 (dr_R0), 6.8.0-147 (gs_G0), 6.8.0-138 (dgp_yelpchi, sel).

## 5. Summary generation time and token usage

**Gemma, AmazonVideo K=2** (`results/gemma_swap/status.jsonl`; 8 shards on 4 GPUs, job totals derived):

| step | items | wall-clock | shard-seconds (rc 0) | note |
|---|---|---|---|---|
| e1_mdk | MDK | 12:59:05-13:05:04, 359 s | 359 | |
| e1_node | 35,747 node summaries | 13:05:05-13:37:25, 32 m 20 s including OOM stops | 4,336 (plus 874 s in 5 failed rc=1 attempts) | resumable; see operator notes |
| e1_meta | 119,829 metapath summaries | 13:55:46-14:57:58, 62 m 12 s | 14,271 | 8.40 per shard-s; 32.1 per wall-s (derived) |
| e1_prompts_G0 | prompts | 52 s | 52 | |

- e1_tt2 (3,117 s) and e1_tt1b (1,796 s) are other target-text jobs in the same queue, excluded because G0 does not use B=40 target caches.
- Operator notes in that file: OOM at 66.6 GB with two eager-attention workers per GPU; a fix capped batches via `max_batch_tokens_sq`. Roughly the first 5,800 neighbour summaries used fixed batches of 16, later ones capped batches. Prompts, model and decoding were unchanged.

**Qwen, YelpChi K=2:**
- `logs/controls/chain.log`: yelp shards 2026-11-01 22:47:19Z to 2026-11-02 03:13:14Z = 4 h 25 m 55 s (15,955 s, derived).
- `logs/controls/YELP_shard{0,1,2}.log`: 3 shard logs; at shard start 33,632 / 34,016 / 34,496 of 162,296 were cached. From about 128,664 remaining, about 8.06 per wall-s across shards (derived).
- Earlier stage, from metadata `created` (which marks about the first write: `8253…` created 13:55:58 versus e1_meta_0 start 13:55:46): queue start 16:15:53 (`logs/controls/YELP_queue.log`), token counts 16:17:05, embeddings 16:19:55, MDK 16:31:19, node summaries 16:50:44, metapath 21:21:40.
- So node summaries took at most 4 h 31 m and metapath at most 5 h 52 m (21:21:40 to 03:13:14). Exact node-stage end: not verified; no log records it. Number of GPUs in the pre-shard stage: not verified.

**Qwen, AmazonVideo K=1:** `gen_K1` 7,832 s, rc 0, 1 GPU (`results/ext/status.jsonl`), for 29,978 metapath requests with 33,418 nodes already cached (`logs/ext/gen_K1.log:24-25`). 3.83 per s (derived); ran alongside other jobs.

**Token usage** (`results/token_usage/token_usage_<exp>.json`):

| experiment | nodes | mean prompt | p95 | max | mean node-summary | mean metapath-summary | mean trimmed neighbours | metapaths | K |
|---|---|---|---|---|---|---|---|---|---|
| dgp_yelpchi | 16,175 | 792.1 | 1,146.3 | 1,845 | 1,302.8 | 425.4 | 38.6 | 12 | 2 |
| gs_G0 | 10,023 | 540.0 | 896.9 | 1,598 | 840.5 | 195.2 | 47.7 | 12 | 2 |
| ext_K1 | 10,023 | 280.8 | 635.0 | 1,251 | 312.5 | 110.9 | 11.9 | 3 | 1 |
| dr_R0 (reference) | 10,023 | 781.5 | 1,205.9 | 1,902 | 1,308.6 | 460.0 | 47.7 | 12 | 2 |

Warning: `token_usage_dgp_amazonvideo.json` holds K=3 values (mean prompt 2,357.6, 39 metapaths, identical to `token_usage_ext_K3.json`). The K=2 figure is `token_usage_dgp_amazonvideo_seed0.json` (781.5).

## 6. Split across training seeds

**The split is fixed; no seed's split differs.**
- Code: `src/dgp_repro/data/__init__.py:54-57` loads `datasets/processed/<d>/split.json` when it exists, independent of training seed. `src/dgp_repro/data/splits.py:11` states it: "the split is fixed (split_seed) and the five experiment seeds vary only training."
- Config: `configs/datasets/amazonvideo.yaml` `split.seed: 0`, commented "fixed split, seeds vary training only". `yelpchi.yaml` also `seed: 0`.
- Data: every `split.json` has `seed: 0`. Every manifest in §4 has `split_seed: 0`.
- Checked: test-node sets from all `RAW/<run>/predictions*.csv` in the 7 experiments match `split.json` test exactly. Hash of sorted ids: `622e06d2` for all AmazonVideo runs (7,425), `e24df05b` for all YelpChi runs (13,479). `predictions` files hold test nodes only, so train/val are covered by the code path and manifest sizes, not by this file check.
- Caveat: `src/dgp_repro/data/splits.py:11-13` marks this as a reconstruction inference about the paper, not a paper statement.

## Missing or contradictory
- `docs/datasets.md:120` says stopped "before the first GPU step", but `logs/flagdata/reddit_mdk.log` shows Reddit embedding reached 9,024/18,389 and left a metadata-only cache; device used not verified.
- `results/gemma_swap/checks/text_checks.md` reports Qwen node_summary at 36,261 lines; `wc -l` now gives 37,124 for `6d167c62839cd689`; cause not verified.
- `configs/datasets/yelpchi.yaml` keeps `reproducibility: BLOCKED` although the data is built and matches; the file's comment says this is deliberate.
- E11's arm-to-cache mapping is inferred (§1); the write-up `reports/2026-10-23-DGP-experiment-log.docx` (`README.md:602`) was not opened.
- sel_amazonvideo has only seed 0 complete, against 5 planned (`results/sel/status.jsonl`).
