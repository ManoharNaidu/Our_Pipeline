# FLAG-Reproduce inventory for DGP+

Read-only inventory, 2026-11-05. Paths are relative to `FLAG-Reproduce/` unless they start with `DGP-Reproduce/` or `Reports/`. "Not verified" means no opened file supports the claim.

## 1. Datasets

| Field | Reddit | Instagram | Amazon (Musical Instruments) | YelpChi |
|---|---|---|---|---|
| FLAG status | canonical, native text | canonical, native text | text-augmented study, `native_text: false`, not a FLAG reproduction | same as Amazon |
| Node type | user | not verified as a config field for Instagram; users per text and label semantics | user | review |
| Nodes after construction | 18,389 | 7,946 | 11,944 | 45,954 |
| Original nodes | 33,434 | 11,339 | 11,944 (no downsampling) | 45,954 (no downsampling) |
| Positives (label 1) | 1,672 (9.1%) | 722 (9.1%) | 821 of 8,639 labelled | 6,677 |
| Text | last three posts, `;`-separated | personal introduction | joined McAuley 2014 reviews | joined Mukherjee 2013 review text |
| Text coverage | 18,389/18,389 non-empty | 7,873/7,946 non-empty (73 empty) | 8,639/11,944 = 72.3%; 3,305 unlabelled users UNRESOLVED and empty; 0 evaluated nodes lack text | 45,954/45,954 |
| Text join quality | native | native | proven for labelled block (labels and U-P-U, 0 mismatches) | node order proven; text join statistical only; R-T-R not reproduced |
| Relations | 1: reply | 1: follow | 3: upu 351,216, usu 7,132,958, uvu 2,073,474 (sum 9,557,648); FLAG GNNs use collapsed `homo` 8,796,784 | 3: rur 98,630, rtr 1,147,232, rsr 6,805,486; FLAG GNNs use collapsed `homo` 7,693,958 |
| Final edges | 42,824 | 76,058 | see above | see above |
| Stored features | 4096-d | 4096-d | 25 engineered | 32 engineered |
| Split train/val/test | 1,839 / 1,839 / 14,711 | 794 / 794 / 6,358 | 2,591 / 864 / 5,184 | 13,785 / 4,596 / 27,573 |
| Split policy | stratified 10/10/80, seed 0, after 1:10 downsample (seed 0); ratio from GraphAdapter/GLBench, paper states none | same as Reddit | CARE-GNN stratified 60% test, `random_state=2`; val = 25% of train, seed 0 (project's addition); unlabelled nodes excluded | same, no exclusion |
| Run seeds | 5 seeds x 5 inits (0-4 x 0-4) on one fixed split | same | same | same |
| Label source | y=1 "Popular Users"; GraphAdapter: top 50% by score | y=1 "Commercial Users"; GraphAdapter binary labelling | CARE-GNN: `votes >= 20`, ratio > 0.8 benign, < 0.2 fraud | CARE-GNN `.mat` labels (marked CANONICAL); original labelling rule not verified |
| Sampler top-k | 10 | 10 | 3 | 3 |
| Graph payload | `data/benchmark/flag_reddit/` | `data/benchmark/flag_instagram/` | `data/benchmark/flag_amazon_text/`, `datasets/processed/amazon/` | `data/benchmark/flag_yelpchi_text/`, `datasets/processed/yelpchi/` |
| Raw data | `data/raw/reddit/reddit.pt` | `data/raw/instagram/instagram.pt` | `data/raw/amazon/Amazon.mat`, `datasets/raw/amazon_musical/` | `data/raw/yelpchi/YelpChi.mat`, `datasets/raw/yelpchi/` |

Evidence:
- Reddit, Instagram construction and splits: `data/benchmark/flag_reddit/dataset_manifest.json`, `data/benchmark/flag_instagram/dataset_manifest.json`; policy code `src/flagbench/datasets/benchmark.py`.
- Reddit semantics: `configs/datasets/reddit.yaml`. Instagram has no YAML under `configs/datasets/`; semantics from `research/dataset_notes.md:119,178-189,198-207,384-386`.
- Reddit and Instagram text counts: counted in `DGP-Reproduce/datasets/processed/{reddit,instagram}/texts.jsonl`, which `DGP-Reproduce/scripts/convert_flag_datasets.py` takes from FLAG's benchmark.
- Amazon, YelpChi: `datasets/processed/{amazon,yelpchi}/metadata.json`, `data/benchmark/flag_{amazon,yelpchi}_text/dataset_manifest.json`, `datasets/VERSIONS.md`, `README.md:122-146`.
- CARE-GNN split: `data/benchmark/native_{amazon,yelpchi}/dataset_manifest.json` (`split_protocol`), `experiments/yelpchi_amazon/build_native_benchmark.py:126-140`. Text payloads inherit it: `src/flagbench/fraud_text/amazon.py:41,154`, `src/flagbench/fraud_text/yelpchi.py:33,93`.
- Runs: `configs/experiments/flag_reproduction.yaml:15-17`; seed and init values from the run JSONs under `results/main/`.
- Top-k: same YAML (`top_k: 10`), `src/flagbench/registry/registry.py:359,367`.

`experiments/` (names only): `amazon_video/build_amazon_video.py`, `yelpchi_amazon/build_native_benchmark.py`, `yelpchi_amazon/README.md`, `yelpchi_amazon/smoke_test.py`. Appears to be dataset build and smoke-test scripts, not a results folder.

## 2. FLAG reproduced metrics (reference)

All values are % test metrics at a validation-swept threshold.

Source: per-backbone cells in `results/cosine_vs_md_comparison.csv` (flag, flag_finetuned, baseline; each n=25) and the raw JSONs under `results/main/` and `results/main_gpu/` (all variants). I recomputed these from the JSONs, with a GPU run replacing a CPU run for the same seed and init, and the flag rows match the CSV. Narrative table: `results/2026-10-02-flag-cosine-vs-md-main-run-report.md` section 8.

- **"Mean" = mean of 7 backbone means. "Std" = spread across the 7 backbones. Both are DERIVED here; neither is printed in a source file.** Use the best-cell rows for a 25-run std.
- Sanity check: flag cosine minus baseline agrees with `README.md` section 11 (for example Amazon -0.055 F1 / +0.050 AUC).

| Dataset | Variant, sampler | AUC | Macro-F1 | Best AUC cell (25 runs) | Best F1 cell (25 runs) |
|---|---|---|---|---|---|
| Reddit | flag, cosine | 62.25 ± 1.34 | 53.66 ± 0.81 | gat 64.78 ± 0.85 | bwgnn 55.03 ± 0.87 |
| Reddit | text, cosine | 61.51 ± 1.39 | 53.17 ± 0.90 | gat 63.72 ± 0.90 | bwgnn 54.69 ± 0.93 |
| Reddit | baseline | 55.00 ± 3.92 | 50.26 ± 1.84 | bwgnn 59.70 ± 1.90 | bwgnn 52.65 ± 1.22 |
| Instagram | flag, cosine | 59.01 ± 1.58 | 53.41 ± 0.62 | care_gnn 60.51 ± 0.62 | care_gnn 54.21 ± 0.60 |
| Instagram | text, cosine | 59.92 ± 1.47 | 54.06 ± 0.57 | gat 61.49 ± 1.02 | gcn 54.51 ± 0.60 |
| Instagram | baseline | 53.02 ± 1.27 | 50.96 ± 0.90 | bwgnn 54.69 ± 1.62 | bwgnn 51.78 ± 1.30 |
| Amazon | flag, cosine | 89.95 ± 2.58 | 76.45 ± 2.67 | gcn 91.82 ± 0.23 | gcn 79.13 ± 0.62 |
| Amazon | flag, FLAG-MD | 90.29 ± 2.29 | 77.96 ± 2.02 | pmp 91.79 ± 0.22 | gcn 79.84 ± 0.42 |
| Amazon | flag_feat, cosine | 95.97 ± 2.20 | 88.53 ± 4.32 | gcn 97.56 ± 0.18 | pmp 91.89 ± 0.78 |
| Amazon | baseline | 84.97 ± 10.21 | 81.95 ± 11.80 | pmp 93.30 ± 1.21 | pmp 91.24 ± 0.44 |
| Amazon | baseline_z | 94.35 ± 3.24 | 86.85 ± 5.88 | gcn 96.76 ± 0.25 | pmp 90.79 ± 1.19 |
| YelpChi | flag, cosine | 68.15 ± 1.37 | 59.03 ± 0.78 | gcn 69.36 ± 0.39 | gcn 59.77 ± 0.37 |
| YelpChi | flag, FLAG-MD | 68.31 ± 1.19 | 59.18 ± 0.60 | gcn 69.45 ± 0.50 | gcn 59.82 ± 0.50 |
| YelpChi | flag_feat, cosine | 79.02 ± 5.97 | 67.06 ± 4.35 | pmp 85.97 ± 0.35 | pmp 72.43 ± 0.51 |
| YelpChi | baseline | 67.13 ± 12.09 | 57.91 ± 8.48 | gcn 76.74 ± 0.18 | bwgnn 64.89 ± 0.14 |
| YelpChi | baseline_z | 72.23 ± 8.23 | 61.91 ± 5.37 | pmp 82.67 ± 0.49 | pmp 69.56 ± 0.44 |

Caveats:
- Stds vary batch order and init only, on one split: main-run report section 15, item 5.
- Amazon and YelpChi are not paper numbers and must be reported separately from Reddit and Instagram: same section, item 2; `README.md:133-137`.
- These are not a reproduction of the paper's values, since the paper's downsampling seed is unpublished: same section, item 1.

### Differences from DGP

| Dataset | Node type | Split | Other |
|---|---|---|---|
| Reddit | same | same sizes, seed 0 | Converted from FLAG's build. DGP edges 42,824 match. |
| Instagram | same | same sizes, seed 0 | DGP edges 76,058 match. |
| Amazon | same (user) | same sizes | DGP keeps 3 relations; FLAG GNNs use collapsed `homo`. DGP sets the 3,305 unlabelled users to label -1, as neighbours. DGP numeric features are off, so flag_feat and baseline see 25 features DGP does not. |
| YelpChi | **Both review nodes, different graph** | **Different** | DGP 67,395 nodes, 17,486,608 edges, 8,919 frauds, split 1,348 / 1,348 / 13,479. FLAG 45,954 nodes, 6,677 frauds, split 13,785 / 4,596 / 27,573. No `flagdata` config exists. **Not comparable.** |

Also:
- Seeds: DGP seeds are 0-4. FLAG uses 5 x 5 seeds and inits.
- Thresholds: both choose the Macro-F1 threshold on validation. DGP's model selection metric is `val_auroc`; FLAG's YAML says `f1_macro`.
- Amazon file identity: the sha256 of `datasets/processed/amazon/flag_dataset.pt` equals the value hard-coded in the DGP converter.
- Amazon split identity: sizes match, but elementwise index equality is **not verified** (torch was not usable here). Indices are copied directly by the converter.

Evidence: `DGP-Reproduce/configs/experiments/flagdata/{reddit,instagram,amazon_musical}.yaml`; `DGP-Reproduce/configs/datasets/{reddit,instagram,amazon_musical,yelpchi}.yaml`; `DGP-Reproduce/scripts/convert_flag_datasets.py:9-17,77-87`; `DGP-Reproduce/datasets/processed/*/split.json`; `DGP-Reproduce/datasets/processed/yelpchi/graph.json`; `DGP-Reproduce/configs/models/dgp.yaml:72,82`; `DGP-Reproduce/src/dgp_repro/metrics/classification.py:7-8`.

## 3. Licences

Search: `find` for `LICEN*` and `COPYING*`, excluding `.venv*`, `cache`, `results`, `logs`.

Files present:
- `methods/care_gnn/LICENSE`
- `methods/glbench/LICENSE`
- `methods/geniepath/LICENSE`
- `methods/glbench/models/alignment/Patton/LICENCE`
- `methods/glbench/models/predictor/LLaGA/LICENSE`
- `methods/glbench/models/predictor/GraphGPT/LICENSE`

Absent:
- FLAG-Reproduce repo root: none found.
- `methods/flag`, `methods/bwgnn`, `methods/dga_gnn`, `methods/pmp`: none found. `methods/README.md:11,93-100` states these four carry no licence and redistribution is not permitted; `README.md:441-448` agrees.

Data terms as stated by the repo, not legal review:
- Reddit and Instagram: "GLBench packaging is MIT; upstream platform terms still apply" (`data/raw/*/dataset_manifest.json`). Research use: `research/dataset_notes.md:388-395`.
- YelpChi: "Treat as research-use-only and do not redistribute" (`datasets/manifests/yelpchi_source.json`, `license_and_ethics`).
- Amazon: no licence field in `datasets/manifests/amazon_source.json`.

## 4. Other items relevant to DGP+

- Do not re-host: `README.md:441-448` warns that the public HF copy `Manu2711/FLAG_Reproduce` contains the four unlicensed `methods/` folders (checked 2026-10-15). Current state not verified.
- Text-only versus features: on Amazon and YelpChi, flag_feat gains mostly from engineered features, and z-scoring recovers much of that on Amazon (`Reports/rebuild/FLAG-report-main.md` sections 4, E9, E12). DGP+ comparisons with numeric features off should use FLAG `flag`/`text`, not flag_feat.
- Reddit and Instagram sit near chance on this benchmark (AUC about 59-62, table above), so a small DGP+ gain may be single-split noise.
- Amazon label caveat: one weak vote statistic remains among the engineered features (main-run report section 15, item 2).
