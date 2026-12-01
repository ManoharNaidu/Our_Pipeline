# Our_Pipeline design

> **Layout update (2026-11-26, decision X17):** the framework is one package, `src/our_pipeline/`. The flat
> `dgp_pipeline/` package described below was an earlier copy and has been removed, and `work/dgp_repro` moved to
> `references/dgp_reproduce/`. The text below is the design record as approved and keeps the old names.

Status: approved 2026-11-05 with the proposals in section 9. `run_queue.py` replaces the planned `queue.py`, which would hide Python's `queue` module; `raw_data.py`, `cache.py`, `pipeline.py` and `runs.py` were added.

## 1. Goal and scope

A short, readable, public implementation of DGP as in the paper, run on five datasets. This replaces the DGP+ plan
(owner decision, 2026-11-05): no Gemma, no K = 1 default, no validation-AUROC epoch rule. **Superseded by the DGP+ section at the end
(owner, later on 2026-11-05):** the paper recipe stays as the base config and DGP+ is added as overlays.

Paper recipe: Qwen3-8B writer and LoRA classifier, K = 2, M = 4, B = 10, lowest validation loss, patience 2, seeds 0-4,
fixed split, Macro-F1 threshold from validation. Sources: `DGP-Reproduce/configs/models/dgp.yaml`,
`docs/inventory/dgp_pipeline.md`.

The code does not replace the current results. Those come from `DGP-Reproduce` code, in
`work/dgp_repro` (see section 6).

## 2. Stage map

Paths are under `DGP-Reproduce/src/dgp_repro/` unless stated. "Refactor" keeps the logic and simplifies the structure,
with the source file named in a comment.

| New module | Source | Action | What changes |
|---|---|---|---|
| `data.py` | `data/graph.py`, `data/splits.py`, `data/relations.py`, `data/__init__.py`, `data/amazon.py`, `data/yelpchi.py` | Refactor | One loader for the on-disk format. `load_split` must not silently redraw a missing split (inventory risk 7) |
| `trimming.py` | `mdk/adjacency.py`, `mdk/diffusion.py`, `mdk/distance.py`, `mdk/trimming.py`, `embeddings/text.py` | Refactor | Keep `paper_eq6` weighted operator only; drop variants and the w/o-MDK path. K stays one setting for hops and diffusion, documented |
| `summarise.py` | `summarization/base.py`, `qwen.py`, `pipeline.py`, `numeric.py`, `utils/cache.py` | Refactor | Keep node and metapath summaries, numeric means, shards, TextStore, source cap. Drop Gemma memory guard, cached-only backend, target texts. Cache key adds template hash and model revision (inventory gap) |
| `prompt.py` | `prompts/builder.py`, `prompts/dgp/final_prompt.txt`, `node_summary.txt`, `metapath_summary.txt` | Refactor | These three templates only. FLAG-derived prompts excluded (no licence) |
| `classifier.py` | `models/qwen_classifier.py`, `models/label_tokens.py`, `models/readout.py` | Refactor | Keep LoRA, Yes/No first-token logit, Eq. 13 and 14, label token checks. Drop 4-bit mode and unused helpers. Keep a mock model for tests |
| `train.py` | `training/trainer.py`, `experiment.py` | Refactor | Paper rule only, no multi-rule mode. `train()` takes train and val data only, as now |
| `evaluate.py` | `metrics/classification.py`, `scripts/stats_standard.py`, `scripts/dr_analysis.py` | Refactor | Threshold, metrics, seed aggregate, one paired bootstrap, one Holm (now three copies). Compare against the paper and FLAG |
| `config.py` | `config.py` | Refactor | Same defaults-and-overrides YAML, no code branches per dataset |
| `scripts/` | `scripts/prepare_data.py`, `generate_summaries.py`, `train.py`, `evaluate.py`; `work/dgp_repro/scripts/repro_queue.py` | Refactor | `queue.py` is one scheduler: one job per GPU, retries, resume |
| `tools/dashboard/` | New, already running | Keep | Read-only, loopback only |

Dropped, not ported: baselines, ablations, grid search, task-aware prompts, discriminative and residual text,
FLAG-architecture study, zero-shot prompts, `training/flag_finetune.py`, `pipeline.py` study branches.

`pipeline.py` (393 lines) becomes a short orchestration function, since most of its length serves those studies.

## 3. Configs

```
configs/
  base.yaml              # paper recipe (from configs/models/dgp.yaml)
  datasets/{amazonvideo,yelpchi,reddit,instagram,amazon_musical}.yaml
```

Dataset differences stay in config:
- Reddit, Instagram, Amazon Instruments: `numeric_summary: false`, as they have no numeric attributes.
- Reddit: `max_input_tokens: 8192`.
- Amazon Instruments: `max_source_tokens: 3900` (recorded deviation).

## 4. Run outputs

Same as now, under `results/raw/<experiment>_seed<k>_<config_hash>/`: `metrics.json`, `predictions.csv`,
`training_log.jsonl`, `run_manifest.json` (config, git commit, seed, GPU, runtime, peak memory, mean and max prompt tokens).

## 5. Tests

Unit tests on a tiny synthetic graph, one file per module. Port what applies from `DGP-Reproduce/tests/unit/`, including
MDK operator equivalence, label tokens, cap, and resume.

Leakage test: epoch and threshold must not change when test labels and predictions are altered.

## 6. Parity

New code must match DGP-Reproduce before it is trusted:

1. Prompts: byte-identical to stored AmazonVideo R0 prompts (no GPU).
2. R0 seed 0 on AmazonVideo: stored `results/raw/dr_R0_seed0_a1e63bf98c/metrics.json` is 64.78 / 75.13 / 32.78
   (Macro-F1 / AUROC / AUPRC). No noise floor is recorded, so the proposed tolerance is the spread across 7 same-config
   seed-0 runs: Macro-F1 0.92, AUROC 0.11, AUPRC 0.34 (`docs/inventory/dgp_experiments.md`).

Work stops if either check fails. One Qwen run took about 1.1 hours.

## 7. Limitations

1. **Not a full reproduction on YelpChi or AmazonVideo.** Paper-rule results are below the paper: YelpChi 61.76 / 78.38 /
   31.05 against 69.07 / 84.28 / 48.87; AmazonVideo 65.16 / 75.07 / 32.33 against 66.91 / 77.32 / 34.63. E19 attributes
   most of the YelpChi gap to the stopping rule, which is itself reconstructed.
2. **Settings are inherited, not validated.** K, M, B, LoRA rank and learning rate are placeholders in the config; the
   paper's grid was never run (`configs/models/dgp.yaml:3`, `docs/inventory/dgp_pipeline.md`).
3. **Reconstructed details.** The prompt layout, patience, LoRA alpha and others are not stated in the paper.
4. **Extension datasets are new ground.** Reddit, Instagram and Amazon Instruments are not in the paper, have no numeric
   summary, and their results have no paper value to compare with.
5. **Amazon Instruments text is cut.** 565 of 8,639 text nodes keep only their first 3,900 tokens.
6. **FLAG comparison is indirect.** FLAG results are GNN means across backbones, and Amazon uses a collapsed graph there.
7. **YelpChi comes from an unofficial mirror**, and FLAG's YelpChi (45,954 nodes) differs from DGP's (67,395).
8. **Fixed split.** One split per dataset, so standard deviations reflect training seeds only.
9. **Mixed stacks.** Stored runs and new runs used different torch and CUDA builds.

## 8. Future study

1. Epoch rule: validation-AUROC selection (E19), tested on fresh data because it was picked after seeing test scores.
2. Gemma-2-9B as writer and classifier. YelpChi Gemma text is already generated.
3. K = 1 for shorter prompts.
4. Run the paper's grid.
5. User-node metapath designs for Reddit and Instagram.

## 9. Decisions needed

| # | Decision | Proposal |
|---|---|---|
| 1 | Scope: paper recipe only, DGP+ removed entirely | Yes |
| 2 | Package name (`dgp_plus` no longer fits) | `dgp_pipeline` |
| 3 | Parity tolerance | Section 6 values |
| 4 | Licence | MIT |
| 5 | Public contents | Code and configs only, plus instructions for fetching data. No data, FLAG-derived prompts or `methods/` folders |

## DGP+ (added 2026-11-05, owner decision; restores the original brief)

DGP+ is DGP with three tweaks, each a config overlay in `configs/dgp_plus/`, so removing one line from an arm switches it off.

| Stage | DGP | DGP+ | Overlay |
|---|---|---|---|
| Hops K | 2 | 1, with K = 2 kept as a comparison arm | `_k1.yaml` |
| Writer and classifier | Qwen3-8B | Gemma-2-9B, eager attention | `_gemma.yaml` |
| Epoch rule | Lowest validation loss, patience 2 | Best validation AUROC, patience 3 (`auroc_es3`); `loss_es2` and `auroc_all` tracked on the same run, so all 10 epochs run | `_auroc_rule.yaml` |

Everything else is unchanged. Five datasets x K = 1, 2 x seeds 0-4 gives 50 training runs.

Code added: `SelectionRule` in `train.py`, per-rule test scoring in `runs.py`, batch memory cap and attention setting in
`summarise.py` and `classifier.py`, `scripts/compare_arms.py`, `tools/check_writer.py`. The package stays `dgp_pipeline`.

Parity gates before training:
1. Prompts byte-identical to stored Gemma prompts on AmazonVideo and YelpChi (K = 2).
2. Writer output identical to the DGP writer on identical input.
3. Rule logic reproduces the stored E19 kept epochs.
4. Arm G0 seed 0 within the Section 6 tolerance of stored `gs_G0_seed0_dd0b80a7a2`.

Known behaviour kept for parity: the writer tokenises with default special tokens, as DGP-Reproduce does. Changing it would
change every cached summary. Summary text also shifts slightly with batch padding, in both code bases.

### Limitations
1. **Untested combination.** Gemma-2-9B has never been run with the validation-AUROC epoch rule, or on YelpChi. E13 showed a
   negative model x prompt interaction, so the E11 and E19 gains may not add up.
2. **Weak statistics on the main gain.** E19's YelpChi gains (p 0.009-0.049 per seed-level test) do not survive Holm
   correction, and the seed spread grew sharply (AUPRC std 0.46 to 5.49).
3. **AmazonVideo epoch rule unconfirmed.** Only one E19 seed finished there, and every rule kept epoch 2.
4. **K = 1 with Gemma untested.** If K = 1 costs more than the noise floor, report DGP+ at K = 2 and keep K = 1 as the
   token-saving variant.
5. **Writer and classifier swapped together.** Gemma writes the summaries and classifies, so the two roles' effects cannot be
   separated.
6. **Extension datasets are new ground.** Reddit, Instagram and Amazon Instruments use converted graphs, so results are not
   comparable to the paper and the DGP+ tweaks were not tuned on them.
7. **Selection on validation.** Choosing the best epoch over 10 inflates validation scores; the test set is the judge.

### Future study
1. Separate writer and classifier: Qwen writer + Gemma classifier, and the reverse (QG0 / X0 in the repo).
2. Run more seeds on YelpChi to tighten the CIs under Holm.
3. Finish E19 on AmazonVideo (seeds 1-4).
4. Tune the learning rate and LoRA rank on YelpChi.
5. Tune the DGP+ settings per extension dataset, and test user-node metapath designs for Reddit and Instagram.
6. Test camouflage robustness: perturb neighbours with opposite-class text and measure the AUROC drop.
7. Late fusion with the MLP, which theory suggests helps most on YelpChi.

**DGP+ comparison baseline (owner, 2026-11-06):** DGP+ is compared with the reproduced DGP runs, not with numbers
reported in the DGP or FLAG papers. This replaces the FLAG column of Phase 4b. The bar was also removed
from the DGP+ comparison (owner, 2026-11-06), after the first results: no test against it survived Holm, and
AmazonVideo Macro-F1 stayed below it.
