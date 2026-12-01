# FLAG Reproduction Benchmark

A reproducible research benchmark for **FLAG: Fraud Detection with LLM-enhanced
Graph Neural Network** (KDD 2025), plus the seven GNN baselines it compares
against, on a shared dataset/split/metric protocol.

> ## Status (2026-11-04): study complete and written up; controls and re-checks added 2026-11-01; no runs in progress
>
> **Full results report: [`results/2026-10-02-flag-cosine-vs-md-main-run-report.md`](results/2026-10-02-flag-cosine-vs-md-main-run-report.md).**
> Written deliverables (2026-10-07/08): `docs/final report.docx` (compact write-up, dataset section updated 2026-10-08),
> `docs/2026-10-07-flag-results-paper.docx` (paper-style results write-up) with its number-by-number source log
> [`docs/2026-10-07-flag-results-number-log.md`](docs/2026-10-07-flag-results-number-log.md), and
> `docs/FLAG-Reproduce_Forensic_Audit_Report.docx` (the code and protocol audit). Headline findings are in §11.
> Companion project: `../DGP-Reproduce` (the DGP paper, whose Markov-diffusion distance FLAG-MD borrows; it also tests
> FLAG's discriminative/residual text inside DGP, runs DGP on the YelpChi release mirror in `datasets/raw/yelpchi/`, and
> has converters for this project's Reddit, Instagram and Amazon benchmark graphs).
> **2026-11-01 → 11-04:** controls with per-node scores (§11 item 7, decision D-008), a re-check of every §11 number and
> of all 199 paper numbers (both pass; one keep rate fixed in `docs/`), and dated update notes in the three `docs/`
> Word files. All branches merged into `master` (`482dd29`, local). Every experiment in one document:
> `../reports/2026-10-23-FLAG-experiment-log.docx` (E1–E14).
>
> All runs complete:
> baseline, `flag` and `flag_finetuned` (each with the paper's cosine sampler and with FLAG-MD) × all 7 backbones ×
> Reddit, Instagram, Amazon, YelpChi × 5 seeds × 5 inits (3,500 runs), plus text + engineered features (`flag_feat`, 700),
> a self-built Amazon Video graph (875), a raw-text-only reference (700) and follow-ups A/B/C (decision D-007, 2,275 runs):
> **8,050 runs, 0 failed**.
>
> - **LLM text** regenerated at the paper's decode budget (550 tokens / 1,200 chars) with batched vLLM on 4 A100s
>   (decision D-005); node coverage 55–74% Reddit, 9–22% Instagram, ≥ 96% Amazon / YelpChi / Amazon Video. The earlier
>   64-token caches (D-004, 0.6–12.9% coverage) and their 4 × 2 results in `results/flag_md/` are superseded.
> - **Amazon/YelpChi/Amazon Video are a text-augmented study** (`native_text: false`), not a reproduction; Amazon and
>   YelpChi use top-3 sampling and a random-neighbour baseline (D-005).
> - **Nothing is claimed as "reproduced".** The paper's downsampling seed is unpublished, and `+FLAG*` reproduces the
>   *released code's* behaviour (GNN retrains, LLM frozen: decision D-001), not LLM fine-tuning.
> - Decisions: [`research/decisions.md`](research/decisions.md) (D-001 … D-007). Ledger:
>   [`research/reproduction_status.md`](research/reproduction_status.md). Live progress: `tools/flag-dashboard/`.

---

## 1. Why this exists

The goal is not to run FLAG once. It is a unified benchmark that can:

- reproduce the published FLAG experiments as faithfully as the released artefacts allow,
- reproduce the seven baselines (GCN, GAT, GeniePath, CARE-GNN, BWGNN, DGA-GNN, PMP)
  **both** as FLAG ran them **and** as their own authors published them,
- run FLAG on multiple GNN backbones, zero-shot and fine-tuned,
- extend to YelpChi, Amazon, T-Finance, T-Social and Elliptic **without pretending
  they have text they do not have**,
- run on CPU-only and on GPU,
- and preserve provenance instead of silently rewriting research code.

## 2. What the audit found

These are the load-bearing findings. Each is backed by a test in
[`tests/integration/test_flag_upstream_claims.py`](tests/integration/test_flag_upstream_claims.py).

1. **The official FLAG repository does not run. 0 of 7 entrypoints execute.**
   Two fail on defects internal to the code, not on missing data:
   `test.py` and `test_dual.py` import `ECELoss` from `utils`, and **it does not
   exist**. Details: [`research/FLAG_ORIGINAL_STATUS.md`](research/FLAG_ORIGINAL_STATUS.md).

2. **The semantic-similarity sampler — a core contribution of the paper — has no
   source in the repository.** Every driver loads pre-built `*_sampler*.pt` files
   that nothing in the repo creates. It must be rebuilt from the paper's Eq. 3-4.

3. **LoRA fine-tuning is a no-op as shipped.** `model.generate()` is
   non-differentiable and the decode -> Sentence-BERT re-encode produces a fresh
   leaf tensor, so no gradient reaches the LoRA parameters. Yet the paper reports
   `+FLAG*` beating `+FLAG`. **We do not know what produced that column.**
   Decision [D-001](research/decisions.md) reproduces the released code as-is —
   LLM frozen, GNN inner loop retrains under the full three-term loss — and
   `flag_finetuned` results are now real GPU runs under that reading, each
   stamped `llm_finetuned: false`. Contacting the authors remains open.

4. **Four of the five bundled baselines are not their published algorithms.**
   FLAG ships its own PyG rewrites. CARE-GNN has no RL neighbour filtering and no
   multi-relation support; BWGNN evaluates its polynomial over **raw adjacency**
   instead of the normalised Laplacian, so it is not a beta wavelet; DGA-GNN has no
   dynamic grouping; GAT's second layer is a `SAGEConv`. This is why every result
   carries an `impl_source` of `flag_bundled` or `official`, never merged.

5. **The paper and the code disagree** on hidden size (64 vs 32), run count
   (25 vs 5), GeniePath depth (2 vs 4 layers), early stopping (described vs not
   implemented), the orthogonality loss (squared dot vs signed cosine — the code's
   form rewards *anti*-alignment, not orthogonality), and even the prompt text.
   Both sides of every disagreement are recorded and exposed as configuration.
   Nothing is silently chosen: [`research/paper_notes.md`](research/paper_notes.md).

6. **`dga.py` cannot aggregate sparse subgraphs.** Its `aggregate` override
   omits `dim_size`, so PyG cannot pass the node count and the result is
   truncated whenever a node has no incoming edge. Latent upstream, fatal here:
   20% of Reddit benchmark nodes are isolated after downsampling. Fixed at
   Level 3 in the adapter, with a test proving it changes nothing upstream could
   already compute. **Found by running the code, not reading it.**

7. **Several of the paper's baseline cells are the trivial classifier.**
   45.46 appears in four Reddit cells with std 0.01; the AUCs in those rows are
   at chance. Those numbers measure a class ratio, not a model
   ([`degenerate_baselines.md`](research/degenerate_baselines.md)).

8. **A torch build on this machine returns silently wrong numbers.**
   `torch==2.4.0+cpu` produced both crashes and an incorrect scatter result at 2
   threads. Pinned to `2.3.1+cpu` after bisection:
   [`research/compatibility_notes.md`](research/compatibility_notes.md).

## 3. Supported methods

| Model | As FLAG ran it | Official source | Fidelity of FLAG's version |
|---|---|---|---|
| GCN | `models.py:GCN` | PyG `GCNConv` | faithful |
| GAT | `models.py:GAT` | PyG `GATConv` | **2nd layer is SAGEConv** |
| GeniePath | `geniepath.py` | PyG example (**no author repo exists**) | closest to faithful |
| CARE-GNN | `caregnn.py` | `YingtongDou/CARE-GNN` | **not CARE-GNN** |
| BWGNN | `bwgnn.py` | `squareRoot3/Rethinking-Anomaly-Detection` | **wrong operator basis** |
| DGA-GNN | `dga.py` | `AtwoodDuan/DGA-GNN` | **not DGA-GNN** |
| PMP | `pmp.py:LASAGE_S` | `Xtra-Computing/PMP` | partial |

Variants: `baseline` (shallow features), `text` (raw-text embeddings),
`flag` (zero-shot), `flag_finetuned` (after LoRA).

## 4. Supported datasets

| Dataset | Source | Native text | Canonical FLAG |
|---|---|---|---|
| **Reddit** | GLBench (33,434 nodes / 198,448 edges) | yes | **yes** |
| **Instagram** | GLBench (11,339 / 144,010) | yes | **yes** |
| Amazon, YelpChi | CARE-GNN `.mat` + review text joined from the raw corpora, verified by `scripts/verify_{amazon,yelpchi}_alignment.py` | **no** (text attached by us) | **text-augmented study only** (D-005) |
| Amazon Video | self-built with CARE-GNN's recipe from McAuley 2014 (6,241 nodes, 208,832 edges) | **no** (text attached by us) | **text-augmented study only**; no paper numbers exist |
| T-Finance, T-Social, Elliptic | DGL / official Drives | **no** | **blocked** |
| Huabei (industrial) | proprietary Alipay | yes | **unobtainable** |

The text-free datasets are **hard-blocked** from the canonical FLAG reproduction. The paper itself
says they *"lack textual information"*, so fabricating text and calling the result
FLAG would be a research-integrity failure. Amazon, YelpChi and Amazon Video were therefore run as a
separate **text-augmented study** (experiment type stamped `native_text: false`), never merged with
the canonical Reddit/Instagram numbers. Because their graphs are dense (average degree 736 / 167), they use
top-3 instead of top-10 semantic sampling and a size-matched random-neighbour sampler for `baseline`/`text` (D-005).

After benchmark construction (1:10 minority downsample, stratified 10/10/80 split, split seed 0; YelpChi keeps its
natural ratio), the edge counts in the dataset manifests are Reddit 302,876 → 42,824 and Instagram 155,349 → 76,058;
the 198,448 / 144,010 above are GLBench's published counts, which no document reconciles with the manifests.
Amazon has 3,305 unlabelled nodes with unresolved identities and empty text. Full detail:
[`research/FINAL_DATASET_INTEGRATION_REPORT.md`](research/FINAL_DATASET_INTEGRATION_REPORT.md).

Provenance chain (verified): **FLAG -> GLBench -> GraphAdapter (WWW'24) ->
ConvoKit / Kim et al. (WWW'20)**. Full detail, including the wrong sources to avoid
(`torch_geometric.datasets.Reddit` is a *different* dataset with the same name):
[`research/dataset_notes.md`](research/dataset_notes.md).

## 5. CPU setup

CPU support here is real, not a flag. All 7 backbones are verified to
forward **and** backward on CPU.

```bash
python -m venv .venv-cpu                  # do NOT use --system-site-packages
.venv-cpu/Scripts/python -m pip install -r environment/cpu.lock.txt   # Windows
# .venv-cpu/bin/python -m pip install -r environment/cpu.lock.txt     # POSIX

bash scripts/setup/fetch_methods.sh       # clone upstream at pinned SHAs
```

Verify:

```bash
.venv-cpu/Scripts/python tests/unit/test_compat_torch_scatter.py          # 9/9
.venv-cpu/Scripts/python tests/integration/test_flag_upstream_claims.py   # 36/36
```

**Pins that matter** — do not casually upgrade these:

| Package | Pin | Reason |
|---|---|---|
| `torch` | `2.3.1+cpu` | `2.4.0+cpu` crashes **and returns wrong numbers** here |
| `torch_geometric` | `2.3.1` | `>=2.4` crashes in `SAGEConv`, which FLAG's GAT needs |
| `torch_scatter` | **not installed** | the wheel destabilises PyG; replaced by an equivalence-tested shim in `src/flagbench/compat/` |
| `transformers` | `4.44.2` | `>=4.42` required for Gemma-2 |

## 6. GPU setup

**Used, on a rented instance.** This development machine has no CUDA, but
`google/gemma-2-9b-it` was run on rented **vast.ai** GPUs (decision D-003) to generate the LLM text caches the
`flag`/`flag_finetuned` variants consume. Full workflow, instance sizing, and cache-integrity checks:
[`docs/vastai_gpu_workflow.md`](docs/vastai_gpu_workflow.md).

The production caches use the **paper-faithful decode budget** (`max_new_tokens=550, truncate_chars=1200`, decision D-005;
`PRODUCTION_LLM_CONFIG` in `src/flagbench/experiments/runner.py`). Node coverage is 55-74% on Reddit, 9-22% on Instagram and
at least 96% on Amazon, YelpChi and Amazon Video, so Instagram `flag` results still rest mostly on the raw-text fallback. The
earlier 64-token caches (D-004) are superseded.

## 7. Quick start

```bash
# one-time setup
python -m venv .venv-cpu                                  # NOT --system-site-packages
.venv-cpu/Scripts/python -m pip install -r environment/cpu.lock.txt
.venv-cpu/Scripts/python -m pip install -e .
bash scripts/setup/fetch_methods.sh                       # upstream at pinned SHAs

# data pipeline (CPU, ~40 min, mostly the 734 MB download)
python -m scripts.download.glbench            --dataset all
python -m scripts.preprocess.build_benchmark  --dataset all
python -m scripts.preprocess.encode_text      --dataset all
python -m scripts.preprocess.sample_subgraphs --dataset all
python -m scripts.preprocess.sample_subgraphs --dataset all --strategy none

# experiments
python -m scripts.train.run --dataset reddit --model gcn --variant baseline
python -m scripts.train.run --dataset reddit,instagram --models all        --variants baseline,text --threshold-policy argmax
python -m analysis.compare_reported --metric f1_macro

# verify the environment at any time
python -m scripts.smoke_test
```

`--dry-run` validates the whole experiment matrix without training and prints
every refused combination with its reason.

## 8-10. FLAG reproduction, baselines, fine-tuning

Implemented and run for **all 7 backbones on all 5 datasets**, 5 seeds × 5 initialisations per cell
(`impl_source=flag_bundled`).

| Variant | What it is | Datasets |
|---|---|---|
| `baseline` | stored (Reddit, Instagram) or engineered (Amazon, YelpChi, Amazon Video) node features | all |
| `baseline_z` | baseline with engineered features z-scored on train-node statistics (D-007) | Amazon, YelpChi, Amazon Video |
| `text` | Sentence-BERT of the raw node text; run with the default, cosine and FLAG-MD neighbourhoods | all |
| `flag` | raw text + Gemma-2-9B discriminative / residual text, dual branch, three-term loss | all |
| `flag_finetuned` (`+FLAG*`) | `flag` + 30 extra GNN epochs with the residual and orthogonality losses; **LLM frozen** (D-001, `llm_finetuned: false`) | all |
| `flag_feat` | `flag` with the z-scored engineered features concatenated onto both branches (D-006) | Amazon, YelpChi, Amazon Video |

Every FLAG variant is run with two neighbour samplers: the paper's **cosine** semantic sampler, reimplemented from
Eq. 3-4 (no upstream source), and **FLAG-MD**, a Markov-diffusion ranking added here (K=2, keeps as many neighbours
as cosine would; `src/flagbench/sampling/markov_diffusion.py`). Training settings: hidden size 32 (the code's value;
the paper says 64), unweighted cross-entropy, 5 epochs; early stopping is unreachable because patience (10) exceeds
the epoch count. LLM text: `google/gemma-2-9b-it`, vLLM, bfloat16, greedy, 550 new tokens / 1,200 characters per node,
generated once per sampled subgraph and cached; nodes whose output fails the one-line-per-node format check fall back
to their raw text. Status ledger: [`research/reproduction_status.md`](research/reproduction_status.md).

## 11. Results

Live tables: [`results/tables/`](results/tables/). Reference targets:
[`research/reported_results.csv`](research/reported_results.csv) — 199 rows from
the paper, used for comparison only. No result is ever adjusted toward them.

**Figure 3(a)** (semantic sampling raises subgraph homophily) — the one paper
claim testable without a GPU:

| graph | verdict |
|---|---|
| original GLBench Instagram | **SUPPORTED** — SS > SS\* > RS ≈ FS' > NS, the paper's ordering |
| our 1:10 benchmark | **NOT SUPPORTED** — and diagnosed |

After downsampling only 1.2% of Reddit nodes have degree > 10, so top-10
selection is a no-op for 98.8% of them and every strategy picks the same
neighbours. Full analysis: [`research/figure3a_reproduction.md`](research/figure3a_reproduction.md).

**Current results** (8,050 runs, `impl_source=flag_bundled`, 5 seeds x 5 inits, cosine sampler for `+FLAG`/`+FLAG*`) are in
[`results/2026-10-02-flag-cosine-vs-md-main-run-report.md`](results/2026-10-02-flag-cosine-vs-md-main-run-report.md), with a
compact write-up in `docs/final report.docx`. Mean over the 14 Reddit/Instagram cells (7 backbones x 2 datasets), paper vs. ours (AUC / F1-macro, %):

| variant | reported | ours | delta (ours - paper) |
|---|---|---|---|
| baseline | 51.50 / 46.72 | 54.01 / 50.61 | +2.51 / +3.90 |
| +text | 56.57 / 47.44 | 60.70 / 53.52 | +4.14 / +6.08 |
| +FLAG | 58.05 / 49.03 | 60.63 / 53.54 | +2.58 / +4.51 |
| +FLAG* | 58.48 / 49.87 | 59.91 / 53.38 | +1.43 / +3.51 |

Of the 56 AUC cells, 12 MATCH (within 1 pp), 13 are CLOSE (within 2 pp) and 31 DEVIATE; for F1-macro, 1 matches and 55
deviate (F1 is confounded by the validation-swept threshold; the released code uses argmax).

The files under [`results/tables/`](results/tables/) (`comparison*.md`, `flag_md_*.md`) were built from the **earlier**
partial run (4 backbones, 4 seeds x 2 inits, 64-token text) and are kept for history only.

### Headline findings (all 8,050 runs)

Numbers are averages over the 7 backbones (fractions, not %); "Δ" is variant minus baseline unless stated. Full
per-cell tables, paired tests and caveats: main-run report §8–§11.

**1. FLAG vs baseline.** FLAG beats the baseline on the native-text graphs with every backbone; on the text-augmented
graphs text alone loses F1 to the engineered features but gains AUC.

| Dataset | metric | flag · cosine | flag · FLAG-MD | flag_finetuned · cosine | flag_finetuned · FLAG-MD |
|---|---|---:|---:|---:|---:|
| Reddit | F1 / AUC | +0.034 / +0.072 | +0.033 / +0.070 | +0.030 / +0.064 | +0.030 / +0.065 |
| Instagram | F1 / AUC | +0.024 / +0.060 | +0.026 / +0.061 | +0.025 / +0.054 | +0.029 / +0.053 |
| Amazon | F1 / AUC | −0.055 / +0.050 | −0.040 / +0.053 | −0.059 / +0.046 | −0.044 / +0.052 |
| YelpChi | F1 / AUC | +0.011 / +0.010 | +0.013 / +0.012 | +0.011 / +0.010 | +0.013 / +0.011 |
| Amazon Video | F1 / AUC | −0.062 / +0.016 | −0.046 / +0.046 | −0.076 / −0.010 | −0.053 / +0.023 |

**2. Cosine vs FLAG-MD.** Over the 56 paired cells of the four original datasets (Amazon Video is reported separately) FLAG-MD's average Δ F1 is +0.005 (AUC +0.001). It is neutral on Reddit,
Instagram and YelpChi (every cell within noise), better on the two user-review graphs (Amazon Δ F1 +0.015, paired
Wilcoxon p < 0.05 for FLAG-MD in 12 of 14 cells; Amazon Video +0.016 / +0.023 F1 and +0.029 / +0.033 AUC for flag /
flag_finetuned), and **never worse beyond noise**. The gain disappears once engineered features are added
(`flag_feat`, Amazon and YelpChi: Δ F1 −0.002, all 14 cells within noise).

**3. What the LLM text adds.** Against a raw-text-only model with the **same** neighbourhoods, flag's LLM branch adds
+0.003 to +0.005 F1 on Reddit, −0.004 to −0.006 on Instagram, +0.003 to +0.004 on YelpChi and **+0.030 to +0.039 F1
(≈ +0.03 AUC) on Amazon**. Raising Reddit's LLM text coverage from 4.4% to 55.5% of nodes moved flag's F1 by only +0.001.
FLAG's benefit on Reddit/Instagram therefore comes mostly from using text at all.

**4. Text + engineered features (`flag_feat`) and scaling (`baseline_z`).**

| Dataset | baseline_z (F1 / AUC) | flag_feat · cosine | flag_feat · FLAG-MD | text beyond scaling |
|---|---:|---:|---:|---|
| Amazon | +0.049 / +0.094 | +0.066 / +0.110 | +0.062 / +0.111 | +0.017 F1 / +0.016 AUC |
| YelpChi | +0.040 / +0.051 | +0.092 / +0.119 | +0.091 / +0.118 | **+0.052 F1 / +0.068 AUC** |
| Amazon Video | +0.067 / +0.139 | +0.087 / +0.146 | +0.089 / +0.152 | ≈ +0.021 F1 / +0.010 AUC |

`flag_feat` beats the raw baseline everywhere and collapses the variance of the unstable backbones (Amazon CARE-GNN /
DGA-GNN std 0.11–0.16 → 0.01–0.03 F1), but z-scoring the baseline alone recovers most of that on the user graphs.
Text adds most where nodes are individual reviews (YelpChi).

**5. `flag_finetuned` ≈ `flag`.** Within ±0.01 F1 in 55 of 56 cells of the four original datasets (largest gap Amazon
CARE-GNN −0.013), at 3–6× the compute. Its extra phase was kept in 27% of runs (471 of 1,750). Under D-001 this is "extra GNN epochs, LLM frozen", so it is not worth its cost here.

**6. Compute.** 4× A100-SXM4-80GB vast.ai instance; batched vLLM generated all 16 LLM-text caches in ≈7 h (instead of an
estimated 10–14 GPU-days with the HF loop); a per-(seed, init) parallel scheduler cut the GNN tail from ~17 h to ~6 h.
Main window 2026-10-01 02:45 → 10-02 14:31 UTC.

**7. Controls (2026-11-01, decision D-008).** 1,900 more CPU runs on Reddit and Instagram (7 backbones × 5 × 5 unless
stated), from `scripts/reproduce/run_controls.sh`, with per-node test scores saved. Analysis:
[`results/controls/analysis/controls.md`](results/controls/analysis/controls.md) (`analysis/controls_analysis.py`),
including mean ROC curves per backbone. Statistics: seed-level paired t (initialisations averaged), Holm per dataset.

- *Re-runs reproduce the stored results bit for bit* when the stored run was on CPU (flag 350/350, text 283/283,
  baseline 350/350 compared). The 67 `text` runs first done on the GPU differ by floating-point order (65 of 67).
- *The LLM text alone* (`flag` − `text_dual`, where `text_dual` is the same dual-branch model and sampler with raw text
  in both branches): Reddit **+0.62 AUC / +0.41 F1** pp (27 and 30 of 35 backbone-seed pairs, Holm p < 0.05);
  Instagram **−0.94 AUC / −0.70 F1** (3 and 4 of 35, Holm p < 0.05). The dual-branch architecture alone
  (`text_dual` − `text`) is +0.09 and +0.03 AUC, not significant.
- *Where it acts.* Splitting the test nodes by whether their subgraph got LLM text: on Reddit flag − text_dual is
  +1.15 AUC on covered nodes and −0.52 on uncovered ones; on Instagram −2.18 and −0.55. On uncovered nodes both models
  see the same inputs, so the LLM text helps on Reddit and hurts on Instagram exactly where it is used.
- *Coverage, two definitions.* The manifests' "node coverage" (Instagram 9.1%, Reddit 55.6%) counts node slots summed
  over all subgraphs. What a prediction uses is its own subgraph, and **42.4% of Instagram and 76.2% of Reddit
  subgraphs** have LLM text. Failures are the large subgraphs (Instagram: 8.3 nodes on average when covered, 61.1 when
  not), which cannot fit one output line per node in 550 tokens.
- *The graph over a graph-free MLP* (same features): with raw-text features the GNNs add −0.5 to +4.3 AUC (Reddit +0.6
  to +4.3, Instagram −0.5 to +3.1). On Reddit's stored features the MLP is at chance (50.6 AUC) unscaled and at 59.3
  z-scored, which beats 6 of 7 GNNs on the same z-scored features; `baseline_z` − `baseline` itself is backbone-
  dependent (Reddit −5.5 to +8.6 AUC).

**Re-check (2026-11-01).** Every number in this section was recomputed from the raw run files by an independent
script (`analysis/verify_readme_numbers.py`, report in `results/verification/2026-11-01/`). All reproduce; the only
error found elsewhere was a 17% keep rate for `flag_finetuned`'s extra phase (correct: 27%), now fixed in `docs/`.
The 199 paper numbers in `research/reported_results.csv` were also re-read from the PDF by a second script
(`analysis/verify_paper_transcription.py`): 199 of 199 match, and no PDF cell of Tables 3-5 is missing.

Four things to read carefully before drawing conclusions:

- **On average `+FLAG`/`+FLAG*` AUC is above the paper's**, same direction
  and similar magnitude as the `baseline` gap below — this looks like the same
  protocol difference (split, downsampling draw, sampler reimplementation), not
  a `+FLAG`-specific effect.
- **`flag_finetuned` here is not LLM fine-tuning.** Per decision D-001 it
  reproduces the released code's actual behaviour — LLM frozen, GNN inner loop
  retrains under the residual + orthogonality losses — and every row carries
  `llm_finetuned: false`.
- **Instagram LLM coverage is low** (9-22% of nodes; Reddit 55-74%; the other datasets at least 96%, decision D-005), so
  Instagram `flag` mostly uses the raw-text fallback, not LLM-generated text. These are node slots summed over all
  subgraphs; per prediction, 42.4% of Instagram and 76.2% of Reddit subgraphs have discriminative text (§11, item 7). (The earlier 0.6%-12.4% figure was the
  superseded 64-token cache, D-004.)
- **47.62 is the trivial classifier** on a 10:1 split, not a model score, and
  shows up repeatedly in `baseline`/`text` rows. The paper's repeated 45.46
  (four Reddit cells, std 0.01) and 47.29 (five Instagram cells) are almost
  certainly the same thing on their split.
  [`research/degenerate_baselines.md`](research/degenerate_baselines.md).
- **The threshold policy is worth 2–4 F1 points** and the paper states none.
  Every result row records which was used.

## 12. Known limitations

- **No local GPU** -> the LLM stage only runs on a rented vast.ai instance
  (D-003). Working, but not free, and not repeatable at zero cost.
- ~~`flag`/`flag_finetuned` only run for 4 of 7 backbones~~ — **closed 2026-10-02**: all 7 backbones, 5 × 5, both samplers.
- ~~LLM text cache has low node coverage (0.6%-12.4%, D-004)~~ — **closed 2026-10-02**: regenerated at the paper's budget
  (D-005); coverage 55–74% Reddit, ≥ 96% Amazon/YelpChi. **Instagram remains low (9–22%)**: most of its subgraphs are
  too large for one output line per node in 550 tokens, as under upstream's own code.
- ~~`+text` has no tracked results~~ — **closed 2026-10-02**: re-run at 5 × 5 on all four datasets, with the default,
  cosine and FLAG-MD neighbourhoods (see the main-run report §11).
- **`flag_finetuned` is not LLM fine-tuning as reproduced here** (D-001) — the
  released code's LoRA gradient path is severed, so this variant reproduces
  "GNN retrains, LLM frozen," not what the paper's `+FLAG*` label implies.
- **Huabei (Table 3) is permanently unreproducible** — proprietary Alipay data.
- **The 1:10 downsampling seed is unpublished and unrecoverable**, so exact
  agreement with Table 4 is impossible in principle. We will not claim it.
- **Split ratios are absent from the paper**; 10/10/80 is inherited from
  GLBench/GraphAdapter and labelled as such.
- **Reference numbers are `TRANSCRIBED`** (the status a human re-read would promote). A machine re-check on
  2026-11-01 read every mean and std back out of the paper PDF (`6. 200.pdf`) and all 199 rows match exactly
  (`analysis/verify_paper_transcription.py`, report `results/verification/2026-11-01/paper_check.json`).
- The paper's stated ablation deltas do not recompute from its own Tables 4-5
  ([`paper_notes.md` §6](research/paper_notes.md)). Unresolved.
- **Amazon, YelpChi and Amazon Video are not like-for-like with the paper**: text was attached by us, prompts were
  drafted here (upstream has none), sampling is top-3 instead of top-10, and their baselines use engineered features
  that FLAG's text variants do not see (hence `flag_feat` and `baseline_z`).
- **All confidence intervals cover seed and initialisation noise only**, on one split and one downsampling draw.
- **Generation numerics**: vLLM in bfloat16 (vLLM refuses float16 for Gemma-2) instead of upstream's HF float16, so the
  text is not guaranteed byte-identical to upstream's path; prompts over Gemma-2's 8,192-token context are recorded as
  format failures (D-005).
- **ROC curves cannot be drawn from stored results**: runs persisted the scalar AUC, not per-node scores.
- **Housekeeping**: `cache/llm/` is git-ignored and was the only copy of the generated text until backed up off-box;
  the Hugging Face token used for generation was pasted into a chat and should be rotated.

## 13. Provenance

| Doc | Contents |
|---|---|
| [`research/paper_notes.md`](research/paper_notes.md) | Paper extracted; every `[PAPER]` vs `[CODE]` conflict |
| [`research/flag_code_audit.md`](research/flag_code_audit.md) | 11 defects, 7 gaps, all test-backed |
| [`research/FLAG_ORIGINAL_STATUS.md`](research/FLAG_ORIGINAL_STATUS.md) | Every entrypoint run, verbatim errors |
| [`research/repository_provenance.md`](research/repository_provenance.md) | 9 repos, SHAs, licences, known bugs |
| [`research/dataset_notes.md`](research/dataset_notes.md) | Provenance chain; wrong sources to avoid |
| [`research/compatibility_notes.md`](research/compatibility_notes.md) | Dependency bisection |
| [`research/implementation_matrix.md`](research/implementation_matrix.md) | What exists vs what must be built |
| [`research/reproduction_status.md`](research/reproduction_status.md) | The ledger + open questions |
| [`research/decisions.md`](research/decisions.md) | D-001 … D-007 (see summary below) |
| [`research/FINAL_DATASET_INTEGRATION_REPORT.md`](research/FINAL_DATASET_INTEGRATION_REPORT.md) | Amazon / YelpChi / Amazon Video integration |
| [`research/flag_md.md`](research/flag_md.md) | FLAG-MD design and maths (results superseded by the main-run report) |
| [`results/2026-10-02-flag-cosine-vs-md-main-run-report.md`](results/2026-10-02-flag-cosine-vs-md-main-run-report.md) | **All results**, compute, incidents, conclusions, how to reproduce (§18) |
| `docs/final report.docx`, `docs/2026-10-07-flag-results-paper.docx`, `docs/FLAG-Reproduce_Forensic_Audit_Report.docx` | Final written deliverables |
| [`docs/2026-10-07-flag-results-number-log.md`](docs/2026-10-07-flag-results-number-log.md) | Source of every number in the results paper |
| [`docs/vastai_gpu_workflow.md`](docs/vastai_gpu_workflow.md) | GPU instance workflow and cache-integrity checks |
| [`methods/README.md`](methods/README.md) | Imported-source provenance table |

**Decisions in one line each** ([`research/decisions.md`](research/decisions.md)):

| ID | Decision |
|---|---|
| D-001 | `+FLAG*` reproduces the released code: LLM frozen, GNN retrains with the full loss; rows stamped `llm_finetuned: false` |
| D-002 | Two baseline lineages, `flag_bundled` and `official`, never merged |
| D-003 | LLM stages GPU-only, on rented vast.ai GPUs; no mock LLM |
| D-004 | 64-token / 300-char decode budget for the first cache (superseded by D-005) |
| D-005 | Paper-faithful 550 / 1,200 budget via batched vLLM (bf16); top-3 sampling and random-neighbour baseline on dense Amazon/YelpChi |
| D-006 | `flag_feat`: text + z-scored engineered features on Amazon/YelpChi |
| D-007 | Follow-ups: `baseline_z`, raw text with the FLAG samplers, `flag_feat` on Amazon Video |

**Licensing.** FLAG, BWGNN, DGA-GNN and PMP ship **no LICENSE file**, so no
redistribution rights are granted. `methods/` is git-ignored and rebuilt from
upstream at pinned SHAs, so this repository re-hosts nobody's code. Permission
must be sought before publishing any artefact that vendors them. **Note:** the public
Hugging Face copy of this folder (`Manu2711/FLAG_Reproduce`, checked 2026-10-15) contains
`methods/{flag,bwgnn,dga_gnn,pmp}`, and any full-folder archive of it
(`FLAG_Reproduce_Backup.tar.gz` in `Manu2711/Major_Project_Backup_Files`) will too. Make those
repos private, or remove the four folders, before sharing them further.

## 14. Citation

```bibtex
@inproceedings{yang2025flag,
  title     = {FLAG: Fraud Detection with LLM-enhanced Graph Neural Network},
  author    = {Yang, Chengdong and Liu, Hongrui and Wang, Daixin and
               Zhang, Zhiqiang and Yang, Cheng and Shi, Chuan},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge
               Discovery and Data Mining},
  pages     = {5150--5160},
  year      = {2025},
  doi       = {10.1145/3711896.3737220}
}

@inproceedings{li2024glbench,
  title     = {GLBench: A Comprehensive Benchmark for Graph with Large Language Models},
  author    = {Li, Yuhan and Wang, Peisong and Zhu, Xiao and Chen, Aochuan and
               Jiang, Haiyun and Cai, Deng and Chan, Victor Wai Kin and Li, Jia},
  booktitle = {NeurIPS Datasets and Benchmarks Track},
  year      = {2024}
}

@inproceedings{huang2024graphadapter,
  title     = {Can GNN be Good Adapter for LLMs?},
  author    = {Huang, Xuanwen and Han, Kaiqiao and Yang, Yang and Bao, Dezheng and
               Tao, Quanjin and Chai, Ziwei and Zhu, Qi},
  booktitle = {Proceedings of the ACM Web Conference 2024},
  pages     = {893--904},
  year      = {2024}
}
```

---

## Operating principles

1. Research fidelity over code beauty.
2. Official implementation over reimplementation.
3. Never label a re-implementation "official".
4. Never alter a baseline's mathematics to fit an interface.
5. Never fabricate text for a text-free dataset and call it FLAG.
6. Never hard-code or hand-edit a result.
7. Say **UNKNOWN** and investigate rather than guess.
8. **Never claim "reproduced" until it has run and been verified.**
