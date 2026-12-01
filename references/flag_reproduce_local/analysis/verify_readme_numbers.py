"""Independent re-check (2026-11-01) of the numbers in README.md §11 against the raw run files.

    python analysis/verify_readme_numbers.py        # stdlib only; read-only; writes results/verification/2026-11-01/

Written from scratch: it reads results/main/**.json and results/main_gpu/**.json directly (no project code), the paper
values in research/reported_results.csv, and the LLM-text cache manifests in cache/llm/. Every check prints the README
claim next to the recomputed value; the report is results/verification/2026-11-01/readme_check.md.

Conventions recovered from the main-run report: one record per (dataset, model, variant, sampler, seed, init);
results/main_gpu/ supersedes CPU duplicates; the sampler is the folder name (default / cosine / md_K2_matched);
"baseline" uses no sampler (folder default); a "cell" is (dataset, model[, sampler]) averaged over its 25 runs.
"""
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "verification", "2026-11-01")
MODELS = ["bwgnn", "care_gnn", "dga_gnn", "gat", "gcn", "geniepath", "pmp"]
DS = ["reddit", "instagram", "amazon_text", "yelpchi_text", "amazon_video_text"]
NAME = {"reddit": "Reddit", "instagram": "Instagram", "amazon_text": "Amazon", "yelpchi_text": "YelpChi",
        "amazon_video_text": "Amazon Video"}
L = []          # report lines
CHECKS = []     # (claim, recomputed, ok)


def say(s=""):
    print(s)
    L.append(s)


def check(what, claim, got, ok):
    CHECKS.append((what, claim, got, ok))
    say(f"- {'OK  ' if ok else 'DIFF'} {what}: README {claim} · recomputed {got}")


def pct_range(lo, hi):
    return f"{lo:.1f}–{hi:.1f}%"


# ---------------------------------------------------------------- load
runs, dup = {}, 0
files = sorted(glob.glob(os.path.join(ROOT, "results", "main", "**", "*.json"), recursive=True))
gpu_files = sorted(glob.glob(os.path.join(ROOT, "results", "main_gpu", "**", "*.json"), recursive=True))
for f in files + gpu_files:                                   # GPU files last, so they replace CPU duplicates
    d = json.load(open(f))
    sampler = os.path.basename(os.path.dirname(f))
    key = (d["dataset"], d["model"], d["variant"], sampler, d["seed"], d["initialization"])
    dup += key in runs
    runs[key] = d
say("# README §11 re-check against the raw run files (2026-11-01)")
say()
say(f"Raw files: {len(files)} in results/main, {len(gpu_files)} in results/main_gpu; unique runs after GPU-supersedes-CPU: "
    f"{len(runs)} ({dup} duplicates dropped).")
status = defaultdict(int)
for d in runs.values():
    status[d["status"]] += 1
say("")
say("## Run count")
check("total runs, all complete", "8,050, 0 failed", f"{len(runs)}, status {dict(status)}",
      len(runs) == 8050 and set(status) == {"completed"})

cell = defaultdict(list)                                       # (ds, model, variant, sampler) -> runs
for (ds, m, v, s, *_), d in runs.items():
    cell[(ds, m, v, s)].append(d)


def mean(ds, m, v, s, metric):
    xs = [d[metric] for d in cell.get((ds, m, v, s), [])]
    return st.fmean(xs) if xs else None


def n(ds, m, v, s):
    return len(cell.get((ds, m, v, s), []))


# ---------------------------------------------------------------- paper vs ours, 14 Reddit/Instagram cells
paper = {}
with open(os.path.join(ROOT, "research", "reported_results.csv")) as fh:
    for r in csv.DictReader(fh):
        if r["source_table"] == "Table 4":
            paper[(r["dataset"], r["model"], r["variant"], r["metric"])] = float(r["mean"])
say("")
say("## Headline: mean over the 14 Reddit/Instagram cells, paper vs ours (AUC / F1-macro, %)")
claims = {"baseline": ((51.50, 46.72), (54.01, 50.61)), "text": ((56.57, 47.44), (60.70, 53.52)),
          "flag": ((58.05, 49.03), (60.63, 53.54)), "flag_finetuned": ((58.48, 49.87), (59.91, 53.38))}
samp = {"baseline": ["default"], "text": ["cosine", "default"], "flag": ["cosine"], "flag_finetuned": ["cosine"]}
grades = {"auc": defaultdict(int), "f1_macro": defaultdict(int)}
for v, ((pa, pf), (oa, of)) in claims.items():
    pav = st.fmean(paper[(ds, m, v, "auc")] for ds in ("reddit", "instagram") for m in MODELS)
    pfv = st.fmean(paper[(ds, m, v, "f1_macro")] for ds in ("reddit", "instagram") for m in MODELS)
    check(f"paper {v}", f"{pa:.2f} / {pf:.2f}", f"{pav:.2f} / {pfv:.2f}", abs(pav - pa) < 0.006 and abs(pfv - pf) < 0.006)
    for s in samp[v]:
        cells = [(ds, m) for ds in ("reddit", "instagram") for m in MODELS]
        if any(n(ds, m, v, s) != 25 for ds, m in cells):
            say(f"  ({v} · {s}: not every cell has 25 runs)")
        oav = st.fmean(100 * mean(ds, m, v, s, "test_auc") for ds, m in cells)
        ofv = st.fmean(100 * mean(ds, m, v, s, "test_f1_macro") for ds, m in cells)
        check(f"ours {v} · {s}", f"{oa:.2f} / {of:.2f}", f"{oav:.2f} / {ofv:.2f}", abs(oav - oa) < 0.006 and abs(ofv - of) < 0.006)
    s = samp[v][0]
    for ds in ("reddit", "instagram"):
        for m in MODELS:
            for met, key in (("auc", "test_auc"), ("f1_macro", "test_f1_macro")):
                diff = abs(100 * mean(ds, m, v, s, key) - paper[(ds, m, v, met)])
                grades[met]["MATCH" if diff <= 1 else "CLOSE" if diff <= 2 else "DEVIATE"] += 1
say("")
check("AUC cells MATCH / CLOSE / DEVIATE (of 56; text · cosine)", "12 / 13 / 31",
      f"{grades['auc']['MATCH']} / {grades['auc']['CLOSE']} / {grades['auc']['DEVIATE']}",
      (grades['auc']['MATCH'], grades['auc']['CLOSE'], grades['auc']['DEVIATE']) == (12, 13, 31))
check("F1 cells MATCH / DEVIATE (of 56)", "1 / 55 (no CLOSE stated)",
      f"{grades['f1_macro']['MATCH']} / {grades['f1_macro']['CLOSE']} CLOSE / {grades['f1_macro']['DEVIATE']}",
      grades['f1_macro']['MATCH'] == 1)


# ---------------------------------------------------------------- finding 1: Δ vs baseline per dataset
def delta(ds, v, s, key, ref=("baseline", "default")):
    xs = [mean(ds, m, v, s, key) - mean(ds, m, *ref, key) for m in MODELS
          if mean(ds, m, v, s, key) is not None and mean(ds, m, *ref, key) is not None]
    return st.fmean(xs) if len(xs) == 7 else None


def fmt(x):
    return ("+" if x >= 0 else "−") + f"{abs(x):.3f}"


say("")
say("## Finding 1: variant − baseline, mean over 7 backbones (F1 / AUC, fractions)")
f1_claim = {
    "reddit": ["+0.034 / +0.072", "+0.033 / +0.070", "+0.030 / +0.064", "+0.030 / +0.065"],
    "instagram": ["+0.024 / +0.060", "+0.026 / +0.061", "+0.025 / +0.054", "+0.029 / +0.053"],
    "amazon_text": ["−0.055 / +0.050", "−0.040 / +0.053", "−0.059 / +0.046", "−0.044 / +0.052"],
    "yelpchi_text": ["+0.011 / +0.010", "+0.013 / +0.012", "+0.011 / +0.010", "+0.013 / +0.011"],
    "amazon_video_text": ["−0.062 / +0.016", "−0.046 / +0.046", "−0.076 / −0.010", "−0.053 / +0.023"]}
for ds, cl in f1_claim.items():
    for (v, s), c in zip([("flag", "cosine"), ("flag", "md_K2_matched"), ("flag_finetuned", "cosine"),
                          ("flag_finetuned", "md_K2_matched")], cl):
        got = f"{fmt(delta(ds, v, s, 'test_f1_macro'))} / {fmt(delta(ds, v, s, 'test_auc'))}"
        check(f"{NAME[ds]} {v} · {s}", c, got, got == c)

# ---------------------------------------------------------------- finding 2: cosine vs FLAG-MD
say("")
say("## Finding 2: FLAG-MD − cosine")
pairs = [(ds, m, v) for ds in DS for m in MODELS for v in ("flag", "flag_finetuned")
         if n(ds, m, v, "cosine") and n(ds, m, v, "md_K2_matched")]
dF = [mean(ds, m, v, "md_K2_matched", "test_f1_macro") - mean(ds, m, v, "cosine", "test_f1_macro") for ds, m, v in pairs]
dA = [mean(ds, m, v, "md_K2_matched", "test_auc") - mean(ds, m, v, "cosine", "test_auc") for ds, m, v in pairs]
check("paired cells", "56", str(len(pairs)), len(pairs) == 56)
got = f"{fmt(st.fmean(dF))} / {fmt(st.fmean(dA))}"
check("mean Δ F1 / Δ AUC over paired cells", "+0.005 / +0.001", got, got == "+0.005 / +0.001")
amz = [x for (ds, _, _), x in zip(pairs, dF) if ds == "amazon_text"]
check("Amazon mean Δ F1", "+0.015", fmt(st.fmean(amz)), fmt(st.fmean(amz)) == "+0.015")
for v, c in (("flag", "+0.016 F1 / +0.029 AUC"), ("flag_finetuned", "+0.023 F1 / +0.033 AUC")):
    xs = [mean("amazon_video_text", m, v, "md_K2_matched", "test_f1_macro") - mean("amazon_video_text", m, v, "cosine", "test_f1_macro") for m in MODELS]
    ys = [mean("amazon_video_text", m, v, "md_K2_matched", "test_auc") - mean("amazon_video_text", m, v, "cosine", "test_auc") for m in MODELS]
    got = f"{fmt(st.fmean(xs))} F1 / {fmt(st.fmean(ys))} AUC"
    check(f"Amazon Video {v}", c, got, got == c)
ff = [mean(ds, m, "flag_feat", "md_K2_matched", "test_f1_macro") - mean(ds, m, "flag_feat", "cosine", "test_f1_macro")
      for ds in DS for m in MODELS if n(ds, m, "flag_feat", "cosine")]
check("flag_feat FLAG-MD − cosine Δ F1", "−0.002 (14 cells)", f"{fmt(st.fmean(ff))} over {len(ff)} cells",
      fmt(st.fmean(ff)) == "−0.002")

# ---------------------------------------------------------------- finding 4: baseline_z and flag_feat
say("")
say("## Finding 4: baseline_z and flag_feat − baseline (F1 / AUC)")
f4 = {"amazon_text": ("+0.049 / +0.094", "+0.066 / +0.110", "+0.062 / +0.111"),
      "yelpchi_text": ("+0.040 / +0.051", "+0.092 / +0.119", "+0.091 / +0.118"),
      "amazon_video_text": ("+0.067 / +0.139", "+0.087 / +0.146", "+0.089 / +0.152")}
for ds, cls in f4.items():
    for (v, s), c in zip([("baseline_z", "default"), ("flag_feat", "cosine"), ("flag_feat", "md_K2_matched")], cls):
        got = f"{fmt(delta(ds, v, s, 'test_f1_macro'))} / {fmt(delta(ds, v, s, 'test_auc'))}"
        check(f"{NAME[ds]} {v} · {s}", c, got, got == c)

# ---------------------------------------------------------------- finding 5: flag_finetuned vs flag
say("")
say("## Finding 5 and the extra fine-tuning phase")
gaps = [(ds, m, s, mean(ds, m, "flag_finetuned", s, "test_f1_macro") - mean(ds, m, "flag", s, "test_f1_macro"))
        for ds in DS for m in MODELS for s in ("cosine", "md_K2_matched") if n(ds, m, "flag", s) and n(ds, m, "flag_finetuned", s)]
within = sum(abs(g) <= 0.01 for *_, g in gaps)
largest = min(gaps, key=lambda x: x[3])
check("cells with |flag_finetuned − flag| F1 ≤ 0.01", "55 of 56", f"{within} of {len(gaps)}", (within, len(gaps)) == (55, 56))
say(f"  largest negative gap: {NAME[largest[0]]} {largest[1]} · {largest[2]} {largest[3]:+.3f} (README: Amazon CARE-GNN −0.013)")
gaps4 = [g for g in gaps if g[0] != "amazon_video_text"]
say(f"  without Amazon Video: {sum(abs(g[3]) <= 0.01 for g in gaps4)} of {len(gaps4)} cells within 0.01")
ft = [d for (ds, m, v, s, *_), d in runs.items() if v == "flag_finetuned"]
app = [((d.get("extra") or {}).get("finetune") or {}).get("applied") for d in ft]
k_all = sum(a is True for a in app)
ft_noav = [a for a, d in zip(app, ft) if d["dataset"] != "amazon_video_text"]
k_noav = sum(a is True for a in ft_noav)
say(f"  extra phase kept (finetune.applied = true): {k_all} of {len(ft)} flag_finetuned runs ({100 * k_all / len(ft):.1f}%); "
    f"without Amazon Video {k_noav} of {len(ft_noav)} ({100 * k_noav / len(ft_noav):.1f}%)")
check("share of flag_finetuned runs whose extra phase was kept (number log, 2026-10-07)", "17%",
      f"{100 * k_all / len(ft):.1f}% (all 5 datasets); {100 * k_noav / len(ft_noav):.1f}% without Amazon Video",
      abs(100 * k_all / len(ft) - 17) < 0.5)

# ---------------------------------------------------------------- LLM text coverage
say("")
say("## LLM text coverage (current 550-token caches)")
cov = defaultdict(list)
for f in glob.glob(os.path.join(ROOT, "cache", "llm", "*.manifest.json")):
    m = json.load(open(f))
    if (m.get("llm_config") or {}).get("max_new_tokens") == 550 and m.get("stats"):
        cov[m["dataset"]].append((m["kind"], m["sampling_config"]["strategy"], m["stats"]["node_coverage"],
                                  m["stats"]["subgraph_success_rate"]))
for ds in DS:
    xs = [c[2] for c in cov[ds]]
    if xs:
        say(f"  {NAME[ds]}: node coverage {pct_range(100 * min(xs), 100 * max(xs))} over {len(xs)} caches")


def rng(ds):
    return 100 * min(c[2] for c in cov[ds]), 100 * max(c[2] for c in cov[ds])


lo, hi = rng("instagram")
check("Instagram node coverage", "9–22%", pct_range(lo, hi), 8.5 <= lo < 9.5 and 21.5 <= hi < 22.5)
lo, hi = rng("reddit")
check("Reddit node coverage", "55–74%", pct_range(lo, hi), 54.5 <= lo < 55.5 and 73.5 <= hi < 74.5)
others = min(rng(ds)[0] for ds in ("amazon_text", "yelpchi_text", "amazon_video_text"))
check("other datasets node coverage", "at least 96%", f"min {others:.1f}%", others >= 95.95)

# ---------------------------------------------------------------- write
ok = sum(c[3] for c in CHECKS)
say("")
say(f"**{ok} of {len(CHECKS)} checks agree; {len(CHECKS) - ok} differ** (listed as DIFF above).")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "readme_check.md"), "w") as fh:
    fh.write("\n".join(L) + "\n")
with open(os.path.join(OUT, "readme_check.json"), "w") as fh:
    json.dump([{"check": a, "readme": b, "recomputed": c, "agrees": d} for a, b, c, d in CHECKS], fh, indent=1)
