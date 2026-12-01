"""Analyse the 2026-11-01 control runs (scripts/reproduce/run_controls.sh) on Reddit and Instagram.

    .venv-gpu/bin/python -m analysis.controls_analysis      # CPU, a few minutes; reads finished runs only
    -> results/controls/analysis/controls.{md,json}, results/controls/analysis/roc_<dataset>.png

What each control isolates (all on the same split, 7 backbones x 5 seeds x 5 initialisations):

    flag  - text_dual    the LLM text alone: same dual-branch model and cosine sampler, but text_dual feeds raw text to
                         both branches (the fallback flag already uses where a subgraph has no LLM text)
    text_dual - text     the dual-branch architecture alone: both see raw text only, same sampler
    flag  - text         both together (the "same neighbourhood" comparison in the 2026-10-07 number log)
    baseline_z - baseline   z-scoring the stored node features (train-node statistics)
    GNN - MLP            what the graph adds over a graph-free model with the same input features

Re-run check: rerun_flag, rerun_text and rerun_baseline repeat runs already in results/main (only adding --save-scores).
A run counts as reproduced when test AUC, test F1, threshold and best epoch are all identical.

Statistics, the same standard as DGP-Reproduce/scripts/stats_standard.py: the 5 initialisations of a seed are averaged,
so the seed is the unit (5 pairs per backbone); two-sided paired t-test over seeds; Holm per dataset over all
comparisons x backbones x metrics. 'all backbones' = paired t over the 35 backbone-seed pairs.

Coverage split: a test node is 'covered' when its subgraph has discriminative LLM text of the right length (the exact
condition in runner.make_dual_feature_fn). On uncovered nodes flag and text_dual receive identical inputs, so any
difference there comes only from how the model was trained; the LLM text acts at inference on covered nodes only.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
CTL = REPO / "results" / "controls"
MAIN = REPO / "results" / "main"
OUT = CTL / "analysis"
DATASETS = ("reddit", "instagram")
MODELS = ("gcn", "gat", "geniepath", "care_gnn", "bwgnn", "dga_gnn", "pmp")
METRICS = {"test_auc": "AUC", "test_f1_macro": "F1-macro"}

# cell name -> control directory
CELLS = {"baseline": "rerun_baseline/default", "baseline_z": "baseline_z/default", "text": "rerun_text/cosine",
         "text_dual": "text_dual/cosine", "flag": "rerun_flag/cosine",
         "mlp_baseline": "mlp_baseline/default", "mlp_baseline_z": "mlp_baseline_z/default",
         "mlp_text": "mlp_text/default"}
RERUNS = {"flag": ("rerun_flag/cosine", "flag/cosine"), "text": ("rerun_text/cosine", "text/cosine"),
          "baseline": ("rerun_baseline/default", "baseline/default")}
COMPARISONS = [  # (label, arm, reference, what it isolates)
    ("flag − text_dual", "flag", "text_dual", "LLM text (architecture and sampler fixed)"),
    ("text_dual − text", "text_dual", "text", "dual-branch architecture (raw text only)"),
    ("flag − text", "flag", "text", "LLM text + architecture"),
    ("baseline_z − baseline", "baseline_z", "baseline", "z-scored stored features"),
]
MLP_COMPARISONS = [("baseline", "mlp_baseline"), ("baseline_z", "mlp_baseline_z"), ("text", "mlp_text")]


def load(rel: str) -> dict:
    """{(dataset, model, seed, init): result dict} for completed runs, plus the score-file path."""
    out = {}
    for f in (CTL / rel).glob("*.json"):
        d = json.loads(f.read_text())
        if d.get("status") != "completed":
            continue
        d["_scores"] = f.parent / "scores" / (f.stem + ".csv.gz")
        out[(d["dataset"], d["model"], d["seed"], d["initialization"])] = d
    return out


def load_main(rel: str) -> dict:
    out = {}
    for f in (MAIN / rel).glob("*.json"):
        d = json.loads(f.read_text())
        if d.get("status") == "completed" and d["dataset"] in DATASETS:
            out[(d["dataset"], d["model"], d["seed"], d["initialization"])] = d
    return out


def holm(p: dict) -> dict:
    out, running = {}, 0.0
    keys = sorted(p, key=p.get)
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - i) * p[k]))
        out[k] = running
    return out


def seed_means(runs: dict, dataset: str, model: str, metric: str) -> dict[int, float]:
    by_seed = defaultdict(list)
    for (ds, m, s, _), d in runs.items():
        if ds == dataset and m == model:
            by_seed[s].append(d[metric])
    return {s: float(np.mean(v)) for s, v in by_seed.items() if len(v) == 5}


def paired(a: dict, b: dict) -> dict | None:
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    d = np.array([a[s] - b[s] for s in seeds]) * 100
    t = stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds])
    return {"n": len(seeds), "delta": float(d.mean()), "better": int((d > 0).sum()), "p": float(t.pvalue),
            "per_unit": d.round(3).tolist()}


def read_scores(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    return {"node": np.array([int(r["node"]) for r in rows]), "label": np.array([int(r["label"]) for r in rows]),
            "score": np.array([float(r["score"]) for r in rows])}


def coverage_sets(dataset: str) -> tuple[set, int, dict]:
    """Central nodes whose cosine-sampler subgraph has discriminative LLM text of the right length, the number of
    subgraphs, and subgraph sizes (nodes) of covered and uncovered subgraphs."""
    from flagbench.experiments.runner import default_sampling_config, load_llm_embeddings, load_subgraphs
    sampling = default_sampling_config(dataset, "semantic")
    disc = load_llm_embeddings(dataset, "discriminative", sampling)
    subs = load_subgraphs(dataset, sampling)
    covered = {int(s.central) for s in subs
               if int(s.central) in disc and disc[int(s.central)].shape[0] == len(s.subset)}
    size = {"covered": [len(s.subset) for s in subs if int(s.central) in covered],
            "uncovered": [len(s.subset) for s in subs if int(s.central) not in covered]}
    return covered, len(subs), size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {c: load(rel) for c, rel in CELLS.items()}
    payload: dict = {"rerun_check": {}, "cells": {}, "comparisons": {}, "mlp": {}, "coverage": {}}
    L = ["# FLAG controls: what the LLM text, the architecture and the graph each add", "",
         "Reddit and Instagram, 7 backbones × 5 seeds × 5 initialisations per cell, CPU. Produced by "
         "`analysis/controls_analysis.py` from the runs of `scripts/reproduce/run_controls.sh` (2026-11-01). "
         "AUC and F1 in percentage points. Seed-level statistics: the 5 initialisations of a seed are averaged; "
         "paired t over seeds; Holm per dataset over comparisons × backbones × metrics.", ""]

    # 1. Re-run check
    L += ["## 1. Re-runs reproduce the stored results", "",
          "| variant | re-run | in results/main | identical (stored on CPU) | identical (stored on GPU) |",
          "|---|---|---|---|---|"]
    for name, (ctl, main) in RERUNS.items():
        a, b = load(ctl), load_main(main)
        tally = defaultdict(lambda: [0, 0])
        for k in set(a) & set(b):
            same = all(a[k][m] == b[k][m] for m in ("test_auc", "test_f1_macro", "threshold", "best_epoch"))
            dev = "cpu" if b[k]["device"] == "cpu" else "gpu"
            tally[dev][0] += same
            tally[dev][1] += 1
        payload["rerun_check"][name] = {k: {"identical": v[0], "compared": v[1]} for k, v in tally.items()}
        cell = lambda dev: f"{tally[dev][0]}/{tally[dev][1]}" if tally[dev][1] else "—"
        L.append(f"| {name} | {len(a)} | {len(b)} | {cell('cpu')} | {cell('gpu')} |")
    L += ["", "Every run first done on CPU is reproduced bit for bit. Runs first done on the GPU differ "
          "(different floating-point order), so the tables below use the CPU re-runs throughout.", ""]

    # 2. Cells
    L += ["## 2. Cells (mean ± std over 25 runs)", ""]
    for ds in DATASETS:
        L += [f"### {ds}", "", "| backbone | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
        for metric, mlabel in METRICS.items():
            for model in MODELS:
                row = []
                for c in CELLS:
                    if c.startswith("mlp") and model != "gcn":
                        row.append("")      # the MLP does not depend on the backbone; shown once
                        continue
                    want = "mlp" if c.startswith("mlp") else model
                    v = [d[metric] * 100 for (dd, m, *_), d in runs[c].items() if dd == ds and m == want]
                    payload["cells"].setdefault(ds, {}).setdefault(c, {}).setdefault(model, {})[metric] = \
                        {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} if v else None
                    row.append(f"{np.mean(v):.2f} ± {np.std(v):.2f}" + ("" if len(v) == 25 else f" (n={len(v)})")
                               if v else "—")
                L.append(f"| {model} {mlabel} | " + " | ".join(row) + " |")
        L += ["", "MLP columns: one graph-free model per feature set, shown on the gcn row.", ""]

    # 3. Paired comparisons
    L += ["## 3. Paired comparisons", "",
          "Δ = arm − reference, mean over seeds (pp); (better) = seeds where the arm is higher, out of 5. "
          "Bold = Holm-corrected p < 0.05.", ""]
    for ds in DATASETS:
        rows, pvals = [], {}
        for label, arm, ref, what in COMPARISONS:
            for metric in METRICS:
                pooled_a, pooled_b = {}, {}
                for model in MODELS:
                    a, b = seed_means(runs[arm], ds, model, metric), seed_means(runs[ref], ds, model, metric)
                    r = paired(a, b)
                    rows.append((label, metric, model, r))
                    if r:
                        pvals[(label, metric, model)] = r["p"]
                    pooled_a.update({(model, s): v for s, v in a.items()})
                    pooled_b.update({(model, s): v for s, v in b.items()})
                r = paired(pooled_a, pooled_b)
                rows.append((label, metric, "all", r))
                if r:
                    pvals[(label, metric, "all")] = r["p"]
        adj = holm(pvals)
        L += [f"### {ds}", "", "| comparison | metric | " + " | ".join(MODELS) + " | all backbones (35 pairs) |",
              "|---|---|" + "---|" * (len(MODELS) + 1)]
        for label, arm, ref, what in COMPARISONS:
            for metric, mlabel in METRICS.items():
                cells = []
                for model in (*MODELS, "all"):
                    r = next(x[3] for x in rows if x[:3] == (label, metric, model))
                    if not r:
                        cells.append("—")
                        continue
                    p_adj = adj[(label, metric, model)]
                    b = "**" if p_adj < 0.05 else ""
                    cells.append(f"{b}{r['delta']:+.2f}{b} ({r['better']}/{r['n']})")
                    payload["comparisons"].setdefault(ds, {}).setdefault(label, {}).setdefault(metric, {})[model] = \
                        {**r, "holm_p": p_adj, "what": what}
                L.append(f"| {label} | {mlabel} | " + " | ".join(cells) + " |")
        L.append("")

    # 4. Graph vs MLP
    L += ["## 4. What the graph adds over a graph-free MLP (AUC, pp)", "",
          "Δ = GNN − MLP with the same input features, mean over the 5 seeds; (better) out of 5.", "",
          "| dataset | features | MLP AUC | " + " | ".join(MODELS) + " |", "|---|---|---|" + "---|" * len(MODELS)]
    for ds in DATASETS:
        for gnn_cell, mlp_cell in MLP_COMPARISONS:
            mlp_by_seed = defaultdict(list)
            for (dd, _, s, _), d in runs[mlp_cell].items():
                if dd == ds:
                    mlp_by_seed[s].append(d["test_auc"])
            mlp = {s: float(np.mean(v)) for s, v in mlp_by_seed.items() if len(v) == 5}
            if not mlp:
                continue
            cells = []
            for model in MODELS:
                r = paired(seed_means(runs[gnn_cell], ds, model, "test_auc"), mlp)
                payload["mlp"].setdefault(ds, {}).setdefault(gnn_cell, {})[model] = r
                cells.append(f"{r['delta']:+.2f} ({r['better']}/{r['n']})" if r else "—")
            L.append(f"| {ds} | {gnn_cell} | {np.mean(list(mlp.values())) * 100:.2f} | " + " | ".join(cells) + " |")
    L.append("")

    # 5. Coverage split
    L += ["## 5. Covered vs uncovered test nodes", "",
          "Covered = the node's subgraph has discriminative LLM text. AUC is computed separately on each group from "
          "the saved per-node scores, per run, then averaged over the 25 runs of each backbone; Δ is flag − "
          "text_dual on the same group. On uncovered nodes the two models receive identical inputs.", ""]
    for ds in DATASETS:
        covered, n_sub, size = coverage_sets(ds)
        sample = next(d for k, d in runs["flag"].items() if k[0] == ds)
        test = read_scores(sample["_scores"])
        is_cov = np.isin(test["node"], list(covered))
        info = {"subgraphs": n_sub, "covered_subgraphs": len(covered), "test_nodes": int(len(test["node"])),
                "test_covered": int(is_cov.sum()),
                "fraud_rate_covered": float(test["label"][is_cov].mean()) if is_cov.any() else None,
                "fraud_rate_uncovered": float(test["label"][~is_cov].mean()),
                "subgraph_nodes": {g: {"mean": float(np.mean(v)), "median": float(np.median(v)), "total": int(np.sum(v))}
                                   for g, v in size.items()}}
        slots = sum(info["subgraph_nodes"][g]["total"] for g in size)
        L += [f"### {ds}", "",
              f"{len(covered):,} of {n_sub:,} subgraphs covered ({len(covered) / n_sub:.1%}); "
              f"test nodes covered {is_cov.sum():,} of {len(is_cov):,} ({is_cov.mean():.1%}); "
              f"fraud rate {info['fraud_rate_covered']:.1%} covered vs {info['fraud_rate_uncovered']:.1%} uncovered. "
              f"Covered subgraphs hold {info['subgraph_nodes']['covered']['mean']:.1f} nodes on average (median "
              f"{info['subgraph_nodes']['covered']['median']:.0f}), uncovered ones "
              f"{info['subgraph_nodes']['uncovered']['mean']:.1f} (median {info['subgraph_nodes']['uncovered']['median']:.0f}). "
              f"The README's 'node coverage' counts node slots over all subgraphs instead: "
              f"{info['subgraph_nodes']['covered']['total']:,} of {slots:,} = "
              f"{info['subgraph_nodes']['covered']['total'] / slots:.1%}.",
              "", "| backbone | flag AUC covered | text_dual AUC covered | Δ covered | flag AUC uncovered | "
              "text_dual AUC uncovered | Δ uncovered | check: AUC from scores = stored |", "|---|---|---|---|---|---|---|---|"]
        per_model = {}
        checks = [0, 0]
        for model in MODELS:
            group = {"flag": {"cov": [], "unc": []}, "text_dual": {"cov": [], "unc": []}}
            pair_cov, pair_unc = [], []
            for key, d in runs["flag"].items():
                if key[0] != ds or key[1] != model or key not in runs["text_dual"]:
                    continue
                vals = {}
                for cell in ("flag", "text_dual"):
                    dd = runs[cell][key]
                    if not dd["_scores"].exists():
                        break
                    sc = read_scores(dd["_scores"])
                    checks[1] += 1
                    checks[0] += abs(roc_auc_score(sc["label"], sc["score"]) - dd["test_auc"]) < 1e-9
                    cov = np.isin(sc["node"], list(covered))
                    vals[cell] = (roc_auc_score(sc["label"][cov], sc["score"][cov]) if len(set(sc["label"][cov])) == 2
                                  else np.nan,
                                  roc_auc_score(sc["label"][~cov], sc["score"][~cov]))
                if len(vals) < 2:
                    continue
                for cell in vals:
                    group[cell]["cov"].append(vals[cell][0])
                    group[cell]["unc"].append(vals[cell][1])
                pair_cov.append(vals["flag"][0] - vals["text_dual"][0])
                pair_unc.append(vals["flag"][1] - vals["text_dual"][1])
            if not pair_cov:
                continue
            m = lambda x: float(np.nanmean(x)) * 100
            per_model[model] = {"flag_cov": m(group["flag"]["cov"]), "dual_cov": m(group["text_dual"]["cov"]),
                                "flag_unc": m(group["flag"]["unc"]), "dual_unc": m(group["text_dual"]["unc"]),
                                "delta_cov": m(pair_cov), "delta_unc": m(pair_unc), "runs": len(pair_cov)}
            r = per_model[model]
            L.append(f"| {model} | {r['flag_cov']:.2f} | {r['dual_cov']:.2f} | {r['delta_cov']:+.2f} | "
                     f"{r['flag_unc']:.2f} | {r['dual_unc']:.2f} | {r['delta_unc']:+.2f} | |")
        if per_model:
            mean = {k: float(np.mean([r[k] for r in per_model.values()])) for k in next(iter(per_model.values()))}
            L.append(f"| mean | {mean['flag_cov']:.2f} | {mean['dual_cov']:.2f} | {mean['delta_cov']:+.2f} | "
                     f"{mean['flag_unc']:.2f} | {mean['dual_unc']:.2f} | {mean['delta_unc']:+.2f} | "
                     f"{checks[0]}/{checks[1]} |")
        info["per_model"], info["score_auc_check"] = per_model, {"identical": checks[0], "runs": checks[1]}
        payload["coverage"][ds] = info
        L.append("")

    # 6. ROC curves: vertical average over the 25 runs of each backbone, one panel per backbone
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(0, 1, 201)
    colors = {"baseline": "#7f7f7f", "text": "#1f77b4", "text_dual": "#2ca02c", "flag": "#d62728", "mlp_text": "#9467bd"}
    for ds in DATASETS:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
        for ax, model in zip(axes.flat, (*MODELS, "mlp")):
            for cell, color in colors.items():
                if (cell == "mlp_text") != (model == "mlp"):
                    continue
                want = model
                tprs = []
                for key, d in runs[cell].items():
                    if key[0] == ds and key[1] == want and d["_scores"].exists():
                        sc = read_scores(d["_scores"])
                        fpr, tpr, _ = roc_curve(sc["label"], sc["score"])
                        tprs.append(np.interp(grid, fpr, tpr))
                if tprs:
                    auc = np.mean([d["test_auc"] for k, d in runs[cell].items() if k[0] == ds and k[1] == want]) * 100
                    ax.plot(grid, np.mean(tprs, 0), color=color, lw=1.6, label=f"{cell} ({auc:.1f})")
            ax.plot([0, 1], [0, 1], ls=":", color="#bbbbbb", lw=1)
            ax.set_title(model)
            ax.legend(fontsize=8, loc="lower right")
        for ax in axes[-1]:
            ax.set_xlabel("false positive rate")
        for ax in axes[:, 0]:
            ax.set_ylabel("true positive rate")
        fig.suptitle(f"{ds}: mean test ROC over 25 runs (legend: mean AUC)")
        fig.tight_layout()
        fig.savefig(OUT / f"roc_{ds}.png", dpi=110)
        plt.close(fig)
    L += ["## 6. ROC curves", "", *[f"![{ds}](roc_{ds}.png)" for ds in DATASETS], ""]

    (OUT / "controls.json").write_text(json.dumps(payload, indent=2, default=str))
    (OUT / "controls.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
