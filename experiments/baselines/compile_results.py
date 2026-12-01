"""Phase 6: compile the whole comparison table, plus the graph-LLM extras (read-only over existing results; nothing rerun).

    .venv/bin/python experiments/baselines/compile_results.py

Writes experiments/baselines/RESULTS.md + results.json (every method x dataset: Macro-F1 / AUROC / AUPRC, runs, GPU,
GPU-h, mean prompt tokens, source, recipe deviations) and RESULTS_GRAPH_LLM_EXTRAS.md + .json (LLaGA, GraphAdapter,
GraphText). New cells: test metrics at the validation threshold from `our_pipeline.evaluate`, mean +- population std
(ddof 0). Filled FLAG-Reproduce cells keep their sample std (ddof 1, B14) and have no AUPRC.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "experiments/baselines"
sys.path.insert(0, str(ROOT / "scripts"))
import compare_arms as ca  # noqa: E402
from our_pipeline.evaluate import compute_metrics  # noqa: E402

DATASETS = ["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"]
LABEL = {"yelpchi": "YelpChi", "amazonvideo": "AmazonVideo", "instagram": "Instagram", "reddit": "Reddit",
         "amazon_musical": "Amazon Instruments"}
METRICS = ("macro_f1", "auroc", "auprc")
DGP_RUNS = {"yelpchi": "dgp_yelpchi_seed*_dc86f96483", "amazonvideo": "dgp_amazonvideo_seed*_seed*_f12e6c750d",
            "instagram": "repro_instagram_seed*_9dcd4dad8e", "reddit": "repro_reddit_seed*_e9acb52042",
            "amazon_musical": "repro_amazon_musical_seed*_8518c483c6"}   # = experiments/gnn/compare_baselines.py
FLAG_DS = {"instagram": "instagram", "reddit": "reddit", "amazon_musical": "amazon_text"}
OURS_STAGE1 = {"pmp": "PMP-cat", "bwgnn": "BWGNN"}                    # rows of experiments/gnn/runs/compare/baselines.json
OURS_EARLIER = {"pmp": "PMP-L1", "bwgnn": "BWGNN-C1"}                 # experiments/gnn/runs/compare/earlier_arms.json
OURS_P5 = {"pmp": "2e15658e40", "bwgnn": "09884e82c7"}                # Phase 5 run hashes (B38)


def stats(rows: list[dict], ddof: int = 0) -> dict:
    return {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows], ddof=ddof))] for m in METRICS}


def cell(method, ds, **kw) -> dict:
    base = {"method": method, "dataset": ds, "status": "filled", "metrics": None, "std": "population (ddof 0)",
            "runs": None, "gpu": None, "gpu_hours": None, "mean_prompt_tokens": None, "source": None,
            "origin": None, "deviations": [], "note": ""}
    base.update(kw)
    return base


def costs() -> tuple[dict, dict]:
    return (json.loads((B / "costs/costs.json").read_text()),
            json.loads((ROOT / "experiments/gnn/runs/compare/costs.json").read_text()))


def dgp_cells(earlier_costs) -> list[dict]:
    out = []
    for ds in DATASETS:
        runs, gpus = [], set()
        for d in sorted((ROOT / "runs/dgp_reference/raw").glob(DGP_RUNS[ds])):
            runs.append(json.loads((d / "metrics.json").read_text())["test"])
            man = json.loads((d / "run_manifest.json").read_text())
            gpus.add((man.get("environment") or {}).get("gpu") or "not recorded")
        assert len(runs) == 5, (ds, len(runs))
        tot = (earlier_costs["totals"].get(ds) or {}).get("dgp") or {}
        gh = None
        if tot.get("training_h") is not None:
            gh = round(tot["training_h"] + (tot.get("generation_h") or 0), 2)
        out.append(cell("DGP (reproduced)", ds, metrics=stats(runs), runs=5, gpu=sorted(gpus), gpu_hours=gh,
                        source=f"runs/dgp_reference/raw/{DGP_RUNS[ds]}", origin="already filled (not rerun)",
                        note="" if tot.get("generation_h") is not None or gh is None else
                        "GPU-h = training only; summary generation not recorded (see COSTS.md)"))
    return out


def flag_csv() -> dict:
    p = ROOT / "references/hf/FLAG-Reproduce/results/cosine_vs_md_comparison.csv"
    out = {}
    for r in csv.DictReader(open(p)):
        out[(r["dataset"], r["model"], r["metric"], r["variant"], r["sampler"])] = (float(r["mean"]), float(r["std"]), int(r["n"]))
    return out


def flag_filled(fc, ds, model, variant, sampler) -> dict:
    fd = FLAG_DS[ds]
    f1 = fc[(fd, model, "F1-macro", variant, sampler)]
    au = fc[(fd, model, "AUC", variant, sampler)]
    return {"macro_f1": [f1[0], f1[1]], "auroc": [au[0], au[1]], "auprc": None}, f1[2]


def gnn_alone_cells(fc, own) -> list[dict]:
    out = []
    for m, name in (("pmp", "PMP (GNN alone)"), ("bwgnn", "BWGNN (GNN alone)")):
        for ds in DATASETS:
            if ds in ("yelpchi", "amazonvideo"):
                s = json.loads((B / f"runs/gnn/{ds}_{m}/summary.json").read_text())
                rows = [json.loads(p.read_text())["test"] for p in sorted((B / f"runs/gnn/{ds}_{m}").glob("seed*/metrics.json"))]
                pv = own["phase1"][f"{ds}/{m}_alone/ours_deberta"]
                out.append(cell(name, ds, metrics=stats(rows), runs=len(rows), gpu=["NVIDIA A100-SXM4-40GB"],
                                gpu_hours=round(pv["training"]["total_seconds"] / 3600, 3), mean_prompt_tokens=0,
                                source=f"experiments/baselines/runs/gnn/{ds}_{m}/", origin="new (Phase 1)",
                                note=f"our_pipeline.gnn, DeBERTa-v3 text features, config {s.get('grid_config')} depth {s.get('depth')}"))
            else:
                met, n = flag_filled(fc, ds, m, "baseline", "none")
                out.append(cell(name, ds, metrics=met, runs=n, std="sample (ddof 1)", gpu=["A100-SXM4-80GB / CPU (FLAG-Reproduce)"],
                                mean_prompt_tokens=0, origin="already filled (not rerun)",
                                source=f"HF FLAG_Reproduce results/cosine_vs_md_comparison.csv ({FLAG_DS[ds]}, {m}, baseline)",
                                deviations=["FLAG-Reproduce `baseline` variant with stored features (GLBench Llama-2 4096-d on "
                                            "Instagram/Reddit, CARE-GNN 25 engineered features on Amazon), not our DeBERTa "
                                            "implementation of the YelpChi/AmazonVideo cells; no AUPRC recorded"]))
    return out


def flag_cells(fc, own) -> list[dict]:
    out = []
    summ = json.loads((B / "runs/flag_llm/summary.json").read_text())
    for m, name in (("pmp", "FLAG (PMP)"), ("bwgnn", "FLAG (BWGNN)")):
        for ds in DATASETS:
            if ds in ("yelpchi", "amazonvideo"):
                s = summ[f"{ds}/{m}/flag"]
                met = {k: [s[k]["mean"], s[k]["std_pop"]] for k in METRICS}
                pf = own["phase2_flag_llm_full"][ds]
                gen_h = sum(g["gpu_seconds"] for g in pf["llm_generation"].values()) / 3600
                tr_h = pf["training"][m]["total_seconds"] / 3600
                pt = own["earlier_frameworks_prompt_tokens"]
                dev = ["AmazonVideo prompts: FLAG's review-level YelpChi prompts reworded for Amazon Video (B21)"] if ds == "amazonvideo" else []
                out.append(cell(name, ds, metrics=met, runs=s["n"], gpu=s["gpu"], gpu_hours=round(gen_h / 2 + tr_h, 2),
                                source=f"experiments/baselines/runs/flag_llm/ours_{ds}__{m}__flag__*.json",
                                origin="new (Phase 2)", deviations=dev,
                                note="GPU-h = half of the shared Gemma-2-9b-it generation (both backbones reuse it) + 25 "
                                     "training runs; generation input tokens in COSTS.md"))
            else:
                met, n = flag_filled(fc, ds, m, "flag", "cosine")
                out.append(cell(name, ds, metrics=met, runs=n, std="sample (ddof 1)", gpu=["A100-SXM4-80GB / CPU (FLAG-Reproduce)"],
                                origin="already filled (not rerun)",
                                source=f"HF FLAG_Reproduce results/cosine_vs_md_comparison.csv ({FLAG_DS[ds]}, {m}, flag, cosine)",
                                note="no AUPRC recorded by FLAG-Reproduce"))
    return out


def cancelled_cells() -> list[dict]:
    out = []
    for name, why in (("InstructGLM", "cancelled (B33): >= 670 GPU-h even in its cheapest form, against a 1-day (96 GPU-h) budget"),
                      ("GraphGPT", "cancelled (B34): ~450+ GPU-h (stage-1 graph matching alone ~350), against a 1-day budget")):
        out += [cell(name, ds, status="empty", origin="not run", note=why) for ds in DATASETS]
    return out


def ours_cells(earlier_costs) -> list[dict]:
    out = []
    bj = json.loads((ROOT / "experiments/gnn/runs/compare/baselines.json").read_text())
    ea = json.loads((ROOT / "experiments/gnn/runs/compare/earlier_arms.json").read_text())
    for m, name in (("pmp", "Ours (PMP)"), ("bwgnn", "Ours (BWGNN)")):
        for ds in DATASETS:
            if ds in ("yelpchi", "amazonvideo"):
                row = next(r for r in bj[ds]["rows"] if r["name"] == OURS_STAGE1[m])
                arm = (earlier_costs["totals"].get(ds) or {}).get("gnn_swap_arm") or {}
                gh = round(sum(v for k, v in arm.items() if k.endswith("_h") and v), 2) if arm else None
                out.append(cell(name, ds, metrics={k: list(row["stats"][k]) for k in METRICS}, runs=row["seeds"],
                                gpu=["NVIDIA A100-SXM4-80GB"], gpu_hours=gh, mean_prompt_tokens=round(row["tokens"], 1),
                                source=f"experiments/gnn/runs/compare/baselines.json ({ds}, {OURS_STAGE1[m]}; raw runs in "
                                       "experiments/gnn/runs/results/raw)", origin="already filled (not rerun)",
                                note="Exp1 stage-1 arm (K=1, neighbours by cosine on the GNN embeddings); GPU-h = the Exp1 "
                                     "collector's per-arm figure (pro-rated summaries + GNN grid + 5 seeds), same for every arm"))
            elif ds in ("instagram", "reddit"):
                a = next(x for x in ea["arms"] if x["dataset"] == ds and x["name"] == OURS_EARLIER[m])
                out.append(cell(name, ds, metrics={k: a[k] for k in METRICS}, runs=a["seeds"], gpu=["A100-SXM4-80GB (stage 1)"],
                                source="experiments/gnn/runs/compare/earlier_arms.json (from experiments/gnn/2026-11-15-exp1-reddit-report.md)",
                                origin="already filled (not rerun)",
                                note=f"{OURS_EARLIER[m]}; per-run files are not on this instance (means/stds from the report)"))
            else:
                rows, toks, gpus, resc_ok = [], [], set(), True
                for d in sorted((ROOT / "experiments/gnn/runs/results/raw").glob(f"amazon_musical_seed*_{OURS_P5[m]}")):
                    met = json.loads((d / "metrics.json").read_text())["test"]
                    nodes, labels, p = ca.read_test_predictions(d / "predictions.csv")
                    re = compute_metrics(labels, p, met["threshold"])
                    resc_ok &= all(abs(re[k] - met[k]) < 1e-6 for k in METRICS)
                    rows.append(met)
                    man = json.loads((d / "run_manifest.json").read_text())
                    toks.append(man["prompt_tokens"]["mean"]); gpus.add(man["environment"]["gpu"])
                pc = json.loads((B / "costs/costs.json").read_text())["phase5_ours_amazon_musical"]["pmp_cat" if m == "pmp" else "bwgnn"]
                out.append(cell(name, ds, metrics=stats(rows), runs=len(rows), gpu=sorted(gpus), gpu_hours=pc["gpu_hours"],
                                mean_prompt_tokens=round(float(np.mean(toks)), 1), origin="new (Phase 5)",
                                source=f"experiments/gnn/runs/results/raw/amazon_musical_seed*_{OURS_P5[m]}/",
                                note=("PMP-cat depth 2" if m == "pmp" else "BWGNN C1") + "; rescored from predictions.csv with "
                                     f"our_pipeline.evaluate: {'identical' if resc_ok else 'MISMATCH'}"))
    return out


def extras_cells() -> list[dict]:
    out = []
    dev = {"llaga": ["DeBERTa-v3 node features instead of the paper's SimTeG/SBERT (LLaGA accepts any; B45)",
                     "scored by yes/no first-token logits (official eval_pretrain_logit.py) with our question prompt (B45, B46)"],
           "graphadapter": ["node texts capped at 1,024 Llama-2 tokens (user, B50)", "torch 1.13.1 instead of 1.10.2 (env, B48)",
                            "fine-tune scores taken at the best-validation-AUROC epoch; pre-train checkpoint epoch 14 (B50, B65)",
                            "batches without tokens skipped (empty texts; B61, B63; affects Amazon Instruments and Instagram)"]}
    for key, name, llm in (("llaga", "LLaGA", "Vicuna-7B-v1.5-16k (frozen)"), ("graphadapter", "GraphAdapter", "Llama-2-13B (frozen)")):
        for ds in DATASETS:
            d = B / f"runs/{key}/{ds}"
            mets = [json.loads(p.read_text()) for p in sorted(d.glob("seed*/metrics.json"))]
            mans = [json.loads(p.read_text()) for p in sorted(d.glob("seed*/run_manifest.json"))]
            rows = [x["test"] for x in mets]
            extra = list(dev[key])
            if key == "llaga" and ds == "instagram":
                extra.append("seed 2: 35 of 7,152 rows overflowed to NaN in the official fp16 eval and were re-scored in bf16 (B55)")
            note_extra = ""
            if key == "llaga" and ds == "yelpchi":
                note_extra = "; GPU-h under-counts seed 3 (eval split across the B56 host crash)"
            if key == "graphadapter" and ds == "yelpchi":
                extra.append("token states split over disk and RAM (storage only, B62); added by the user after the B50 skip")
            peak = max((x.get("peak_gpu_mem_mb_sampled") or x.get("peak_gpu_mem_mb_sampled_dataset") or 0) for x in mans)
            out.append(cell(name, ds, metrics=stats(rows), runs=len(rows), gpu=sorted({x["gpu"] for x in mans}),
                            gpu_hours=round(sum(x["gpu_hours"] for x in mans), 2), origin="new (graph-LLM extras)",
                            source=f"experiments/baselines/runs/{key}/{ds}/seed*/", deviations=extra,
                            note=f"{llm}; peak GPU memory {peak / 1024:.1f} GB (sampled); torch {mans[0].get('torch')}, CUDA {mans[0].get('cuda')}{note_extra}"))
    out += [cell("GraphText", ds, status="empty", origin="not run",
                 note="skipped (user, B53): ~25-30 GPU-h would not fit the 1-day deadline") for ds in DATASETS]
    return out


def fmt(c, m) -> str:
    if not c["metrics"] or c["metrics"].get(m) is None:
        return "–"
    v = c["metrics"][m]
    return f"{v[0]:.2f} ± {v[1]:.2f}{'¹' if c['std'].startswith('sample') else ''}"


def table(cells, order) -> list[str]:
    lines = ["| Method | " + " | ".join(LABEL[d] for d in DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    for meth in order:
        for metric, lab in (("macro_f1", "Macro-F1"), ("auroc", "AUROC"), ("auprc", "AUPRC")):
            row = [f"**{meth}**" if metric == "macro_f1" else "", ]
            row[0] = f"{'**' + meth + '** ' if metric == 'macro_f1' else ''}{lab}"
            for d in DATASETS:
                c = next(x for x in cells if x["method"] == meth and x["dataset"] == d)
                if c["status"] == "empty":
                    row.append("— (not run)" if metric == "macro_f1" else "")
                else:
                    row.append(fmt(c, metric) + ("†" if c["deviations"] and metric == "macro_f1" else ""))
            lines.append("| " + " | ".join(row) + " |")
    return lines


def detail(cells) -> list[str]:
    lines = ["| Method | Dataset | Runs | GPU | GPU-h | Mean prompt tokens | Origin | Source |", "|---|---|---:|---|---:|---:|---|---|"]
    for c in cells:
        if c["status"] == "empty":
            lines.append(f"| {c['method']} | {LABEL[c['dataset']]} | – | – | – | – | {c['origin']} | {c['note']} |")
            continue
        gh = f"{c['gpu_hours']:.2f}" if c["gpu_hours"] is not None else "not recorded"
        pt = f"{c['mean_prompt_tokens']:.0f}" if c["mean_prompt_tokens"] is not None else "–"
        lines.append(f"| {c['method']} | {LABEL[c['dataset']]} | {c['runs']} | {', '.join(c['gpu'] or ['–'])} | {gh} | {pt} | "
                     f"{c['origin']} | `{c['source']}` |")
    return lines


def deviations(cells) -> list[str]:
    seen, lines = {}, []
    for c in cells:
        for d in c["deviations"]:
            seen.setdefault((c["method"], d), []).append(LABEL[c["dataset"]])
    for (meth, d), dss in seen.items():
        lines.append(f"- **{meth}** ({', '.join(dss)}): {d}")
    return lines


def main() -> int:
    own, earlier = costs()
    fc = flag_csv()
    cells = (gnn_alone_cells(fc, own) + flag_cells(fc, own) + cancelled_cells() + dgp_cells(earlier)
             + extras_cells() + ours_cells(earlier))
    order = ["PMP (GNN alone)", "BWGNN (GNN alone)", "FLAG (PMP)", "FLAG (BWGNN)", "InstructGLM", "GraphGPT",
             "DGP (reproduced)", "LLaGA", "GraphAdapter", "GraphText", "Ours (PMP)", "Ours (BWGNN)"]
    fl = json.loads((B / "runs/flag_text/summary.json").read_text())
    cons = []
    for ds in ("yelpchi", "amazonvideo"):
        for m in ("pmp", "bwgnn"):
            a = next(c for c in cells if c["method"] == f"{m.upper()} (GNN alone)" and c["dataset"] == ds)
            t = fl[f"{ds}/{m}/text"]
            cons.append({"dataset": ds, "model": m, "phase1a_ours_deberta": a["metrics"],
                         "phase1b_flag_text_minilm": {k: [t[k]["mean"], t[k]["std_pop"]] for k in METRICS}, "runs": t["n"]})
    data = {"generated_by": "experiments/baselines/compile_results.py",
            "protocol": "our graphs and split.json; test metrics at the validation threshold (0.05-0.95, first best) "
                        "from our_pipeline.evaluate; mean +- population std unless 'std' says sample",
            "cells": cells, "phase1_consistency": cons}
    (B / "results.json").write_text(json.dumps(data, indent=1))
    ext = [c for c in cells if c["method"] in ("LLaGA", "GraphAdapter", "GraphText")]
    (B / "RESULTS_GRAPH_LLM_EXTRAS.json").write_text(json.dumps({"generated_by": data["generated_by"],
                                                                  "protocol": data["protocol"], "cells": ext}, indent=1))

    head = ["Test set, threshold chosen on validation (best of 0.05–0.95, first best), metrics from `our_pipeline.evaluate`, "
            "our graphs and `split.json` for every new cell. Mean ± population std (ddof 0) unless marked ¹ "
            "(sample std, ddof 1, kept from FLAG-Reproduce, B14). † = deviates from the method's published recipe "
            "(listed below). GNN and FLAG cells: 25 runs (5 seeds × 5 inits); LLM methods: seeds 0–4.", ""]
    md = ["# Results: the whole comparison table (Phase 6)", "", "Generated by `experiments/baselines/compile_results.py` "
          "(read-only; nothing rerun). Machine-readable: `results.json`.", ""] + head + table(cells, order)
    md += ["", "## Recipe deviations (†)", ""] + deviations(cells)
    md += ["", "## Per cell: runs, GPU, GPU-hours, prompt tokens, source", "",
           "GPU-h: measured where recorded (`COSTS.md` has the breakdown, tokens included). Mean prompt tokens = LLM "
           "classifier prompt length where the method has one (Ours); 0 for methods without an LLM.", ""] + detail(cells)
    md += ["", "## Phase 1 consistency check (not table cells)", "",
           "Same graphs and splits; (a) = table cells (our implementation, DeBERTa text), (b) = FLAG-Reproduce upstream code, "
           "`text` variant (MiniLM text). Population std.", "",
           "| Dataset | Model | (a) Macro-F1 | (a) AUROC | (a) AUPRC | (b) Macro-F1 | (b) AUROC | (b) AUPRC |",
           "|---|---|---|---|---|---|---|---|"]
    for r in cons:
        a, b2 = r["phase1a_ours_deberta"], r["phase1b_flag_text_minilm"]
        md.append(f"| {LABEL[r['dataset']]} | {r['model'].upper()} | " + " | ".join(f"{a[k][0]:.2f} ± {a[k][1]:.2f}" for k in METRICS)
                  + " | " + " | ".join(f"{b2[k][0]:.2f} ± {b2[k][1]:.2f}" for k in METRICS) + " |")
    md += ["", "## Notes", "",
           "- FLAG's own YelpChi/AmazonVideo graphs differ from ours; the YelpChi/AmazonVideo FLAG cells here are new runs on "
           "our graphs (Phase 2). The filled Instagram/Reddit/Amazon Instruments FLAG and GNN-alone cells are FLAG-Reproduce's "
           "runs on the same graphs and splits.",
           "- Phase 2 generation used Gemma-2-9b-it @11c9b309 via vLLM (B25; two report lines that said Qwen3-8B were corrected, B66).",
           "- Ours on Instagram/Reddit: means and stds from the 2026-11-15 report; the per-run files are not on this instance.",
           "- Decisions B1–B66 in `DECISIONS.md`; costs in `COSTS.md`."]
    (B / "RESULTS.md").write_text("\n".join(md) + "\n")

    emd = ["# Graph-LLM extras: LLaGA, GraphAdapter (GraphText skipped)", "",
           "Generated by `experiments/baselines/compile_results.py`. Machine-readable: `RESULTS_GRAPH_LLM_EXTRAS.json`. "
           "Per-method details: `LLAGA_REPORT.md`, `GRAPHADAPTER_REPORT.md`.", ""] + head
    emd += table(ext, ["LLaGA", "GraphAdapter", "GraphText"])
    emd += ["", "## Recipe deviations (†)", ""] + deviations(ext) + ["", "## Per cell", ""] + detail(ext)
    tot = {m: sum(c["gpu_hours"] for c in ext if c["method"] == m and c["gpu_hours"]) for m in ("LLaGA", "GraphAdapter")}
    emd += ["", f"GPU-h used: LLaGA {tot['LLaGA']:.1f}, GraphAdapter {tot['GraphAdapter']:.1f}, total "
                f"{sum(tot.values()):.1f} of the 48 GPU-h budget (failed attempts excluded; listed in `COSTS.md`)."]
    (B / "RESULTS_GRAPH_LLM_EXTRAS.md").write_text("\n".join(emd) + "\n")
    print("\n".join(table(cells, order)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
