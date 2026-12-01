"""Compare the Exp1 arms with the reproduced DGP and FLAG results (decisions X10, X11).

    python experiments/gnn/compare_baselines.py --markdown out.md --json out.json

DGP reproduced: the stored DGP-Reproduce runs (HF Manu2711/DGP_Reproduce, results/raw), copied to
runs/dgp_reference/raw/. Same graphs, splits and test nodes as this repo (checked per run), so each arm gets the
statistics of scripts/compare_arms.py: Δ over paired seeds, paired bootstrap 95% CI over test nodes, paired t over seeds,
Holm over all DGP tests of this call.

FLAG reproduced: per-run JSONs from HF Manu2711/FLAG_Reproduce (results/main, with results/main_gpu replacing the CPU
run of the same seed and init), in references/hf/FLAG-Reproduce/. Context only: means, no test. FLAG reports no AUPRC.
Instagram and Reddit use the same graphs and splits as here. YelpChi and AmazonVideo do not (FLAG: 45,954 and 6,241
nodes, test 27,573 and 1,202; here: 67,395 and 37,126 nodes, test 13,479 and 7,424), so those rows are not comparable.

Arms without finished runs are skipped, so the script can be re-run while the queue is going. Arms are compared only with the
published-method baselines DGP and FLAG, never with our own earlier pipeline runs (X11, X12). The JSON is also read by dashboard_ext.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_arms as ca  # noqa: E402
from our_pipeline.evaluate import METRICS, compute_metrics  # noqa: E402

DGP_RUNS = {   # dataset -> run-folder glob under runs/dgp_reference/raw (the runs behind docs/DGP_BASELINE.md)
    "yelpchi": "dgp_yelpchi_seed*_dc86f96483",
    "amazonvideo": "dgp_amazonvideo_seed*_seed*_f12e6c750d",
    "instagram": "repro_instagram_seed*_9dcd4dad8e",
    "reddit": "repro_reddit_seed*_e9acb52042",
    "amazon_musical": "repro_amazon_musical_seed*_8518c483c6",
}
FLAG_DATASET = {"yelpchi": "yelpchi_text", "amazonvideo": "amazon_video_text", "instagram": "instagram",
                "reddit": "reddit"}
FLAG_SAME_GRAPH = {"instagram": True, "reddit": True, "yelpchi": False, "amazonvideo": False}
FLAG_ROWS = [("GNN baseline", "baseline", "default"), ("FLAG (cosine)", "flag", "cosine"),
             ("FLAG (FLAG-MD)", "flag", "md_K2_matched"), ("FLAG + features (cosine)", "flag_feat", "cosine")]

EXP1 = ROOT / "experiments/gnn/configs"
DEFAULT_ARMS = [
    (fam, str(EXP1 / f"{d}_{key}.yaml"))
    for d in ("yelpchi", "amazonvideo")
    for key, fam in [("pmp_cat", "PMP-cat"), ("pmp_merge", "PMP-merge"), ("bwgnn", "BWGNN"),
                     ("pmp_cat_num", "PMP-cat + rating"), ("pmp_merge_num", "PMP-merge + rating"),
                     ("bwgnn_num", "BWGNN + rating")]]


def load_dgp(dataset: str, raw: Path) -> dict:
    runs = {}
    for run_dir in sorted(raw.glob(DGP_RUNS[dataset])):
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        nodes, labels, p = ca.read_test_predictions(run_dir / "predictions.csv")
        rescored = compute_metrics(labels, p, metrics["test"]["threshold"])
        off = {m: rescored[m] - metrics["test"][m] for m in METRICS if abs(rescored[m] - metrics["test"][m]) > 1e-6}
        if off:
            print(f"warning: {run_dir.name}/predictions.csv does not reproduce metrics.json: {off}", file=sys.stderr)
        runs[int(metrics["seed"])] = {"test": metrics["test"], "threshold": float(metrics["test"]["threshold"]),
                                      "tokens": float("nan"), "nodes": nodes, "labels": labels, "p": p}
    if len(runs) != 5:
        raise SystemExit(f"DGP reproduced {dataset}: expected 5 runs under {raw}, found {len(runs)}")
    return {"name": "DGP reproduced", "config": DGP_RUNS[dataset], "dataset": dataset, "runs": runs}


def load_flag(results: Path) -> dict:
    """(dataset, variant, sampler) -> backbone -> list of (test AUROC, test Macro-F1) in %, one per seed × init."""
    cells: dict = defaultdict(dict)
    for sub in ("main", "main_gpu"):            # main_gpu after main, so a GPU run replaces the CPU run
        for f in sorted((results / sub).glob("*/*/*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("status") != "completed":
                continue
            key = (d["dataset"], d["variant"], f.parent.name)
            cells[key][(d["model"], d["seed"], d["initialization"])] = (100 * d["test_auc"], 100 * d["test_f1_macro"],
                                                                         100 * d["validation_auc"])
    out = {}
    for key, runs in cells.items():
        per_model = defaultdict(list)
        for (model, _, _), v in runs.items():
            per_model[model].append(v)
        out[key] = dict(per_model)
    return out


def flag_summary(per_model: dict) -> dict:
    means = {m: np.mean(v, axis=0) for m, v in per_model.items()}
    auc = [v[0] for v in means.values()]
    f1 = [v[1] for v in means.values()]
    best = max(means, key=lambda m: means[m][0])
    return {"backbones": len(means), "runs": {m: len(v) for m, v in per_model.items()},
            "auroc": (float(np.mean(auc)), float(np.std(auc))), "macro_f1": (float(np.mean(f1)), float(np.std(f1))),
            "best_auroc": (best, float(means[best][0]), float(np.std([r[0] for r in per_model[best]])))}


FLAG_VARIANTS = ("flag", "flag_finetuned", "flag_feat")     # FLAG proper; `baseline`, `baseline_z`, `text` are not FLAG
VARIANT_LABEL = {"flag": "FLAG", "flag_finetuned": "FLAG fine-tuned", "flag_feat": "FLAG + features"}
SAMPLER_LABEL = {"cosine": "cosine", "md_K2_matched": "FLAG-MD"}


def flag_best(flag: dict, flag_dataset: str) -> dict | None:
    """The best FLAG result of one dataset over every FLAG variant × sampler × GNN backbone (each cell = mean of its
    25 runs). best_auroc / best_macro_f1: the cell with the highest mean test metric, i.e. the strongest FLAG number
    (optimistic for FLAG, so conservative for us). val_selected: the cell with the highest mean validation AUROC."""
    cells = []
    for (ds, variant, sampler), per_model in flag.items():
        if ds != flag_dataset or variant not in FLAG_VARIANTS:
            continue
        for model, runs in per_model.items():
            a = np.array(runs)
            cells.append({"variant": variant, "sampler": sampler, "backbone": model, "runs": len(runs),
                          "label": f"{VARIANT_LABEL[variant]} · {SAMPLER_LABEL.get(sampler, sampler)} · {model}",
                          "auroc": (float(a[:, 0].mean()), float(a[:, 0].std())),
                          "macro_f1": (float(a[:, 1].mean()), float(a[:, 1].std())),
                          "val_auroc": float(a[:, 2].mean())})
    if not cells:
        return None
    return {"cells": len(cells),
            "best_auroc": max(cells, key=lambda c: c["auroc"][0]),
            "best_macro_f1": max(cells, key=lambda c: c["macro_f1"][0]),
            "val_selected": max(cells, key=lambda c: c["val_auroc"])}


def main():
    made = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    made.add_argument("--arm", action="append", type=ca.named_config, metavar="NAME=CONFIG",
                      help="default: the 12 YelpChi/AmazonVideo Exp1 arms")
    made.add_argument("--dgp-raw", type=Path, default=ROOT / "runs/dgp_reference/raw")
    made.add_argument("--flag-results", type=Path, default=ROOT / "references/hf/FLAG-Reproduce/results")
    made.add_argument("--json", type=Path)
    made.add_argument("--markdown", type=Path)
    args = made.parse_args()

    arms_by_ds: dict[str, list[dict]] = defaultdict(list)
    for name, path in args.arm or DEFAULT_ARMS:
        try:
            arm = ca.load_arm(name, path)
        except SystemExit as e:                 # no finished runs yet
            print(f"skip: {e}", file=sys.stderr)
            continue
        arms_by_ds[arm["dataset"]].append(arm)

    dgp = {d: load_dgp(d, args.dgp_raw) for d in arms_by_ds}
    # only arms with all 5 seeds are tested; partial arms are shown as means (a t-test needs >= 2 pairs, and a
    # partial arm would change the Holm family size each time the script is re-run)
    records = {d: [dict(r, config=a["config"]) for a in arms_by_ds[d] if len(a["runs"]) == 5
                   for r in ca.compare(a, dgp[d])] for d in arms_by_ds}
    family = [r for rs in records.values() for r in rs]
    if family:
        ca.apply_holm(family)
    flag = load_flag(args.flag_results)

    lines = ["# Exp1 arms against DGP reproduced and FLAG reproduced", "",
             "Test set, %. Arms: mean ± population std over finished seeds. Δ = arm − DGP reproduced over paired seeds; "
             "CI = paired bootstrap 95% over test nodes; p = paired t over seeds; Holm over all "
             f"{len(family)} tests against DGP in this table."]
    out_json = {}
    for d in arms_by_ds:
        rows = [ca.arm_row(dgp[d])] + [ca.arm_row(a) for a in arms_by_ds[d]]
        lines += ["", f"## {d}", "", "| Method | Seeds | Macro-F1 | AUROC | AUPRC |", "|---|---|---|---|---|"]
        for row in rows:
            cells = " | ".join(f"{row['stats'][m][0]:.2f} ± {row['stats'][m][1]:.2f}" for m in METRICS)
            lines.append(f"| {row['name']} | {row['seeds']} | {cells} |")
        fk = FLAG_DATASET.get(d)
        tag = "" if FLAG_SAME_GRAPH.get(d) else " (different graph and split: not comparable)"
        best = flag_best(flag, fk) if fk else None
        if best:
            for what, c in (("best AUROC", best["best_auroc"]), ("best Macro-F1", best["best_macro_f1"]),
                            ("chosen on validation AUROC", best["val_selected"])):
                lines.append(f"| **Best FLAG, {what}**{tag}: {c['label']} | {c['runs']} runs | {c['macro_f1'][0]:.2f} ± "
                             f"{c['macro_f1'][1]:.2f} | {c['auroc'][0]:.2f} ± {c['auroc'][1]:.2f} | n/a |")
        flag_rows = []
        for label, variant, sampler in FLAG_ROWS:
            if fk and (fk, variant, sampler) in flag:
                s = flag_summary(flag[(fk, variant, sampler)])
                flag_rows.append((label, s))
                b = s["best_auroc"]
                n = sorted(set(s["runs"].values()))
                lines.append(f"| {label}{tag}, mean of {s['backbones']} GNNs | {'/'.join(map(str, n))} runs each "
                             f"| {s['macro_f1'][0]:.2f} ± {s['macro_f1'][1]:.2f} | {s['auroc'][0]:.2f} ± "
                             f"{s['auroc'][1]:.2f} (best {b[0]} {b[1]:.2f} ± {b[2]:.2f}) | n/a |")
        lines += ["", "| Arm | Against | Metric | Δ (seeds better) | 95% CI | p | Holm |", "|---|---|---|---|---|---|---|"]
        for r in records[d]:
            held = f"{r['holm']:.4f}"
            held = f"**{held}**" if r["holm"] < ca.ALPHA else held
            lines.append(f"| {r['arm']} | {r['reference']} | {ca.LABELS[r['metric']]} | {r['delta']:+.2f} "
                         f"({r['better']}/{len(r['seeds'])}) | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] "
                         f"| {r['p']:.4f} | {held} |")
        out_json[d] = {"rows": rows, "dgp_tests": records[d], "flag": {k: v for k, v in flag_rows},
                       "flag_best": best, "flag_same_graph": FLAG_SAME_GRAPH.get(d)}
    lines += ["", "Best FLAG = the best of every FLAG variant (zero-shot, fine-tuned, + features) × sampler (cosine, "
              f"FLAG-MD) × 7 GNN backbones, each cell the mean of its 25 runs ± std over them. Picked on test (the "
              "strongest FLAG number); the validation-chosen cell is shown too. "
              "FLAG 7-GNN mean std = spread across backbone means; best = backbone with the highest mean AUROC, std over its "
              "runs (population std). FLAG reports no AUPRC. Arms with fewer than 5 seeds are not tested. Holm values < 0.05 in bold."]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(out_json, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
