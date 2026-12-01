"""Rescore FLAG-Reproduce runs on our graphs with our_pipeline.evaluate (rule 2), checking ids and labels (rule 1).

    python experiments/baselines/flag_rescore.py experiments/baselines/runs/flag_text [--expect-runs 25]

For every completed run JSON (written by flagbench scripts.train.run --save-scores --results-dir DIR):
  * val / test node ids in the score file must equal our split.json val / test ids exactly;
  * the labels in the score file must equal our labels;
  * threshold = select_threshold(val), metrics = compute_metrics(test) at that threshold.
FLAG's own threshold and metrics are kept beside ours for comparison. Writes DIR/rescored.json (per run) and
DIR/summary.json (per dataset x model: mean, population std, sample std, n).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from our_pipeline.evaluate import METRICS, compute_metrics, select_threshold  # noqa: E402

GPU_NAMES: dict = {}


def load_scores(path: Path):
    rows = defaultdict(list)
    with gzip.open(path, "rt") as f:
        header = f.readline().strip().split(",")
        assert header == ["node", "split", "label", "score"], header
        for line in f:
            node, split, label, score = line.rstrip("\n").split(",")
            rows[split].append((int(node), int(label), float(score)))
    return {k: np.array(v, dtype=object) for k, v in rows.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--expect-runs", type=int, default=25)
    args = ap.parse_args(argv)
    rdir = Path(args.results_dir)

    from our_pipeline.graph.data import load_graph, load_split

    cache = {}
    per_run = []
    for jf in sorted(rdir.glob("*.json")):
        if jf.name in ("rescored.json", "summary.json"):
            continue
        run = json.loads(jf.read_text())
        if run.get("status") != "completed":
            continue
        ds = run["dataset"].removeprefix("ours_")
        if ds not in cache:
            d = ROOT / "data" / "processed" / ds
            cache[ds] = (load_graph(d), load_split(d))
        graph, split = cache[ds]
        sc = load_scores(rdir / "scores" / (jf.stem + ".csv.gz"))
        out = {"dataset": ds, "model": run["model"], "variant": run["variant"], "seed": run["seed"],
               "init": run["initialization"], "file": jf.name, "gpu": run.get("device_name"),
               "training_time_s": run.get("training_time"), "best_epoch": run.get("best_epoch")}
        probs = {}
        for name in ("val", "test"):
            arr = sc[name]
            ids = np.array([r[0] for r in arr], dtype=np.int64)
            labels = np.array([r[1] for r in arr], dtype=np.int64)
            assert np.array_equal(np.sort(ids), np.sort(np.asarray(getattr(split, name)))), f"{jf.name}: {name} ids"
            assert np.array_equal(labels, np.asarray(graph.labels)[ids]), f"{jf.name}: {name} labels"
            probs[name] = (labels, np.array([r[2] for r in arr], dtype=np.float64))
        thr = select_threshold(*probs["val"])
        out["threshold"] = thr
        out["test"] = compute_metrics(*probs["test"], thr)
        out["flag_own"] = {"threshold": run.get("threshold"), "macro_f1": 100 * run["test_f1_macro"],
                           "auroc": 100 * run["test_auc"]}
        per_run.append(out)

    groups = defaultdict(list)
    for r in per_run:
        groups[(r["dataset"], r["model"], r["variant"])].append(r)
    summary = {}
    for (ds, m, v), rs in sorted(groups.items()):
        s = {"n": len(rs), "complete": len(rs) == args.expect_runs,
             "gpu": sorted({r["gpu"] for r in rs if r["gpu"]}),
             "training_time_s_total": round(sum(r["training_time_s"] or 0 for r in rs), 1)}
        for metric in METRICS:
            vals = np.array([r["test"][metric] for r in rs])
            s[metric] = {"mean": float(vals.mean()), "std_pop": float(vals.std()),
                         "std_sample": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")}
        s["flag_own_mean"] = {k: float(np.mean([r["flag_own"][k] for r in rs])) for k in ("macro_f1", "auroc")}
        summary[f"{ds}/{m}/{v}"] = s
        print(f"{ds:12s} {m:6s} {v:5s} n={len(rs):2d}  " + "  ".join(
            f"{k} {s[k]['mean']:.2f}±{s[k]['std_pop']:.2f}" for k in METRICS)
            + f"   (FLAG's own: F1 {s['flag_own_mean']['macro_f1']:.2f}, AUROC {s['flag_own_mean']['auroc']:.2f})")
    (rdir / "rescored.json").write_text(json.dumps(per_run, indent=1))
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
