"""Phase 1 (a): PMP / BWGNN alone, our implementation on DeBERTa text features, 5 seeds x 5 inits.

    python experiments/baselines/gnn_eval.py --dataset yelpchi --model pmp --device cuda:0

Model selection reuses the Exp1 embedding-grid manifests (validation AUROC only; same rule as make_arm_configs.py:
better depth by chosen-config validation AUROC, tie -> lower depth). PMP runs with relation mode `cat`, BWGNN `merge`,
exactly as the Ours arms. Per run: seed drives dropout, init seeds parameter initialisation on its own axis
(FLAG-Reproduce protocol). Threshold from validation (our_pipeline.evaluate.select_threshold), metrics on test
(compute_metrics). Test labels are read only after training, for scoring.

Writes experiments/baselines/runs/gnn/<dataset>_<model>/{seed<s>_init<i>/{metrics.json,scores.npz},summary.json}.
Finished runs are skipped (never overwritten).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "gnn"))

import train_gnn as T  # noqa: E402  (sha256_16, split_hash, versions)
from our_pipeline.evaluate import METRICS, compute_metrics, select_threshold  # noqa: E402
from our_pipeline.gnn import bwgnn as B  # noqa: E402
from our_pipeline.gnn import pmp as G  # noqa: E402

FAMILIES = {"pmp": ("pmp_cat_l", "cat", G), "bwgnn": ("bwgnn_c", "merge", B)}
INIT_OFFSET = 10_000            # init seeds 10000..10004, disjoint from the dropout seeds 0..4


def choose(dataset: str, model: str) -> tuple[int, str, dict, dict]:
    """Depth and grid config from the Exp1 manifests (validation AUROC; tie -> lower depth)."""
    prefix = FAMILIES[model][0]
    best = None
    for depth in (1, 2):
        m = json.loads((ROOT / f"experiments/gnn/runs/embeddings/{dataset}_{prefix}{depth}/manifest.json").read_text())
        auc = m["chosen_config"]["val_auroc"]
        if best is None or auc > best[3]["chosen_config"]["val_auroc"]:
            best = (depth, m["chosen"], m["chosen_config"]["hyperparameters"], m)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"])
    ap.add_argument("--model", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import torch
    from our_pipeline.config import load_config
    from our_pipeline.graph.data import load_graph, load_split

    depth, grid_name, hp, sel = choose(args.dataset, args.model)
    _, relation_mode, M = FAMILIES[args.model]
    cfg = load_config(sel["config_file"])
    data_dir = Path(cfg["paths"]["data"]) / cfg["dataset"]["name"]
    graph, split = load_graph(data_dir), load_split(data_dir)

    # Rule 1: our split, ids identical to split.json and to the split the selection manifest used.
    raw = json.loads((data_dir / "split.json").read_text())
    for name in ("train", "val", "test"):
        assert np.array_equal(np.asarray(raw[name]), np.asarray(getattr(split, name))), name
    assert T.split_hash(split) == sel["split"]["sha1_sorted_ids"], "split differs from the selection manifest"
    features, emb_path = G.load_text_embeddings(graph, cfg)
    assert T.sha256_16(emb_path) == sel["features"]["sha256_16"], "DeBERTa embeddings differ from the selection run"

    out = Path(args.out or ROOT / f"experiments/baselines/runs/gnn/{args.dataset}_{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    nodes = G.labelled_nodes(graph.labels, split)             # test ids only, no test labels
    gpu = torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "cpu"

    # Sanity: the selection run (seed 0, single seed) must be reproduced before the grid runs.
    check = M.TRAIN(features, graph.relations, nodes, hp, depth, relation_mode, seed=0, device=args.device)
    check_auc = 100 * check.val_auroc
    ref_auc = sel["chosen_config"]["val_auroc"]
    print(f"selection check: val AUROC {check_auc:.4f} vs manifest {ref_auc:.4f}", flush=True)

    test_y = np.asarray(graph.labels)[np.asarray(split.test, dtype=np.int64)]
    val_idx, test_idx = nodes.val_idx, np.asarray(split.test, dtype=np.int64)
    runs = []
    for s in range(args.seeds):
        for i in range(args.inits):
            rd = out / f"seed{s}_init{i}"
            if (rd / "metrics.json").exists():
                runs.append(json.loads((rd / "metrics.json").read_text()))
                continue
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(torch.device(args.device))
            t0 = time.time()
            res = M.TRAIN(features, graph.relations, nodes, hp, depth, relation_mode, seed=s,
                          device=args.device, init_seed=INIT_OFFSET + i)
            secs = time.time() - t0
            p_val, p_test = res.all_scores[val_idx], res.all_scores[test_idx]
            assert np.allclose(p_val, res.val_scores)
            thr = select_threshold(nodes.val_y, p_val)
            rec = {"dataset": args.dataset, "model": args.model, "seed": s, "init": i, "init_seed": INIT_OFFSET + i,
                   "depth": depth, "grid_config": grid_name, "relation_mode": relation_mode, "threshold": thr,
                   "val": compute_metrics(nodes.val_y, p_val, thr), "test": compute_metrics(test_y, p_test, thr),
                   "best_epoch_0based": res.best_epoch, "epochs_run": res.epochs_run,
                   "runtime_seconds": round(secs, 2), "gpu": gpu,
                   "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(torch.device(args.device)) / 1e9, 3)
                   if args.device.startswith("cuda") else None}
            rd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rd / "scores.npz", val_idx=val_idx, val_scores=p_val, test_idx=test_idx,
                                test_scores=p_test)
            (rd / "metrics.json").write_text(json.dumps(rec, indent=2))
            runs.append(rec)
            print(f"seed {s} init {i}: test F1 {rec['test']['macro_f1']:.2f} AUROC {rec['test']['auroc']:.2f} "
                  f"AUPRC {rec['test']['auprc']:.2f} thr {thr:.2f} epoch {res.best_epoch} {secs:.1f}s", flush=True)

    agg = {m: {"mean": float(np.mean([r["test"][m] for r in runs])),
               "std_pop": float(np.std([r["test"][m] for r in runs])),
               "std_sample": float(np.std([r["test"][m] for r in runs], ddof=1))} for m in METRICS}
    distinct = len({round(r["test"]["auroc"], 8) for r in runs})
    summary = {"dataset": args.dataset, "model": args.model, "implementation": "our_pipeline.gnn",
               "features": "DeBERTa-v3-base text embeddings (Exp1 cache)", "embedding_path": str(emb_path),
               "depth": depth, "grid_config": grid_name, "hyperparameters": hp, "relation_mode": relation_mode,
               "selection": "Exp1 manifests: depth with higher chosen-config val AUROC (tie -> lower); grid by val AUROC",
               "selection_check": {"val_auroc_rerun": check_auc, "val_auroc_manifest": ref_auc},
               "runs": len(runs), "distinct_test_auroc_values": distinct, "test": agg,
               "split_sha1": T.split_hash(split), "gpu": gpu, "versions": T.versions(),
               "total_runtime_seconds": round(sum(r["runtime_seconds"] for r in runs), 1),
               "peak_gpu_mem_gb": max((r["peak_gpu_mem_gb"] or 0) for r in runs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({m: f"{v['mean']:.2f} ± {v['std_pop']:.2f}" for m, v in agg.items()}), f"distinct={distinct}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
