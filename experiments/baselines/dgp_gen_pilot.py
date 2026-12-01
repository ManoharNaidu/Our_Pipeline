"""Gap 1 (user, 2026-11-28): DGP's Instagram / Reddit summary generation was never timed and its caches were not kept.
Measure it on a sample with DGP's own code and extrapolate.

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=2 .venv/bin/python experiments/baselines/dgp_gen_pilot.py --dataset instagram

DGP-Reproduce code (references/dgp_reproduce/src, run unchanged, loaded at runtime only by this script) with the exact
configuration of the reference runs (runs/dgp_reference/raw/repro_<ds>_seed*/run_manifest.json -> experiment config
configs/experiments/flagdata/<ds>.yaml: Qwen3-8B summarizer, HF generate, bf16, batch 16, greedy, B=10, K=2, M=4, MDK).
Graph: Our_Pipeline data/processed/<ds> (the same FLAG-converted graph DGP used; node/edge counts asserted against the
reference run's dataset_summary).

1. DGP's own MDK trimming (stage `mdk`) -> the exact request lists: node summaries for every neighbour any trim keeps,
   metapath summaries for every non-empty (target, metapath) pair.
2. Timed sample A: N node-summary requests drawn uniformly (default_rng(0)) from all node requests, through DGP's
   node_summaries() (outer batch 64, summarizer batch 16).
3. Timed sample B: N metapath requests drawn uniformly (default_rng(1)); their neighbours' node summaries are generated
   first (timed separately, not counted), then DGP's metapath_summaries() (outer batch 32).
4. GPU-seconds = per-request time x request count, per stage. Input tokens = Qwen3 tokens of the chat-rendered prompts.

All caches go to experiments/baselines/runs/dgp_gen_pilot/<ds>/cache (new); nothing in references/ or runs/ is written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DGP = ROOT / "references/dgp_reproduce"
sys.path[:0] = [str(DGP / "src"), str(DGP / "scripts")]
REF_RUN = {"instagram": "repro_instagram_seed0_9dcd4dad8e", "reddit": "repro_reddit_seed0_e9acb52042",
           "amazonvideo": None, "yelpchi": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(REF_RUN))
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    from _common import experiment_config
    from dgp_repro.data import load_graph, load_split
    from dgp_repro.embeddings import make_embedder
    from dgp_repro.experiment import make_token_counter
    from dgp_repro.pipeline import run_dgp_prompt_pipeline
    from dgp_repro.summarization import make_summarizer
    from dgp_repro.summarization.base import fill_summary_template, load_template, template_names
    from dgp_repro.summarization.pipeline import metapath_summaries, node_summaries
    from dgp_repro.utils.cache import TextStore

    ns = argparse.Namespace(dataset=args.dataset, mode="gpu", config=None,
                            set=[f"dataset.processed_dir={ROOT / 'data/processed' / args.dataset}"])
    cfg = experiment_config(ns)
    if REF_RUN[args.dataset]:
        ref = json.loads((ROOT / f"runs/dgp_reference/raw/{REF_RUN[args.dataset]}/run_manifest.json").read_text())
        for k in ("dgp", "components", "summarizer", "embedder", "mdk"):
            assert cfg[k] == ref["config"][k], f"config differs from the reference run: {k}"
    # The reference config leaves the DeBERTa revision unpinned (resolved online at the time); offline there is no
    # default ref, so pin Our_Pipeline's revision (configs/base.yaml). It only affects which neighbours MDK keeps.
    cfg["embedder"]["revision"] = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
    out = ROOT / f"experiments/baselines/runs/dgp_gen_pilot/{args.dataset}"
    cache_root = out / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    graph = load_graph(cfg["dataset"])
    split = load_split(cfg["dataset"], graph)
    if REF_RUN[args.dataset]:
        s, r = graph.summary(), ref["dataset_summary"]
        assert (s["nodes"], s["edges"], s["frauds"]) == (r["nodes"], r["edges"], r["frauds"]), (s, r)
    counter, counter_name, tok = make_token_counter(cfg)
    t0 = time.time()
    embedder = make_embedder(cfg["embedder"], device)
    ps = run_dgp_prompt_pipeline(graph, split, cfg, summarizer=None, embedder=embedder, token_counter=counter,
                                 token_counter_name=counter_name, cache_root=cache_root, until="mdk")
    mdk_s = time.time() - t0
    del embedder
    torch.cuda.empty_cache()

    # rebuild the request lists exactly as run_dgp_prompt_pipeline does after the mdk stage
    from dgp_repro.pipeline import _load_trim
    import glob
    trim_files = sorted(glob.glob(str(cache_root / "mdk" / "*" / "*.npz")))
    trims = {Path(f).stem: _load_trim(f)[0] for f in trim_files}
    targets = split.all_targets()
    used = sorted({int(u) for nb in trims.values() for nbrs in nb.values() for u in nbrs})
    requests = [(int(v), name, [int(u) for u in nb[int(v)]]) for name, nb in trims.items() for v in targets]
    meta_requests = [r for r in requests if r[2]]
    print(f"metapaths {list(trims)}; node requests {len(used)}; metapath requests {len(meta_requests)}", flush=True)

    summarizer = make_summarizer(cfg["summarizer"], device)
    node_t, meta_t = template_names(False, False)
    B_node, B_meta = cfg["dgp"]["B_node"], cfg["dgp"]["B_meta"]
    texts = graph.texts

    def rendered_tokens(prompts):
        r = [summarizer._render(p) for p in prompts]
        return sum(len(x) for x in summarizer.tokenizer(r, add_special_tokens=False)["input_ids"])

    def timed(fn):
        torch.cuda.synchronize(); t = time.time(); res = fn(); torch.cuda.synchronize()
        return res, time.time() - t

    # A. node summaries
    n_a = min(args.n, len(used))
    sample_a = sorted(np.random.default_rng(0).choice(used, n_a, replace=False).tolist())
    store_a = TextStore(out / "cache/pilot_node_A.jsonl")
    _, secs_a = timed(lambda: node_summaries(texts, sample_a, summarizer, load_template(node_t), B_node, store_a))
    in_a = rendered_tokens([fill_summary_template(load_template(node_t), texts[u], B_node) for u in sample_a])
    gen_a = [json.loads(l).get("generated_tokens") for l in open(store_a.path)]

    # B. metapath summaries (neighbour node summaries first, untimed for the estimate)
    n_b = min(args.n, len(meta_requests))
    idx = np.sort(np.random.default_rng(1).choice(len(meta_requests), n_b, replace=False))
    sample_b = [meta_requests[i] for i in idx]
    nbr_nodes = sorted({u for _, _, nb in sample_b for u in nb})
    store_n = TextStore(out / "cache/pilot_node_for_B.jsonl")
    per_node, secs_nb = timed(lambda: node_summaries(texts, nbr_nodes, summarizer, load_template(node_t), B_node, store_n))
    store_b = TextStore(out / "cache/pilot_meta_B.jsonl")
    _, secs_b = timed(lambda: metapath_summaries(sample_b, per_node, summarizer, load_template(meta_t), B_meta, store_b))
    from dgp_repro.summarization.pipeline import join_neighbor_texts
    in_b = rendered_tokens([fill_summary_template(load_template(meta_t), join_neighbor_texts(nb, per_node), B_meta)
                            for _, _, nb in sample_b])
    gen_b = [json.loads(l).get("generated_tokens") for l in open(store_b.path)]

    def stage(n_req_total, n, secs, tin, gens):
        g = [x for x in gens if x is not None]
        return {"requests_total": n_req_total, "sample": n, "sample_seconds": round(secs, 1),
                "seconds_per_request": secs / n, "input_tokens_sample": tin, "generated_tokens_sample": sum(g),
                "estimated_gpu_seconds": round(secs / n * n_req_total),
                "estimated_input_tokens": round(tin / n * n_req_total),
                "estimated_generated_tokens": round(sum(g) / max(len(g), 1) * n_req_total)}

    rec = {"dataset": args.dataset, "experiment_config": cfg.get("experiment"), "reference_run": REF_RUN[args.dataset],
           "summarizer": cfg["summarizer"], "engine": "HF transformers generate (DGP QwenSummarizer)",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "mdk_seconds_incl_deberta": round(mdk_s, 1), "metapaths": list(trims),
           "node_summaries": stage(len(used), n_a, secs_a, in_a, gen_a),
           "metapath_summaries": stage(len(meta_requests), n_b, secs_b, in_b, gen_b),
           "neighbour_node_summaries_for_B": {"requests": len(nbr_nodes), "seconds": round(secs_nb, 1),
                                              "note": "prerequisite of sample B, not used in the estimate"},
           "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tot = rec["node_summaries"]["estimated_gpu_seconds"] + rec["metapath_summaries"]["estimated_gpu_seconds"]
    rec["estimated_total"] = {"requests": len(used) + len(meta_requests), "gpu_seconds": tot,
                              "gpu_hours": round(tot / 3600, 2),
                              "input_tokens": rec["node_summaries"]["estimated_input_tokens"]
                              + rec["metapath_summaries"]["estimated_input_tokens"],
                              "generated_tokens": rec["node_summaries"]["estimated_generated_tokens"]
                              + rec["metapath_summaries"]["estimated_generated_tokens"],
                              "kind": "estimated from a timed uniform sample"}
    (out / "pilot.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
