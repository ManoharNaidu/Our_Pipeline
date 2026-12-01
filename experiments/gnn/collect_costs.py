"""Tokens and time per framework and dataset: the GNN-swap arms, DGP reproduced, FLAG reproduced (decision X14).

    HF_HUB_OFFLINE=1 .venv/bin/python experiments/gnn/collect_costs.py   # writes experiments/gnn/runs/compare/costs.json

Read-only. Every number says where it comes from ("source") and whether it is measured or estimated ("kind").

GNN-swap arms (YelpChi, AmazonVideo; Gemma-2-9b-it, HF generate):
  generation = node + metapath summary jobs in experiments/gnn/runs/queue/status.jsonl (GPU-seconds of successful
  attempts, one GPU per job); requests = the summary keys the arms' trims need (union over a dataset's arms, shared
  in one store); generated tokens = Gemma tokens of those summaries; GNN = runtime_seconds of the depth/config grid
  in experiments/gnn/runs/embeddings; classifier = run_manifest.json (prompt_tokens, train_seconds, runtime_seconds).
DGP reproduced (Qwen3-8B, HF generate): classifier from runs/dgp_reference/raw manifests and DGP-Reproduce
  results/token_usage; generation from its summary caches (AmazonVideo node 6d167c62839cd689 first 35,747 lines +
  metapath b19e6c18ffa0f14f, per HANDOFF_4GPU.md; time MEASURED 4.1 GPU-h in research/compute_plan.md; YelpChi node
  eab6055fbc8b8443 + metapath e2e0bb54d3f7c08c, time ESTIMATED at the measured 10.5 summaries/s). Instagram/Reddit
  summary caches are not in the repo.
FLAG reproduced (Gemma-2-9b-it, vLLM): generation from cache/llm/*.manifest.json (vLLM runs of 2026-10-01/02 behind
  results/main; seconds, subgraphs) and Gemma tokens of the cached outputs; GNN time = training_time +
  inference_time of each run JSON (results/main + main_gpu).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_baselines as cb  # noqa: E402
import dashboard_ext as dx  # noqa: E402  (Arm: the exact summary keys each arm needs)

OUT = ROOT / "experiments/gnn/runs/compare/costs.json"
DGP_HF = ROOT / "references/hf/DGP-Reproduce"
FLAG_HF = ROOT / "references/hf/FLAG-Reproduce"
GEMMA = ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819")
DATASETS = ("yelpchi", "amazonvideo", "instagram", "reddit")
DGP_TOKEN_USAGE = {"yelpchi": "dgp_yelpchi", "amazonvideo": "dgp_amazonvideo_seed0", "instagram": "repro_instagram",
                   "reddit": "repro_reddit"}
DGP_CACHES = {   # dataset -> (node cache, lines used or None, metapath cache, measured GPU-seconds or None)
    "amazonvideo": ("6d167c62839cd689", 35747, "b19e6c18ffa0f14f", 4.1 * 3600),
    "yelpchi": ("eab6055fbc8b8443", None, "e2e0bb54d3f7c08c", None),
}
DGP_RATE = 10.5          # summaries/s, Qwen3-8B on one A100-80GB, MEASURED (DGP-Reproduce research/compute_plan.md §4)
FLAG_STRATEGY = {"semantic": "cosine", "markov_diffusion": "md_K2_matched"}


def tokenizer(name, revision=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision)


def n_tokens(tok, texts: list[str]) -> int:
    total = 0
    for i in range(0, len(texts), 4096):
        total += sum(len(x) for x in tok(texts[i:i + 4096], add_special_tokens=False)["input_ids"])
    return total


def read_store(path: Path, limit: int | None = None) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r["text"]
    return out


def mean(xs):
    return float(np.mean(xs)) if xs else None


def queue_seconds() -> dict:
    """job -> seconds of its successful attempt; and job -> seconds of failed attempts."""
    ok, failed = {}, defaultdict(float)
    for line in (ROOT / "experiments/gnn/runs/queue/status.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "end" and "seconds" in e:
            if e.get("rc") == 0:
                ok[e["job"]] = e["seconds"]
            else:
                failed[e["job"]] += e["seconds"]
    return {"ok": ok, "failed": dict(failed)}


def ours(gemma) -> dict:
    """Per dataset: the whole 6-arm generation (measured), and per arm its own share. Each arm's neighbours differ,
    so most metapath summaries belong to one arm only; an arm's generation time is its own requests at the dataset's
    measured throughput (all-arm GPU-seconds / all-arm requests)."""
    q = queue_seconds()
    arms = [dx.Arm(p) for p in sorted(dx.CONFIGS.glob("*.yaml")) if not p.name.startswith("_")
            and p.stem.split("_")[0] in ("yelpchi", "amazonvideo")]
    emb = ROOT / "experiments/gnn/runs/embeddings"
    out = {}
    for ds in ("yelpchi", "amazonvideo"):
        mine = [a for a in arms if a.dataset == ds]
        stores, tok = {}, {}
        node, meta = defaultdict(set), defaultdict(set)
        for a in mine:
            a.load_needs()
            node[a.node_store] |= a.node_keys or set()
            meta[a.meta_store] |= a.meta_keys or set()
        for store in list(node) + list(meta):
            if store not in stores:
                stores[store] = read_store(store)
                keys = list(stores[store])
                lens = gemma([stores[store][k] for k in keys], add_special_tokens=False)["input_ids"]
                tok[store] = dict(zip(keys, map(len, lens)))
        requests = sum(len(k) for k in node.values()) + sum(len(k) for k in meta.values())
        generated = sum(tok[st].get(k, 0) for d_ in (node, meta) for st, ks in d_.items() for k in ks)
        jobs = [j for j in q["ok"] if j.startswith(ds + "_")]
        gen_s = sum(q["ok"][j] for j in jobs if re.search(r"_(node|meta)_\d+$", j))
        rate = requests / gen_s if gen_s else None
        prep_s = sum(q["ok"][j] for j in jobs if j.endswith(("_trim", "_prompts")))
        gnn_all = {m.parent.name: (dx.read_json(m) or {}).get("runtime_seconds", 0) for m in emb.glob(f"{ds}_*/manifest.json")}
        per_arm = {}
        for a in mine:
            runs = []
            for s_ in a.seeds:
                d = a.results / f"{ds}_seed{s_}_{a.hash}"
                if (d / "metrics.json").exists():
                    runs.append(dx.read_json(d / "run_manifest.json"))
            a_req = len(a.node_keys or ()) + len(a.meta_keys or ())
            a_tok = sum(tok[a.node_store].get(k, 0) for k in a.node_keys or ()) + \
                sum(tok[a.meta_store].get(k, 0) for k in a.meta_keys or ())
            gnn_s = sum(v for n, v in gnn_all.items()
                        if n.startswith(f"{ds}_{a.family}_") and n.endswith("_num") == a.numeric)
            per_arm[a.name] = {
                "seeds": len(runs), "requests": a_req, "generated_tokens": a_tok,
                "generation_seconds": a_req / rate if rate else None, "gnn_seconds": gnn_s,
                "prompt_tokens_mean": mean([r["prompt_tokens"]["mean"] for r in runs]),
                "train_seconds_per_seed": mean([r["train_seconds"] for r in runs]),
                "runtime_seconds_per_seed": mean([r["runtime_seconds"] for r in runs]),
                "gpu": sorted({r["environment"].get("gpu") for r in runs}),
            }
        done = [v for v in per_arm.values() if v["seeds"] == 5]
        out[ds] = {
            "llm": "google/gemma-2-9b-it", "engine": "HF transformers generate", "tokenizer": "Gemma-2",
            "all_arms": {"arms": len(mine), "requests": requests, "generated_tokens": generated, "gpu_seconds": gen_s,
                         "summaries_per_second": rate, "gnn_grid_seconds": sum(gnn_all.values()), "prep_seconds": prep_s,
                         "failed_attempt_seconds": sum(v for j, v in q["failed"].items() if j.startswith(ds + "_")),
                         "kind": "measured", "source": "queue status.jsonl node+meta summary jobs; embeddings manifests"},
            "generation": {"requests": mean([v["requests"] for v in per_arm.values()]),
                           "generated_tokens": mean([v["generated_tokens"] for v in per_arm.values()]),
                           "gpu_seconds": mean([v["generation_seconds"] for v in per_arm.values() if v["generation_seconds"]]),
                           "kind": "pro-rated",
                           "source": "mean over the dataset's arms of each arm's own summary requests (counted exactly) "
                                     "and Gemma tokens; time = requests at the measured all-arm throughput"},
            "gnn": {"gpu_seconds": mean([v["gnn_seconds"] for v in per_arm.values()]), "kind": "measured",
                    "source": "embeddings manifests: the arm's own depth/config grid, mean over arms"},
            "classifier": {"prompt_tokens_mean": mean([v["prompt_tokens_mean"] for v in done]),
                           "train_seconds_per_seed": mean([v["train_seconds_per_seed"] for v in done]),
                           "runtime_seconds_per_seed": mean([v["runtime_seconds_per_seed"] for v in done]),
                           "kind": "measured", "source": "run_manifest.json, mean over arms with all 5 seeds",
                           "arms_finished": len(done)},
            "per_arm": per_arm,
        }
    return out


def dgp(qwen) -> dict:
    out = {}
    for ds in DATASETS:
        runs = [json.loads((d / "run_manifest.json").read_text())
                for d in sorted((ROOT / "runs/dgp_reference/raw").glob(cb.DGP_RUNS[ds]))]
        tu = json.loads((DGP_HF / f"results/token_usage/token_usage_{DGP_TOKEN_USAGE[ds]}.json").read_text())
        row = {"llm": "Qwen/Qwen3-8B", "engine": "HF transformers generate", "tokenizer": "Qwen3",
               "classifier": {"prompt_tokens_mean": tu["mean_final_prompt_tokens"],
                              "train_seconds_per_seed": mean([r["train_seconds"] for r in runs]),
                              "runtime_seconds_per_seed": mean([r["runtime_seconds"] for r in runs]),
                              "kind": "measured",
                              "source": f"runs/dgp_reference/raw manifests; token_usage_{DGP_TOKEN_USAGE[ds]}.json",
                              "note": "two runs often shared one GPU (DGP-Reproduce README §17), so per-seed times may be inflated"},
               "generation": None}
        if ds in DGP_CACHES:
            node_key, lines, meta_key, measured = DGP_CACHES[ds]
            nodes = read_store(DGP_HF / f"datasets/cache/node_summaries/{node_key}/summaries.jsonl", lines)
            metas = read_store(DGP_HF / f"datasets/cache/metapath_summaries/{meta_key}/summaries.jsonl")
            requests = len(nodes) + len(metas)
            row["generation"] = {
                "requests": requests, "generated_tokens": n_tokens(qwen, list(nodes.values()) + list(metas.values())),
                "gpu_seconds": measured if measured else requests / DGP_RATE,
                "kind": "measured" if measured else "estimated",
                "source": (f"caches node {node_key} + metapath {meta_key}; "
                           + ("time MEASURED in research/compute_plan.md" if measured
                              else f"time = requests / {DGP_RATE} summaries/s (measured rate on AmazonVideo)"))}
        out[ds] = row
    return out


def flag(gemma) -> dict:
    gen = defaultdict(lambda: defaultdict(lambda: {"requests": 0, "gpu_seconds": 0.0, "texts": []}))
    for f in sorted((FLAG_HF / "cache/llm").glob("*.manifest.json")):
        d = json.loads(f.read_text())
        if d["llm_config"].get("engine") != "vllm" or d["dataset"] not in cb.FLAG_DATASET.values():
            continue                                   # earlier, partial HF runs; results/main uses the vLLM text
        sampler = FLAG_STRATEGY[d["sampling_config"]["strategy"]]
        g = gen[d["dataset"]][sampler]
        g["requests"] += d["stats"]["total_subgraphs"]
        g["gpu_seconds"] += d["stats"]["seconds"]
        g["texts"] += [line for lines in json.loads((FLAG_HF / d["output"]).read_text()).values() for line in lines]
    gnn = defaultdict(list)
    for sub in ("main", "main_gpu"):
        for f in sorted((FLAG_HF / "results" / sub).glob("*/*/*.json")):
            d = json.loads(f.read_text())
            if d.get("status") == "completed":
                gnn[(d["dataset"], d["variant"], f.parent.name, d["model"], d["seed"], d["initialization"])] = [
                    d["training_time"] + d["inference_time"], d.get("device_name")]
    cells = defaultdict(list)
    for (ds, variant, sampler, model, _, _), (t, dev) in gnn.items():
        cells[(ds, variant, sampler, model)].append((t, dev))
    flag_scores = cb.load_flag(FLAG_HF / "results")
    out = {}
    for ds in DATASETS:
        fk = cb.FLAG_DATASET[ds]
        best = cb.flag_best(flag_scores, fk)
        b = best["best_auroc"]
        times = cells[(fk, b["variant"], b["sampler"], b["backbone"])]
        g = gen[fk]
        out[ds] = {
            "llm": "google/gemma-2-9b-it", "engine": "vLLM", "tokenizer": "Gemma-2",
            "same_graph": cb.FLAG_SAME_GRAPH[ds],
            "generation": {s: {"requests": v["requests"], "generated_tokens": n_tokens(gemma, v["texts"]),
                               "gpu_seconds": v["gpu_seconds"], "kind": "measured",
                               "source": "cache/llm manifests (discriminative + residual), vLLM"}
                           for s, v in g.items()},
            "best_cell": {"label": b["label"], "sampler": b["sampler"], "runs": len(times),
                          "gnn_seconds_per_run": mean([t for t, _ in times]),
                          "devices": sorted({str(dv) for _, dv in times}), "kind": "measured",
                          "source": "results/main(+_gpu) run JSONs: training_time + inference_time"},
            "classifier": {"prompt_tokens_mean": None, "note": "GNN classifier on text embeddings; no LLM prompt"},
        }
    return out


def totals(o: dict, d: dict, f: dict) -> dict:
    """GPU-hours for one 5-seed result (LLM frameworks) / one 25-run cell (FLAG), from the parts above."""
    t = {}
    for ds in DATASETS:
        row = {}
        if ds in o and o[ds]["classifier"]["runtime_seconds_per_seed"]:
            x = o[ds]
            row["gnn_swap_arm"] = {"generation_h": x["generation"]["gpu_seconds"] / 3600,
                                   "gnn_h": x["gnn"]["gpu_seconds"] / 3600,
                                   "training_h": 5 * x["classifier"]["runtime_seconds_per_seed"] / 3600,
                                   "note": "one arm: its own summaries (pro-rated time), its GNN grid, 5 seeds"}
        x = d[ds]
        row["dgp"] = {"generation_h": x["generation"]["gpu_seconds"] / 3600 if x["generation"] else None,
                      "training_h": 5 * x["classifier"]["runtime_seconds_per_seed"] / 3600,
                      "generation_kind": x["generation"]["kind"] if x["generation"] else "not recorded"}
        x = f[ds]
        gen = x["generation"].get(x["best_cell"]["sampler"])
        row["flag_best"] = {"generation_h": gen["gpu_seconds"] / 3600 if gen else None,
                            "gnn_device": "CPU" if all(dv == "x86_64" for dv in x["best_cell"]["devices"]) else "GPU",
                            "training_h": x["best_cell"]["runs"] * (x["best_cell"]["gnn_seconds_per_run"] or 0) / 3600,
                            "note": f"{x['best_cell']['label']}; {x['best_cell']['runs']} runs"}
        t[ds] = row
    return t


def main():
    gemma = tokenizer(*GEMMA)
    qwen = tokenizer("Qwen/Qwen3-8B")
    o, d, f = ours(gemma), dgp(qwen), flag(gemma)
    data = {"gnn_swap": o, "dgp": d, "flag": f, "totals": totals(o, d, f),
            "caveats": ["Token counts use each framework's own tokenizer (Gemma-2 for the arms and FLAG, Qwen3 for DGP).",
                        "FLAG generated with vLLM; DGP and the arms used HF generate, which is several times slower "
                        "per token, so generation time is not a like-for-like efficiency measure.",
                        "Generation input (prompt) tokens are not recorded by any of the three; only generated tokens are counted.",
                        "LLM work ran on A100-SXM4-80GB for all three; DGP seeds often shared a GPU (two runs per GPU). Some FLAG GNN runs ran on CPU (device x86_64), so totals are compute hours, not all GPU-hours.",
                        "FLAG's text-encoder (sentence embedding) step is not timed in its records and is not included.",
                        "FLAG YelpChi/AmazonVideo use different, smaller graphs than DGP and the arms."]}
    OUT.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    print(json.dumps(data["totals"], indent=1, default=float))


if __name__ == "__main__":
    main()
