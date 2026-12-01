"""Phase 2 pilot: FLAG's LLM text generation on 500 subgraphs of our graph, to measure cost before the full run.

    cd /workspace/FLAG-Reproduce && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 .venv-vllm/bin/python \
        /workspace/Our_Pipeline/experiments/baselines/flag_llm_pilot.py --dataset yelpchi --n 500

Uses flagbench's own VLLMEnhancer, build_prompt and parse_response unchanged, with FLAG-Reproduce's recorded LLM
config (google/gemma-2-9b-it, bfloat16, vLLM, greedy, 550 new tokens, 1,200 chars per text, seed 0) and FLAG's cosine
sampler (2 hops, top_k 3, the review-dataset value). Prompts: prompts/ours_<dataset>/ (see DECISIONS B21).
The sample is 500 subgraph centres drawn uniformly (numpy default_rng(0)), both kinds (discriminative, residual).

Nothing is written to FLAG-Reproduce/cache/llm (a --limit run there would sit under the full run's cache key).
Writes experiments/baselines/runs/flag_llm_pilot/<dataset>/{pilot.json, outputs.json}: time, prompt and generated
token counts (Gemma tokenizer, from vLLM's own outputs), format failures, extrapolation to all subgraphs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

FLAG_ROOT = Path("/workspace/FLAG-Reproduce")
OUR_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(FLAG_ROOT), str(FLAG_ROOT / "src"), str(Path(__file__).resolve().parent / "adapters")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["yelpchi", "amazonvideo"])
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    import flag_adapter
    flag_adapter.register()
    from flagbench.experiments.runner import load_benchmark, load_subgraphs
    from flagbench.llm.enhance import LLMConfig, PromptSet, VLLMEnhancer, build_prompt
    from flagbench.sampling.semantic import SamplingConfig
    from flagbench.registry.registry import get_dataset

    ds = flag_adapter.key(args.dataset)
    payload = load_benchmark(ds)
    raw_texts = payload["raw_texts"]
    sampling = SamplingConfig(hops=2, top_k=get_dataset(ds).default_top_k, similarity_threshold=0.0,
                              strategy="semantic", seed=0)
    subgraphs = load_subgraphs(ds, sampling)
    pick = np.sort(np.random.default_rng(0).choice(len(subgraphs), size=args.n, replace=False))
    sample = [subgraphs[i] for i in pick]
    prompts = PromptSet.load(ds)
    config = LLMConfig(model_id="google/gemma-2-9b-it", dtype="bfloat16", max_new_tokens=550,
                       truncate_chars=1200, engine="vllm")
    noun = "reviews"

    enh = VLLMEnhancer(config)
    t0 = time.time()
    enh.load()
    load_s = time.time() - t0
    captured = []
    original = enh._llm.generate

    def generate(prompts_, params, **kw):
        outs = original(prompts_, params, **kw)
        captured.extend(outs)
        return outs

    enh._llm.generate = generate

    out_dir = OUR_ROOT / f"experiments/baselines/runs/flag_llm_pilot/{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": ds, "sampling": sampling.as_record(), "llm_config": config.as_record(),
           "prompt_hashes": prompts.hashes, "noun": noun, "sample_size": args.n,
           "sample_rule": "numpy default_rng(0).choice(len(subgraphs), n, replace=False)",
           "total_subgraphs": len(subgraphs), "model_load_seconds": round(load_s, 1),
           "gpu": torch.cuda.get_device_name(0), "kinds": {}}
    outputs = {}
    for kind in ("discriminative", "residual"):
        captured.clear()
        torch.cuda.synchronize()
        t0 = time.time()
        results, stats = enh.enhance(sample, raw_texts, prompts, kind, noun=noun, progress=False)
        secs = time.time() - t0
        p_tok = sum(len(o.prompt_token_ids) for o in captured)
        g_tok = sum(len(o.outputs[0].token_ids) for o in captured)
        hit_cap = sum(1 for o in captured if len(o.outputs[0].token_ids) >= config.max_new_tokens)
        k = {"stats": stats.as_record(), "seconds": round(secs, 1), "requests": len(captured),
             "prompt_tokens": p_tok, "generated_tokens": g_tok,
             "prompt_tokens_mean": p_tok / max(len(captured), 1),
             "generated_tokens_mean": g_tok / max(len(captured), 1),
             "outputs_at_max_new_tokens": hit_cap,
             "requests_per_second": len(captured) / secs}
        scale = len(subgraphs) / args.n
        k["extrapolated_full"] = {"requests": len(subgraphs), "gpu_seconds": round(secs * scale, 0),
                                  "prompt_tokens": round(p_tok * scale), "generated_tokens": round(g_tok * scale)}
        rec["kinds"][kind] = k
        outputs[kind] = {str(c): v for c, v in results.items()}
        print(kind, json.dumps(k, indent=1), flush=True)
    full = sum(v["extrapolated_full"]["gpu_seconds"] for v in rec["kinds"].values())
    rec["extrapolated_full_gpu_hours_both_kinds"] = round(full / 3600, 2)
    first = sample[0]
    rec["example"] = {"central": int(first.central), "nodes": first.subset.tolist(),
                      "prompt": build_prompt(prompts, "discriminative", [raw_texts[i] for i in first.subset.tolist()],
                                             config, noun),
                      "discriminative": outputs["discriminative"].get(str(int(first.central))),
                      "residual": outputs["residual"].get(str(int(first.central)))}
    rec["peak_gpu_mem_note"] = "vLLM pre-allocates gpu_memory_utilization=0.80 of the GPU"
    rec["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "pilot.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (out_dir / "outputs.json").write_text(json.dumps(outputs, ensure_ascii=False))
    print("full run estimate (both kinds):", rec["extrapolated_full_gpu_hours_both_kinds"], "GPU-h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
