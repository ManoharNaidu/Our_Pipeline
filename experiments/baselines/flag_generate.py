"""Phase 2 full run: FLAG's own generate_text (scripts/llm/generate_text.py, unchanged) on our graphs, sharded.

    cd /workspace/FLAG-Reproduce && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 .venv-vllm/bin/python \
        /workspace/Our_Pipeline/experiments/baselines/flag_generate.py --dataset ours_yelpchi --kind discriminative \
        --engine vllm --dtype bfloat16 --num-shards 4 --shard 0

All arguments go to generate_text.main. This wrapper only, in this process:
  * registers the ours_* datasets (flag_adapter.register; DECISIONS B21),
  * sets DATASET_NOUN["ours_*"] = "reviews" (FLAG's noun for its review datasets; the pilot used the same),
  * records tokens: wraps the vLLM engine's generate() and writes, next to nothing of FLAG's, a sidecar
    Our_Pipeline/experiments/baselines/runs/flag_gen/<dataset>/<kind>[.shardIofN|.merge].json with requests,
    prompt / generated tokens (vLLM's own token ids), wall seconds, GPU, versions.
FLAG writes its cache to FLAG-Reproduce/cache/llm/<key>.json (+ .partIofN shards); new files only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

FLAG_ROOT = Path("/workspace/FLAG-Reproduce")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(FLAG_ROOT), str(FLAG_ROOT / "src"), str(HERE / "adapters")]


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--dataset"); ap.add_argument("--kind"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--merge", action="store_true")
    known, _ = ap.parse_known_args()
    assert "," not in known.dataset and known.kind in ("discriminative", "residual"), "one dataset and kind per process"

    import torch
    import flag_adapter
    flag_adapter.register()
    from flagbench.llm import enhance as E
    from scripts.llm import generate_text as G
    for ds in flag_adapter.TEMPLATE:
        G.DATASET_NOUN[flag_adapter.key(ds)] = "reviews"

    acc = {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0, "outputs_at_max_new_tokens": 0,
           "generate_seconds": 0.0}
    original_load = E.VLLMEnhancer.load

    def load(self):
        original_load(self)
        gen = self._llm.generate
        if getattr(gen, "_wrapped", False):
            return

        def generate(prompts, params, **kw):
            t = time.time()
            outs = gen(prompts, params, **kw)
            acc["generate_seconds"] += time.time() - t
            for o in outs:
                acc["requests"] += 1
                acc["prompt_tokens"] += len(o.prompt_token_ids)
                n = len(o.outputs[0].token_ids)
                acc["generated_tokens"] += n
                acc["outputs_at_max_new_tokens"] += n >= self.config.max_new_tokens
            return outs
        generate._wrapped = True
        self._llm.generate = generate

    E.VLLMEnhancer.load = load
    t0 = time.time()
    rc = G.main(sys.argv[1:])
    tag = "merge" if known.merge else (f"shard{known.shard}of{known.num_shards}" if known.num_shards > 1 else "full")
    out = HERE / "runs/flag_gen" / known.dataset / f"{known.kind}.{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": known.dataset, "kind": known.kind, "tag": tag, "exit_code": rc,
           "wall_seconds": round(time.time() - t0, 1), **acc,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "torch": torch.__version__, "argv": sys.argv[1:],
           "peak_gpu_mem_note": "vLLM pre-allocates gpu_memory_utilization=0.80 of the GPU (32 GB of 40 GB)",
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import vllm
        rec["vllm"] = vllm.__version__
    except Exception:
        pass
    if out.exists():                       # a resumed shard that was skipped: keep the first record
        out = out.with_name(out.stem + f".rerun{int(time.time())}.json")
    out.write_text(json.dumps(rec, indent=1))
    print("token record ->", out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
