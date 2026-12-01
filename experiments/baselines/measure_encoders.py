"""Re-measure the text-encoder step (time + input tokens) that no earlier record timed.

    HF_HUB_OFFLINE=1 .venv/bin/python experiments/baselines/measure_encoders.py --dataset yelpchi --encoder deberta --device cuda:0
    (MiniLM: run with FLAG-Reproduce/.venv-vllm/bin/python ... --encoder minilm)

Encodes every node text again into memory (nothing is written to any cache), compares the result with the cached
embeddings that the runs used (max abs difference), and records wall time, GPU, peak memory and the number of input
tokens after the encoder's own truncation (DeBERTa max_length 512 as in our config; MiniLM max_seq_length of the
sentence-transformers model, as FLAG's encode_text). Appends one JSON line to experiments/baselines/costs/encoders.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FLAG = Path(__file__).resolve().parents[2] / "references/flag_reproduce_local"   # B64: was /workspace/FLAG-Reproduce (deleted)
OUT = ROOT / "experiments/baselines/costs/encoders.jsonl"


def texts_for(dataset: str) -> list[str]:
    sys.path.insert(0, str(ROOT))
    from our_pipeline.graph.data import load_graph
    return [str(t) for t in load_graph(ROOT / "data/processed" / dataset).texts]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--encoder", required=True, choices=["deberta", "minilm"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    import torch

    texts = texts_for(args.dataset)
    torch.cuda.reset_peak_memory_stats()
    if args.encoder == "deberta":
        from our_pipeline.config import load_config
        from our_pipeline.graph.data import load_graph
        from our_pipeline.gnn.pmp import load_text_embeddings
        from our_pipeline.graph.trimming import make_embedder
        cfg = load_config(ROOT / f"configs/ours/{args.dataset}_k1.yaml")
        cached, path = load_text_embeddings(load_graph(ROOT / "data/processed" / args.dataset), cfg)
        emb = make_embedder(cfg["embedder"], args.device)
        tok = emb.tokenizer if hasattr(emb, "tokenizer") else None
        torch.cuda.synchronize(); t0 = time.time()
        fresh = np.asarray(emb.embed(texts), dtype=np.float32)
        torch.cuda.synchronize(); secs = time.time() - t0
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(cfg["embedder"]["model_id"], revision=cfg["embedder"].get("revision"))
        max_len = cfg["embedder"]["max_length"]
        model_id = f"{cfg['embedder']['model_id']}@{cfg['embedder'].get('revision')}"
    else:
        from sentence_transformers import SentenceTransformer
        path = FLAG / f"cache/embeddings/ours_{args.dataset}__all-MiniLM-L6-v2__raw.pt"
        cached = torch.load(path, map_location="cpu").numpy()
        model = SentenceTransformer("all-MiniLM-L6-v2", device=args.device)
        torch.cuda.synchronize(); t0 = time.time()
        fresh = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False)
        torch.cuda.synchronize(); secs = time.time() - t0
        tok, max_len = model.tokenizer, model.max_seq_length
        model_id = "sentence-transformers/all-MiniLM-L6-v2"

    n_tok, n_trunc = 0, 0
    for i in range(0, len(texts), 4096):
        ids = tok(texts[i:i + 4096], add_special_tokens=True, truncation=False)["input_ids"]
        lens = np.array([len(x) for x in ids])
        n_tok += int(np.minimum(lens, max_len).sum())
        n_trunc += int((lens > max_len).sum())
    rec = {"dataset": args.dataset, "encoder": model_id, "nodes": len(texts), "input_tokens": n_tok,
           "max_length": max_len, "texts_truncated": n_trunc, "seconds": round(secs, 2),
           "gpu": torch.cuda.get_device_name(0), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
           "torch": torch.__version__, "cache_compared": str(path),
           "max_abs_diff_vs_cache": float(np.abs(fresh - cached).max()),
           "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "note": "re-measured 2026-11-28; the original encoding run was not timed"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
