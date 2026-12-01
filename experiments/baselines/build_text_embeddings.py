"""Phase 5 prerequisite: build the cached DeBERTaV3 text embeddings of one dataset, exactly as
our_pipeline.pipeline._diffusion_features does (same embedding_path, same make_embedder call), and nothing else.
New file only: refuses to run if the cache file already exists.

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/baselines/build_text_embeddings.py \
        configs/ours/amazon_musical_k1.yaml
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from our_pipeline.config import load_config
from our_pipeline.graph.data import load_graph
from our_pipeline.graph.trimming import make_embedder
from our_pipeline.pipeline import embedding_path


def main(config: str) -> int:
    import torch
    cfg = load_config(config)
    graph = load_graph(Path(cfg["paths"]["data"]) / cfg["dataset"]["name"])   # as train_gnn.py
    path = embedding_path(graph, cfg)
    if path.exists():
        print("exists, nothing to do:", path)
        return 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    emb = make_embedder(cfg["embedder"], "cuda:0").embed(graph.texts)
    np.save(path, emb)
    rec = {"dataset": graph.name, "nodes": graph.num_nodes, "shape": list(np.shape(emb)), "path": str(path),
           "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0),
           "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20), "embedder": cfg["embedder"]}
    (path.parent / "build_record.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(rec, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
