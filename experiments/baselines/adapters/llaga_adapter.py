"""LLaGA adapter (graph-LLM extras, B42+): our processed graph -> LLaGA's own input format.

Writes, under <llaga_root>/dataset/ours_<name>/ (new folder; refuses to overwrite):
  processed_data.pt            torch_geometric Data(edge_index, num_nodes, y, train_id, val_id, test_id)
  deberta_x.pt                 the pipeline's cached DeBERTaV3 text embeddings (same as the GNN rows), float32 [N, 768]
  sampled_2_10_{train,val,test}.jsonl   LLaGA ND samples (2 hops x 10 neighbours) built with LLaGA's own
                               utils.data_process.get_fix_shape_subgraph_sequence_fast, the GLBench converter's format
  adapter_record.json          provenance, counts, split checks, sha256 of every input
and <llaga_root>/dataset/laplacian_2_10.pt with LLaGA's own build_laplacian_emb (dataset-independent).

Graph: all relations collapsed to one homogeneous undirected graph (union, duplicates and self-loops removed), as the
FLAG adapter does (B18). Task: the dataset's own yes/no question; answers "yes"/"no" (lowercase, so they are the
tokens LLaGA's eval_pretrain_logit.py scores). The split comes from data/processed/<name>/split.json and is asserted.

Run with the LLaGA venv (needs LLaGA's utils on the path), from anywhere:
    /workspace/ext/llaga_venv/bin/python experiments/baselines/adapters/llaga_adapter.py instagram \
        --repo /workspace/Our_Pipeline --llaga-root /workspace/ext/llaga_official
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# one sentence per dataset saying what a node is; the question is the dataset's own (configs/datasets/<name>.yaml)
NODE_NOUN = {
    "yelpchi": "a review on Yelp, and edges connect reviews that share a user, a product and month, or a product and star rating",
    "amazonvideo": "a review of an Amazon Instant Video product, and edges connect reviews that share a user, a product, or a product and star rating",
    "instagram": "a user on Instagram, and edges connect users who follow each other",
    "reddit": "a user on Reddit, and edges connect users who interacted with each other",
    "amazon_musical": "a user who reviews Amazon Musical Instruments products, and edges connect users who reviewed a common product, gave the same star rating within a week, or have similar review texts",
}
QUESTION = {"yelpchi": "Is this fraud?", "amazonvideo": "Is this fraud?", "instagram": "Is this a commercial user?",
            "reddit": "Is this a popular user?", "amazon_musical": "Is this fraud?"}
HOPS, SAMPLE = 2, 10       # LLaGA ND template defaults (scripts/train.sh: use_hop=2, sample_size=10)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_embeddings(repo: Path, name: str, n: int):
    hits = []
    for meta in glob.glob(str(repo / "runs/cache/embeddings/*/metadata.json")):
        m = json.load(open(meta))
        if m.get("dataset") == name and m.get("model_id") == "microsoft/deberta-v3-base":
            hits.append((Path(meta).parent / "text_embeddings.npy", m))
    assert len(hits) == 1, f"expected exactly one DeBERTa cache for {name}, found {len(hits)}"
    path, m = hits[0]
    assert m["revision"].startswith("8ccc9b6f") and m["nodes"] == n, m
    return path, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(QUESTION))
    ap.add_argument("--repo", default="/workspace/Our_Pipeline")
    ap.add_argument("--llaga-root", default="/workspace/ext/llaga_official")
    ap.add_argument("--sample-seed", type=int, default=0)
    args = ap.parse_args()
    repo, root = Path(args.repo), Path(args.llaga_root)
    sys.path.insert(0, str(root))
    os.chdir(root)                                   # LLaGA writes dataset/laplacian_* relative to its root
    import torch
    from torch_geometric.data import Data
    from utils.data_process import get_fix_shape_subgraph_sequence_fast, build_laplacian_emb
    from utils.constants import DEFAULT_GRAPH_TOKEN, DEFAULT_GRAPH_PAD_ID

    src = repo / "data/processed" / args.dataset
    out = root / "dataset" / f"ours_{args.dataset}"
    assert not out.exists(), f"{out} exists; refusing to overwrite"

    y = np.load(src / "labels.npy")
    n = len(y)
    split = json.load(open(src / "split.json"))
    ids = {k: [int(i) for i in split[k]] for k in ("train", "val", "test")}
    assert not (set(ids["train"]) & set(ids["val"]) or set(ids["train"]) & set(ids["test"]) or set(ids["val"]) & set(ids["test"]))
    assert all(0 <= i < n for v in ids.values() for i in v) and all(y[i] in (0, 1) for v in ids.values() for i in v)

    # homogeneous undirected graph: union of relations, no duplicates, no self-loops
    rel_files = sorted(glob.glob(str(src / "relation_*.npz")))
    A = None
    for f in rel_files:
        M = sp.load_npz(f).tocsr()
        A = M if A is None else A + M
    A = ((A + A.T) > 0).astype(np.int8).tocoo()
    keep = A.row != A.col
    edge_index = torch.tensor(np.vstack([A.row[keep], A.col[keep]]), dtype=torch.long)

    emb_path, emb_meta = find_embeddings(repo, args.dataset, n)
    x = torch.tensor(np.load(emb_path), dtype=torch.float32)
    assert x.shape == (n, 768), x.shape

    out.mkdir(parents=True)
    data = Data(edge_index=edge_index, num_nodes=n, y=torch.tensor(y, dtype=torch.long))
    for k in ids:
        data[f"{k}_id"] = np.array(ids[k])
    data.label_texts = ["no", "yes"]
    torch.save(data, out / "processed_data.pt")
    torch.save(x, out / "deberta_x.pt")

    edge_list = [[] for _ in range(n)]
    r, c = edge_index.numpy()
    for a, b in zip(r, c):
        edge_list[a].append(int(b))
    prompt = (f"Given a node-centered graph: {DEFAULT_GRAPH_TOKEN}, each node represents {NODE_NOUN[args.dataset]}. "
              f"{QUESTION[args.dataset]} Please answer yes or no.")
    random.seed(args.sample_seed)                    # LLaGA samples neighbours with python's random module
    written = {}
    for k in ("train", "val", "test"):
        with open(out / f"sampled_{HOPS}_{SAMPLE}_{k}.jsonl", "w") as f:
            for i in ids[k]:
                seq = get_fix_shape_subgraph_sequence_fast(edge_list, i, HOPS, SAMPLE)
                conv = [{"from": "human", "value": prompt}, {"from": "gpt", "value": "yes" if y[i] == 1 else "no"}]
                f.write(json.dumps({"id": i, "graph": seq, "conversations": conv}) + "\n")
        back = [json.loads(l)["id"] for l in open(out / f"sampled_{HOPS}_{SAMPLE}_{k}.jsonl")]
        assert back == ids[k], f"{k} ids differ from split.json"
        written[k] = len(back)

    lap = root / "dataset" / f"laplacian_{HOPS}_{SAMPLE}.pt"
    if not lap.exists():
        build_laplacian_emb(HOPS, SAMPLE)
    rec = {"dataset": args.dataset, "nodes": n, "positives": int((y == 1).sum()),
           "undirected_edges_no_selfloops": int(edge_index.shape[1]), "relations": [Path(f).stem for f in rel_files],
           "split_sizes": written, "split_equals_split_json": True,
           "split_json_sha256": sha256(src / "split.json"), "labels_sha256": sha256(src / "labels.npy"),
           "embeddings": {"path": str(emb_path), "sha256": sha256(emb_path), "meta": emb_meta},
           "prompt_template": prompt, "answers": ["no", "yes"], "hops": HOPS, "sample_size": SAMPLE,
           "sample_seed": args.sample_seed, "laplacian": str(lap), "laplacian_sha256": sha256(lap)}
    (out / "adapter_record.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("embeddings",)}, indent=1))


if __name__ == "__main__":
    main()
