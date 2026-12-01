"""GraphAdapter adapter (graph-LLM extras, B50+): our processed graph -> GraphAdapter's own input files.

Writes <ga_root>/datasets/ours_<name>/ (new folder; refuses to overwrite), in the layout the official code reads:
  x_text.npy      node texts, each capped at 1,024 Llama-2 tokens (user, B50; the official code has no cap and one
                  Amazon Instruments text has 360,482 tokens). Cap = tokenize without special tokens, keep the first
                  1,024 tokens, decode. Texts under the cap are kept byte for byte.
  edge_index.npy  [E, 2] int64, relations collapsed to one undirected graph (union, duplicates and self-loops removed,
                  as the FLAG and LLaGA adapters, B18/B45); the code itself adds self-loops and symmetrises.
  y.npy           labels (0/1)
  train.npy, vaild.npy, test.npy   boolean masks from split.json (file names as the official arxiv branch reads them)
  adapter_record.json  provenance, counts, cap statistics, sha256 of inputs, split check

Run with the GraphAdapter venv:
    /workspace/ext/graphadapter_venv/bin/python experiments/baselines/adapters/graphadapter_adapter.py instagram
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

LLAMA = "/workspace/.hf_home/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1"
CAP = 1024


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["amazonvideo", "instagram", "reddit", "amazon_musical", "yelpchi"])   # YelpChi added by the user (B62)
    ap.add_argument("--repo", default="/workspace/Our_Pipeline")
    ap.add_argument("--ga-root", default="/workspace/ext/graphadapter_official")
    args = ap.parse_args()
    src = Path(args.repo) / "data/processed" / args.dataset
    out = Path(args.ga_root) / "datasets" / f"ours_{args.dataset}"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLAMA, use_fast=False)

    y = np.load(src / "labels.npy")
    n = len(y)
    split = json.load(open(src / "split.json"))
    ids = {k: np.array([int(i) for i in split[k]]) for k in ("train", "val", "test")}
    masks = {}
    for k, v in ids.items():
        m = np.zeros(n, dtype=bool)
        m[v] = True
        assert m.sum() == len(v), f"duplicate ids in {k}"
        masks[k] = m
    assert not (masks["train"] & masks["val"]).any() and not (masks["train"] & masks["test"]).any() and not (masks["val"] & masks["test"]).any()

    texts = [json.loads(l)["text"] for l in open(src / "texts.jsonl")]
    assert len(texts) == n
    capped, lens = [], []
    for t in texts:
        t_ids = tok(t, add_special_tokens=False)["input_ids"]
        lens.append(len(t_ids))
        capped.append(t if len(t_ids) <= CAP else tok.decode(t_ids[:CAP], skip_special_tokens=True))
    lens = np.array(lens)

    A = None
    for f in sorted(glob.glob(str(src / "relation_*.npz"))):
        M = sp.load_npz(f).tocsr()
        A = M if A is None else A + M
    A = ((A + A.T) > 0).astype(np.int8).tocoo()
    keep = A.row != A.col
    edge_index = np.stack([A.row[keep], A.col[keep]], axis=1).astype(np.int64)

    out.mkdir(parents=True)
    np.save(out / "x_text.npy", np.array(capped, dtype=str))   # fixed-width unicode: the official loader uses np.load without allow_pickle (B57)
    np.save(out / "edge_index.npy", edge_index)
    np.save(out / "y.npy", y.astype(np.int64))
    np.save(out / "train.npy", masks["train"])
    np.save(out / "vaild.npy", masks["val"])           # sic: the official code's file name
    np.save(out / "test.npy", masks["test"])
    for k, f in (("train", "train.npy"), ("val", "vaild.npy"), ("test", "test.npy")):
        assert np.array_equal(np.flatnonzero(np.load(out / f)), np.sort(ids[k])), f"{k} mask differs from split.json"
    rec = {"dataset": args.dataset, "nodes": n, "positives": int((y == 1).sum()),
           "undirected_edges_no_selfloops": int(edge_index.shape[0]),
           "split_sizes": {k: int(m.sum()) for k, m in masks.items()}, "split_equals_split_json": True,
           "split_json_sha256": sha256(src / "split.json"), "labels_sha256": sha256(src / "labels.npy"),
           "texts_sha256": sha256(src / "texts.jsonl"), "tokenizer": LLAMA,
           "text_cap_tokens": CAP, "nodes_over_cap": int((lens > CAP).sum()),
           "tokens_before_cap": int(lens.sum()), "tokens_after_cap": int(np.minimum(lens, CAP).sum()),
           "max_tokens_before_cap": int(lens.max())}
    (out / "adapter_record.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
