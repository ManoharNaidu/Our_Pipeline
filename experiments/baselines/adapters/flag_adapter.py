"""Our graph + split -> FLAG-Reproduce (flagbench) payload, and a launcher that runs flagbench's own scripts on it.

    # 1. build the payload (writes FLAG-Reproduce/data/benchmark/flag_ours_<ds>/graph.pt + manifest; new files only)
    .venv/bin/python experiments/baselines/adapters/flag_adapter.py build yelpchi
    # 2. run any flagbench module with the ours_* datasets registered (from the FLAG-Reproduce root, its own venv)
    FLAG-Reproduce/.venv-gpu/bin/python Our_Pipeline/experiments/baselines/adapters/flag_adapter.py \
        run scripts.preprocess.encode_text --dataset ours_yelpchi ...

Dataset keys are `ours_<dataset>` so nothing collides with FLAG-Reproduce's own yelpchi_text / amazon_text caches or
results. Each is registered at runtime with the same sampling settings FLAG-Reproduce uses for its review datasets
(yelpchi_text / amazon_text: top_k 3, plain variants use random sampling). No flagbench file is modified.

Payload, as flag_adapter.dataset_adapter.to_flag_payload writes it:
  edge_index  union of our relations, duplicates removed (flagbench's "union" strategy; FLAG collapses relations
              because no backbone consumes multi-relation graphs)
  y           our labels; train/val/test masks = our split.json (asserted equal)
  raw_texts   our node texts
  x           our numeric attributes (only the `baseline` variant reads x; not used in Phase 1(b))
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import runpy
import sys
from pathlib import Path

OUR_ROOT = Path(__file__).resolve().parents[3]
FLAG_ROOT = Path("/workspace/FLAG-Reproduce")
TEMPLATE = {"yelpchi": "yelpchi_text", "amazonvideo": "amazon_text"}   # FLAG's settings for review/user datasets


def key(dataset: str) -> str:
    return f"ours_{dataset}"


def build(dataset: str) -> Path:
    import numpy as np
    import torch

    from our_pipeline.graph.data import load_graph, load_split

    data_dir = OUR_ROOT / "data" / "processed" / dataset
    graph, split = load_graph(data_dir), load_split(data_dir)
    n = graph.num_nodes
    raw = json.loads((data_dir / "split.json").read_text())
    for name in ("train", "val", "test"):
        assert np.array_equal(np.asarray(raw[name]), np.asarray(getattr(split, name))), name

    rel = graph.relations.items() if hasattr(graph.relations, "items") else graph.relations
    parts, per_relation = [], {}
    for name, m in rel:
        coo = m.tocoo()
        parts.append(torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long))
        per_relation[str(name)] = int(coo.nnz)
    edge_index = torch.unique(torch.cat(parts, 1).t(), dim=0).t().contiguous()

    def mask(ids):
        out = torch.zeros(n, dtype=torch.bool)
        out[torch.as_tensor(np.asarray(ids, dtype=np.int64))] = True
        return out

    payload = {
        "x": torch.as_tensor(np.asarray(graph.numeric, dtype=np.float32)),
        "edge_index": edge_index,
        "y": torch.as_tensor(np.asarray(graph.labels, dtype=np.int64)),
        "raw_texts": [str(t) for t in graph.texts],
        "train_mask": mask(split.train), "val_mask": mask(split.val), "test_mask": mask(split.test),
        "original_node_ids": torch.arange(n),
        "label_names": ["benign", "fraud"],
    }
    for name in ("train", "val", "test"):          # masks round-trip to exactly our ids
        assert np.array_equal(np.sort(np.asarray(getattr(split, name))),
                              torch.nonzero(payload[f"{name}_mask"]).flatten().numpy()), name
    split_sha = hashlib.sha1(json.dumps({k: sorted(int(v) for v in raw[k]) for k in ("train", "val", "test")},
                                        sort_keys=True).encode()).hexdigest()
    manifest = {
        "dataset": key(dataset), "source": f"Our_Pipeline data/processed/{dataset}", "template_settings": TEMPLATE[dataset],
        "experiment_type": "baseline_on_our_graph", "num_nodes": n, "num_edges_union": int(edge_index.shape[1]),
        "relations_collapsed": per_relation, "edge_strategy": "union (torch.unique), self loops kept as in our graph",
        "split_sha1_sorted_ids": split_sha, "split_sizes": {k: len(raw[k]) for k in ("train", "val", "test")},
        "labels": {"fraud": int((payload["y"] == 1).sum()), "benign": int((payload["y"] == 0).sum())},
        "x": f"our numeric attributes {tuple(payload['x'].shape)} (read only by the baseline variant)",
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    out = FLAG_ROOT / "data" / "benchmark" / f"flag_{key(dataset)}"
    if (out / "graph.pt").exists():
        raise SystemExit(f"{out}/graph.pt exists; not overwriting")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out / "graph.pt")
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return out / "graph.pt"


def register() -> None:
    """Add the ours_* datasets to flagbench's registry (in this process only), copying the template's settings."""
    from dataclasses import replace

    from flagbench.registry import registry as R

    for ds, tmpl in TEMPLATE.items():
        base = R.DATASET_REGISTRY[tmpl]
        R.DATASET_REGISTRY[key(ds)] = replace(
            base, key=key(ds), display_name=f"{ds} (Our_Pipeline graph + split)",
            source=f"Our_Pipeline data/processed/{ds}", notes=f"settings copied from {tmpl}; relations collapsed (union)")


def allow_dataset_choices() -> None:
    """flagbench's preprocessing CLIs hard-code their --dataset choices; append the ours_* keys wherever a choices
    list names yelpchi_text (in this process only; the scripts themselves are unchanged)."""
    import argparse

    original = argparse._ActionsContainer.add_argument

    def add_argument(self, *args, **kwargs):
        choices = kwargs.get("choices")
        if choices is not None and "yelpchi_text" in list(choices):
            kwargs["choices"] = list(choices) + [key(ds) for ds in TEMPLATE]
        return original(self, *args, **kwargs)

    argparse._ActionsContainer.add_argument = add_argument


def run(module: str, argv: list[str]) -> None:
    sys.path[:0] = [str(FLAG_ROOT), str(FLAG_ROOT / "src")]
    register()
    allow_dataset_choices()
    sys.argv = [module] + argv
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        sys.path.insert(0, str(OUR_ROOT))
        build(sys.argv[2])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(f"unknown command {cmd}")
