"""Check the new code against DGP-Reproduce, without a GPU.

    python tools/check_parity.py --config configs/datasets/amazonvideo.yaml --reference-prompts <stored prompts.jsonl> \
        --reference-cache <DGP datasets/cache> --data <DGP datasets/processed> --cache runs/parity_cache

Stored embeddings and summaries are imported into the new cache layout, trims are recomputed, and the final prompts
must equal the stored prompts byte for byte. Each stored summary is matched by its key, so any change in trimmed
neighbours becomes a cache miss and fails loudly.
"""

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from our_pipeline.config import deep_merge, load_config  # noqa: E402
from our_pipeline.graph.data import load_graph, load_split  # noqa: E402
from our_pipeline.pipeline import build_prompts, embedding_path, metapath_store, node_store, trims_for  # noqa: E402


def stored(cache: Path, stage: str, dataset: str, template: str, writer: str) -> list[Path]:
    """Stored summary files by this writer for this stage, newest format, B = 10."""
    found = []
    for meta_path in glob.glob(str(cache / stage / "*" / "metadata.json")):
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if (meta.get("dataset") == dataset and meta.get("summarizer") == writer and meta.get("template") == template
                and meta.get("B_node") == 10 and meta.get("node_template", "node_summary") == "node_summary"):
            found.append(Path(meta_path).parent)
    return found


def import_rows(source: Path, store, keep) -> int:
    rows = []
    for line in open(source / "summaries.jsonl", encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if keep(row["key"]) and row["key"] not in store:
            rows.append((row["key"], row["text"]))
    store.add_many(rows)
    return len(rows)


def main():
    made = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("config", "reference-prompts", "reference-cache", "data", "cache"):
        made.add_argument(f"--{name}", required=True)
    args = made.parse_args()
    cfg = deep_merge(load_config(args.config), {"paths": {"data": args.data, "cache": args.cache}})
    name = cfg["dataset"]["name"]
    reference_cache = Path(args.reference_cache)
    directory = Path(args.data) / name
    graph, split = load_graph(directory), load_split(directory)

    target = embedding_path(graph, cfg)
    if not target.exists():
        for meta_path in glob.glob(str(reference_cache / "embeddings" / "*" / "metadata.json")):
            if json.loads(Path(meta_path).read_text(encoding="utf-8")).get("dataset") == name:
                shutil.copy(Path(meta_path).parent / "text_embeddings.npy", target)
    trims, trim_dir = trims_for(graph, split, cfg, "cpu", print)

    used = {str(int(u)) for trim in trims.values() for found in trim.values() for u in found}
    nodes = node_store(graph, cfg)
    for source in stored(reference_cache, "node_summaries", name, "node_summary", cfg["summarizer"]["model_id"]):
        print("imported node summaries:", import_rows(source, nodes, lambda key: key in used), "from", source.name)
    missing = used - set(nodes.data)
    paths = metapath_store(graph, cfg, nodes, trim_dir)
    for source in stored(reference_cache, "metapath_summaries", name, "metapath_summary", cfg["summarizer"]["model_id"]):
        print("imported metapath summaries:", import_rows(source, paths, lambda key: True), "from", source.name)

    result = build_prompts({**cfg, "summarizer": {**cfg["summarizer"], "backend": "fail"}}, "cpu")
    reference = {}
    for line in open(args.reference_prompts, encoding="utf-8"):
        row = json.loads(line)
        reference[int(row["node"])] = row["prompt"]
    differing = [v for v, prompt in result.prompts.items() if reference.get(v) != prompt]
    print(json.dumps({"dataset": name, "prompts": len(result.prompts), "reference_prompts": len(reference),
                      "differing": len(differing), "first_differing": differing[:3], "missing_node_summaries": len(missing),
                      "mean_tokens": round(result.mean_tokens, 1), "max_tokens": result.max_tokens,
                      "truncated_targets": result.truncated_targets}, indent=2))
    if differing or len(reference) != len(result.prompts) or np.isnan(result.mean_tokens):
        raise SystemExit("PARITY FAILED")
    print("PARITY OK: prompts are byte-identical")


if __name__ == "__main__":
    main()
