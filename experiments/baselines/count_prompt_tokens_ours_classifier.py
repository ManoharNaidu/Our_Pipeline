"""Classifier prompt tokens for Our arms (user, 2026-12-01). CPU only, no model is loaded or run.

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python experiments/baselines/count_prompt_tokens_ours_classifier.py

Rebuilds the final prompt per target node (train + val + test) as `our_pipeline.pipeline.build_prompts` does: the
target text cut to method.max_target_tokens (1,024) with the classifier's tokenizer, then one line per metapath with
its cached summary. Read-only: trims and summary stores must already exist, else the arm is reported as missing.

Two counts per prompt, both with the classifier's tokenizer (Gemma-2-9b-it at the configs' revision):
  raw       len(tokenizer.encode(prompt, add_special_tokens=False)), the figure each run stores in
            run_manifest.json prompt_tokens (mean / max / truncated_targets); checked against every seed's manifest.
  rendered  the chat-rendered prompt, as LoraClassifier.last_token_logits tokenizes it (what the LoRA model reads).
"truncated" is the number of targets whose text was cut at max_target_tokens; "over_max_seq_len" counts rendered
prompts above classifier.max_seq_len (the classifier would refuse them). Writes costs/prompt_tokens_ours_classifier.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/baselines/costs/prompt_tokens_ours_classifier.json"
ARMS = {"instagram": ["instagram_pmp_l1", "instagram_bwgnn_c1"], "reddit": ["reddit_pmp_l1", "reddit_bwgnn_c1"],
        "amazon_musical": ["amazon_musical_pmp_cat", "amazon_musical_bwgnn"],
        "yelpchi": ["yelpchi_pmp_cat", "yelpchi_bwgnn"], "amazonvideo": ["amazonvideo_pmp_cat", "amazonvideo_bwgnn"]}


def read_store(path: Path) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r["text"]
    return out


def stats(x: list[int]) -> dict:
    a = np.asarray(x)
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": int(a.max()), "min": int(a.min())}


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    sys.path[:0] = [str(ROOT), str(ROOT / "experiments/gnn")]
    import dashboard_ext as dx

    from our_pipeline.graph.data import load_graph, load_split
    from our_pipeline.model.classifier import render_chat_prompt
    from our_pipeline.text.prompt import MetapathBlock, build_prompt, load_template, truncate_to_tokens
    from our_pipeline.text.summarise import metapath_key, numeric_mean
    from our_pipeline.text.tokenizer import load_tokenizer

    template = load_template("final_prompt")
    res = {"missing": {}}
    for ds, stems in ARMS.items():
        graph = tok = None
        for stem in stems:
            try:
                a = dx.Arm(dx.CONFIGS / f"{stem}.yaml")
            except FileNotFoundError as e:
                res["missing"][stem] = f"input not on this machine: {e.filename}"
                print(stem, "MISSING", e.filename, flush=True); continue
            absent = [k for k, ok in {"trims": all((a.trim_dir / f"{m}.npz").exists() for m in a.metapaths),
                                      "metapath_store": a.meta_store.exists()}.items() if not ok]
            if absent:
                res["missing"][stem] = {"absent": absent, "trim_dir": str(a.trim_dir), "metapath_store": str(a.meta_store)}
                print(stem, "MISSING", absent, flush=True); continue
            cfg, method = a.cfg, a.cfg["method"]
            data_dir = Path(cfg["paths"]["data"]) / ds
            if graph is None:
                graph, tok = load_graph(data_dir), load_tokenizer(cfg)
            split = load_split(data_dir)
            trims = {name: dx.load_trim(a.trim_dir / f"{name}.npz") for name in a.metapaths}
            store = read_store(a.meta_store)
            path_text, miss = {}, 0
            for name, trim in trims.items():
                for v in a.targets:
                    found = [int(u) for u in trim[v]]
                    if found:
                        k = metapath_key(v, name, found)
                        if k in store:
                            path_text[(v, name)] = store[k]
                        else:
                            miss += 1
            if miss:
                res["missing"][stem] = {"metapath_summaries_missing": miss}
                print(stem, "MISSING", miss, "metapath summaries", flush=True); continue
            prompts, truncated = [], 0
            for v in a.targets:
                target_text = truncate_to_tokens(tok, graph.texts[v], method["max_target_tokens"])
                truncated += target_text != graph.texts[v]
                blocks = [MetapathBlock(name, len(trim[v]), path_text.get((v, name)),
                                        numeric_mean(graph.numeric, trim[v]) if method["numeric_summary"] else None)
                          for name, trim in trims.items()]
                prompts.append(build_prompt(target_text, blocks, graph.numeric_names, cfg["dataset"]["question"],
                                            template, method["numeric_precision"]))
            raw = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
            rendered = [len(x) for x in tok([render_chat_prompt(tok, p) for p in prompts],
                                            add_special_tokens=False)["input_ids"]]
            row = {"config_hash": a.hash, "tokenizer": f"{cfg['classifier']['model_id']}@{cfg['classifier'].get('revision')}",
                   "nodes_counted": "all targets: train + val + test", "split_sizes": split.sizes(),
                   "prompts": len(prompts), "raw": stats(raw), "rendered": stats(rendered),
                   "truncated_targets": int(truncated), "max_target_tokens": method["max_target_tokens"],
                   "over_max_seq_len": int(sum(n > cfg["classifier"]["max_seq_len"] for n in rendered)),
                   "max_seq_len": cfg["classifier"]["max_seq_len"]}
            checks = []
            for s in a.seeds:
                mf = a.results / f"{ds}_seed{s}_{a.hash}" / "run_manifest.json"
                if mf.exists():
                    pt = json.loads(mf.read_text())["prompt_tokens"]
                    checks.append({"seed": s, "manifest": pt,
                                   "match": abs(pt["mean"] - row["raw"]["mean"]) < 1e-6 and pt["max"] == row["raw"]["max"]
                                   and pt["truncated_targets"] == row["truncated_targets"]})
            row["manifest_check"] = checks or "no run manifests on this machine"
            res[stem] = row
            print(stem, json.dumps(row), flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
