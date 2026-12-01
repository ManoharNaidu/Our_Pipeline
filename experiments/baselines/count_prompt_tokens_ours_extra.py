"""Copy of count_prompt_tokens.py (user, 2026-12-01): ours() covers Instagram, Reddit and Amazon Instruments,
handles summarizer.max_source_tokens as the pipeline does, and writes costs/prompt_tokens_ours_extra.json.

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python experiments/baselines/count_prompt_tokens_ours_extra.py ours

Original docstring follows.
Gap 3 (user, 2026-11-28): generation INPUT (prompt) tokens were never recorded for the earlier frameworks.
Rebuild every generation prompt exactly as each framework's own code built it, and count tokens on CPU.

    .venv/bin/python experiments/baselines/count_prompt_tokens.py ours            # Our arms (Gemma-2, YelpChi/AmazonVideo)
    FLAG-Reproduce/.venv-gpu/bin/python experiments/baselines/count_prompt_tokens.py flag   # FLAG reproduced (Gemma-2, vLLM)
    .venv/bin/python experiments/baselines/count_prompt_tokens.py dgp             # DGP reproduced (Qwen3-8B)

Counting rule: the token ids the model actually received. HF generate paths (Ours, DGP) tokenize the chat-rendered
prompt with the tokenizer's default call (as `tokenizer(rendered, padding=True)` in both summarizers; padding is
excluded); FLAG's vLLM path counts `len(tokenizer(prompt)["input_ids"])` of the raw prompt string (its own n_tok).
Every rebuild is checked against what the original run stored (keys present in the summary stores; FLAG: one output
line per subgraph node and subgraph counts equal to the cache manifests). Writes costs/prompt_tokens_<part>.json.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/baselines/costs"
GEMMA = ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819")


def count(tok, texts, batch=2048, **kw) -> list[int]:
    out = []
    for i in range(0, len(texts), batch):
        out += [len(x) for x in tok(texts[i:i + batch], **kw)["input_ids"]]
    return out


def read_store(path: Path) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r["text"]
    return out


# ---------------------------------------------------------------- Ours (GNN-swap arms)
# Extra arms (user, 2026-12-01): Instagram, Reddit, Amazon Instruments. Config stems; dx.Arm exposes the dataset name.
EXTRA_ARMS = ["instagram_pmp_l1", "instagram_bwgnn_c1", "reddit_pmp_l1", "reddit_bwgnn_c1",
              "amazon_musical_pmp_cat", "amazon_musical_bwgnn"]


def ours() -> dict:
    sys.path.insert(0, str(ROOT / "experiments/gnn"))
    import dashboard_ext as dx
    from transformers import AutoTokenizer

    from our_pipeline.graph.data import load_graph
    from our_pipeline.text.summarise import cap_source_tokens, fill_template, metapath_key
    from our_pipeline.text.tokenizer import load_tokenizer

    res, arms = {}, []
    for stem in EXTRA_ARMS:
        path = dx.CONFIGS / f"{stem}.yaml"
        try:
            a = dx.Arm(path)
        except FileNotFoundError as e:     # dx.Arm hashes the GNN embedding file, so it is the first input it needs
            res.setdefault("missing", {})[stem] = f"input not on this machine: {e.filename}"
            print(stem, "MISSING", e.filename, flush=True); continue
        needed = {"trims": all((a.trim_dir / f"{m}.npz").exists() for m in a.metapaths),
                  "node_store": a.node_store.exists(), "metapath_store": a.meta_store.exists()}
        if not all(needed.values()):
            res.setdefault("missing", {})[stem] = {"absent": [k for k, v in needed.items() if not v],
                                                    "trim_dir": str(a.trim_dir), "node_store": str(a.node_store),
                                                    "metapath_store": str(a.meta_store)}
            print(stem, "MISSING", res["missing"][stem], flush=True); continue
        arms.append(a)
    for ds in dict.fromkeys(a.dataset for a in arms):
        mine = [a for a in arms if a.dataset == ds]
        w = mine[0].cfg["summarizer"]
        assert all(a.cfg["summarizer"] == w for a in mine)
        tok = AutoTokenizer.from_pretrained(w["model_id"], revision=w.get("revision"))
        render = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,  # noqa: E731
                                                  add_generation_prompt=True, enable_thinking=False)
        graph = load_graph(Path(mine[0].cfg["paths"]["data"]) / ds)
        node_tpl = (ROOT / "our_pipeline/text/templates/node_summary.txt").read_text()
        meta_tpl = (ROOT / "our_pipeline/text/templates/metapath_summary.txt").read_text()
        m = mine[0].cfg["method"]
        node_store = read_store(mine[0].node_store)
        node_tok, meta_tok = {}, {}
        per_arm = {}
        # Source cap as pipeline.build_prompts: each needed node's text cut to its first `cap` tokens of the
        # classifier's tokenizer (load_tokenizer) before the node-summary prompt is filled. Cutting is per node, so
        # capping the union of all arms' nodes gives the same text per node as each arm's own run.
        cap = w.get("max_source_tokens")
        texts, cap_info = graph.texts, None
        for a in mine:
            assert a.node_store == mine[0].node_store
            a.load_needs()
        if cap:
            assert all(a.cfg["classifier"] == mine[0].cfg["classifier"] for a in mine)
            union = sorted({int(k) for a in mine for k in a.node_keys})
            texts, cut = cap_source_tokens(graph.texts, union, load_tokenizer(mine[0].cfg), cap)
            cap_info = {"max_source_tokens": cap, "nodes_cut": cut, "of": len(union)}
            print(ds, "source cap", cap_info, flush=True)
        for a in mine:
            meta_items = {}
            for name in a.metapaths:
                trim = dx.load_trim(a.trim_dir / f"{name}.npz")
                for v in a.targets:
                    found = [int(u) for u in trim[v]]
                    if found:
                        meta_items[metapath_key(v, name, found)] = "\n".join(node_store[str(u)] for u in found)
            assert set(meta_items) == a.meta_keys
            meta_store_keys = set(read_store(a.meta_store))
            missing = len(set(meta_items) - meta_store_keys)
            node_missing = sum(k not in node_store for k in a.node_keys)
            todo_n = [k for k in a.node_keys if k not in node_tok]
            if todo_n:
                rendered = [render(fill_template(node_tpl, texts[int(k)], m["B_node"])) for k in todo_n]
                node_tok.update(zip(todo_n, count(tok, rendered)))
            todo_m = [k for k in meta_items if (a.meta_store, k) not in meta_tok]
            rendered = [render(fill_template(meta_tpl, meta_items[k], m["B_meta"])) for k in todo_m]
            meta_tok.update({(a.meta_store, k): n for k, n in zip(todo_m, count(tok, rendered))})
            n_in = sum(node_tok[k] for k in a.node_keys)
            m_in = sum(meta_tok[(a.meta_store, k)] for k in meta_items)
            per_arm[a.name] = {"node_requests": len(a.node_keys), "node_input_tokens": n_in,
                               "node_input_tokens_mean": n_in / max(len(a.node_keys), 1),
                               "metapath_requests": len(meta_items), "metapath_input_tokens": m_in,
                               "metapath_input_tokens_mean": m_in / max(len(meta_items), 1),
                               "input_tokens": n_in + m_in, "metapath_keys_missing_from_store": missing,
                               "node_keys_missing_from_store": node_missing}
            print(a.name, per_arm[a.name], flush=True)
        union_nodes = set().union(*(a.node_keys for a in mine))
        res[ds] = {"tokenizer": f"{w['model_id']}@{w.get('revision')}", "source_cap": cap_info, "per_arm": per_arm,
                   "all_arms": {"node_requests": len(union_nodes),
                                "node_input_tokens": sum(node_tok[k] for k in union_nodes),
                                "metapath_requests": len(meta_tok), "metapath_input_tokens": sum(meta_tok.values())},
                   "arm_mean_input_tokens": sum(v["input_tokens"] for v in per_arm.values()) / len(per_arm)}
        res[ds]["all_arms"]["input_tokens"] = res[ds]["all_arms"]["node_input_tokens"] + \
            res[ds]["all_arms"]["metapath_input_tokens"]
    return res


# ---------------------------------------------------------------- FLAG reproduced (its own graphs)
FLAG_DL = ROOT / "references/hf/flag_dl/FLAG-Reproduce"
FLAG_HF = ROOT / "references/hf/FLAG-Reproduce"
FLAG_CODE = ROOT / "references/flag_reproduce_local"   # B64: was /workspace/FLAG-Reproduce (deleted)
FLAG_SETS = {"instagram": 10, "reddit": 10, "yelpchi_text": 3, "amazon_video_text": 3, "amazon_text": 3}


def flag() -> dict:
    sys.path[:0] = [str(FLAG_CODE), str(FLAG_CODE / "src")]
    import torch
    from transformers import AutoTokenizer

    import flagbench.experiments.runner as runner
    from flagbench.llm.enhance import LLMConfig, PromptSet, build_prompt
    from scripts.llm.generate_text import DATASET_NOUN

    runner.ROOT = FLAG_DL                                   # read FLAG's original graphs and sampling caches
    tok = AutoTokenizer.from_pretrained(*GEMMA[:1], revision=GEMMA[1])
    manifests = [json.loads(p.read_text()) for p in sorted((FLAG_HF / "cache/llm").glob("*.manifest.json"))]
    res = {}
    for ds, k in FLAG_SETS.items():
        payload = runner.load_benchmark(ds)
        texts = payload["raw_texts"]
        prompts = PromptSet.load(ds)
        mine = [m for m in manifests if m["dataset"] == ds and m["llm_config"].get("engine") == "vllm"]
        mine.sort(key=lambda m: m["sampling_config"]["strategy"] != "semantic")   # cosine first (FLAG-MD reuse)
        cosine_subsets = {}
        for m in mine:
            sc = m["sampling_config"]
            from flagbench.sampling.semantic import SamplingConfig
            cfg = SamplingConfig(**{f: sc[f] for f in SamplingConfig.__dataclass_fields__ if f in sc})
            assert cfg.cache_key() == sc["cache_key"], (cfg.cache_key(), sc["cache_key"])
            try:
                subgraphs = runner.load_subgraphs(ds, cfg)
            except FileNotFoundError:
                print("no sampling cache for", ds, sc["cache_key"]); continue
            assert len(subgraphs) == m["stats"]["total_subgraphs"], ds
            assert prompts.hashes == m["prompt_hashes"], f"{ds}: prompt files differ from the run"
            lc = m["llm_config"]
            llm = LLMConfig(**{f: lc[f] for f in LLMConfig.__dataclass_fields__ if f in lc})
            out_path = FLAG_HF / m["output"]
            outs = json.loads(out_path.read_text()) if out_path.exists() else {}
            n_nodes = {sg.central: len(sg.subset) for sg in subgraphs}
            bad = sum(1 for c, lines in outs.items() if len(lines) != n_nodes[int(c)])
            ps = [build_prompt(prompts, m["kind"], [texts[i] for i in sg.subset.tolist()], llm,
                               DATASET_NOUN.get(ds, "posts")) for sg in subgraphs]
            n = count(tok, ps)
            if sc["strategy"] == "semantic":
                cosine_subsets = {sg.central: sg.subset.tolist() for sg in subgraphs}
            reuse = m.get("reuse_from_cosine")
            regenerated = None
            if reuse:          # FLAG-MD: only subgraphs whose node list differs from cosine's were sent to the LLM
                gen_mask = [cosine_subsets.get(sg.central) != sg.subset.tolist() for sg in subgraphs]
                assert sum(gen_mask) == reuse["regenerated_subgraphs"], (sum(gen_mask), reuse["regenerated_subgraphs"])
                regenerated = {"requests": int(sum(gen_mask)),
                               "input_tokens": int(sum(x for x, g in zip(n, gen_mask) if g))}
            key = f"{ds}/{sc['strategy']}/{m['kind']}"
            res[key] = {"cache_key": m["cache_key"], "requests": len(ps), "input_tokens": int(sum(n)),
                        "input_tokens_mean": float(sum(n) / len(n)), "over_8192": int(sum(x >= 8192 for x in n)),
                        "outputs_checked": len(outs), "outputs_line_count_mismatch": bad,
                        "manifest_seconds": m["stats"]["seconds"], "generated_at": m.get("generated_at"),
                        "actually_generated": regenerated or {"requests": len(ps), "input_tokens": int(sum(n))}}
            print(key, res[key], flush=True)
            del ps
        del payload
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return res


# ---------------------------------------------------------------- DGP reproduced (Qwen3-8B)
DGP = ROOT / "references/dgp_reproduce"
DGP_HF = ROOT / "references/hf/DGP-Reproduce"
DGP_CACHES = {"amazonvideo": ("6d167c62839cd689", 35747, "b19e6c18ffa0f14f"),      # as experiments/gnn/collect_costs.py
              "yelpchi": ("eab6055fbc8b8443", None, "e2e0bb54d3f7c08c")}


def dgp() -> dict:
    """YelpChi / AmazonVideo: exact. The DGP summary caches hold every summary text; the neighbour lists come from
    DGP's own MDK trims, recomputed by dgp_gen_pilot.py and checked against the cache keys (which hash each request's
    neighbour list). Instagram / Reddit: node prompts exact (raw text); metapath prompts need the node summaries, which
    were not kept, so their input tokens are the pilot's sample estimate."""
    import glob
    sys.path[:0] = [str(DGP / "src"), str(DGP / "scripts")]
    from transformers import AutoTokenizer

    from dgp_repro.data import load_graph, load_split
    from dgp_repro.pipeline import _load_trim
    from dgp_repro.summarization.base import fill_summary_template, load_template, template_names
    from dgp_repro.summarization.pipeline import join_neighbor_texts, metapath_key

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    render = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,  # noqa: E731
                                              add_generation_prompt=True, enable_thinking=False)
    node_t, meta_t = (load_template(n) for n in template_names(False, False))
    res = {}
    for ds in ("yelpchi", "amazonvideo", "instagram", "reddit"):
        pdir = ROOT / f"experiments/baselines/runs/dgp_gen_pilot/{ds}"
        files = sorted(glob.glob(str(pdir / "cache/mdk/*/*.npz")))
        if not files:
            print("no trims yet for", ds); continue
        graph = load_graph({"name": ds, "processed_dir": str(ROOT / "data/processed" / ds)})
        split = load_split({"name": ds, "processed_dir": str(ROOT / "data/processed" / ds), "split": {}}, graph)
        trims = {Path(f).stem: _load_trim(f)[0] for f in files}
        targets = [int(v) for v in split.all_targets()]
        used = sorted({int(u) for nb in trims.values() for nbrs in nb.values() for u in nbrs})
        reqs = [(v, name, [int(u) for u in nb[v]]) for name, nb in trims.items() for v in targets if len(nb[v])]
        node_in = count(tok, [render(fill_summary_template(node_t, graph.texts[u], 10)) for u in used])
        row = {"tokenizer": "Qwen/Qwen3-8B", "node_requests": len(used), "node_input_tokens": int(sum(node_in)),
               "metapath_requests": len(reqs)}
        if ds in DGP_CACHES:
            nk, lines, mk = DGP_CACHES[ds]
            nodes = read_store(DGP_HF / f"datasets/cache/node_summaries/{nk}/summaries.jsonl")
            metas = read_store(DGP_HF / f"datasets/cache/metapath_summaries/{mk}/summaries.jsonl")
            keys = [metapath_key(v, n, nb) for v, n, nb in reqs]
            hit = sum(k in metas for k in keys)
            node_hit = sum(str(u) in nodes for u in used)
            row["check"] = {"metapath_keys_rebuilt_found_in_cache": hit, "of": len(keys), "cache_size": len(metas),
                            "node_keys_found": node_hit, "node_of": len(used)}
            per_node = {u: nodes[str(u)] for u in used if str(u) in nodes}
            ok = [(k, nb) for k, (v, n, nb) in zip(keys, reqs) if k in metas and all(u in per_node for u in nb)]
            meta_in = count(tok, [render(fill_summary_template(meta_t, join_neighbor_texts(nb, per_node), 10))
                                  for _, nb in ok])
            row["metapath_input_tokens"] = int(sum(meta_in))
            row["metapath_input_tokens_counted_over"] = len(ok)
            row["kind"] = "exact (rebuilt prompts)" if len(ok) == len(reqs) else "rebuilt where trims match the cache"
        else:
            pf = pdir / "pilot.json"
            if pf.exists():
                row["metapath_input_tokens"] = json.loads(pf.read_text())["metapath_summaries"]["estimated_input_tokens"]
                row["kind"] = "node exact; metapath estimated from the timed 500-request sample (node summaries not kept)"
            else:
                row["metapath_input_tokens"] = None
                row["kind"] = "node exact; metapath missing (pilot did not finish: out of GPU memory on A100-40GB)"
        row["input_tokens"] = (row["node_input_tokens"] + row["metapath_input_tokens"]
                               if row["metapath_input_tokens"] is not None else None)
        res[ds] = row
        print(ds, row, flush=True)
    return res


def main() -> int:
    part = sys.argv[1]
    sys.path.insert(0, str(ROOT))
    data = {"ours": ours, "flag": flag, "dgp": dgp}[part]()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("prompt_tokens_ours_extra.json" if part == "ours" else f"prompt_tokens_{part}.json")
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    out.write_text(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
