"""LLaGA input tokens per target node (user, 2026-12-02). CPU only: no model, no forward pass.

    HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
        /workspace/tok431_venv/bin/python experiments/baselines/count_prompt_tokens_llaga.py

Run with transformers 4.31.0 (the version of the LLaGA runs, see run_manifest.json) and the slow LlamaTokenizer, as
LLaGA loads it (model/builder.py and train/train.py: AutoTokenizer.from_pretrained(..., use_fast=False)).

How LLaGA (VITA-Group/LLaGA @288240f1 + patches/llaga_01_ours_datasets_nc_logit.diff, ND template, --conv_mode v1 /
--version v1) builds the LLM input for one target node, copied from the official code:
  * text: conversation template vicuna_v1 (utils/conversation.py, SeparatorStyle.TWO):
        "<system> USER: <question> ASSISTANT:"                      (evaluation, eval/eval_pretrain_logit.py)
        "<system> USER: <question> ASSISTANT: <yes|no></s>"         (training, train/train.py preprocess_v1)
    <question> is the adapter's prompt, one per dataset (adapters/llaga_adapter.py), containing "<graph>" once.
  * tokenizer_graph_token (utils/utils.py): the text is split at "<graph>", each chunk tokenized with BOS, BOS kept only
    for the first chunk, and ONE placeholder id (GRAPH_TOKEN_INDEX = -200) put where "<graph>" was.
  * prepare_inputs_labels_for_multimodal (model/llaga_arch.py): the placeholder is replaced by the projected graph
    features, one position per entry of the node sequence. With use_hop=2, sample_neighbor_size=10 the sequence from
    utils/data_process.get_fix_shape_subgraph_sequence_fast has 1 + 10 + 100 = 111 entries; padding entries
    (DEFAULT_GRAPH_PAD_ID = -500) are zeroed by encode_graphs but still occupy a position. mm_use_graph_start_end and
    mm_use_graph_special_token are off, so no extra positions.
  So: text tokens = token ids excluding the placeholder (the placeholder is NOT counted as a text token),
      graph tokens = 111 positions, total = text + graph. "graph_nonpad" counts the real node ids among the 111.
The answer is read from the yes/no logits of the first generated position (eval_pretrain_logit.py), so evaluation
generates nothing; in training the answer tokens ("yes"/"no" + "</s>") are part of the input and are reported apart.

Checks: val/test records in runs/llaga/<ds>/seed{0..4}/answers_{val,test}.jsonl must have the split.json ids in order,
the same prompt and graph in every seed; the train sequences are rebuilt with the adapter's sampler (python random,
seed 0, train then val then test) and the rebuilt val/test sequences must equal the answer files, which makes the
train rebuild exact. labels.npy is not needed: the question is the same for every node.
Writes costs/prompt_tokens_llaga.json (refuses to overwrite).
"""
from __future__ import annotations

import ast
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
OUT = BASE / "costs/prompt_tokens_llaga.json"
VICUNA = "/workspace/.hf_home/hub/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4"
DATASETS = ["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"]
SEEDS = range(5)
HOPS, SAMPLE = 2, 10                       # llaga_run.sh: --use_hop 2 --sample_neighbor_size 10
GRAPH_TOKEN_INDEX, DEFAULT_GRAPH_TOKEN, DEFAULT_GRAPH_PAD_ID = -200, "<graph>", -500   # utils/constants.py
SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions.")   # conv_vicuna_v1
ROLES, SEP, SEP2 = ("USER", "ASSISTANT"), " ", "</s>"


def vicuna_v1_prompt(messages):
    """Conversation.get_prompt for SeparatorStyle.TWO (utils/conversation.py), plain-text messages."""
    seps = [SEP, SEP2]
    ret = SYSTEM + seps[0]
    for i, (role, message) in enumerate(messages):
        ret += role + ": " + message + seps[i % 2] if message else role + ":"
    return ret


def tokenizer_graph_token(prompt, tokenizer, graph_token_index=GRAPH_TOKEN_INDEX):
    """utils/utils.py tokenizer_graph_token, without the torch return type."""
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split(DEFAULT_GRAPH_TOKEN)]

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep] * len(X)) for ele in sublist][:-1]
    input_ids, offset = [], 0
    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])
    for x in insert_separator(prompt_chunks, [graph_token_index] * (offset + 1)):
        input_ids.extend(x[offset:])
    return input_ids


def get_fix_shape_subgraph_sequence_fast(edge_list, node_idx, k_hop, sample_size, avoid_idx=None):
    """utils/data_process.py, verbatim."""
    assert k_hop > 0 and sample_size > 0
    neighbors = [[node_idx]]
    for t in range(k_hop):
        last_hop = neighbors[-1]
        current_hop = []
        for i in last_hop:
            if i == DEFAULT_GRAPH_PAD_ID:
                current_hop.extend([DEFAULT_GRAPH_PAD_ID] * sample_size)
                continue
            node_neighbor = copy.copy(edge_list[i])
            if t == 0 and avoid_idx is not None and avoid_idx in node_neighbor:
                node_neighbor.remove(avoid_idx)
            if len(node_neighbor) > sample_size:
                sampled_neighbor = random.sample(node_neighbor, sample_size)
            else:
                sampled_neighbor = node_neighbor + [DEFAULT_GRAPH_PAD_ID] * (sample_size - len(node_neighbor))
            current_hop.extend(sampled_neighbor)
        neighbors.append(current_hop)
    return [n for hop in neighbors for n in hop]


def adapter_prompts():
    """NODE_NOUN / QUESTION dicts of adapters/llaga_adapter.py, read as literals (the adapter imports torch)."""
    tree = ast.parse((BASE / "adapters/llaga_adapter.py").read_text())
    vals = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
            for t in node.targets if isinstance(t, ast.Name) and t.id in ("NODE_NOUN", "QUESTION")}
    return {d: (f"Given a node-centered graph: {DEFAULT_GRAPH_TOKEN}, each node represents {vals['NODE_NOUN'][d]}. "
                f"{vals['QUESTION'][d]} Please answer yes or no.") for d in DATASETS}


def edge_list_of(src: Path, n: int):
    """adapters/llaga_adapter.py: union of relations, symmetric, no self-loops, in COO order."""
    A = None
    for f in sorted(src.glob("relation_*.npz")):
        M = sp.load_npz(f).tocsr()
        A = M if A is None else A + M
    A = ((A + A.T) > 0).astype(np.int8).tocoo()
    keep = A.row != A.col
    edge_list = [[] for _ in range(n)]
    for a, b in zip(A.row[keep], A.col[keep]):
        edge_list[a].append(int(b))
    return edge_list


def stats(x) -> dict:
    a = np.asarray(x, dtype=float)
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": int(a.max()), "min": int(a.min())}


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    import transformers
    from transformers import AutoTokenizer
    assert transformers.__version__ == "4.31.0", transformers.__version__
    tok = AutoTokenizer.from_pretrained(VICUNA, use_fast=False)
    prompts = adapter_prompts()
    res = {"method": "LLaGA (VITA-Group/LLaGA @288240f1 + patches/llaga_01_ours_datasets_nc_logit.diff), ND template, "
                     "use_hop 2, sample_neighbor_size 10, conv v1",
           "tokenizer": "lmsys/vicuna-7b-v1.5-16k @c8df3ca4 (slow LlamaTokenizer, transformers 4.31.0)",
           "graph_positions_rule": "one LLM input position per entry of the 111-entry node sequence (1+10+100), "
                                   "padding entries included (zeroed, still a position); the <graph> placeholder "
                                   "itself is not counted as a text token",
           "counted_exactly": True, "missing": {}, "datasets": {}}
    for ds in DATASETS:
        t0 = time.time()
        src = ROOT / "data/processed" / ds
        runs = BASE / "runs/llaga" / ds
        need = [src / "split.json", src / "graph.json"] + [runs / f"seed{s}" / f"answers_{k}.jsonl" for s in SEEDS
                                                           for k in ("val", "test")]
        absent = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
        if absent:
            res["missing"][ds] = absent
            print(ds, "MISSING", absent, flush=True)
            continue
        split = json.load(open(src / "split.json"))
        ids = {k: [int(i) for i in split[k]] for k in ("train", "val", "test")}
        n = json.load(open(src / "graph.json"))
        n = n["summary"]["nodes"] if isinstance(n.get("summary"), dict) and "nodes" in n["summary"] else \
            sum(1 for _ in open(src / "texts.jsonl"))
        # val/test records as scored, identical across seeds?
        recs = {}
        for k in ("val", "test"):
            per_seed = [[json.loads(l) for l in open(runs / f"seed{s}" / f"answers_{k}.jsonl")] for s in SEEDS]
            for s, r in zip(SEEDS, per_seed):
                assert [x["question_id"] for x in r] == ids[k], f"{ds} seed{s} {k}: ids differ from split.json"
            same_prompt = all([x["prompt"] for x in r] == [x["prompt"] for x in per_seed[0]] for r in per_seed)
            same_graph = all([x["graph"] for x in r] == [x["graph"] for x in per_seed[0]] for r in per_seed)
            assert same_prompt and same_graph, f"{ds} {k}: records differ across seeds (count per seed)"
            recs[k] = per_seed[0]
        prompt_set = {x["prompt"] for k in recs for x in recs[k]}
        assert prompt_set == {prompts[ds]}, f"{ds}: answer-file prompts differ from the adapter template"
        # rebuild every split's node sequence with the adapter's sampler and seed
        edge_list = edge_list_of(src, n)
        random.seed(0)
        seqs = {k: [get_fix_shape_subgraph_sequence_fast(edge_list, i, HOPS, SAMPLE) for i in ids[k]]
                for k in ("train", "val", "test")}
        for k in ("val", "test"):
            got = [x["graph"][0] if isinstance(x["graph"][0], list) else x["graph"] for x in recs[k]]
            assert got == seqs[k], f"{ds} {k}: rebuilt node sequences differ from the answer files"
        # token counts (the question is identical for every node; counted once, applied per node)
        q = prompts[ds]
        eval_ids = tokenizer_graph_token(vicuna_v1_prompt([(ROLES[0], q), (ROLES[1], None)]), tok)
        assert eval_ids.count(GRAPH_TOKEN_INDEX) == 1
        text_eval = len(eval_ids) - 1
        train_text = {}
        for ans in ("yes", "no"):
            t_ids = tokenizer_graph_token(vicuna_v1_prompt([(ROLES[0], q), (ROLES[1], ans)]), tok)
            train_text[ans] = len(t_ids) - 1
        assert train_text["yes"] == train_text["no"], train_text   # so labels are not needed
        answer_tokens = train_text["yes"] - text_eval
        row = {"nodes": n, "prompt": q, "text_tokens_eval": text_eval, "text_tokens_train": train_text["yes"],
               "answer_tokens_train": answer_tokens,
               "answer_note": "train input ends ' ASSISTANT: yes</s>' / ' ASSISTANT: no</s>' vs eval ' ASSISTANT:'; "
                              "eval scores yes/no from first-position logits, nothing generated",
               "seeds_identical": "val/test prompt and graph identical in seeds 0-4; counted once per dataset",
               "train_rebuild": "exact (rebuilt val/test sequences equal the answer files)", "splits": {}}
        for k in ("train", "val", "test"):
            g = [len(s) for s in seqs[k]]
            nonpad = [sum(v != DEFAULT_GRAPH_PAD_ID for v in s) for s in seqs[k]]
            text = text_eval if k != "train" else train_text["yes"]
            row["splits"][k] = {"nodes": len(seqs[k]),
                                "text_tokens": stats([text] * len(g)),
                                "graph_tokens": stats(g), "graph_nonpad_entries": stats(nonpad),
                                "total_input_tokens": stats([text + x for x in g]),
                                "total_input_tokens_sum": int(sum(text + x for x in g))}
            if k == "train":
                row["splits"][k]["note"] = "training input includes the answer tokens"
        row["seconds"] = round(time.time() - t0, 1)
        res["datasets"][ds] = row
        print(ds, json.dumps({k: (v["total_input_tokens"]["mean"], v["graph_nonpad_entries"]["mean"])
                              for k, v in row["splits"].items()}), "text eval/train", text_eval, train_text["yes"],
              flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
