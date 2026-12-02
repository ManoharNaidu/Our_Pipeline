"""GraphAdapter input tokens per node (user, 2026-12-02). CPU only: no model, no forward pass.

    HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
        /workspace/tok431_venv/bin/python experiments/baselines/count_prompt_tokens_graphadapter.py

Run with transformers 4.31.0 (the GraphAdapter env, envs/setup_graphadapter_env.sh) and the slow LlamaTokenizer, as
preprocess.py loads it (AutoTokenizer.from_pretrained(plm_path, use_fast=False); pad_token '[PAD]').

What the frozen Llama-2-13b reads, from the official code (zjunet/GraphAdapter @012c8a6c preprocess.py +
prompt_config.py, with patches/graphadapter_01_ours_split_scores_single_copy.diff; that patch changes storage, the
dataset names and the templates, not which texts are tokenized):
  * texts: x_text.npy written by adapters/graphadapter_adapter.py = every node's text (ALL nodes of the graph,
    labelled or not, not only train/val/test targets), cut to its first 1,024 Llama-2 tokens (tokenize without special
    tokens, keep 1,024, decode with skip_special_tokens; shorter texts kept as is), stored as a fixed-width numpy str
    array. No neighbour texts are included anywhere: the graph enters only in pretrain.py / finetune.py (GNN side).
  * stage preprocess_pretrain (--type pretrain, build_pretrain_data_by_tables): per node
        tokenizer.encode(template_l)  +  tokenizer(text)['input_ids'][1:]       (the text's own BOS dropped)
    i.e. BOS + template_l + text; no template_r (no question).
  * stage preprocess_prompt (--type prompt, get_prompt_embedding): per node
        tokenizer(template_l + text + template_r)['input_ids']                  (BOS + whole prompt)
  Both: truncation=True with the tokenizer's model_max_length (1e30 for Llama-2-13b-hf), so no further cut; batch 2,
  shuffle off, padded to the longer text of each pair with pad id = unk id (padding is masked out; reported apart as
  "padded positions"). The progress-bar counts in the logs (e.g. YelpChi 33,698) are these batches: ceil(nodes / 2).
  The templates (prompt_config.py, ours_ branch of the patch):
        template_l = "Here is {noun}: \\n\\n"
        template_r = ".\\n\\nQuestion: {question} Answer yes or no.\\nAnswer: \\""
Both stages run once per dataset and are shared by the 5 fine-tune seeds; fine-tuning runs no LLM.
Per target node = pretrain tokens + prompt tokens of that node (each node passes through both stages).
labels.npy is not needed: every node is processed. Writes costs/prompt_tokens_graphadapter.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
OUT = BASE / "costs/prompt_tokens_graphadapter.json"
LLAMA = "/workspace/.hf_home/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1"
CAP = 1024
DATASETS = ["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"]
BATCH = 2                                   # preprocess.py --batch_size default, as run
# prompt_config.py, ours_ branch of patches/graphadapter_01_ours_split_scores_single_copy.diff
NOUN_Q = {"instagram": ("an account on Instagram, and its personal profile reads", "Is this a commercial user?"),
          "reddit": ("a user on Reddit, and the user's posts read", "Is this a popular user?"),
          "amazonvideo": ("a review of an Amazon Instant Video product, and it reads", "Is this fraud?"),
          "amazon_musical": ("a user who reviews Amazon Musical Instruments products, and the user's reviews read",
                             "Is this fraud?"),
          "yelpchi": ("a review on Yelp, and it reads", "Is this fraud?")}
# GRAPHADAPTER_REPORT.md: nodes over the cap (exact) and tokens after the cap (millions, 2 decimals), recorded at run time
REPORTED = {"instagram": (0, 0.47), "reddit": (314, 3.72), "amazonvideo": (402, 4.62), "amazon_musical": (2657, 5.01),
            "yelpchi": (332, 13.22)}


def stats(x) -> dict:
    a = np.asarray(x, dtype=float)
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": int(a.max()), "min": int(a.min())}


def padded_positions(lens: list[int]) -> int:
    return sum(BATCH * max(lens[i:i + BATCH]) if len(lens[i:i + BATCH]) == BATCH else lens[i]
               for i in range(0, len(lens), BATCH))


def count(ds: str) -> dict:
    import transformers
    from transformers import AutoTokenizer
    assert transformers.__version__ == "4.31.0", transformers.__version__
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(LLAMA, use_fast=False)
    tok.pad_token = "[PAD]"
    src = ROOT / "data/processed" / ds
    texts = [json.loads(l)["text"] for l in open(src / "texts.jsonl")]
    split = json.load(open(src / "split.json"))
    # cap exactly as adapters/graphadapter_adapter.py, then the numpy str round trip of x_text.npy
    capped, lens = [], []
    for t in texts:
        t_ids = tok(t, add_special_tokens=False)["input_ids"]
        lens.append(len(t_ids))
        capped.append(t if len(t_ids) <= CAP else tok.decode(t_ids[:CAP], skip_special_tokens=True))
    lens = np.array(lens)
    x_text = [str(s) for s in np.array(capped, dtype=str)]
    over, after = int((lens > CAP).sum()), int(np.minimum(lens, CAP).sum())
    rep_over, rep_after_m = REPORTED[ds]
    cap_check = {"nodes_over_cap": over, "reported_nodes_over_cap": rep_over,
                 "tokens_after_cap": after, "reported_tokens_after_cap_millions": rep_after_m,
                 "match": over == rep_over and round(after / 1e6, 2) == rep_after_m,
                 "max_tokens_before_cap": int(lens.max())}
    noun, q = NOUN_Q[ds]
    template_l = f"Here is {noun}: \n\n"
    template_r = f".\n\nQuestion: {q} Answer yes or no.\nAnswer: \""
    tl = tok.encode(template_l)
    pre, prm, text_only = [], [], []
    for f in x_text:
        ids = tok(f, padding=True, truncation=True)["input_ids"]
        pre.append(len(tl) + len(ids) - 1)
        text_only.append(len(ids) - 1)
        prm.append(len(tok(template_l + f + template_r, padding=True, truncation=True)["input_ids"]))
    pre, prm, text_only = np.array(pre), np.array(prm), np.array(text_only)
    n = len(texts)
    targets = {k: np.array([int(i) for i in split[k]]) for k in ("train", "val", "test")}
    all_t = np.concatenate(list(targets.values()))
    stage = lambda a, idx=None: {**stats(a if idx is None else a[idx]),
                                 "total": int(a.sum() if idx is None else a[idx].sum())}
    row = {"nodes_all": n, "batches_per_stage": -(-n // BATCH), "template_l": template_l, "template_r": template_r,
           "template_l_tokens_incl_bos": len(tl), "cap_check": cap_check,
           "text_tokens_after_cap": {**stats(text_only), "truncated_at_1024": over},
           "stages_all_nodes": {
               "preprocess_pretrain": {"texts": n, **stage(pre), "truncated_at_1024": over,
                                       "padded_positions": padded_positions(pre.tolist())},
               "preprocess_prompt": {"texts": n, **stage(prm), "truncated_at_1024": over,
                                     "padded_positions": padded_positions(prm.tolist())}},
           "one_time_total_input_tokens": int(pre.sum() + prm.sum()),
           "per_target_node": {}, "seconds": None}
    for k, idx in [*targets.items(), ("train+val+test", all_t)]:
        row["per_target_node"][k] = {"nodes": int(len(idx)),
                                     "pretrain_stage": stats(pre[idx]), "prompt_stage": stats(prm[idx]),
                                     "both_stages": stats(pre[idx] + prm[idx]),
                                     "truncated_at_1024": int((lens[idx] > CAP).sum())}
    row["per_node_all_nodes_both_stages"] = stats(pre + prm)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    res = {"method": "GraphAdapter (zjunet/GraphAdapter @012c8a6c + patches/graphadapter_01_ours_split_scores_single_copy.diff)",
           "tokenizer": "meta-llama/Llama-2-13b-hf @5c31dfb6 (slow LlamaTokenizer, transformers 4.31.0)",
           "text_cap_tokens": CAP, "counted_exactly": True, "missing": {}, "datasets": {}}
    todo = []
    for ds in DATASETS:
        src = ROOT / "data/processed" / ds
        absent = [f for f in ("texts.jsonl", "split.json") if not (src / f).exists()]
        if absent:
            res["missing"][ds] = absent
            print(ds, "MISSING", absent, flush=True)
        else:
            todo.append(ds)
    with ProcessPoolExecutor(max_workers=len(todo)) as ex:
        for ds, row in zip(todo, ex.map(count, todo)):
            res["datasets"][ds] = row
            p = row["per_target_node"]["train+val+test"]
            print(ds, "cap check", row["cap_check"], "| per target node both stages", p["both_stages"],
                  "| pretrain", p["pretrain_stage"]["mean"], "prompt", p["prompt_stage"]["mean"],
                  "| one-time total", row["one_time_total_input_tokens"], f"({row['seconds']} s)", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
