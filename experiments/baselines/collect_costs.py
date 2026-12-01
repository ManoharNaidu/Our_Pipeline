"""Tokens and time for every results-table cell, in one place (user request 2026-11-28; extends decision X14).

    .venv/bin/python experiments/baselines/collect_costs.py   # writes experiments/baselines/costs/costs.json + COSTS.md

Read-only over run outputs. Every number carries `kind` (measured / re-measured / estimated / missing) and `source`.
Stages per cell:
  llm_generation   requests, input (prompt) tokens, generated tokens, GPU-seconds   (0 for methods without an LLM)
  text_encoder     encoder, input tokens, GPU-seconds                              (costs/encoders.jsonl, re-measured)
  preprocessing    other one-off steps (subgraph sampling, ...)
  training         per-run seconds, runs, total seconds, peak memory, GPU
  llm_classifier   prompt tokens and train time per seed (LLM-classifier methods)
Earlier frameworks (Ours / DGP / FLAG, filled cells) are copied from experiments/gnn/runs/compare/costs.json
(experiments/gnn/collect_costs.py) with their own kind/source labels, and their known gaps are listed.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "experiments/baselines"
FLAG = Path(__file__).resolve().parents[2] / "references/flag_reproduce_local"   # B64: was /workspace/FLAG-Reproduce (deleted)
OUT = B / "costs"


def encoders() -> dict:
    out = {}
    p = OUT / "encoders.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[(r["dataset"], "deberta" if "deberta" in r["encoder"] else "minilm")] = r
    return out


def enc_block(rec: dict | None) -> dict:
    if rec is None:
        return {"kind": "missing"}
    return {"encoder": rec["encoder"], "input_tokens": rec["input_tokens"], "texts_truncated": rec["texts_truncated"],
            "max_length": rec["max_length"], "gpu_seconds": rec["seconds"], "gpu": rec["gpu"],
            "peak_gpu_mem_gb": rec["peak_gpu_mem_gb"], "kind": "re-measured",
            "source": "costs/encoders.jsonl (re-encoded 2026-11-28, identical to the cached embeddings)",
            "shared_with": "one encoding per dataset, shared by every cell that uses it"}


def no_llm() -> dict:
    return {"requests": 0, "input_tokens": 0, "generated_tokens": 0, "gpu_seconds": 0, "kind": "measured",
            "note": "no LLM in this method"}


def phase1(enc: dict) -> dict:
    cells = {}
    for ds in ("yelpchi", "amazonvideo"):
        for m in ("pmp", "bwgnn"):
            s = json.loads((B / f"runs/gnn/{ds}_{m}/summary.json").read_text())
            runs = [json.loads(p.read_text()) for p in sorted((B / f"runs/gnn/{ds}_{m}").glob("seed*/metrics.json"))]
            grid = json.loads((ROOT / f"experiments/gnn/runs/embeddings/{ds}_{'pmp_cat_l' if m == 'pmp' else 'bwgnn_c'}"
                                     f"{s['depth']}/manifest.json").read_text())
            cells[f"{ds}/{m}_alone/ours_deberta"] = {
                "table_cell": True, "method": f"{m.upper()} alone (our implementation, DeBERTa)",
                "llm_generation": no_llm(),
                "text_encoder": enc_block(enc.get((ds, "deberta"))),
                "preprocessing": {"model_selection_grid_seconds": grid["runtime_seconds"], "kind": "measured",
                                  "source": "Exp1 embedding-grid manifest (shared with the Ours arm)"},
                "training": {"runs": len(runs), "seconds_per_run_mean": sum(r["runtime_seconds"] for r in runs) / len(runs),
                             "total_seconds": sum(r["runtime_seconds"] for r in runs),
                             "peak_gpu_mem_gb": max(r["peak_gpu_mem_gb"] for r in runs), "gpu": s["gpu"],
                             "kind": "measured", "source": f"runs/gnn/{ds}_{m}/seed*/metrics.json"},
            }
    fs = json.loads((B / "runs/flag_text/summary.json").read_text())
    for ds in ("yelpchi", "amazonvideo"):
        samp = json.loads((FLAG / f"cache/sampling/ours_{ds}__random_h2_k3_t0_perhop_s0.json").read_text())
        for m in ("pmp", "bwgnn"):
            s = fs[f"{ds}/{m}/text"]
            cells[f"{ds}/{m}_alone/flag_text_minilm"] = {
                "table_cell": False, "method": f"{m.upper()} (FLAG-Reproduce code, text variant, MiniLM) - consistency check",
                "llm_generation": no_llm(),
                "text_encoder": enc_block(enc.get((ds, "minilm"))),
                "preprocessing": {"subgraph_sampling_seconds": samp["seconds"], "sampler": samp["config"]["cache_key"],
                                  "kind": "measured", "source": "FLAG-Reproduce cache/sampling/*.json"},
                "training": {"runs": s["n"], "seconds_per_run_mean": s["training_time_s_total"] / s["n"],
                             "total_seconds": s["training_time_s_total"], "gpu": s["gpu"],
                             "note": "CPU-bound subgraph batching (GPU util 2-9 %); flagbench training_time per run",
                             "kind": "measured", "source": "runs/flag_text/*.json training_time"},
            }
    return cells


def earlier() -> dict:
    p = ROOT / "experiments/gnn/runs/compare/costs.json"
    c = json.loads(p.read_text())
    gaps = [
        "DGP Instagram: summary generation timed here on a 500-request sample (0.83 GPU-h on A100-40GB; the same "
        "method on AmazonVideo gives 7.84 GPU-h against DGP's recorded 4.1 GPU-h on A100-80GB, so ~0.43 GPU-h in "
        "DGP's setting). Tokens from the sample match the real run within 0.1-1.6 % on AmazonVideo/YelpChi.",
        "DGP Reddit: generation still missing; the pilot ran out of memory on A100-40GB at DGP's batch size 16.",
        "DGP YelpChi: generation time estimated (10.5 summaries/s); the pilot here gives 10.83 GPU-h on A100-40GB "
        "(~5.7 GPU-h after the AmazonVideo calibration), consistent with the earlier 5.9 GPU-h estimate.",
        "Generation input tokens: now recounted exactly for Ours, FLAG and DGP YelpChi/AmazonVideo; DGP Instagram "
        "metapath part estimated from the sample; DGP Reddit metapath part missing.",
        "Text-encoder time not recorded for any earlier framework (DeBERTa for DGP/Ours, MiniLM for FLAG); the "
        "DeBERTa/MiniLM rows re-measured here for YelpChi/AmazonVideo apply to Ours (same embeddings).",
        "Ours (PMP/BWGNN) on Instagram / Reddit: not in this collector (gnn_swap covers YelpChi / AmazonVideo).",
    ]
    return {"source": str(p.relative_to(ROOT)), "produced_by": "experiments/gnn/collect_costs.py",
            "frameworks": {k: c[k] for k in ("gnn_swap", "dgp", "flag")}, "totals": c["totals"],
            "caveats": c["caveats"], "known_gaps": gaps}


FLAG_NAME = {"yelpchi": "yelpchi_text", "amazonvideo": "amazon_video_text", "instagram": "instagram",
             "reddit": "reddit", "amazon_musical": "amazon_text"}


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def prompt_tokens() -> dict:
    """Gap 3: generation input tokens of the earlier frameworks, rebuilt by count_prompt_tokens.py."""
    out = {}
    o, d, f = load("prompt_tokens_ours.json"), load("prompt_tokens_dgp.json"), load("prompt_tokens_flag.json")
    if o:
        out["ours_arms"] = {ds: {"input_tokens_all_arms": v["all_arms"]["input_tokens"],
                                 "input_tokens_arm_mean": v["arm_mean_input_tokens"],
                                 "per_arm": {a: r["input_tokens"] for a, r in v["per_arm"].items()},
                                 "tokenizer": v["tokenizer"], "kind": "exact (rebuilt prompts)"} for ds, v in o.items()}
    if d:
        out["dgp"] = {ds: {k: v.get(k) for k in ("node_requests", "node_input_tokens", "metapath_requests",
                                                 "metapath_input_tokens", "input_tokens", "kind", "check")}
                      for ds, v in d.items()}
    if f:
        flag = {}
        for ds, fk in FLAG_NAME.items():
            for strat, label in (("semantic", "cosine"), ("markov_diffusion", "md_K2_matched")):
                rows = [v for k, v in f.items() if k.startswith(f"{fk}/{strat}/")]
                if rows:
                    flag.setdefault(ds, {})[label] = {
                        "requests_sent": sum(r["actually_generated"]["requests"] for r in rows),
                        "input_tokens_sent": sum(r["actually_generated"]["input_tokens"] for r in rows),
                        "input_tokens_all_subgraphs": sum(r["input_tokens"] for r in rows),
                        "kinds": len(rows), "flag_dataset": fk, "kind": "exact (rebuilt prompts, Gemma-2 tokens)"}
        out["flag"] = flag
    return out


def dgp_generation() -> dict:
    """Gap 1: DGP summary generation timed on a sample (dgp_gen_pilot.py); AmazonVideo/YelpChi rerun as calibration."""
    out = {}
    for ds in ("instagram", "reddit", "amazonvideo", "yelpchi"):
        p = B / f"runs/dgp_gen_pilot/{ds}/pilot.json"
        if not p.exists():
            out[ds] = {"kind": "missing", "note": "pilot ran out of GPU memory on A100-40GB at DGP's batch size 16 "
                       "(long Reddit posts); not retried with a smaller batch (task rule)"} if ds == "reddit" else None
            continue
        r = json.loads(p.read_text())
        out[ds] = {**r["estimated_total"], "gpu": r["gpu"], "engine": r["engine"],
                   "node": {k: r["node_summaries"][k] for k in ("requests_total", "seconds_per_request")},
                   "metapath": {k: r["metapath_summaries"][k] for k in ("requests_total", "seconds_per_request")},
                   "role": "estimate" if ds in ("instagram", "reddit") else "calibration against the recorded value",
                   "source": f"runs/dgp_gen_pilot/{ds}/pilot.json"}
    return out


def phase2_pilot() -> dict:
    out = {}
    for ds in ("yelpchi", "amazonvideo"):
        p = B / f"runs/flag_llm_pilot/{ds}/pilot.json"
        if p.exists():
            r = json.loads(p.read_text())
            out[ds] = {"subgraphs": r["total_subgraphs"], "gpu": r["gpu"],
                       "estimated_gpu_hours_both_kinds": r["extrapolated_full_gpu_hours_both_kinds"],
                       "per_kind": {k: {"sample_seconds": v["seconds"], "format_failures": v["stats"]["format_failures"],
                                        **v["extrapolated_full"]} for k, v in r["kinds"].items()},
                       "kind": "estimated from a timed 500-subgraph sample (FLAG's vLLM enhancer)"}
    return out


def phase2_full() -> dict:
    """Measured: vLLM token counts and wall time per shard (flag_generate.py sidecars) + GNN training (runs/flag_llm)."""
    import glob
    out = {}
    for ds in ("yelpchi", "amazonvideo"):
        d = B / f"runs/flag_gen/ours_{ds}"
        if not d.exists():
            continue
        gen = {}
        for kind in ("discriminative", "residual"):
            used = {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0, "outputs_at_max_new_tokens": 0, "gpu_seconds": 0.0}
            lost = 0.0
            for f in sorted(d.glob(f"{kind}.shard*.json")):
                r = json.loads(f.read_text())
                if r["exit_code"] != 0:          # YelpChi first run: output not written (B26), cost counted as lost
                    lost += r["wall_seconds"]
                    continue
                for k in ("requests", "prompt_tokens", "generated_tokens", "outputs_at_max_new_tokens"):
                    used[k] += r[k]
                used["gpu_seconds"] += r["wall_seconds"]
            gen[kind] = {**used, "lost_gpu_seconds_failed_first_run": lost}
        tr = {}
        for m in ("pmp", "bwgnn"):
            rs = [json.loads(Path(f).read_text()) for f in glob.glob(str(B / f"runs/flag_llm/ours_{ds}__{m}__flag__*.json"))]
            tr[m] = {"runs": len(rs), "total_seconds": round(sum(r["training_time"] for r in rs), 1),
                     "peak_gpu_mem_mb": max((r["extra"].get("peak_gpu_mem_mb", 0) for r in rs), default=0),
                     "gpu": sorted({r["device_name"] for r in rs})}
        out[ds] = {"llm_generation": gen, "training": tr, "gpu": "NVIDIA A100-SXM4-40GB, 4 shards in parallel",
                   "kind": "measured", "source": "runs/flag_gen/*, runs/flag_llm/*.json"}
    return out


def phase5_ours() -> dict:
    """Phase 5: Ours (PMP-cat, BWGNN) on Amazon Instruments (B38). Job GPU-seconds from the queue status log."""
    q = ROOT / "experiments/gnn/runs/queue_stage2_80gb/status.jsonl"
    secs: dict = {}
    for line in q.read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "end" and r.get("rc") == 0:
            arm = "pmp_cat" if "_pmp_cat" in r["job"] else "bwgnn" if "_bwgnn" in r["job"] else "other"
            secs.setdefault(arm, {}).setdefault(r["job"], r["seconds"])
    out = {}
    for arm, h in (("pmp_cat", "2e15658e40"), ("bwgnn", "09884e82c7")):
        man = [json.loads(p.read_text()) for p in
               sorted((ROOT / "experiments/gnn/runs/results/raw").glob(f"amazon_musical_seed*_{h}/run_manifest.json"))]
        jobs = secs.get(arm, {})
        out[arm] = {"runs": len(man), "run_hash": h,
                    "queue_job_gpu_seconds": round(sum(jobs.values()), 1), "queue_jobs": len(jobs),
                    "train_seconds_total": round(sum(m["train_seconds"] for m in man), 1),
                    "runtime_seconds_total": round(sum(m["runtime_seconds"] for m in man), 1),
                    "gpu_hours": round(sum(jobs.values()) / 3600, 2),
                    "peak_gpu_mem_gb": max(m["peak_memory"]["gpu_peak_gb"] for m in man),
                    "prompt_tokens_mean": round(sum(m["prompt_tokens"]["mean"] for m in man) / len(man), 1),
                    "gpu": sorted({m["environment"]["gpu"] for m in man}), "kind": "measured",
                    "source": "experiments/gnn/runs/queue_stage2_80gb/status.jsonl (job seconds: trim, node/metapath "
                              "summaries, 5 training seeds) + results/raw/amazon_musical_seed*_<hash>/run_manifest.json"}
    return out


GRAPH_LLM_FAILED = {   # GPU time of failed attempts, not in any run manifest (B55, B56, B60-B63); hours, approximate
    "llaga": [("instagram s2 NaN re-score (B55), bf16 re-eval of 35 rows", 0.02),
              ("yelpchi s3 + amazonvideo s4 lost to the host crash (B56)", 0.15)],
    "graphadapter": [("amazon_musical stage 1 attempt 2: disk full at conversion (B62)", 0.40),
                     ("amazon_musical stage 1 + prompt stage attempt 3, pretrain crashed at the first eval (B63)", 0.80),
                     ("amazon_musical / amazonvideo / instagram / reddit failed starts (allow_pickle, tokenizer, "
                      "empty batch, mask bug; B57-B61)", 0.10)]}


def graph_llm_extras() -> dict:
    """LLaGA and GraphAdapter (B42-B65): per dataset, from each seed's run_manifest.json."""
    out = {}
    for m in ("llaga", "graphadapter"):
        out[m] = {}
        for d in sorted((B / f"runs/{m}").iterdir()):
            man = [json.loads(p.read_text()) for p in sorted(d.glob("seed*/run_manifest.json"))]
            if not man:
                continue
            rec = {"runs": len(man), "gpu_hours": round(sum(x["gpu_hours"] for x in man), 3),
                   "gpu": sorted({x["gpu"] for x in man if x.get("gpu")}),
                   "torch": sorted({str(x.get("torch")) for x in man}), "cuda": sorted({str(x.get("cuda")) for x in man}),
                   "kind": "measured", "source": f"experiments/baselines/runs/{m}/{d.name}/seed*/run_manifest.json"}
            if m == "llaga":
                rec["peak_gpu_mem_mb"] = max(x["peak_gpu_mem_mb_sampled"] or 0 for x in man)
                rec["train_seconds_total"] = round(sum(x["train_seconds"] for x in man), 1)
                rec["eval_seconds_total"] = round(sum(x["eval_seconds"] for x in man), 1)
                rec["llm"] = "lmsys/vicuna-7b-v1.5-16k (frozen; projector trained)"
            else:
                rec["peak_gpu_mem_mb"] = max(x["peak_gpu_mem_mb_sampled_dataset"] or 0 for x in man)
                rec["shared_stage_seconds"] = man[0]["shared_stage_seconds"]
                rec["finetune_seconds_total"] = sum(x["finetune_seconds"] for x in man)
                rec["llm"] = "meta-llama/Llama-2-13b-hf (frozen; token states, GNN adapter)"
            out[m][d.name] = rec
        out[m]["_failed_attempts_not_in_totals"] = GRAPH_LLM_FAILED[m]
    return out


def main() -> int:
    enc = encoders()
    data = {"phase1": phase1(enc), "earlier_frameworks": earlier(),
            "text_encoders_remeasured": [enc[k] for k in sorted(enc)],
            "earlier_frameworks_prompt_tokens": prompt_tokens(), "dgp_generation_measured_here": dgp_generation(),
            "phase2_flag_llm_pilot": phase2_pilot(), "phase2_flag_llm_full": phase2_full(),
            "phase5_ours_amazon_musical": phase5_ours(), "graph_llm_extras": graph_llm_extras()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "costs.json").write_text(json.dumps(data, indent=2))

    lines = ["# Costs: tokens and time per cell", "",
             "Generated by `experiments/baselines/collect_costs.py` from run records. GPU: A100-SXM4-40GB (this "
             "instance) unless noted. Earlier frameworks ran on A100-80GB.", "",
             "## Phase 1 (GNN alone): no LLM, so 0 LLM tokens", "",
             "| Cell | Encoder input tokens | Encoder GPU-s | Pre-processing s | Runs | s/run | Training total |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in data["phase1"].items():
        te, pr, tr = v["text_encoder"], v["preprocessing"], v["training"]
        pre = pr.get("model_selection_grid_seconds", pr.get("subgraph_sampling_seconds"))
        lines.append(f"| {k}{'' if v['table_cell'] else ' (check)'} | {te.get('input_tokens', 0):,} | "
                     f"{te.get('gpu_seconds', 0):.0f} | {pre:.0f} | {tr['runs']} | {tr['seconds_per_run_mean']:.1f} | "
                     f"{tr['total_seconds'] / 3600:.2f} h |")
    lines += ["", "Encoder rows are re-measured (the original encodings were never timed); the re-encoded vectors are "
              "identical to the cached ones (max abs diff 0.0). One encoding per dataset is shared by all cells.", "",
              "## Earlier frameworks (filled cells)", "",
              "Copied from `experiments/gnn/runs/compare/costs.json` (Exp1 collector, decision X14). Per-dataset totals:",
              "", "```", json.dumps(data["earlier_frameworks"]["totals"], indent=1), "```", "", "Known gaps:", ""]
    lines += [f"- {g}" for g in data["earlier_frameworks"]["known_gaps"]]
    pt = data["earlier_frameworks_prompt_tokens"]
    lines += ["", "## Generation input (prompt) tokens, recounted (gap 3)", "",
              "Prompts rebuilt with each framework's own code and tokenizer (`count_prompt_tokens.py`); checks: every "
              "rebuilt key found in the original summary stores (Ours, DGP YelpChi/AmazonVideo), one FLAG output line "
              "per subgraph node.", "", "| Framework | Dataset | Requests | Input tokens | Kind |", "|---|---|---:|---:|---|"]
    for ds, v in (pt.get("ours_arms") or {}).items():
        lines.append(f"| Ours (6 arms, union) | {ds} | | {v['input_tokens_all_arms']:,} | {v['kind']} |")
        lines.append(f"| Ours (per arm, mean) | {ds} | | {v['input_tokens_arm_mean']:,.0f} | {v['kind']} |")
    for ds, v in (pt.get("dgp") or {}).items():
        it = f"{v['input_tokens']:,}" if v["input_tokens"] is not None else "missing"
        lines.append(f"| DGP | {ds} | {v['node_requests'] + v['metapath_requests']:,} | {it} | {v['kind']} |")
    for ds, v in (pt.get("flag") or {}).items():
        for sampler, r in v.items():
            lines.append(f"| FLAG {sampler} ({r['flag_dataset']}) | {ds} | {r['requests_sent']:,} | "
                         f"{r['input_tokens_sent']:,} | {r['kind']} |")
    lines += ["", "## DGP summary generation timed here (gap 1)", "",
              "| Dataset | Requests | GPU-h | Input tokens | Generated tokens | Role |", "|---|---:|---:|---:|---:|---|"]
    for ds, v in data["dgp_generation_measured_here"].items():
        if v and v.get("gpu_hours") is not None:
            lines.append(f"| {ds} | {v['requests']:,} | {v['gpu_hours']:.2f} | {v['input_tokens']:,} | "
                         f"{v['generated_tokens']:,} | {v['role']} |")
        elif v:
            lines.append(f"| {ds} | | missing | | | {v['note']} |")
    lines += ["", "## Phase 2 (FLAG with LLM on our graphs): pilot estimate", ""]
    for ds, v in data["phase2_flag_llm_pilot"].items():
        lines.append(f"- {ds}: {v['subgraphs']:,} subgraphs, ~{v['estimated_gpu_hours_both_kinds']:.1f} GPU-h "
                     f"(both kinds, {v['gpu']})")
    lines += ["", "## Phase 2 (FLAG with LLM on our graphs): measured", "",
              "Gemma-2-9b-it (@11c9b309) via FLAG's vLLM enhancer (bf16, 550 new tokens). Tokens are vLLM's own token ids. GPU-h = sum of "
              "shard wall time (4 x A100-40GB in parallel).", "",
              "| Dataset | Kind | Requests | Input tokens | Generated tokens | Hit cap | GPU-h | Lost GPU-h (B26) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds, v in data["phase2_flag_llm_full"].items():
        for kind, g in v["llm_generation"].items():
            lines.append(f"| {ds} | {kind} | {g['requests']:,} | {g['prompt_tokens']:,} | {g['generated_tokens']:,} | "
                         f"{g['outputs_at_max_new_tokens']} | {g['gpu_seconds'] / 3600:.2f} | "
                         f"{g['lost_gpu_seconds_failed_first_run'] / 3600:.2f} |")
    lines += ["", "| Dataset | Model | Runs | Training total | Peak GPU mem |", "|---|---|---:|---:|---:|"]
    for ds, v in data["phase2_flag_llm_full"].items():
        for m, t in v["training"].items():
            lines.append(f"| {ds} | {m} | {t['runs']} | {t['total_seconds'] / 3600:.2f} h | {t['peak_gpu_mem_mb']:.0f} MB |")
    lines += ["", "## Phase 5: Ours on Amazon Instruments (A100-SXM4-80GB, measured)", "",
              "| Arm | Runs | GPU-h (all queue jobs) | Training total | Peak GPU mem | Mean prompt tokens |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, v in data["phase5_ours_amazon_musical"].items():
        lines.append(f"| {arm} | {v['runs']} | {v['gpu_hours']:.2f} | {v['train_seconds_total'] / 3600:.2f} h | "
                     f"{v['peak_gpu_mem_gb']:.1f} GB | {v['prompt_tokens_mean']:.0f} |")
    lines += ["", "## Graph-LLM extras: LLaGA and GraphAdapter (A100-SXM4-80GB, measured)", "",
              "GPU-h are the sum of each seed's manifest. GraphAdapter's preprocessing and pre-training run once per "
              "dataset and are split evenly over its 5 seeds. Failed attempts are listed separately below and are "
              "not in these totals.", "",
              "| Method | Dataset | Runs | GPU-h | Peak GPU mem |", "|---|---|---:|---:|---:|"]
    for m, v in data["graph_llm_extras"].items():
        for ds, r in v.items():
            if ds.startswith("_"):
                continue
            lines.append(f"| {m} | {ds} | {r['runs']} | {r['gpu_hours']:.2f} | {r['peak_gpu_mem_mb'] / 1024:.1f} GB |")
    lines += ["", "Failed attempts (approximate GPU-h, not in the totals):", ""]
    for m, v in data["graph_llm_extras"].items():
        lines += [f"- {m}: {n} ({h:.2f} GPU-h)" for n, h in v["_failed_attempts_not_in_totals"]]
    (B / "COSTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
