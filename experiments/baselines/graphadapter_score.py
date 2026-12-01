"""Score one GraphAdapter fine-tune seed with our_pipeline.evaluate (graph-LLM extras).

Scores = P(class 1) from GraphAdapter's classifier at its best-validation-AUROC epoch (patched finetune_utils.py).
Asserts val/test ids equal split.json; threshold on validation only; test labels read only here. The per-dataset
preprocessing + pre-training time is shared by the 5 seeds and is split evenly over them in gpu_hours.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from our_pipeline.evaluate import compute_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)            # runs/graphadapter/<dataset>
    ap.add_argument("--gpu-index", type=int, required=True)
    ap.add_argument("--ga-python", required=True)
    a = ap.parse_args()
    out = Path(a.out); r = out / f"seed{a.seed}"
    src = ROOT / "data/processed" / a.dataset
    split = json.load(open(src / "split.json")); labels = np.load(src / "labels.npy")
    vid, tid = np.load(r / "ids_val.npy"), np.load(r / "ids_test.npy")
    assert vid.tolist() == sorted(int(i) for i in split["val"]), "val ids differ from split.json"
    assert tid.tolist() == sorted(int(i) for i in split["test"]), "test ids differ from split.json"
    vp, tp = np.load(r / "scores_val.npy"), np.load(r / "scores_test.npy")
    assert len(vp) == len(vid) and len(tp) == len(tid) and np.isfinite(vp).all() and np.isfinite(tp).all()
    thr = select_threshold(labels[vid], vp)
    val, test = compute_metrics(labels[vid], vp, thr), compute_metrics(labels[tid], tp, thr)

    shared = {s: int((out / f".stage_{s}").read_text()) for s in ("preprocess_pretrain", "preprocess_prompt", "pretrain")}
    ft = int((r / ".finetune_seconds").read_text())
    mem = [int(l.split()[1]) for l in (out / "gpu_mem_mb.txt").read_text().splitlines() if len(l.split()) == 2 and l.split()[1].isdigit()]
    v = subprocess.run([a.ga_python, "-c", "import torch, transformers, torch_geometric; print(torch.__version__, torch.version.cuda, "
                        "transformers.__version__, torch_geometric.__version__, torch.cuda.get_device_name(0))"],
                       capture_output=True, text=True, env={"CUDA_VISIBLE_DEVICES": str(a.gpu_index), "PATH": "/usr/bin:/bin"}).stdout.split(maxsplit=4)
    tok = out / "token_embedding_bytes.txt"
    metrics = {"method": "graphadapter", "dataset": a.dataset, "seed": a.seed, "threshold": thr, "val": val, "test": test,
               "n_val": len(vid), "n_test": len(tid), "score": "P(class 1) at the best-validation-AUROC fine-tune epoch"}
    manifest = {"method": "GraphAdapter (official zjunet/GraphAdapter @012c8a6c + patches/graphadapter_01_ours_split_scores_single_copy.diff)",
                "base_llm": "meta-llama/Llama-2-13b-hf @5c31dfb6 (frozen, fp16)", "text_cap_tokens": 1024,
                "dataset": a.dataset, "seed": a.seed, "gpu": v[4].strip() if len(v) > 4 else None,
                "torch": v[0] if v else None, "cuda": v[1] if len(v) > 1 else None,
                "transformers": v[2] if len(v) > 2 else None, "torch_geometric": v[3] if len(v) > 3 else None,
                "shared_stage_seconds": shared, "finetune_seconds": ft,
                "gpu_hours": round((sum(shared.values()) / 5 + ft) / 3600, 4),
                "peak_gpu_mem_mb_sampled_dataset": max(mem) if mem else None,
                "token_embedding_dir_bytes": int(tok.read_text().split()[0]) if tok.exists() else None,
                "split_equals_split_json": True, "scored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (r / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (r / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"dataset": a.dataset, "seed": a.seed, "test": test, "thr": thr, "gpu_hours": manifest["gpu_hours"]}))


if __name__ == "__main__":
    main()
