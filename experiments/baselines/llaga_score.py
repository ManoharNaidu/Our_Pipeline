"""Score one LLaGA run with our_pipeline.evaluate (graph-LLM extras).

P(yes) = softmax over LLaGA's [yes, no] next-token logits (eval_pretrain_logit.py). Asserts the scored ids equal
split.json; the threshold is chosen on validation only; test labels are read only here. Writes metrics.json and
run_manifest.json (GPU, torch/CUDA, runtimes, peak GPU memory).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from our_pipeline.evaluate import compute_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[2]


def load_answers(path: Path):
    ids, p, bad = [], [], 0
    for line in open(path):
        r = json.loads(line)
        y, n = r["logit"]
        if y == 0 and n == 0:          # eval_pretrain_logit.py writes 0/0 when the forward pass raised
            bad += 1
        m = max(y, n)
        p.append(float(np.exp(y - m) / (np.exp(y - m) + np.exp(n - m))))
        ids.append(int(r["question_id"]))
    return ids, np.array(p), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-seconds", type=float, required=True)
    ap.add_argument("--eval-seconds", type=float, required=True)
    ap.add_argument("--gpu-index", type=int, required=True)
    ap.add_argument("--llaga-python", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    src = ROOT / "data/processed" / a.dataset
    split = json.load(open(src / "split.json"))
    labels = np.load(src / "labels.npy")

    vid, vp, vbad = load_answers(out / "answers_val.jsonl")
    tid, tp, tbad = load_answers(out / "answers_test.jsonl")
    assert vid == [int(i) for i in split["val"]], "val ids differ from split.json"
    assert tid == [int(i) for i in split["test"]], "test ids differ from split.json"
    assert vbad == 0 and tbad == 0, f"forward-pass errors: val {vbad}, test {tbad}"

    thr = select_threshold(labels[vid], vp)                     # validation only
    val = compute_metrics(labels[vid], vp, thr)
    test = compute_metrics(labels[tid], tp, thr)                # test labels read only here
    np.save(out / "scores_val.npy", vp)
    np.save(out / "scores_test.npy", tp)

    mem = [int(x) for x in (out / "gpu_mem_mb.txt").read_text().split() if x.strip().isdigit()]
    versions = subprocess.run([a.llaga_python, "-c", "import torch, transformers, flash_attn; print(torch.__version__, "
                               "torch.version.cuda, transformers.__version__, flash_attn.__version__, "
                               "torch.cuda.get_device_name(0))"], capture_output=True, text=True,
                              env={"CUDA_VISIBLE_DEVICES": str(a.gpu_index), "PATH": "/usr/bin:/bin"}).stdout.split(maxsplit=4)
    metrics = {"method": "llaga", "dataset": a.dataset, "seed": a.seed, "threshold": thr, "val": val, "test": test,
               "n_val": len(vid), "n_test": len(tid), "score": "softmax([yes, no] next-token logits)[yes]"}
    manifest = {"method": "LLaGA (official VITA-Group/LLaGA @288240f1 + patches/llaga_01_ours_datasets_nc_logit.diff)",
                "base_llm": "lmsys/vicuna-7b-v1.5-16k @c8df3ca4 (frozen)", "node_features": "DeBERTaV3 (pipeline cache)",
                "dataset": a.dataset, "seed": a.seed, "gpu": versions[4].strip() if len(versions) > 4 else None,
                "torch": versions[0] if versions else None, "cuda": versions[1] if len(versions) > 1 else None,
                "transformers": versions[2] if len(versions) > 2 else None,
                "flash_attn": versions[3] if len(versions) > 3 else None,
                "train_seconds": a.train_seconds, "eval_seconds": a.eval_seconds,
                "gpu_hours": round((a.train_seconds + a.eval_seconds) / 3600, 4),
                "peak_gpu_mem_mb_sampled": max(mem) if mem else None, "split_equals_split_json": True,
                "scored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"dataset": a.dataset, "seed": a.seed, "test": test, "thr": thr,
                      "gpu_hours": manifest["gpu_hours"], "peak_mb": manifest["peak_gpu_mem_mb_sampled"]}))


if __name__ == "__main__":
    main()
