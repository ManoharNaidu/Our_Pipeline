"""Paper-recipe DGP on the three datasets without runs, one job per GPU, resumable.

    nohup python scripts/repro_queue.py > logs/repro/queue.log 2>&1 &

Reddit, Instagram and Amazon Instruments go through embeddings + MDK, sharded node and metapath summaries,
prompts and training. AmazonVideo and YelpChi are not rerun: their stored 5-seed runs in DGP-Reproduce are the results.
A free GPU takes the first ready job in list order. A job that fails is retried twice; its dependants then never start,
and other datasets carry on. Finished jobs leave results/repro/done/<job>; events go to results/repro/status.jsonl.
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT.parent.parent / ".venv" / "bin" / "python")
OUT, LOGS = ROOT / "results" / "repro", ROOT / "logs" / "repro"
(OUT / "done").mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
GPUS = list(range(8))
SEEDS = range(5)
MAX_TRIES = 3
ENV = {"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
CONFIGS = {"amazonvideo": "configs/experiments/dgp_amazon.yaml", "yelpchi": "configs/experiments/dgp_yelp.yaml",
           "instagram": "configs/experiments/flagdata/instagram.yaml", "reddit": "configs/experiments/flagdata/reddit.yaml",
           "amazon_musical": "configs/experiments/flagdata/amazon_musical.yaml"}
NEW = ("instagram", "reddit", "amazon_musical")


def job(name, script, dataset, extra, deps=(), shard=None):
    cmd = [PY, "-W", "ignore", script, "--dataset", dataset, "--config", CONFIGS[dataset], "--device", "cuda:0", *extra]
    return {"name": name, "cmd": cmd, "deps": list(deps), "shard": shard, "tries": 0}


def gen(name, dataset, until, deps=(), shard=None):
    return job(name, "scripts/generate_summaries.py", dataset, ["--until", until], deps, shard)


def build_jobs():
    jobs = []
    for d in NEW:
        node = [f"{d}_node_{i}" for i in range(8)]
        meta = [f"{d}_meta_{i}" for i in range(8)]
        jobs.append(gen(f"{d}_mdk", d, "mdk"))
        jobs += [gen(node[i], d, "node_summaries", [f"{d}_mdk"], f"{i}/8") for i in range(8)]
        jobs += [gen(meta[i], d, "metapath_summaries", node, f"{i}/8") for i in range(8)]
        jobs.append(gen(f"{d}_prompts", d, "prompts", meta))
    for d in NEW:                       # AmazonVideo and YelpChi keep their stored 5-seed runs (owner decision 2026-11-05)
        jobs += [job(f"{d}_train_s{s}", "scripts/train.py", d, ["--experiment", f"repro_{d}", "--seeds", str(s)],
                     [f"{d}_prompts"]) for s in SEEDS]
    return jobs


def event(**fields):
    with open(OUT / "status.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}) + "\n")


def is_done(name):
    return (OUT / "done" / name).exists()


def main():
    jobs = build_jobs()
    running = {}                              # gpu -> (job, process, start time, log file)
    failed = set()
    event(event="queue_start", jobs=len(jobs))
    while True:
        for gpu, (j, proc, start, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            seconds = round(time.time() - start)
            event(event="end", job=j["name"], gpu=gpu, rc=proc.returncode, seconds=seconds)
            del running[gpu]
            if proc.returncode == 0:
                (OUT / "done" / j["name"]).touch()
            elif j["tries"] >= MAX_TRIES:
                failed.add(j["name"])
                event(event="gave_up", job=j["name"])
        active = {r[0]["name"] for r in running.values()}
        ready = [j for j in jobs if not is_done(j["name"]) and j["name"] not in active and j["name"] not in failed
                 and all(is_done(d) for d in j["deps"])]
        for gpu in [g for g in GPUS if g not in running]:
            if not ready:
                break
            j = ready.pop(0)
            j["tries"] += 1
            env = {**os.environ, **ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
            if j["shard"]:
                env["DGP_GEN_SHARD"] = j["shard"]
            log = open(LOGS / f"{j['name']}.log", "a", encoding="utf-8")
            running[gpu] = (j, subprocess.Popen(j["cmd"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT),
                            time.time(), log)
            event(event="start", job=j["name"], gpu=gpu, attempt=j["tries"])
        if not running:
            remaining = [j["name"] for j in jobs if not is_done(j["name"])]
            event(event="queue_end", remaining=len(remaining), failed=sorted(failed))
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
