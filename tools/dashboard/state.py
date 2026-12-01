"""Builds the dashboard state from run outputs. Reads only; it never writes to a run.

Every time estimate here comes from something measured on this run:
  summaries  remaining items / rate over the last 10 minutes
  training   mean time of the arm's finished seeds; before any has finished, the running seed's time per epoch
             times 10 epochs (every DGP+ run does all 10), marked rough
Run with the project's .venv: arms are matched to run folders through our_pipeline.config.config_hash.
"""
import calendar
import glob
import heapq
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from statistics import mean, pstdev

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PIPELINE, "src"))
from our_pipeline.config import config_hash, load_config  # noqa: E402

WORK = os.path.join(PIPELINE, "references", "dgp_reproduce")
RESULTS = os.path.join(PIPELINE, "runs", "results")
REPRO = os.path.join(PIPELINE, "runs", "queue")
LOGS = os.path.join(REPRO, "logs")
CACHE = os.path.join(PIPELINE, "runs", "cache")
PARITY_RAW = os.path.join(PIPELINE, "runs", "parity_results", "raw")
STORED_ROOTS = {"stored": os.path.join(PIPELINE, "..", "DGP-Reproduce", "results", "raw")}

DATASETS = ("amazonvideo", "yelpchi", "instagram", "reddit", "amazon_musical")
ARMS = tuple(f"{dataset}_k{k}" for dataset in DATASETS for k in (2, 1))
R0_PARITY_RUN = "amazonvideo_seed0_b824f57f71"     # the Qwen check; the other folder there is the Gemma one
PARITY_GPU = 7
PARITY_STORED = {"macro_f1": 63.63433249969369, "auroc": 76.21163362108335, "auprc": 33.95845628487386}   # gs_G0 seed 0
PARITY_TOLERANCE = {"macro_f1": 0.92, "auroc": 0.11, "auprc": 0.34}                 # docs/DESIGN.md section 6
METRICS = ("macro_f1", "auroc", "auprc")
GPU_COUNT, MAX_EPOCHS, SEEDS = 8, 10, 5
ERROR_LINE = re.compile(r"\w*Error: .+")
JOB_NAME = re.compile(r"(.+?)_(trim|node|meta|prompts|train)(?:_s?(\d))?$")
STAGES = (("trim", "Trimming", 1), ("node", "Node summaries", 8), ("meta", "Metapath summaries", 8),
          ("prompts", "Prompts", 1), ("train", "Training", SEEDS))
STORES = {"node": ("node_summaries", "node_summary", r"node summaries: (\d+) nodes needed"),
          "meta": ("metapath_summaries", "metapath_summary", r"metapath summaries: (\d+) requests")}

rate_samples: dict = {}                  # (dataset, stage) -> deque of (time, count)
gpu_history = {i: deque(maxlen=60) for i in range(GPU_COUNT)}     # one sample every 10 s
ARM_HASHES: dict = {}


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def read_json(path):
    try:
        return json.loads(read(path) or "{}")
    except ValueError:
        return {}                        # a file still being written


def count_lines(path):
    try:
        with open(path, "rb") as f:
            return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
    except OSError:
        return 0


def epoch_seconds(stamp):
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def events():
    rows = []
    for line in read(os.path.join(REPRO, "status.jsonl")).splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def job_history(rows):
    """job -> {starts, ends, running gpu, seconds run}. A start with no end before the next queue start was stopped."""
    jobs, live = {}, {}
    for row in rows:
        if row.get("event") == "queue_start":
            live = {}
        elif row.get("event") == "start":
            job = jobs.setdefault(row["job"], {"name": row["job"], "attempts": 0, "seconds": 0, "first": None,
                                               "last": None, "failures": 0, "gpu": None, "since": None})
            job["attempts"] += 1
            job["first"] = job["first"] or epoch_seconds(row["t"])
            live[row["gpu"]] = job
            job["gpu"], job["since"] = row["gpu"], epoch_seconds(row["t"])
        elif row.get("event") == "end" and row["job"] in jobs:
            job = jobs[row["job"]]
            job["seconds"] += row["seconds"]
            job["last"] = epoch_seconds(row["t"])
            job["failures"] += 1 if row["rc"] else 0
            job["gpu"], job["since"] = None, None
            live.pop(row["gpu"], None)
    for job in jobs.values():
        if job["gpu"] is not None and live.get(job["gpu"]) is not job:
            job["gpu"], job["since"] = None, None
    return jobs


def arm_parts(arm):
    dataset, k = arm.rsplit("_k", 1)
    return dataset, int(k)


def arm_hash(arm):
    """The hash in this arm's run folders. Cached, since the config files do not change during a run."""
    if arm not in ARM_HASHES:
        ARM_HASHES[arm] = config_hash(load_config(os.path.join(PIPELINE, "configs", "dgp_plus", f"{arm}.yaml")))
    return ARM_HASHES[arm]


def store_count(arm, stage):
    """Lines in this arm's Gemma store. K = 1 and K = 2 share node summaries; metapath stores are tied to the K of a trim."""
    folder = STORES[stage][0]
    dataset, k = arm_parts(arm)
    best = 0
    for meta in glob.glob(os.path.join(CACHE, folder, "*", "metadata.json")):
        data = read_json(meta)
        if data.get("dataset") != dataset or "gemma" not in str(data.get("model", "")).lower():
            continue
        if stage == "meta" and read_json(os.path.join(CACHE, "trims", data.get("trims", ""), "metadata.json")).get("K") != k:
            continue
        best = max(best, count_lines(os.path.join(os.path.dirname(meta), "summaries.jsonl")))
    return best


def store_total(dataset, stage):
    prefix = "node" if stage == "node" else "meta"
    for path in sorted(glob.glob(os.path.join(LOGS, f"{dataset}_{prefix}_*.log"))):
        found = re.search(STORES[stage][2], read(path))
        if found:
            return int(found.group(1))
    return None


def sample_rates():
    """Add one summary count per running dataset stage, so rates exist even with no browser open."""
    now = time.time()
    for arm in ARMS:
        for stage in STORES:
            samples = rate_samples.setdefault((arm, stage), deque(maxlen=60))
            samples.append((now, store_count(arm, stage)))


def rate_per_second(dataset, stage):
    samples = rate_samples.get((dataset, stage))
    if not samples or len(samples) < 3:
        return None
    start, end = samples[0], samples[-1]
    return (end[1] - start[1]) / (end[0] - start[0]) if end[1] > start[1] else None


def gpus(jobs):
    query = "index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    on_gpu = {j["gpu"]: j["name"] for j in jobs.values() if j["gpu"] is not None}
    if gemma_parity_folder() and not os.path.exists(os.path.join(gemma_parity_folder(), "metrics.json")):
        on_gpu[PARITY_GPU] = "Gemma classifier parity"
    rows = []
    for line in out.strip().splitlines():
        i, util, used, total, temp, power = (x.strip() for x in line.split(","))
        rows.append({"gpu": int(i), "util": int(util), "used_gb": int(used) / 1024, "total_gb": int(total) / 1024,
                     "temp": int(temp), "watts": float(power), "job": on_gpu.get(int(i)),
                     "history": list(gpu_history[int(i)])})
    return rows


def sample_gpus():
    for row in gpus({}):
        gpu_history[row["gpu"]].append(row["util"])


def gemma_parity_folder():
    found = [f for f in glob.glob(os.path.join(PARITY_RAW, "amazonvideo_seed0_*")) if os.path.basename(f) != R0_PARITY_RUN]
    return found[0] if found else None


def parity_state():
    """Live state of the check that unlocks DGP+ training."""
    folder = gemma_parity_folder()
    out = {"stored": PARITY_STORED, "tolerance": PARITY_TOLERANCE, "state": "queued", "epochs": 0, "result": None,
           "gaps": None, "passed": None}
    if not folder:
        return out
    log = os.path.join(folder, "training_log.jsonl")
    out["state"], out["epochs"] = "running", count_lines(log)
    test = read_json(os.path.join(folder, "metrics.json")).get("test")
    if test:
        gaps = {m: abs(test[m] - PARITY_STORED[m]) for m in METRICS}
        out.update(state="done", result={m: test[m] for m in METRICS}, gaps=gaps,
                   passed=all(gaps[m] <= PARITY_TOLERANCE[m] for m in METRICS))
    return out


def seed_runs(arm):
    """Finished seeds from metrics.json and run_manifest.json."""
    runs = []
    dataset, _ = arm_parts(arm)
    for folder in sorted(glob.glob(os.path.join(RESULTS, "raw", f"{dataset}_seed*_{arm_hash(arm)}"))):
        metrics = read_json(os.path.join(folder, "metrics.json"))
        if "test" not in metrics:
            continue
        manifest = read_json(os.path.join(folder, "run_manifest.json"))
        runs.append({"seed": metrics["seed"], "best_epoch": metrics["best_epoch"],
                     "epochs": count_lines(os.path.join(folder, "training_log.jsonl")),
                     "threshold": metrics["test"].get("threshold"), "runtime_s": manifest.get("runtime_seconds"),
                     "gpu_peak_gb": manifest.get("peak_memory", {}).get("gpu_peak_gb"),
                     "prompt_tokens": manifest.get("prompt_tokens", {}).get("mean"),
                     **{m: metrics["test"][m] for m in METRICS}})
    return runs


def summarise(runs):
    if not runs:
        return None
    return {m: {"mean": mean(r[m] for r in runs), "std": pstdev([r[m] for r in runs])} for m in METRICS}


def stored_result(pattern, root):
    runs = []
    for path in glob.glob(os.path.join(STORED_ROOTS[root], pattern, "metrics.json")):
        test = read_json(path).get("test")
        if test:
            runs.append({m: test[m] for m in METRICS})
    return summarise(runs), len(runs)


def training_detail(job):
    """Live view of one running seed: per-epoch curves and the epoch auroc_es3 holds so far. All 10 epochs always run."""
    found = JOB_NAME.match(job["name"])
    arm, seed = found[1], found[3]
    logs = glob.glob(os.path.join(RESULTS, "raw", f"{arm_parts(arm)[0]}_seed{seed}_{arm_hash(arm)}", "training_log.jsonl"))
    epochs = []
    if logs:
        for line in read(logs[0]).splitlines():
            try:
                epochs.append(json.loads(line))
            except ValueError:
                pass
    elapsed = time.time() - job["since"]
    best = None
    for i, epoch in enumerate(epochs):                      # auroc_es3: stops looking after 3 epochs without a new best
        if best is None or epoch["val_auroc"] > epochs[best]["val_auroc"]:
            best = i
        elif i - best >= 3:
            break
    stale = len(epochs) - 1 - best if epochs else 0
    per_epoch = elapsed / len(epochs) if epochs else None
    return {"dataset": arm, "seed": int(seed), "gpu": job["gpu"], "elapsed_s": elapsed, "attempts": job["attempts"],
            "epoch": len(epochs), "best_epoch": best + 1 if epochs else None, "stale_epochs": stale,
            "per_epoch_s": per_epoch, "epochs_left": MAX_EPOCHS - len(epochs),
            "val_loss": [e["val_loss"] for e in epochs], "val_auroc": [e["val_auroc"] for e in epochs],
            "val_auprc": [e["val_auprc"] for e in epochs]}


def expected_seed_seconds(dataset, jobs, details, all_runs):
    """(seconds per seed, basis). Basis is "measured" from finished seeds, "rough" from a running seed, else None."""
    done = [j["seconds"] for n, j in jobs.items() if n.startswith(f"{dataset}_train_") and j["last"] and not j["failures"]
            and j["gpu"] is None]
    if done:
        return mean(done), "measured"
    rates = [d["per_epoch_s"] for d in details if d["dataset"] == dataset and d["per_epoch_s"]]
    if rates:
        return mean(rates) * MAX_EPOCHS, "rough"
    return None, None


def dataset_stages(dataset, jobs, done_jobs, details, all_runs):
    """Stage rows for one dataset, each with progress, elapsed time and an estimate of GPU-seconds still to do."""
    rows, remaining_gpu_s, unknown = [], 0.0, False
    for key, title, count in STAGES:
        names = [f"{dataset}_{key}"] if count == 1 else \
            [f"{dataset}_{key}_{'s' if key == 'train' else ''}{i}" for i in range(count)]
        finished = sum(n in done_jobs for n in names)
        seen = [jobs[n] for n in names if n in jobs]
        running = sum(1 for j in seen if j["gpu"] is not None)
        started = min((j["first"] for j in seen), default=None)
        ended = max((j["last"] or 0 for j in seen), default=0)
        state = "done" if finished == count else "running" if running else "queued" if not seen else "waiting"
        row = {"key": key, "name": title, "state": state, "finished": finished, "count": count, "running": running,
               "elapsed_s": (ended if state == "done" else time.time()) - started if started else None,
               "gpu_s": sum(j["seconds"] for j in seen), "items": None, "items_total": None, "rate_per_min": None,
               "eta_s": None, "basis": None}
        if key in STORES:
            total, have = store_total(dataset, key), store_count(dataset, key)
            rate = rate_per_second(dataset, key)
            row.update(items=min(have, total) if total else have, items_total=total,
                       rate_per_min=rate * 60 if rate and state == "running" else None)
            if state != "done":
                if total and rate:
                    row.update(eta_s=max(total - have, 0) / rate, basis="measured")
                    remaining_gpu_s += row["eta_s"] * max(running, 1)
                else:
                    unknown = True
        elif key == "train" and state != "done":
            per_seed, basis = expected_seed_seconds(dataset, jobs, details, all_runs)
            if per_seed:
                active = [max(per_seed - (time.time() - jobs[n]["since"]), 0) for n in names
                          if n in jobs and jobs[n]["gpu"] is not None]
                waiting = [per_seed] * (count - finished - len(active))
                # A waiting seed needs a free GPU first, so it starts when the soonest running seed ends.
                eta = (min(active, default=0) + per_seed) if waiting else max(active, default=0)
                row.update(gpu_left_s=sum(active) + sum(waiting), eta_s=eta, basis=basis, active_s=active, waiting_s=waiting)
            else:
                unknown = True
        rows.append(row)
    return rows, remaining_gpu_s, unknown


def finish_after(active: list[float], waiting: list[float]) -> float:
    """Seconds until the last job ends, giving each waiting job the next GPU to come free."""
    free = sorted(active) + [0.0] * max(GPU_COUNT - len(active), 0)
    heapq.heapify(free)
    for seconds in waiting:
        heapq.heapreplace(free, free[0] + seconds)
    return max(free, default=0.0)


def failures(jobs, done_jobs, rows):
    gave_up = {r["job"] for r in rows if r.get("event") == "gave_up"}
    out = []
    for name, job in sorted(jobs.items()):
        if not job["failures"]:
            continue
        reasons = ERROR_LINE.findall(read(os.path.join(LOGS, f"{name}.log")))
        out.append({"job": name, "failures": job["failures"], "reason": reasons[-1][:140] if reasons else "not found in log",
                    "state": "recovered" if name in done_jobs else "gave up" if name in gave_up else "retrying"})
    return out


def activity(rows):
    feed = []
    for row in rows[-200:]:
        kind = row.get("event")
        if kind == "start" and row.get("attempt", 1) > 1:
            text = f"{row['job']} retry {row['attempt']} on GPU {row['gpu']}"
        elif kind == "end" and row["rc"]:
            text = f"{row['job']} failed after {row['seconds']} s"
        elif kind == "end":
            text = f"{row['job']} finished in {row['seconds']} s on GPU {row['gpu']}"
        elif kind == "gave_up":
            text = f"{row['job']} gave up"
        elif kind == "queue_start":
            text = "Queue started"
        elif kind == "queue_end":
            text = f"Queue ended, {row.get('unfinished', row.get('remaining'))} jobs left for later"
        else:
            continue
        feed.append({"t": row["t"][11:19], "text": text, "bad": kind in ("gave_up",) or (kind == "end" and row["rc"] != 0)})
    return feed[-12:][::-1]


def snapshot():
    rows = events()
    jobs = job_history(rows)
    done_jobs = {os.path.basename(p) for p in glob.glob(os.path.join(REPRO, "done", "*"))}
    now = time.time()
    references = read_json(os.path.join(HERE, "references.json"))
    all_runs = {arm: seed_runs(arm) for arm in ARMS}
    details = [training_detail(j) for j in jobs.values() if j["gpu"] is not None and "_train_" in j["name"]]

    def title(arm):
        dataset, k = arm_parts(arm)
        return f"{references[dataset]['title']}, K = {k}"

    pipelines, gpu_left, unknown, active, waiting = [], 0.0, False, [], []
    for arm in ARMS:
        stages, left, missing = dataset_stages(arm, jobs, done_jobs, details, all_runs)
        gpu_left += left
        unknown = unknown or missing
        active += [s for row in stages for s in row.get("active_s", [])]
        waiting += [s for row in stages for s in row.get("waiting_s", [])]
        pipelines.append({"key": arm, "name": title(arm), "stages": stages, "seeds": len(all_runs[arm])})

    results = []
    for dataset in DATASETS:
        ref = references[dataset]
        shared = {"name": ref["title"]}
        result, seeds = stored_result(ref["stored"], ref["stored_in"])
        results.append({**shared, "key": dataset, "arm": "DGP reproduced", "seeds": seeds, "result": result,
                        "reference": None, "prompt_tokens": ref["prompt_tokens"]})
        reproduced = {metric: value["mean"] for metric, value in result.items()} if result else None
        for k in (2, 1):
            runs = all_runs[f"{dataset}_k{k}"]
            results.append({**shared, "key": f"{dataset}_k{k}", "arm": f"DGP+ K = {k}", "seeds": len(runs),
                            "result": summarise(runs), "reference": reproduced, "prompt_tokens": runs[0]["prompt_tokens"] if runs else None})

    starts = [epoch_seconds(r["t"]) for r in rows if r.get("event") == "queue_start"]
    ended = bool(rows) and rows[-1].get("event") == "queue_end"
    last_time = epoch_seconds(rows[-1]["t"]) if rows else now
    gpu_rows = gpus(jobs)
    open_failures = [f for f in failures(jobs, done_jobs, rows)]
    gpu_seconds = sum(j["seconds"] for j in jobs.values()) + sum(now - j["since"] for j in jobs.values() if j["gpu"] is not None)
    gpu_left += sum(active) + sum(waiting)
    eta = None if unknown or ended else finish_after(active, waiting)
    total_jobs = len(ARMS) * 23     # trim + 8 + 8 + prompts + 5 seeds
    done_new = len(done_jobs)
    disk = shutil.disk_usage(WORK)
    return {"now": time.strftime("%H:%M:%S UTC", time.gmtime(now)),
            "overview": {"started": bool(rows), "ended": ended, "elapsed_s": ((last_time if ended else now) - starts[0]) if starts else 0,
                         "eta_s": eta, "eta_partial": (gpu_left / GPU_COUNT) if unknown and gpu_left else None,
                         "finish_at": time.strftime("%H:%M UTC", time.gmtime(now + eta)) if eta is not None else None,
                         "jobs_done": done_new, "jobs_total": total_jobs,
                         "seeds_done": sum(len(r) for r in all_runs.values()), "seeds_total": SEEDS * len(ARMS),
                         "gpu_hours": gpu_seconds / 3600, "gpus_busy": sum(1 for g in gpu_rows if g["job"]),
                         "mean_util": mean(g["util"] for g in gpu_rows) if gpu_rows else None,
                         "disk_free_tb": disk.free / 1e12},
            "pipelines": pipelines, "training": sorted(details, key=lambda d: d["gpu"]), "gpus": gpu_rows,
            "results": results, "seeds": all_runs, "parity": parity_state(), "failures": open_failures,
            "activity": activity(rows), "plan": read_json(os.path.join(HERE, "plan.json")).get("items", [])}


def start_sampler():
    def loop():
        while True:
            try:
                sample_rates()
                sample_gpus()
            except Exception as error:   # the dashboard must outlive a half-written file
                print("sampler:", error, flush=True)
            time.sleep(10)
    threading.Thread(target=loop, daemon=True).start()
