"""Read-only progress dashboard for the Exp1 extension (GNN swap on YelpChi and AmazonVideo, 2026-11-19).

    .venv/bin/python experiments/gnn/dashboard_ext.py [--host 127.0.0.1] [--port 17100] [--arms 'yelpchi_*,amazonvideo_*']

Serves `/` (a page that refreshes itself every 10 s) and `/api/state` (JSON). It never writes anything: cache keys are
recomputed here with the same formula as our_pipeline.text.cache.artifact_dir instead of calling it (that call creates
folders). Progress is exact: an arm's node-summary progress is |store keys ∩ nodes its trims use|, and its metapath
progress is |store keys ∩ the metapath keys its trims request|, so summaries shared with earlier arms count as done.
Sources: experiments/gnn/runs/queue/{status.jsonl,done/,logs/}, runs/cache/, experiments/gnn/runs/{embeddings,results}/,
runs/dgp_reference/raw/ (DGP reproduced, the reference for Δ), references/hf/FLAG-Reproduce/ (FLAG reproduced, context),
experiments/gnn/runs/compare/baselines*.json (paired tests against DGP, written by compare_baselines.py) and nvidia-smi.
Arms are compared only with the published-method baselines DGP and FLAG, never with our own earlier pipeline runs
(decisions X11, X12). Instagram/Reddit arms (finished 2026-11-15) are shown from runs/compare/earlier_arms.json.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import threading
import time
from collections import deque
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

from our_pipeline.config import config_hash, load_config  # noqa: E402
from our_pipeline.graph.data import load_split  # noqa: E402
from our_pipeline.graph.trimming import enumerate_metapaths, load_trim, metapath_name  # noqa: E402
from our_pipeline.pipeline import _template_hash  # noqa: E402
from our_pipeline.text.prompt import prompt_version  # noqa: E402
from our_pipeline.text.summarise import in_shard, metapath_key  # noqa: E402
import compare_baselines as cb  # noqa: E402  (same folder; DGP run globs and FLAG aggregation)

QUEUE = ROOT / "experiments/gnn/runs/queue"
CONFIGS = ROOT / "experiments/gnn/configs"
EMB = ROOT / "experiments/gnn/runs/embeddings"
METRICS = ("macro_f1", "auroc", "auprc")
SHARDS = 8
FAMILY_LABEL = {"pmp_cat": "PMP · cat", "pmp_merge": "PMP · merge", "bwgnn": "BWGNN · merge"}


def key_of(metadata: dict) -> str:
    """The cache folder name, as our_pipeline.text.cache.artifact_dir computes it (without creating anything)."""
    return hashlib.sha1(json.dumps(metadata, sort_keys=True, default=str).encode()).hexdigest()[:16]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class StoreReader:
    """Keys of an append-only JSONL store, read incrementally (only complete lines)."""

    def __init__(self):
        self.files: dict[Path, tuple[int, set]] = {}

    def keys(self, path: Path) -> set:
        offset, keys = self.files.get(path, (0, set()))
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return keys
        if size > offset:
            with open(path, "rb") as f:
                f.seek(offset)
                chunk = f.read(size - offset)
            end = chunk.rfind(b"\n") + 1
            for line in chunk[:end].splitlines():
                try:
                    keys.add(json.loads(line)["key"])
                except Exception:
                    pass
            offset += end
        self.files[path] = (offset, keys)
        return keys


class Arm:
    """One experiment config: its cache keys and, once its trims exist, the exact work it needs."""

    def __init__(self, path: Path):
        self.path, self.name = path, path.stem
        self.cfg = load_config(path)
        self.dataset = self.cfg["dataset"]["name"]
        self.hash = config_hash(self.cfg)
        stem = self.name[len(self.dataset) + 1:]
        self.numeric = stem.endswith("_num")
        self.family = stem[:-4] if self.numeric else stem
        emb_dir = Path(self.cfg["method"]["selection_embeddings"]).parent
        self.gnn = read_json(emb_dir / "manifest.json") or {}
        self.depth = self.gnn.get("layers")
        method, writer = self.cfg["method"], self.cfg["summarizer"]
        split = load_split(Path(self.cfg["paths"]["data"]) / self.dataset)
        self.targets = [int(v) for v in split.targets()]
        emb_sha = hashlib.sha256(Path(method["selection_embeddings"]).read_bytes()).hexdigest()[:16]
        trim_meta = {"dataset": self.dataset, "split_seed": split.seed, "K": method["K"], "M": method["M"],
                     "targets": hashlib.sha1(np.sort(split.targets()).astype(np.int64).tobytes()).hexdigest()[:16],
                     "embedder": self.cfg["embedder"].get("model_id", "hashing"),
                     "selection": method["selection"], "selection_embeddings_sha": emb_sha}
        self.trim_dir = Path(self.cfg["paths"]["cache"]) / "trims" / key_of(trim_meta)
        base = {"dataset": self.dataset, "model": writer.get("model_id", "mock"), "revision": writer.get("revision"),
                "prompt_version": prompt_version()}
        node_meta = {**base, "template": _template_hash("node_summary"), "budget": method["B_node"]}
        if writer.get("max_source_tokens"):
            node_meta["max_source_tokens"] = writer["max_source_tokens"]
        node_key = key_of(node_meta)
        self.node_store = Path(self.cfg["paths"]["cache"]) / "node_summaries" / node_key / "summaries.jsonl"
        meta_meta = {**base, "template": _template_hash("metapath_summary"), "budget": method["B_meta"],
                     "node_store": node_key, "trims": self.trim_dir.name}
        self.meta_store = Path(self.cfg["paths"]["cache"]) / "metapath_summaries" / key_of(meta_meta) / "summaries.jsonl"
        self.metapaths = [metapath_name(p) for p in enumerate_metapaths(self.cfg["dataset"]["relations"], method["K"])]
        self.results = Path(self.cfg["paths"]["results"]) / "raw"
        self.seeds = list(self.cfg["seeds"])
        self.node_keys: set | None = None
        self.meta_keys: set | None = None

    def load_needs(self) -> None:
        """Once every trim file exists: the node ids and metapath keys this arm's summaries need."""
        if self.node_keys is not None or not all((self.trim_dir / f"{m}.npz").exists() for m in self.metapaths):
            return
        used, requests = set(), set()
        for name in self.metapaths:
            trim = load_trim(self.trim_dir / f"{name}.npz")
            for found in trim.values():
                used.update(str(int(u)) for u in found)
            for v in self.targets:
                found = [int(u) for u in trim[v]]
                if found:
                    requests.add(metapath_key(v, name, found))
        self.node_keys, self.meta_keys = used, requests


def gpu_rows() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                              "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            rows.append({"index": int(p[0]), "name": p[1], "util": float(p[2]), "mem_used": float(p[3]),
                         "mem_total": float(p[4]), "temp": float(p[5]), "power": float(p[6])})
        except Exception:
            continue
    return rows


def queue_events() -> dict:
    """The latest queue session from status.jsonl: running jobs, attempts, failures, recent events."""
    lines = []
    try:
        lines = (QUEUE / "status.jsonl").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        pass
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except Exception:
            pass
    last_start = max((i for i, e in enumerate(events) if e.get("event") == "queue_start"), default=None)
    session = events[last_start:] if last_start is not None else []
    running, ended, failed, first_start, ended_at = {}, {}, set(), None, None
    for e in session:
        ev = e.get("event")
        if ev == "queue_start":
            first_start = e["t"]
        elif ev == "start":
            running[e["job"]] = e
        elif ev == "end":
            running.pop(e["job"], None)
            ended[e["job"]] = e
        elif ev == "gave_up":
            failed.add(e["job"])
        elif ev == "queue_end":
            ended_at = e["t"]
    durations: dict[tuple, list] = {}               # (dataset, job kind) -> seconds of successful runs, all sessions
    for e in events:
        if e.get("event") == "end" and e.get("rc") == 0 and e.get("seconds"):
            durations.setdefault(job_kind(e["job"]), []).append(float(e["seconds"]))
    alive = subprocess.run(["pgrep", "-f", "scripts/run_queue.py"], capture_output=True).returncode == 0
    return {"alive": alive, "started": first_start, "ended": ended_at, "total": session[0].get("jobs") if session else 0,
            "running": running if alive else {}, "ended_jobs": ended, "durations": durations, "failed": sorted(failed),
            "recent": [e for e in session if e.get("event") in ("start", "end", "gave_up", "queue_end")][-14:][::-1]}


def job_kind(job: str) -> tuple[str, str]:
    """'yelpchi_pmp_cat_meta_3' -> ('yelpchi', 'meta'); 'x_train_s2' -> (dataset, 'train')."""
    parts = job.split("_")
    while parts and (parts[-1].isdigit() or (parts[-1][:1] == "s" and parts[-1][1:].isdigit())):
        parts.pop()
    return parts[0], parts[-1]


# Fallback seconds per job kind before the queue has finished one (A100-80GB, from the Instagram/Reddit runs)
DEFAULT_SECONDS = {"trim": 20, "node": 300, "meta": 450, "prompts": 30, "train": 4800}


def forecast(arm_jobs: list[tuple[str, list[list[str]]]], q: dict, n_gpus: int, now: float, seed_epochs: dict) -> dict:
    """Simulate the rest of the queue: every GPU takes the next ready job when it frees up.

    arm_jobs: per arm, its stages in order (trim, node shards, meta shards, prompts, train seeds); a stage may start
    only when the previous stage of the same arm has finished. A job's length is the mean of finished jobs of the same
    dataset and kind; a running job keeps its elapsed time (training uses its epoch pace once past the mean).
    Returns per-job and per-arm finish times and the queue ETA.
    """
    def est(job):
        d = q["durations"].get(job_kind(job))
        return sum(d) / len(d) if d else DEFAULT_SECONDS.get(job_kind(job)[1], 600)

    free = []                                       # per GPU: time it becomes free
    finish: dict[str, float] = {}
    left_work = 0.0                                 # GPU-seconds still to run
    for job, e in q["running"].items():
        elapsed = iso_age(e["t"]) or 0.0
        left = est(job) - elapsed
        if left < 60:                               # running longer than usual
            ep = seed_epochs.get(job)
            left = (elapsed / ep) if ep else 0.1 * est(job)   # about one more epoch, or a tenth of the usual length
        finish[job] = now + max(left, 30)
        left_work += max(left, 30)
        free.append(finish[job])
    free += [now] * max(0, n_gpus - len(free))
    pending = []                                    # (arm index, stage index, job)
    for ai, (_, stages) in enumerate(arm_jobs):
        for si, stage in enumerate(stages):
            pending += [(ai, si, j) for j in stage if not done(j) and j not in finish and j not in q["failed"]]

    def stage_end(ai, si):                          # when stage si of arm ai is complete (inf if it has unscheduled jobs)
        jobs = arm_jobs[ai][1][si]
        ends = [finish.get(j, now if done(j) or j in q["failed"] else float("inf")) for j in jobs]
        return max(ends, default=now)

    while pending:
        g = min(range(len(free)), key=lambda i: free[i])
        t = free[g]
        ready = [(max(t, stage_end(ai, si - 1) if si else t), k) for k, (ai, si, j) in enumerate(pending)
                 if si == 0 or stage_end(ai, si - 1) < float("inf")]
        if not ready:
            break
        start, k = min(ready)                       # earliest-startable job, queue order on ties
        ai, si, j = pending.pop(k)
        finish[j] = start + est(j)
        left_work += est(j)
        free[g] = finish[j]
    arm_end = {}
    for name, stages in arm_jobs:
        ends = [finish[j] for st in stages for j in st if j in finish]
        arm_end[name] = max(ends) if ends else None
    all_end = max(finish.values()) if finish else None
    return {"job_end": finish, "arm_end": arm_end, "eta_s": (all_end - now) if all_end else None,
            "eta_at": datetime.fromtimestamp(all_end, UTC).strftime("%Y-%m-%d %H:%M UTC") if all_end else None,
            "gpu_hours_left": left_work / 3600}


def done(job: str) -> bool:
    return (QUEUE / "done" / job).exists()


def iso_age(t: str | None) -> float | None:
    if not t:
        return None
    return time.time() - datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()


def seed_metrics(results: Path, dataset: str, h: str, seeds) -> dict:
    out = {}
    for s in seeds:
        m = read_json(results / f"{dataset}_seed{s}_{h}" / "metrics.json")
        if m:
            out[s] = {k: m["test"][k] for k in METRICS}
    return out


def dgp_seed_metrics(dataset: str) -> dict:
    out = {}
    for run_dir in sorted((ROOT / "runs/dgp_reference/raw").glob(cb.DGP_RUNS[dataset])):
        m = read_json(run_dir / "metrics.json")
        if m:
            out[int(m["seed"])] = {k: m["test"][k] for k in METRICS}
    return out


def dgp_tests_file() -> str | None:
    files = sorted((ROOT / "experiments/gnn/runs/compare").glob("baselines*.json"), key=lambda p: p.stat().st_mtime)
    return str(files[-1].relative_to(ROOT)) if files else None


def dgp_tests() -> dict:
    """Arm config stem -> paired tests against DGP reproduced, from the newest compare_baselines.py JSON."""
    f = dgp_tests_file()
    data = read_json(ROOT / f) if f else None
    out = {}
    for d in (data or {}).values():
        for r in d.get("dgp_tests", []):
            if "config" not in r:
                continue
            e = out.setdefault(Path(r["config"]).stem, {"n": len(r["seeds"]), "metrics": {}})
            e["metrics"][r["metric"]] = {k: r[k] for k in ("delta", "better", "ci95", "p", "holm")}
    return out


def mean_std(values: list[float]) -> list[float] | None:
    return [float(np.mean(values)), float(np.std(values))] if values else None


class State:
    def __init__(self, patterns: list[str]):
        files = sorted(p for p in CONFIGS.glob("*.yaml") if not p.name.startswith("_")
                       and any(fnmatch.fnmatch(p.stem, pat) for pat in patterns))
        self.arms = [Arm(p) for p in files]
        self.stores = StoreReader()
        self.history: dict[str, deque] = {}          # arm stage -> (time, done) samples, for rates
        self.gpu_hist: dict[int, deque] = {}       # GPU index -> (time, util %, has a queue job) samples
        self.gpu_free_since: dict[int, float] = {}  # GPU index -> time it was first seen without a queue job
        self.lock = threading.Lock()
        self.cache, self.cache_t = None, 0.0
        self.reference = {}                          # DGP reproduced, per seed (X10, X11)
        self.flag = {}                               # FLAG reproduced, 7-GNN summaries (context only)
        flag = cb.load_flag(cb.ROOT / "references/hf/FLAG-Reproduce/results")
        self.earlier = (read_json(ROOT / "experiments/gnn/runs/compare/earlier_arms.json") or {}).get("arms", [])
        self.datasets = sorted({a.dataset for a in self.arms})
        for ds in self.datasets + sorted({e["dataset"] for e in self.earlier} - set(self.datasets)):
            self.reference[ds] = dgp_seed_metrics(ds)
            rows = []
            for label, variant, sampler in cb.FLAG_ROWS:
                cell = flag.get((cb.FLAG_DATASET.get(ds), variant, sampler))
                if cell:
                    sm = cb.flag_summary(cell)
                    rows.append({"label": label, "auroc": sm["auroc"], "macro_f1": sm["macro_f1"],
                                 "best": sm["best_auroc"][:2], "backbones": sm["backbones"]})
            best = cb.flag_best(flag, cb.FLAG_DATASET.get(ds)) if cb.FLAG_DATASET.get(ds) else None
            self.flag[ds] = {"same_graph": cb.FLAG_SAME_GRAPH.get(ds), "rows": rows, "best": best}

    def rate(self, key: str, value: int) -> float | None:
        h = self.history.setdefault(key, deque(maxlen=200))
        now = time.time()
        h.append((now, value))
        old = [x for x in h if now - x[0] <= 900]                  # last 15 minutes
        if len(old) < 2 or old[-1][0] - old[0][0] < 30:
            return None
        return (old[-1][1] - old[0][1]) / (old[-1][0] - old[0][0])

    def stage(self, arm: Arm, kind: str, keys: set | None, store: Path, q: dict) -> dict:
        jobs = [f"{arm.name}_{kind}_{i}" for i in range(SHARDS)]
        shards_done = sum(done(j) for j in jobs)
        running = [j for j in jobs if j in q["running"]]
        out = {"shards_done": shards_done, "shards": SHARDS, "running": len(running)}
        if keys is not None:
            have = keys & self.stores.keys(store)
            out.update(done=len(have), needed=len(keys))
            r = self.rate(f"{arm.name}:{kind}", len(have)) if running else None
            out["per_min"] = r * 60 if r else None
            out["eta_s"] = (len(keys) - len(have)) / r if r and r > 0 else None
        if shards_done == SHARDS:
            out["state"] = "done"
        elif running:
            out["state"] = "running"
        elif any(j in q["failed"] for j in jobs):
            out["state"] = "failed"
        else:
            out["state"] = "waiting"
        return out

    def build(self) -> dict:
        q = queue_events()
        arms, totals = [], {"jobs": 0, "done": 0}
        arm_jobs, seed_epochs = [], {}
        for arm in self.arms:
            arm.load_needs()
            job_names = ([f"{arm.name}_trim"] + [f"{arm.name}_{k}_{i}" for k in ("node", "meta") for i in range(SHARDS)]
                         + [f"{arm.name}_prompts"] + [f"{arm.name}_train_s{s}" for s in arm.seeds])
            totals["jobs"] += len(job_names)
            arm_jobs.append((arm.name, [[f"{arm.name}_trim"]]
                             + [[f"{arm.name}_{k}_{i}" for i in range(SHARDS)] for k in ("node", "meta")]
                             + [[f"{arm.name}_prompts"], [f"{arm.name}_train_s{x}" for x in arm.seeds]]))
            totals["done"] += sum(done(j) for j in job_names)

            def simple(job):
                return ("done" if done(job) else "running" if job in q["running"] else
                        "failed" if job in q["failed"] else "waiting")
            seeds = []
            for s in arm.seeds:
                job = f"{arm.name}_train_s{s}"
                run_dir = arm.results / f"{arm.dataset}_seed{s}_{arm.hash}"
                log = []
                try:
                    log = [json.loads(x) for x in (run_dir / "training_log.jsonl").read_text().splitlines() if x.strip()]
                except Exception:
                    pass
                m = read_json(run_dir / "metrics.json")
                st = "done" if m else simple(job)
                started = q["running"].get(job, {}).get("t")
                if log:
                    seed_epochs[job] = len(log)
                seeds.append({"seed": s, "state": st, "job": job, "gpu": q["running"].get(job, {}).get("gpu"),
                              "epoch": len(log), "max_epochs": arm.cfg["training"]["max_epochs"],
                              "val_auroc": [round(e.get("val_auroc", 0), 2) for e in log],
                              "elapsed_s": iso_age(started),
                              "best_epoch": m.get("best_epoch") if m else None,
                              "test": {k: m["test"][k] for k in METRICS} if m else None})
            res = seed_metrics(arm.results, arm.dataset, arm.hash, arm.seeds)
            ref = self.reference.get(arm.dataset, {})
            tests = dgp_tests().get(arm.name)
            if tests and tests["n"] != len(res):
                tests = None                        # stale: written before the arm's latest seed finished
            paired = sorted(set(res) & set(ref))
            arms.append({
                "name": arm.name, "dataset": arm.dataset, "family": FAMILY_LABEL.get(arm.family, arm.family),
                "features": "DeBERTa + rating" if arm.numeric else "DeBERTa",
                "depth": arm.depth, "depth_label": ("C" if arm.family == "bwgnn" else "L") + str(arm.depth),
                "gnn_val_auroc": (arm.gnn.get("chosen_config") or {}).get("val_auroc"),
                "gnn_config": arm.gnn.get("chosen"), "hash": arm.hash,
                "trim": simple(f"{arm.name}_trim"),
                "node": self.stage(arm, "node", arm.node_keys, arm.node_store, q),
                "meta": self.stage(arm, "meta", arm.meta_keys, arm.meta_store, q),
                "prompts": simple(f"{arm.name}_prompts"),
                "seeds": seeds,
                "result": {k: mean_std([res[s][k] for s in res]) for k in METRICS} if res else None,
                "delta": {k: float(np.mean([res[s][k] - ref[s][k] for s in paired])) for k in METRICS} if paired else None,
                "n_seeds": len(res), "tests": tests["metrics"] if tests else None,
            })
        running = []
        for job, e in q["running"].items():
            running.append({"job": job, "gpu": e.get("gpu"), "attempt": e.get("attempt"), "elapsed_s": iso_age(e["t"]),
                            "log_tail": tail(QUEUE / "logs" / f"{job}.log")})
        failed = [{"job": j, "log_tail": tail(QUEUE / "logs" / f"{j}.log", 12)} for j in q["failed"]]
        gpus = gpu_rows()
        by_gpu = {e.get("gpu"): job for job, e in q["running"].items()}
        now = time.time()
        for g in gpus:
            g["job"] = by_gpu.get(g["index"])
            h = self.gpu_hist.setdefault(g["index"], deque(maxlen=400))
            h.append((now, g["util"], g["job"] is not None))
            recent = [u for t, u, _ in h if now - t <= 300]
            g["util_avg_5m"] = sum(recent) / len(recent)
            g["window_s"] = now - h[0][0] if now - h[0][0] < 300 else 300
            if g["job"] is None:                    # no queue job: idle (brief gaps between jobs are normal)
                g["idle_s"] = now - self.gpu_free_since.setdefault(g["index"], now)
            else:
                self.gpu_free_since.pop(g["index"], None)
                g["idle_s"] = None
            # busy in the queue but the GPU has barely worked for 5 minutes (e.g. a CPU-bound phase or a stall)
            g["underused"] = g["job"] is not None and g["window_s"] >= 240 and g["util_avg_5m"] < 10
        gnn = []
        for m in sorted(EMB.glob("*/manifest.json")):
            d = read_json(m) or {}
            if d.get("dataset") not in self.datasets:
                continue
            c = d.get("chosen_config") or {}
            gnn.append({"name": m.parent.name, "dataset": d.get("dataset"), "model": d.get("model"),
                        "layers": d.get("layers"), "mode": d.get("relation_mode"),
                        "numeric": bool((d.get("features") or {}).get("numeric_attributes_used")),
                        "chosen": d.get("chosen"), "val_auroc": c.get("val_auroc"),
                        "best_epoch": c.get("best_epoch_0based"), "seconds": d.get("runtime_seconds"),
                        "picked": any(Path(a.cfg["method"]["selection_embeddings"]).parent.name == m.parent.name
                                      for a in self.arms)})
        ref = {ds: {k: mean_std([v[k] for v in r.values()]) for k in METRICS} for ds, r in self.reference.items()}
        fc = forecast(arm_jobs, q, len(gpus) or 4, now, seed_epochs) if q["alive"] else None
        if fc:
            for a in arms:
                end = fc["arm_end"].get(a["name"])
                a["eta_s"] = end - now if end else None
                for sd in a["seeds"]:
                    e = fc["job_end"].get(sd["job"])
                    sd["eta_s"] = e - now if e else None
        return {"now": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "queue": {"alive": q["alive"], "started": q["started"], "ended": q["ended"],
                          "elapsed_s": iso_age(q["started"]), "jobs": totals["jobs"], "done": totals["done"],
                          "failed": len(q["failed"]), "running": len(q["running"]),
                          "eta_s": fc["eta_s"] if fc else None, "eta_at": fc["eta_at"] if fc else None,
                          "gpu_hours_left": fc["gpu_hours_left"] if fc else None},
                "running": sorted(running, key=lambda r: r["gpu"] if r["gpu"] is not None else 99),
                "failed": failed, "recent": q["recent"], "gpus": gpus, "arms": arms, "gnn": gnn, "reference": ref,
                "reference_name": "DGP reproduced", "flag": self.flag, "earlier": self.earlier,
                "costs": read_json(ROOT / "experiments/gnn/runs/compare/costs.json"), "tests_file": dgp_tests_file()}

    def get(self) -> dict:
        with self.lock:
            if self.cache is None or time.time() - self.cache_t > 8:
                self.cache, self.cache_t = self.build(), time.time()
            return self.cache


def tail(path: Path, n: int = 3) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 6000))
            text = f.read().decode("utf-8", "replace")
    except Exception:
        return []
    lines = [x.split("\r")[-1].strip() for x in text.splitlines()]
    return [x for x in lines if x][-n:]


PAGE = (Path(__file__).resolve().parent / "dashboard_ext.html")


def serve(state: State, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                body, ctype = json.dumps(state.get(), default=str).encode(), "application/json"
            elif path in ("/", "/index.html"):
                body, ctype = PAGE.read_bytes(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"dashboard on http://{host}:{port} with {len(state.arms)} arms", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main() -> None:
    global QUEUE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=17100)
    p.add_argument("--arms", default="yelpchi_*,amazonvideo_*", help="comma-separated globs over experiments/gnn/configs")
    p.add_argument("--queue", default=str(QUEUE.relative_to(ROOT)), help="queue folder (--out of run_queue.py), relative to the repo root")
    args = p.parse_args()
    QUEUE = ROOT / args.queue
    state = State([x.strip() for x in args.arms.split(",") if x.strip()])

    def sampler():                                  # keeps the progress rates fresh between page loads
        while True:
            try:
                state.get()
            except Exception as exc:                # never let a half-written file stop the server
                print(f"sampler: {exc!r}", flush=True)
            time.sleep(15)
    threading.Thread(target=sampler, daemon=True).start()
    serve(state, args.host, args.port)


if __name__ == "__main__":
    main()
