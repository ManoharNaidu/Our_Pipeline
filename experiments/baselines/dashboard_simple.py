"""Simple read-only baselines dashboard in the GNN Swap dashboard's style (stdlib only; nothing is written).

    python3 experiments/baselines/dashboard_simple.py --host 127.0.0.1 --port 17200

Serves dashboard_simple.html at / and a JSON snapshot at /api/state. The page polls every 20 s.
Sources: nvidia-smi, ps, runs/{llaga,graphadapter}/<dataset>/(seed*/metrics.json, .stage_*, *.log),
logs/llaga/queue.log, logs/graphadapter/*.log, logs/graphadapter/eta.txt (operator projection, B57).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "dashboard_simple.html"
DEADLINE = dt.datetime(2026, 12, 1, 6, 0, tzinfo=dt.timezone.utc)   # YelpChi GraphAdapter runs past it by user decision (B62)
BUDGET_GPU_H = 48.0
DATASETS = ["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"]
DS_LABEL = {"yelpchi": "YelpChi", "amazonvideo": "AmazonVideo", "instagram": "Instagram", "reddit": "Reddit",
            "amazon_musical": "Amazon Instruments"}
METHODS = [("llaga", "LLaGA", "Vicuna-7B-v1.5-16k frozen · linear projector"),
           ("graphadapter", "GraphAdapter", "Llama-2-13B frozen · GNN adapter"),
           ("graphtext", "GraphText", "skipped: over the 1-day deadline (B53)")]
SKIPPED = {**{("graphtext", d): "skipped (B53)" for d in DATASETS}}
GA_STAGES = ["preprocess_pretrain", "preprocess_prompt", "pretrain"]
PHASES = [
    ("1", "PMP / BWGNN alone", "done", "8 cells × 25 runs"),
    ("2", "FLAG (PMP / BWGNN)", "done", "4 cells × 25 runs (B30)"),
    ("3", "InstructGLM", "cancelled", "≥ 670 GPU-h, over budget (B33)"),
    ("4", "GraphGPT", "cancelled", "≈ 450+ GPU-h, over budget (B34)"),
    ("5", "Ours on Amazon Instruments", "done", "2 arms × 5 seeds (B38)"),
    ("6", "Compile results table", "done", "RESULTS.md / results.json (B66)"),
    ("7", "Graph-LLM extras", "done", "LLaGA 25 + GraphAdapter 25 runs; GraphText skipped (B53)"),
]
TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\s+(.*)$")


def tail(path: Path, n: int = 8000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def last_progress(path: Path) -> str:
    """Last tqdm / log line of a stage log (carriage returns split)."""
    parts = [x.strip() for x in re.split(r"[\r\n]", tail(path, 4000)) if x.strip()]
    for x in reversed(parts):
        m = re.search(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([^<\]]+)<([^,\]]+)", x)
        if m:
            return f"{m.group(2)}/{m.group(3)} ({m.group(1)}%) · {m.group(4)} elapsed · ~{m.group(5).strip()} left"
        m = re.search(r"epoch: (\d+) , loss: ([\d.]+), eval loss: ([\d.]+)", x)
        if m:
            return f"epoch {int(m.group(1)) + 1}/15 done · eval loss {float(m.group(3)):.3f}"
    return parts[-1][:160] if parts else ""


def processes() -> list[str]:
    try:
        return subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=10).stdout.splitlines()
    except Exception:
        return []


def gpus(procs: list[str]) -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        i, name, util, used, total = [c.strip() for c in line.split(",")]
        job, detail = None, ""
        for p in procs:
            m = re.search(r"graphadapter_run(?:_split)?\.sh (\w+) (\d+)$", p) or re.search(r"llaga_run\.sh (\w+) (\d+) (\d+)$", p)
            if m and m.groups()[-1] == i:
                if "graphadapter" in p:
                    ds = m.group(1); job = f"GraphAdapter · {DS_LABEL.get(ds, ds)}"; detail = ga_stage(ds)[1]
                else:
                    job = f"LLaGA · {DS_LABEL.get(m.group(1), m.group(1))} · seed {m.group(2)}"
                break
        rows.append({"index": int(i), "name": name.replace("NVIDIA ", ""), "util": int(util), "mem_used": int(used),
                     "mem_total": int(total), "job": job, "detail": detail})
    return rows


def ga_stage(ds: str) -> tuple[str, str]:
    """(stage name, progress text) of a GraphAdapter dataset run."""
    out = HERE / "runs/graphadapter" / ds
    for s in GA_STAGES:
        if not (out / f".stage_{s}").exists():
            log = out / f"{s}.log"
            return (s, last_progress(log)) if log.exists() else (s, "waiting")
    n = len(list(out.glob("seed*/metrics.json")))
    return ("finetune", f"{n}/5 seeds scored") if n < 5 else ("done", "")


def eta_file() -> dict:
    out = {}
    p = HERE / "logs/graphadapter/eta.txt"
    for line in (p.read_text().splitlines() if p.exists() else []):
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = dt.datetime.strptime(parts[1], "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc)
    return out


def ms(vals):
    return [statistics.mean(vals), statistics.pstdev(vals)] if vals else None


def cells(procs: list[str]) -> tuple[list[dict], float]:
    etas, used, out = eta_file(), 0.0, []
    running_llaga = {(m.group(1), m.group(2)) for p in procs for m in [re.search(r"llaga_run\.sh (\w+) (\d+) \d+$", p)] if m}
    running_ga = {m.group(1) for p in procs for m in [re.search(r"graphadapter_run(?:_split)?\.sh (\w+) \d+$", p)] if m}
    for key, label, note in METHODS:
        row = {"key": key, "label": label, "note": note, "cells": []}
        for ds in DATASETS:
            c = {"dataset": ds}
            if (key, ds) in SKIPPED:
                c.update(state="skipped", reason=SKIPPED[(key, ds)])
                row["cells"].append(c)
                continue
            seeds, met = [], []
            for s in range(5):
                f = HERE / "runs" / key / ds / f"seed{s}" / "metrics.json"
                if f.exists():
                    m = json.loads(f.read_text()); met.append(m["test"])
                    try:
                        used += json.loads((f.parent / "run_manifest.json").read_text()).get("gpu_hours") or 0
                    except Exception:
                        pass
                    seeds.append({"seed": s, "state": "done", "auroc": m["test"]["auroc"]})
                elif (key == "llaga" and (ds, str(s)) in running_llaga) or (key == "graphadapter" and ds in running_ga):
                    seeds.append({"seed": s, "state": "running"})
                else:
                    seeds.append({"seed": s, "state": "waiting"})
            n = sum(x["state"] == "done" for x in seeds)
            state = "done" if n == 5 else "running" if any(x["state"] == "running" for x in seeds) or n else "waiting"
            c.update(state=state, seeds=seeds, n=n,
                     macro_f1=ms([t["macro_f1"] for t in met]), auroc=ms([t["auroc"] for t in met]),
                     auprc=ms([t["auprc"] for t in met]))
            if key == "graphadapter" and state != "done":
                st, prog = ga_stage(ds)
                c.update(stage=st, progress=prog)
                if ds in etas:
                    c["eta"] = etas[ds].isoformat()
            row["cells"].append(c)
        out.append(row)
    return out, used


def events(n: int = 14) -> list[list[str]]:
    ev = []
    for p in [HERE / "logs/llaga/queue.log", *sorted((HERE / "logs/graphadapter").glob("*.log"))]:
        src = "LLaGA" if "llaga" in str(p) else ("GA queue" if p.stem == "queue" else f"GA {DS_LABEL.get(p.stem, p.stem)}")
        for line in tail(p, 6000).splitlines():
            m = TS.match(line.strip())
            if m:
                ev.append([m.group(1), src, m.group(2)])
    return sorted(ev)[-n:][::-1]


def disk() -> dict:
    try:
        o = subprocess.run(["df", "-B1", "--output=size,used,avail", "/workspace"], capture_output=True, text=True).stdout
        size, used, avail = map(int, o.splitlines()[1].split())
        return {"size_gb": size / 1e9, "used_gb": used / 1e9, "free_gb": avail / 1e9}
    except Exception:
        return {}


def state() -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    procs = processes()
    rows, used = cells(procs)
    total = sum(1 for r in rows for c in r["cells"] if c["state"] != "skipped")
    done_cells = sum(1 for r in rows for c in r["cells"] if c["state"] == "done")
    seeds_total = total * 5
    seeds_done = sum(c.get("n", 0) for r in rows for c in r["cells"])
    etas = eta_file()
    finish = max(etas.values()) if etas else None
    return {"now": now.isoformat(), "deadline": DEADLINE.isoformat(), "finish": finish.isoformat() if finish else None,
            "gpus": gpus(procs), "methods": rows, "datasets": [[d, DS_LABEL[d]] for d in DATASETS],
            "cells_done": done_cells, "cells_total": total, "seeds_done": seeds_done, "seeds_total": seeds_total,
            "gpu_hours": used, "budget": BUDGET_GPU_H, "phases": PHASES, "events": events(), "disk": disk()}


def serve(host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                body, ctype = json.dumps(state(), default=str).encode(), "application/json"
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

    print(f"baselines dashboard on http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17200)
    a = ap.parse_args()
    serve(a.host, a.port)
