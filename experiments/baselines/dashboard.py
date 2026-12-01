"""Read-only progress + results dashboard for the baselines task (stdlib only; nothing is written).

    python3 experiments/baselines/dashboard.py --host 127.0.0.1 --port 17200

Sources (read on every request): logs/phase2/flag_gen/* (worker logs and status), runs/{llaga,graphadapter,graphtext}/*/seed*/,
logs/llaga/queue.log, /workspace/ext/logs/dl_*.log, experiments/gnn/runs/results/raw (Phase 5), nvidia-smi, PHASE1_REPORT.md,
PHASE2_PILOT.md, COSTS.md, TODO.md, the DECISIONS.md log. Page refreshes itself every 60 s.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN = HERE / "logs/phase2/flag_gen"
JOBS = [(d, k) for d in ("ours_yelpchi", "ours_amazonvideo") for k in ("discriminative", "residual")]
SHARDS = 4
# GPU-hours per job from the pilot (PHASE2_PILOT.md), used only to weight overall progress
WEIGHT = {("ours_yelpchi", "discriminative"): 11.6, ("ours_yelpchi", "residual"): 7.5,
          ("ours_amazonvideo", "discriminative"): 3.1, ("ours_amazonvideo", "residual"): 2.5}
TQDM = re.compile(r"Processed prompts:\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([^<\]]+)<([^,\]]+)")
RENDER = re.compile(r"Rendering prompts:\s+(\d+)%")

PHASES = [
    ("0", "Setup", "done", ""),
    ("1", "PMP / BWGNN alone (YelpChi, AmazonVideo)", "done", "8 cells × 25 runs; see Results"),
    ("2", "FLAG (PMP / BWGNN) on YelpChi, AmazonVideo", "done", "4 cells × 25 runs (B30); PHASE2_REPORT.md"),
    ("3", "InstructGLM on 5 datasets", "cancelled", "over the 1-day budget: ≥ 670 GPU-h even in its cheapest form (B33)"),
    ("4", "GraphGPT on 5 datasets", "cancelled", "over the 1-day budget: ≈ 450+ GPU-h, stage 1 alone ≈ 350 (B34)"),
    ("5", "Ours on Amazon Instruments", "done", "2 arms × 5 seeds on 2 × A100-80GB, finished 2026-11-30 06:27 UTC (B38); on HF"),
    ("6", "Compile results table", "not started", "waits for the user's go-ahead (B39)"),
    ("7", "Graph-LLM extras: LLaGA, GraphAdapter (GraphText skipped, B53)", None, "48 GPU-h budget, deadline ≈ 06:00 UTC 12-01 (B42, B53)"),
]


def tail(path: Path, n: int = 6000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def statuses() -> dict:
    done = {}
    for g in range(SHARDS):
        p = GEN / f"worker{g}.status"
        if p.exists():
            for line in p.read_text().splitlines():
                parts = line.split()           # ts DS K shard G exit RC
                if len(parts) >= 7:
                    done[(parts[1], parts[2], int(parts[4]))] = (parts[0], parts[6])
    return done


def sidecar(ds, kind, g):
    """flag_generate.py's token record for this shard (latest one, reruns included); has the real exit code."""
    import json
    fs = sorted((HERE / "runs/flag_gen" / ds).glob(f"{kind}.shard{g}of{SHARDS}*.json"), key=lambda f: f.stat().st_mtime)
    return json.loads(fs[-1].read_text()) if fs else None


def chain_alive(g: int) -> bool:
    try:
        return subprocess.run(["pgrep", "-f", f"flag_gen_chain.sh {g}"], capture_output=True).returncode == 0
    except Exception:
        return False


def results_table() -> str:
    """Phase 2 cells (runs/flag_llm/summary.json, written by flag_rescore.py) next to Phase 1 (a) and (b)."""
    import json

    def load(p):
        try:
            return json.loads((HERE / p).read_text())
        except Exception:
            return {}
    flag, text = load("runs/flag_llm/summary.json"), load("runs/flag_text/summary.json")
    alone = {f"{d}/{m}": load(f"runs/gnn/{d}_{m}/summary.json") for d in ("yelpchi", "amazonvideo") for m in ("pmp", "bwgnn")}

    def cell(rec, metric):
        if not rec or metric not in rec:
            return "<td class='muted'>pending</td>"
        r = rec[metric]
        if isinstance(r, dict):
            return f"<td>{r['mean']:.2f} ± {r['std_pop']:.2f}</td>"
        return "<td class='muted'>—</td>"

    def find_alone(rec, metric):
        # Phase 1 (a) summaries may keep metrics under "test" or at top level
        for k in (metric, f"test_{metric}"):
            if k in rec:
                return {metric: rec[k]}
        t = rec.get("test") or rec.get("metrics") or {}
        return {metric: t[metric]} if metric in t else {}

    rows = []
    for d in ("yelpchi", "amazonvideo"):
        for m in ("pmp", "bwgnn"):
            f = flag.get(f"{d}/{m}/flag", {})
            n = f"{f.get('n', 0)}/25" if f else "0/25"
            for label, rec in (("FLAG (LLM text)", f), ("FLAG code, MiniLM text only", text.get(f"{d}/{m}/text", {})),
                               ("alone, DeBERTa (ours)", None)):
                if rec is None:
                    a = alone[f"{d}/{m}"]
                    tds = "".join(cell(find_alone(a, k), k) for k in ("macro_f1", "auroc", "auprc"))
                    runs = "25"
                else:
                    tds = "".join(cell(rec, k) for k in ("macro_f1", "auroc", "auprc"))
                    runs = n if label.startswith("FLAG (") else str(rec.get("n", ""))
                b = " class='hl'" if label.startswith("FLAG (") else ""
                rows.append(f"<tr{b}><td>{'YelpChi' if d == 'yelpchi' else 'AmazonVideo'}</td><td>{m.upper()}</td>"
                            f"<td>{label}</td>{tds}<td>{runs}</td></tr>")
    return ("<div class='tw'><table><thead><tr><th>Dataset</th><th>Backbone</th><th>Setting</th><th>Macro-F1</th>"
            "<th>AUROC</th><th>AUPRC</th><th>runs</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            "<p class='muted'>Test set, threshold chosen on validation, mean ± population std over 5 seeds × 5 inits, "
            "our graphs and splits. Highlighted rows are the Phase 2 cells; they fill in as rescoring finishes.</p>")


def shard_state(ds, kind, g, done):
    rec = sidecar(ds, kind, g)
    if rec is not None and not GEN.joinpath(f"{ds}_{kind}_shard{g}.rerun").exists():
        if rec.get("exit_code") != 0:
            if chain_alive(g):
                return ("queued", 0.0, "first run's output was lost (B26); rerun queued, starts when this GPU "
                                       "finishes AmazonVideo")
            return ("failed", 0.0, f"exit {rec.get('exit_code')}: generated but not saved (B26); rerun needed")
        return ("done", 1.0, f"finished {rec['finished_at'][11:16]} UTC")
    if (ds, kind, g) in done and not GEN.joinpath(f"{ds}_{kind}_shard{g}.rerun").exists():
        ts, rc = done[(ds, kind, g)]
        return ("done", 1.0, f"finished {ts[11:16]} UTC") if rc == "0" else ("failed", 0.0, f"exit {rc} at {ts[11:16]}")
    rerun = GEN / f"{ds}_{kind}_shard{g}.rerun"
    log = GEN / (f"{ds}_{kind}_shard{g}.rerun.log" if rerun.exists() else f"{ds}_{kind}_shard{g}.log")
    if not log.exists():
        return ("pending", 0.0, "")
    t = tail(log)
    m = list(TQDM.finditer(t))
    if m:
        pct, cur, tot, el, rem = m[-1].groups()
        return ("running", int(cur) / int(tot), f"{int(cur):,}/{int(tot):,} · elapsed {el} · left ~{rem.strip()}")
    r = list(RENDER.finditer(t))
    if r:
        return ("running", 0.0, f"rendering prompts {r[-1].group(1)}%")
    return ("running", 0.0, "loading model")


def downstream() -> str:
    """Merge / encode / train / rescore progress per dataset (logs/phase2/after_gen_<ds>.log, flag_llm_<ds>_<m>.log)."""
    rows = []
    R = HERE / "runs/flag_llm"
    for d in ("amazonvideo", "yelpchi"):
        log = HERE / f"logs/phase2/after_gen_{d}.log"
        lt = tail(log, 20000)
        steps = [l.split(" ", 1)[1] for l in lt.splitlines() if re.match(r"\d{4}-\d\d-\d\dT", l)]
        gpu_of = {(m, int(sd)): g for m, sd, g in re.findall(r"launched (\w+) seed (\d) inits \S+ on GPU (\d)", lt)}
        last = [x for x in steps if not x.startswith("launched")]
        state = ("error — see log" if "Traceback" in lt or "expected 50" in lt else
                 (last[-1] if last else ("encoding" if log.exists() else "not started")))
        if state == "encoded" and gpu_of:
            state = f"training ({len(gpu_of)} processes on GPUs {', '.join(sorted(set(gpu_of.values())))})"
        for m in ("pmp", "bwgnn"):
            cells, total = [], 0
            for sd in range(5):
                n = len(list(R.glob(f"ours_{d}__{m}__flag__s{sd}i*__*.json")))
                total += n
                g = gpu_of.get((m, sd))
                cls = "done" if n == 5 else ("running" if g is not None else "pending")
                cells.append(f"<td><div class='st {cls}'>{n}/5</div><div class='bar'><span style='width:{n*20}%'></span>"
                             f"</div><div class='note'>{'GPU ' + g if g is not None and n < 5 else ''}</div></td>")
            rows.append(f"<tr><th>{d}<br><small>{m.upper()} · {total}/25</small></th><td>{html.escape(state)}</td>"
                        + "".join(cells) + "</tr>")
    return ("<div class='tw'><table class='grid'><thead><tr><th>cell</th><th>stage</th>"
            + "".join(f"<th>seed {sd}</th>" for sd in range(5)) + "</tr></thead><tbody>" + "".join(rows)
            + "</tbody></table></div><p class='muted'>Stages: encoded → training (one process per model × seed, "
            "spread over all 4 GPUs) → trained → rescored. Counts are finished runs (5 inits per seed).</p>")


def gpu_procs() -> dict:
    try:
        idx = dict(l.split(", ")[::-1] for l in subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                   "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines())
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        out: dict = {}
        for a in apps:
            out[idx.get(a.split(", ")[0], "?")] = out.get(idx.get(a.split(", ")[0], "?"), 0) + 1
        return out
    except Exception:
        return {}


def gpus() -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [[c.strip() for c in l.split(",")] for l in out.strip().splitlines()]
    except Exception:
        return []


def inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)
    return s


def md(text: str, skip_title: bool = True) -> str:
    """Tiny markdown subset: headings, pipe tables, bullet lists, paragraphs, code fences."""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
            continue
        if l.startswith("#"):
            lvl = len(l) - len(l.lstrip("#"))
            if not (skip_title and lvl == 1):
                out.append(f"<h{min(lvl + 2, 6)}>{inline(l.lstrip('#').strip())}</h{min(lvl + 2, 6)}>")
        elif l.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            head, body = rows[0], rows[1:]
            out.append('<div class="tw"><table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in head)
                       + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r)
                                                         + "</tr>" for r in body) + "</tbody></table></div>")
            continue
        elif re.match(r"\s*[-*] ", l):
            items = []
            while i < len(lines) and (re.match(r"\s*[-*] ", lines[i]) or (lines[i].startswith("  ") and items)):
                if re.match(r"\s*[-*] ", lines[i]):
                    items.append(re.sub(r"^\s*[-*] (\[[ x]\] )?", "", lines[i]))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        elif l.strip():
            para = [l]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"\s*([#|`]|[-*] )", lines[i + 1]):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{inline(' '.join(para))}</p>")
        i += 1
    return "\n".join(out)


def read(name: str) -> str:
    p = HERE / name
    return p.read_text(encoding="utf-8") if p.exists() else f"_{name} not found_"


# ---- timing: elapsed / ETA per phase (file times; nothing is written) ----
# Result files per phase for progress once it starts (5 datasets × seeds 0–4; Ours: Amazon Instruments × seeds 0–4).
TRACK = {"3": ("runs/instructglm/**/*.json", 25), "4": ("runs/graphgpt/**/*.json", 25),
         "5": ("runs/ours_instruments/**/*.json", 5),
         "7": ("runs/[lg][lr]a*/*/seed*/metrics.json", 45)}   # llaga 25 + graphadapter 20 (YelpChi skipped, B50); GraphText skipped (B53)
EXTRAS = [("llaga", "LLaGA", "Vicuna-7B-v1.5-16k, frozen; projector trained"),
          ("graphadapter", "GraphAdapter", "Llama-2-13B, frozen; GNN adapter (B50)"),
          ("graphtext", "GraphText", "skipped: over the 1-day deadline (B53)")]
EXTRA_DS = ["yelpchi", "amazonvideo", "instagram", "reddit", "amazon_musical"]
SKIPPED = {("graphadapter", "yelpchi"): "skipped: token states ≈ 136 GB > disk (B50)",
           **{("graphtext", d): "skipped: over the 1-day deadline (B53)" for d in EXTRA_DS}}
BUDGET_GPU_H = 48.0


def _mtimes(pattern: str) -> list[float]:
    return [f.stat().st_mtime for f in HERE.glob(pattern) if f.is_file()]


def _fmt_dur(sec) -> str:
    if sec is None:
        return "—"
    sec = int(max(sec, 0))
    d, r = divmod(sec, 86400); h, r = divmod(r, 3600); m = r // 60
    return (f"{d}d " if d else "") + (f"{h}h {m:02d}m" if d or h else f"{m}m")


def _fmt_t(ts) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%m-%d %H:%M") if ts else "—"


def phase2_fraction(gen_frac: float) -> float:
    """Generation is ~90 % of Phase 2's GPU time (COSTS.md), training + rescoring the rest."""
    n = len(list((HERE / "runs/flag_llm").glob("ours_*__flag__*.json")))
    return 0.9 * gen_frac + 0.1 * min(n / 100, 1.0)


def timing(gen_frac: float) -> list[dict]:
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    out = []
    for n, title, static, note in PHASES:
        logs = _mtimes(f"logs/phase{n}/**/*") if n != "7" else _mtimes("logs/llaga/**/*") + _mtimes("logs/graphadapter/**/*") + _mtimes("logs/graphtext/**/*")
        report = HERE / f"PHASE{n}_REPORT.md"
        start = min(logs) if logs else None
        if n == "0":
            start = dt.datetime(2026, 11, 28, 2, 37, tzinfo=dt.timezone.utc).timestamp()  # PLAN.md first written
        end, frac, status = None, None, static or "running"
        if report.exists() or static == "done":
            end = report.stat().st_mtime if report.exists() else max(logs) if logs else None
            frac, status = 1.0, "done"
        elif static in ("cancelled", "blocked", "moved"):
            frac = None
        elif n == "2":
            frac = phase2_fraction(gen_frac)
        elif n in TRACK and start:
            pat, want = TRACK[n]
            frac, status = min(len(_mtimes(pat)) / want, 1.0), "running"
        elapsed = ((end or now) - start) if start else None
        eta = None
        if status != "done" and frac and elapsed:
            eta = elapsed / frac * (1 - frac)
        out.append({"n": n, "title": title, "status": status, "note": note, "start": start, "end": end,
                    "elapsed": elapsed, "frac": frac, "eta": eta})
    return out


def progress_html(tl: list[dict]) -> str:
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    t0 = min((t["start"] for t in tl if t["start"]), default=None)
    done = sum(t["status"] in ("done", "cancelled") for t in tl)
    running = [t for t in tl if t["status"].startswith("running")]
    nxt = next((t for t in tl if t["status"] not in ("done", "cancelled")), None)
    if running:
        cur = f"Phase {running[0]['n']}: " + running[0]["title"]
        eta_all = (f"Phase {running[0]['n']}: {_fmt_dur(running[0]['eta'])} (from its progress so far)"
                   if running[0]["eta"] is not None else "estimating") + "; Phase 6 after the user's go-ahead"
    else:
        cur = f"idle: waiting for the go-ahead on Phase {nxt['n']}" if nxt else "all phases done"
        eta_all = "see the Graph-LLM extras section" if nxt else "—"
    kpi = (f"<div class='kpi'><div><b>{done} / {len(tl)}</b><span>phases done or cancelled</span></div>"
           f"<div><b>{_fmt_dur(now - t0) if t0 else '—'}</b><span>wall time since start ({_fmt_t(t0)} UTC)</span></div>"
           f"<div><b>{html.escape(cur)}</b><span>now</span></div></div>"
           f"<div class='bar big'><span style='width:{done / len(tl) * 100:.0f}%'></span></div>"
           f"<p class='muted'>Overall ETA: {html.escape(eta_all)}</p>")
    rows = []
    for t in tl:
        st = t["status"]
        pct = f"{t['frac'] * 100:.0f}%" if t["frac"] is not None else "—"
        bar = (f"<div class='bar'><span style='width:{(t['frac'] or 0) * 100:.1f}%'></span></div>"
               if t["frac"] is not None else "")
        eta = ("—" if st == "done" else _fmt_dur(t["eta"]) if t["eta"] is not None else
               st if st in ("not started", "cancelled", "blocked", "moved") else "estimating")
        fin = (_fmt_t(t["end"]) if t["end"] else
               _fmt_t(now + t["eta"]) + " (est.)" if t["eta"] is not None else "—")
        rows.append(f"<tr class='{'hl' if st.startswith('running') else ''}'><td>{t['n']}</td><td>{html.escape(t['title'])}"
                    f"<div class='note'>{html.escape(t['note'])}</div></td>"
                    f"<td><span class='pill {st.split()[0]}'>{html.escape(st)}</span></td><td>{pct}{bar}</td>"
                    f"<td>{_fmt_t(t['start'])}</td><td>{_fmt_dur(t['elapsed'])}</td><td>{eta}</td><td>{fin}</td></tr>")
    return (kpi + "<div class='tw'><table><thead><tr><th>#</th><th>Phase</th><th>Status</th><th>Progress</th>"
            "<th>Started (UTC)</th><th>Elapsed</th><th>ETA</th><th>Finished / expected (UTC)</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div><p class='muted'>Times come from file timestamps (first log of the "
            "phase → its report). Elapsed is wall-clock and includes waiting for approvals. ETA = elapsed ÷ progress × "
            "what is left, so it is shown only while a phase runs; Phase 2 progress weights generation 90 %, training "
            "10 % (measured GPU time).</p>")


def _mean_std(vals):
    import statistics as st
    return (st.mean(vals), st.pstdev(vals)) if vals else (None, None)


def extras_html() -> str:
    """Graph-LLM extras: per method × dataset seeds done, mean ± population std of test metrics, GPU-h vs budget."""
    import json as _j
    used, rows = 0.0, []
    for key, name, note in EXTRAS:
        cells = []
        for ds in EXTRA_DS:
            if (key, ds) in SKIPPED:
                cells.append(f"<td><span class='pill cancelled'>skipped</span><div class='note'>{html.escape(SKIPPED[(key, ds)])}</div></td>")
                continue
            ms = []
            for f in sorted((HERE / "runs" / key / ds).glob("seed*/metrics.json")):
                try:
                    m = _j.loads(f.read_text()); man = _j.loads((f.parent / "run_manifest.json").read_text())
                    ms.append(m); used += float(man.get("gpu_hours") or 0)
                except Exception:
                    pass
            running = [d.name for d in (HERE / "runs" / key / ds).glob("seed*") if d.is_dir() and not (d / "metrics.json").exists()]
            if not ms and not running:
                cells.append("<td><span class='pill not'>not started</span></td>")
                continue
            f1 = _mean_std([m["test"]["macro_f1"] for m in ms]); au = _mean_std([m["test"]["auroc"] for m in ms])
            ap = _mean_std([m["test"]["auprc"] for m in ms])
            st = "done" if len(ms) >= 5 else "running"
            txt = (f"F1 {f1[0]:.2f} ± {f1[1]:.2f}<br>AUROC {au[0]:.2f} ± {au[1]:.2f}<br><small>AUPRC {ap[0]:.2f} ± {ap[1]:.2f}</small>"
                   if ms else "")
            cells.append(f"<td><span class='pill {st}'>{len(ms)}/5 seeds</span>"
                         f"{' <small>running: ' + ', '.join(running) + '</small>' if running else ''}<div>{txt}</div></td>")
        rows.append(f"<tr><th>{name}<div class='note'>{html.escape(note)}</div></th>{''.join(cells)}</tr>")
    q = tail(HERE / "logs/llaga/queue.log", 1500).strip().splitlines()[-6:]
    dl = []
    for f in sorted(Path("/workspace/ext/logs").glob("dl_*.log")):
        t = tail(f, 300)
        dl.append(f"{f.stem[3:]}: {'done' if 'path=' in t else 'running'}")
    pct = min(used / BUDGET_GPU_H, 1) * 100
    # live LLaGA ETA: remaining jobs x mean finished-job wall time / 2 workers (queue.log start/end pairs)
    import datetime as _dt
    st, durs = {}, []
    for l in tail(HERE / "logs/llaga/queue.log", 20000).splitlines():
        p_ = l.split()
        if len(p_) >= 3 and p_[1] in ("start", "end"):
            k = (p_[2], p_[3]); t = _dt.datetime.strptime(p_[0], "%Y-%m-%dT%H:%M:%SZ")
            if p_[1] == "start": st[k] = t
            elif k in st and (t - st[k]).total_seconds() >= 60: durs.append((t - st[k]).total_seconds())   # skip instant 'already done' resumes
    n_done = len(list((HERE / "runs/llaga").glob("*/seed*/metrics.json")))
    now = _dt.datetime.utcnow()
    if durs and n_done < 25:
        llaga_eta = now + _dt.timedelta(seconds=(25 - n_done) * (sum(durs) / len(durs)) / 2)
        eta_txt = f"LLaGA {n_done}/25 · ETA ≈ {llaga_eta:%H:%M} UTC (in {(llaga_eta - now).total_seconds() / 3600:.1f} h)"
    else:
        llaga_eta = now; eta_txt = f"LLaGA {n_done}/25 done"
    ga_lo, ga_hi = llaga_eta + _dt.timedelta(hours=6), llaga_eta + _dt.timedelta(hours=10)
    _eta_f = HERE / "logs/graphadapter/eta.txt"   # GraphAdapter projection, written by the operator from measured stage times
    _ga = []
    for _l in (_eta_f.read_text().splitlines() if _eta_f.exists() else []):
        _ds, _t = _l.split()[:2]; _t = _dt.datetime.strptime(_t, "%Y-%m-%dT%H:%M")
        _ga.append(f"{_ds} {_t:%H:%M} ({max((_t - now).total_seconds(), 0) / 3600:.1f} h)")
    eta_txt += f"<br>GraphAdapter ETA: " + (", ".join(_ga) if _ga else "not projected yet")
    eta_txt += (f"<br>Deadline 06:00 UTC 12-01 (in {(_dt.datetime(2026, 12, 1, 6) - now).total_seconds() / 3600:.1f} h)")
    return (f"<div class='kpi'><div><b>{used:.1f} / {BUDGET_GPU_H:.0f} GPU-h</b><span>used by finished runs (manifests); "
            f"keep ≥ 10 % spare → 43 usable</span></div><div><b>" + eta_txt + "</b><span>ETA (deadline ≈ 06:00 UTC 12-01)</span></div><div><b>{html.escape(', '.join(dl) or '—')}</b><span>model downloads</span></div></div>"
            f"<div class='bar big'><span style='width:{pct:.1f}%'></span></div>"
            "<div class='tw'><table class='grid'><thead><tr><th>method</th>"
            + "".join(f"<th>{d}</th>" for d in EXTRA_DS) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            "<p class='muted'>Test metrics at the validation threshold (our_pipeline.evaluate), mean ± population std over "
            "finished seeds. GPU-h excludes pilots' failed attempts and model downloads. Plan: PLAN_GRAPH_LLM_EXTRAS.md. "
            "B55: LLaGA Instagram seed 2 had 35/7,152 rows whose official fp16 eval logits overflowed to NaN; those rows only were re-scored in bf16 (training precision) with the same checkpoint. "
            "<b>Incident 30 Nov:</b> CUDA 'unspecified launch failure' on both GPUs ≈ 09:54 UTC, host rebooted 10:00 UTC; GPUs idle until the queue was restarted 11:28 UTC (≈ 1.5 h lost). YelpChi s3 eval resumes from row 3,621 (the one error row dropped); AmazonVideo s4 retrains from scratch. Pre-crash files kept as *.crash_1000utc*.</p>"
            "<h3>LLaGA queue (latest lines)</h3><pre>" + html.escape("\n".join(q) or "—") + "</pre>")


def phase5_html() -> str:
    """Ours on Amazon Instruments (Phase 5), from experiments/gnn/runs/results/raw (read-only)."""
    import json as _j
    raw = HERE.parent / "gnn/runs/results/raw"
    out = []
    for h, name in (("2e15658e40", "Ours (PMP-cat, depth 2)"), ("09884e82c7", "Ours (BWGNN, C1)")):
        ms, mans = [], []
        for s in range(5):
            d = raw / f"amazon_musical_seed{s}_{h}"
            try:
                ms.append(_j.loads((d / "metrics.json").read_text())); mans.append(_j.loads((d / "run_manifest.json").read_text()))
            except Exception:
                pass
        if not ms:
            continue
        f = lambda k: "%.2f ± %.2f" % _mean_std([m["test"][k] for m in ms])
        gh = sum(m.get("runtime_seconds", 0) for m in mans) / 3600
        pk = max(m.get("peak_memory", {}).get("gpu_peak_gb", 0) for m in mans)
        out.append(f"<tr><td>{name}</td><td>{len(ms)}</td><td>{f('macro_f1')}</td><td>{f('auroc')}</td><td>{f('auprc')}</td>"
                   f"<td>{gh:.1f}</td><td>{pk:.1f} GB</td></tr>")
    return ("<div class='tw'><table><thead><tr><th>arm</th><th>seeds</th><th>test Macro-F1</th><th>AUROC</th><th>AUPRC</th>"
            "<th>GPU-h</th><th>peak mem</th></tr></thead><tbody>" + "".join(out) + "</tbody></table></div>"
            "<p class='muted'>Pipeline metrics on A100-SXM4-80GB (mean ± population std); final rescoring with "
            "our_pipeline.evaluate in Phase 6, after the user's go-ahead (B39).</p>")


def page() -> str:
    done = statuses()
    rows, total_w, done_w, n_done, n_fail = [], 0.0, 0.0, 0, 0
    for ds, kind in JOBS:
        cells = []
        for g in range(SHARDS):
            st, frac, note = shard_state(ds, kind, g, done)
            n_done += st == "done"
            n_fail += st == "failed"
            total_w += WEIGHT[(ds, kind)] / SHARDS
            done_w += WEIGHT[(ds, kind)] / SHARDS * frac
            cells.append(f'<td><div class="st {st}">{st}</div><div class="bar"><span style="width:{frac*100:.1f}%">'
                         f'</span></div><div class="note">{html.escape(note)}</div></td>')
        rows.append(f"<tr><th>{ds.replace('ours_', '')}<br><small>{kind}</small></th>{''.join(cells)}</tr>")
    overall = done_w / total_w if total_w else 0
    tl = timing(overall)
    procs = gpu_procs()
    gpu_rows = "".join(
        f"<tr><td>{g[0]}</td><td>{html.escape(g[1])}</td><td><div class='bar'><span style='width:{g[2]}%'></span>"
        f"</div>{g[2]} %</td><td>{int(g[3])/1024:.1f} / {int(g[4])/1024:.0f} GB</td><td>{procs.get(g[0], 0)}</td></tr>"
        for g in gpus())
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    decisions = "\n".join(read("DECISIONS.md").splitlines()[:2] + read("DECISIONS.md").splitlines()[-6:])
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="60"><title>Baselines Dashboard</title><style>{CSS}</style></head><body><main>
<header><h1>Baselines dashboard</h1><span class="muted">updated {now} · refreshes every 60 s</span></header>
<nav><a href="#progress">Progress</a><a href="#extras">Graph-LLM extras</a><a href="#phase5">Phase 5 results</a><a href="#phase2">Phase 2 generation</a><a href="#downstream">Phase 2 training</a><a href="#gpus">GPUs</a><a href="#cells">Results</a><a href="#results">Phase 1 report</a>
<a href="#pilot">Phase 2 pilot</a><a href="#costs">Costs</a><a href="#todo">To-do</a><a href="#decisions">Decisions</a></nav>
<section id="progress"><h2>Progress, elapsed time and ETA</h2>{progress_html(tl)}</section>
<section id="extras"><h2>Graph-LLM extras: LLaGA, GraphAdapter, GraphText</h2>{extras_html()}</section>
<section id="phase5"><h2>Phase 5: Ours on Amazon Instruments (done)</h2>{phase5_html()}</section>
<section id="gpus"><h2>GPUs</h2><div class="tw"><table><thead><tr><th>#</th><th>GPU</th><th>Utilisation</th><th>Memory</th><th>processes</th></tr>
</thead><tbody>{gpu_rows}</tbody></table></div></section>
<section id="phase2"><h2>Phase 2: FLAG LLM generation (done)</h2><details><summary>show</summary>
<div class="kpi"><div><b>{overall*100:.1f}%</b><span>overall incl. YelpChi rerun (weighted by pilot GPU-h)</span></div>
<div><b>{n_done}/{len(JOBS)*SHARDS}</b><span>shards done</span></div><div><b>~25 GPU-h</b><span>pilot estimate, 4 × A100-40GB</span></div></div>
<div class="bar big"><span style="width:{overall*100:.1f}%"></span></div>
<div class="tw"><table class="grid"><thead><tr><th>job</th>{''.join(f'<th>GPU {g} · shard {g}</th>' for g in range(SHARDS))}
</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div class="note-box"><b>Notes.</b> B26: the first YelpChi generation could not be saved (missing cache folder) and
was rerun. B28: AmazonVideo's encoding first ran in the wrong Python environment (17:00) and was restarted at 22:00.
B29: GNN training split into one process per model × seed over all 4 GPUs (22:20).</div>
<h3>Plan (UTC, 2026-11-28)</h3><ul>
<li>Generation: done for both datasets (YelpChi rerun finished 22:15).</li>
<li>22:20: AmazonVideo training on 4 GPUs (39 runs left) → rescore; YelpChi encoding, then training on 4 GPUs.</li>
<li>Training done and rescored (AmazonVideo 22:43, YelpChi 22:53). Report, costs and HF backup done (B30). Waiting for the go-ahead on Phase 3.</li></ul>
<p class="muted">Each GPU runs its shard of the four jobs in order. "left" is vLLM's own estimate for the current job.</p></details></section>
<section id="downstream"><h2>Phase 2: encoding, training, rescoring (done)</h2><details><summary>show</summary>{downstream()}</details></section>
<section id="cells"><h2>Results: FLAG cells (Phase 2) vs Phase 1</h2>{results_table()}</section>
<section id="results"><h2>Phase 1 report</h2><details><summary>show</summary>{md(read("PHASE1_REPORT.md"))}</details></section>
<section id="pilot"><h2>Phase 2 pilot</h2><details><summary>show</summary>{md(read("PHASE2_PILOT.md"))}</details></section>
<section id="costs"><h2>Costs: tokens and time</h2><details><summary>show</summary>{md(read("COSTS.md"))}</details></section>
<section id="todo"><h2>To-do</h2>{md(read("TODO.md"))}</section>
<section id="decisions"><h2>Latest decisions</h2>{md(decisions)}</section>
</main></body></html>"""


CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1b;--muted:#6b6b66;--line:#e3e2dd;--acc:#2f6fdb;--ok:#2e8b57;--warn:#c98a00;--bad:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--fg:#eceae4;--muted:#9a988f;--line:#33322f;--acc:#6ea0ff;--ok:#4cbf7f;--warn:#e0a92a;--bad:#ef6b5b}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
header{display:flex;flex-wrap:wrap;align-items:baseline;gap:12px}h1{margin:8px 0;font-size:22px}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;margin:6px 0 14px}nav a{color:var(--acc);text-decoration:none}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:0 0 14px}
h2{font-size:17px;margin:4px 0 10px}h3,h4,h5{font-size:15px;margin:14px 0 6px}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{font-weight:600}
td{font-variant-numeric:tabular-nums}.muted,.note,small{color:var(--muted)}.note{font-size:12px}
.bar{background:var(--line);border-radius:4px;height:6px;overflow:hidden;margin:4px 0;min-width:60px}
.bar span{display:block;height:100%;background:var(--acc)}.bar.big{height:10px}
.st{font-weight:600;font-size:12px;text-transform:uppercase}.st.done{color:var(--ok)}.st.running{color:var(--acc)}
.st.failed{color:var(--bad)}.st.queued{color:var(--warn)}
tr.hl td{background:color-mix(in srgb,var(--acc) 8%,transparent)}
.note-box{border-left:3px solid var(--warn);padding:6px 10px;margin:8px 0;background:color-mix(in srgb,var(--warn) 8%,transparent)}.st.pending{color:var(--muted)}
.pill{padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
.pill.done{color:var(--ok)}.pill.running{color:var(--acc)}.pill.failed{color:var(--bad)}.pill.not{color:var(--muted)}.pill.cancelled{color:var(--bad);text-decoration:line-through}.pill.blocked{color:var(--bad);font-weight:600}.pill.moved{color:var(--acc);font-weight:600}
.kpi{display:flex;flex-wrap:wrap;gap:24px;margin-bottom:8px}.kpi b{font-size:22px;display:block}.kpi span{color:var(--muted);font-size:12px}
code{font-size:12px;background:var(--line);padding:0 3px;border-radius:3px}pre{overflow-x:auto;font-size:12px;background:var(--bg);padding:8px;border-radius:6px}
details summary{cursor:pointer;color:var(--acc)}
"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body, code = page().encode(), 200
        except Exception as e:          # keep serving if a source file is mid-write
            body, code = f"<pre>dashboard error: {html.escape(repr(e))}</pre>".encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17200)
    a = ap.parse_args()
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
