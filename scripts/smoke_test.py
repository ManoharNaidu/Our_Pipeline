"""Smoke tests: quick checks that this machine can run the pipeline end to end. Run from the repository root.

    python scripts/smoke_test.py                       # every check
    python scripts/smoke_test.py --only pipeline gnn   # some checks
    python scripts/smoke_test.py --require-models      # a model that is not in the local cache is a failure

Checks (each prints PASS, WARN, SKIP or FAIL; the exit code is 1 when any check fails):
    imports   the package and the Exp1 GNN modules import
    cli       every command-line script answers --help (so its imports and argument parser work)
    pipeline  a tiny synthetic graph with mock models runs through scripts/train.py and scripts/evaluate.py on CPU
    gnn       train_gnn.py trains PMP and BWGNN for 2 epochs on that graph, then Ours K=1 runs with
              method.selection: embedding_cosine on the PMP embeddings (the Exp1 path)
    data      each processed dataset in data/processed has all its files, loads, matches the counts in its config,
              and has a valid split (disjoint, in range, labelled nodes only)
    gpu       each GPU runs a bf16 matmul; warns below 40 GB or without bf16
    models    the tokenizers of the models pinned in configs/ load offline (HF_HUB_OFFLINE=1) from the local cache

Nothing outside a temporary folder is written. Real data and the model cache are only read.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CHECKS = ["imports", "cli", "pipeline", "gnn", "data", "gpu", "models"]
MIN_GPU_GB = 40


class Skip(Exception):
    pass


class Warn(Exception):
    pass


def run(cmd: list[str], env: dict | None = None, timeout: int = 600) -> str:
    """Run a command from the repository root; raise with its output if it fails."""
    full_env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run(cmd, cwd=ROOT, env={**full_env, **(env or {})}, capture_output=True, text=True,
                          timeout=timeout)
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"`{' '.join(map(str, cmd))}` exited with {done.returncode}:\n{tail}")
    return done.stdout


# ---------------------------------------------------------------------------------------------------------------- checks

def check_imports(_tmp: Path) -> str:
    import importlib

    sys.path[:0] = [str(ROOT)]
    modules = ["our_pipeline", "our_pipeline.config", "our_pipeline.pipeline", "our_pipeline.runs",
               "our_pipeline.evaluate", "our_pipeline.graph.data", "our_pipeline.graph.trimming",
               "our_pipeline.model.classifier", "our_pipeline.model.train", "our_pipeline.text.summarise",
               "our_pipeline.text.prompt", "our_pipeline.gnn.pmp", "our_pipeline.gnn.bwgnn"]
    for name in modules:
        importlib.import_module(name)
    import peft
    import scipy
    import sklearn
    import torch
    import transformers
    return (f"{len(modules)} modules; torch {torch.__version__}, transformers {transformers.__version__}, "
            f"peft {peft.__version__}, scipy {scipy.__version__}, sklearn {sklearn.__version__}")


def check_cli(_tmp: Path) -> str:
    # only files with an argument parser: a script without one would really run when given --help
    scripts = [p for folder in ("scripts", "experiments/gnn") for p in sorted((ROOT / folder).glob("*.py"))
               if p.name != Path(__file__).name and "parse_args" in p.read_text(encoding="utf-8")]
    for path in scripts:
        run([PY, str(path), "--help"], timeout=120)
    return f"{len(scripts)} scripts answer --help"


def _tiny_dataset(tmp: Path, nodes: int = 120, seed: int = 0) -> None:
    """The synthetic review graph of tests/conftest.py: two relations, a rating, a few fraud phrasings."""
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from our_pipeline.graph.data import Graph, make_split
    from our_pipeline.graph.raw import relation_from_keys

    benign = ["the food was warm and the staff were friendly", "great location and a quiet comfortable room",
              "portions were generous and the service was quick"]
    fraud = ["best place ever amazing amazing must visit now", "five stars best deal click my profile for coupons",
             "worst service ever do not go never again"]
    rng = np.random.default_rng(seed)
    users, products = rng.integers(0, 20, nodes), rng.integers(0, 6, nodes)
    labels = (users < 6).astype(np.int8)
    ratings = np.where(labels == 1, rng.choice([1.0, 5.0], nodes), rng.integers(2, 6, nodes).astype(float))
    texts = [str(rng.choice(fraud if y else benign)) + f" review {i}" for i, y in enumerate(labels)]
    relations = {"RUR": relation_from_keys(users.tolist()),
                 "RSR": relation_from_keys(list(zip(products.tolist(), ratings.tolist())))}
    labels[-1] = -1
    graph = Graph("tiny", relations, texts, ratings.reshape(-1, 1).astype(np.float32), ["rating"], labels,
                  [f"n{i}" for i in range(nodes)])
    directory = tmp / "data" / "tiny"
    graph.save(directory)
    make_split(graph.labels, {"train": 40, "val": 30, "test": 40}, seed=0).save(directory / "split.json")


def _tiny_config(tmp: Path, name: str, parents: list[Path], extra: str = "") -> Path:
    path = tmp / f"{name}.yaml"
    path.write_text(
        f"defaults: [{', '.join(str(p) for p in parents)}]\n"
        f"paths: {{data: {tmp / 'data'}, cache: {tmp / 'cache'}, results: {tmp / 'results' / name}}}\n"
        "dataset: {name: tiny, relations: [RUR, RSR], question: 'Is this fraud?'}\n"
        "embedder: {backend: hashing, dim: 16}\n"
        "summarizer: {backend: mock}\n"
        "classifier: {backend: mock}\n"
        "training: {learning_rate: 0.05, max_epochs: 2, eval_batch_size: 16}\n"
        "seeds: [0]\n" + extra, encoding="utf-8")
    return path


def _expect_run(results: Path) -> None:
    runs = list((results / "raw").iterdir()) if (results / "raw").is_dir() else []
    if not runs:
        raise RuntimeError(f"no run folder under {results / 'raw'}")
    names = {p.name for p in runs[0].iterdir()}
    missing = {"metrics.json", "predictions.csv", "run_manifest.json", "training_log.jsonl"} - names
    if missing:
        raise RuntimeError(f"run folder {runs[0]} lacks {sorted(missing)}")
    metrics = json.loads((runs[0] / "metrics.json").read_text(encoding="utf-8"))
    if not {"macro_f1", "auroc", "auprc"} <= set(metrics.get("test", {})):
        raise RuntimeError(f"metrics.json has no test macro_f1/auroc/auprc: {sorted(metrics)}")


def check_pipeline(tmp: Path) -> str:
    _tiny_dataset(tmp)
    cfg = _tiny_config(tmp, "tiny_dgp", [ROOT / "configs" / "base.yaml"])
    t0 = time.time()
    run([PY, "scripts/train.py", "--config", str(cfg), "--seeds", "0", "--device", "cpu"])
    _expect_run(tmp / "results" / "tiny_dgp")
    table = run([PY, "scripts/evaluate.py", str(cfg)])
    if "| tiny | 1 |" not in table:
        raise RuntimeError(f"evaluate.py did not report the run:\n{table}")
    return f"train.py + evaluate.py on a 120-node graph with mock models in {time.time() - t0:.0f}s"


def check_gnn(tmp: Path) -> str:
    if not (tmp / "data" / "tiny").exists():          # --only gnn: build the graph and the embedding cache first
        check_pipeline(tmp)
    cfg = _tiny_config(tmp, "tiny_dgp", [ROOT / "configs" / "base.yaml"])
    t0 = time.time()
    trained = {}
    for model, grid, mode in (("pmp", "A1", "merge"), ("pmp", "A1", "cat"), ("bwgnn", "B1", "merge")):
        out = tmp / "gnn" / f"{model}_{mode}"
        run([PY, "experiments/gnn/train_gnn.py", "--config", str(cfg), "--model", model, "--layers", "1",
             "--relation-mode", mode, "--grid", grid, "--max-epochs", "2", "--device", "cpu", "--out", str(out)])
        if not (out / "embeddings.npy").exists() or not (out / "manifest.json").exists():
            raise RuntimeError(f"train_gnn.py wrote no embeddings.npy / manifest.json in {out}")
        trained[f"{model}_{mode}"] = out
    # Ours K=1 with neighbours ranked by cosine on the GNN embeddings, as in the Exp1 arm configs
    arm = _tiny_config(tmp, "tiny_arm", [ROOT / "configs" / "base.yaml", ROOT / "configs" / "ours" / "_k1.yaml"],
                       "method:\n  selection: embedding_cosine\n"
                       f"  selection_embeddings: {trained['pmp_merge'] / 'embeddings.npy'}\n")
    run([PY, "scripts/train.py", "--config", str(arm), "--seeds", "0", "--device", "cpu"])
    _expect_run(tmp / "results" / "tiny_arm")
    return f"PMP merge/cat + BWGNN embeddings, then Ours K=1 with embedding_cosine, in {time.time() - t0:.0f}s"


def check_data(_tmp: Path) -> str:
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from our_pipeline.config import load_config
    from our_pipeline.graph.data import load_graph, load_split

    checked, absent, problems = [], [], []
    for path in sorted((ROOT / "configs" / "datasets").glob("*.yaml")):
        cfg = load_config(path)
        name = cfg["dataset"]["name"]
        directory = ROOT / cfg["paths"]["data"] / name
        if not (directory / "graph.json").exists():
            absent.append(name)
            continue
        meta = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
        needed = ["split.json", "texts.jsonl", "labels.npy", "numeric.npy"] + [f"relation_{r}.npz" for r in
                                                                               meta["relations"]]
        missing = [f for f in needed if not (directory / f).exists()]
        if missing:
            problems.append(f"{name}: missing {', '.join(missing)}")
            continue
        try:
            graph, split = load_graph(directory), load_split(directory)
        except Exception as error:  # noqa: BLE001
            problems.append(f"{name}: does not load ({error})")
            continue
        summary = graph.summary()
        wrong = {k: (v, summary[k]) for k, v in cfg["dataset"].get("expected", {}).items() if summary.get(k) != v}
        if wrong:
            problems.append(f"{name}: counts differ (expected, found) {wrong}")
        relations = cfg["dataset"].get("relations")
        if relations and sorted(relations) != sorted(graph.relations):
            problems.append(f"{name}: relations {sorted(graph.relations)} != config {sorted(relations)}")
        parts = [split.train, split.val, split.test]
        ids = np.concatenate(parts)
        if len(np.unique(ids)) != len(ids):
            problems.append(f"{name}: train/val/test overlap")
        elif ids.min() < 0 or ids.max() >= graph.num_nodes:
            problems.append(f"{name}: split ids outside 0..{graph.num_nodes - 1}")
        elif (graph.labels[ids] < 0).any():
            problems.append(f"{name}: split contains unlabelled nodes")
        checked.append(f"{name} {'/'.join(str(len(p)) for p in parts)}")
    if problems:
        raise RuntimeError("; ".join(problems))
    note = f"; not present: {', '.join(absent)}" if absent else ""
    if not checked:
        raise Skip(f"no processed datasets{note}")
    return f"{', '.join(checked)} (train/val/test){note}"


def check_gpu(_tmp: Path) -> str:
    import shutil

    import torch

    if not torch.cuda.is_available():
        if shutil.which("nvidia-smi"):
            raise RuntimeError(f"nvidia-smi finds a GPU but torch {torch.__version__} (CUDA {torch.version.cuda}) "
                               "cannot use it: install a torch build for this driver (TORCH_INDEX)")
        raise Skip("no GPU (tests run on CPU; summarising and training need a GPU)")
    found, warnings = [], []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        gb = props.total_memory / 1024 ** 3
        device = torch.device("cuda", index)
        a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
        value = (a @ a.T).float().diagonal().mean().item()
        torch.cuda.synchronize(device)
        if not value == value or value <= 0:      # NaN or impossible for a Gram matrix diagonal
            raise RuntimeError(f"cuda:{index} gave a wrong bf16 matmul result ({value})")
        found.append(f"cuda:{index} {props.name} {gb:.0f} GB")
        if gb < MIN_GPU_GB:
            warnings.append(f"cuda:{index} has {gb:.0f} GB (< {MIN_GPU_GB} GB needed for Gemma-2-9b training)")
        if props.major < 8:
            warnings.append(f"cuda:{index} is pre-Ampere (compute {props.major}.{props.minor}): bf16 is emulated")
    message = f"{len(found)} GPU(s): {'; '.join(found)}"
    if warnings:
        raise Warn(f"{message}. " + "; ".join(warnings))
    return message


MODEL_PROBE = """
import json, sys
from transformers import AutoConfig, AutoTokenizer
ok, missing = [], []
for model, rev in json.loads(sys.argv[1]):
    try:
        AutoConfig.from_pretrained(model, revision=rev)
        AutoTokenizer.from_pretrained(model, revision=rev)
        ok.append(f"{model}@{rev[:8]}")
    except Exception as error:
        missing.append(f"{model}@{rev[:8]} ({type(error).__name__})")
print(json.dumps({"ok": ok, "missing": missing}))
"""


def check_models(_tmp: Path, require: bool = False) -> str:
    sys.path.insert(0, str(ROOT))
    from our_pipeline.config import load_config

    pairs = set()        # the same files setup.sh --models downloads from
    paths = sorted((ROOT / "configs").glob("datasets/*.yaml")) + sorted((ROOT / "configs").glob("ours/[a-z]*_k?.yaml"))
    for path in paths:
        cfg = load_config(path)
        for section in ("embedder", "summarizer", "classifier"):
            part = cfg.get(section) or {}
            if part.get("model_id") and part.get("revision"):
                pairs.add((part["model_id"], part["revision"]))
    out = run([PY, "-c", MODEL_PROBE, json.dumps(sorted(pairs))],
              env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, timeout=600)
    result = json.loads(out.strip().splitlines()[-1])
    message = f"offline: {', '.join(result['ok']) or 'none'}"
    if result["missing"]:
        detail = f"{message}; not in the local cache: {', '.join(result['missing'])} (bash setup.sh --models)"
        if require:
            raise RuntimeError(detail)
        raise Warn(detail)
    return message


# ------------------------------------------------------------------------------------------------------------------ main

def main() -> int:
    made = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    made.add_argument("--only", nargs="+", choices=CHECKS, help="run only these checks")
    made.add_argument("--skip", nargs="+", choices=CHECKS, default=[], help="leave these checks out")
    made.add_argument("--require-models", action="store_true", help="a pinned model missing from the cache fails")
    made.add_argument("--keep", action="store_true", help="keep the temporary folder and print its path")
    args = made.parse_args()
    selected = [c for c in (args.only or CHECKS) if c not in args.skip]

    colours = {"PASS": "32", "WARN": "33", "SKIP": "36", "FAIL": "31"}
    counts = dict.fromkeys(colours, 0)
    tmp = Path(tempfile.mkdtemp(prefix="our_pipeline_smoke_"))
    try:
        for name in selected:
            check = globals()[f"check_{name}"]
            t0 = time.time()
            try:
                detail = check(tmp, args.require_models) if name == "models" else check(tmp)
                status = "PASS"
            except Skip as note:
                status, detail = "SKIP", str(note)
            except Warn as note:
                status, detail = "WARN", str(note)
            except Exception as error:  # noqa: BLE001
                status = "FAIL"
                detail = str(error) if isinstance(error, RuntimeError) else traceback.format_exc(limit=3).strip()
            counts[status] += 1
            print(f"\033[{colours[status]}m{status}\033[0m {name:<9} {detail}  [{time.time() - t0:.0f}s]", flush=True)
    finally:
        if args.keep:
            print(f"temporary folder kept: {tmp}")
        else:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    print("smoke tests: " + ", ".join(f"{n} {s.lower()}" for s, n in counts.items() if n))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
