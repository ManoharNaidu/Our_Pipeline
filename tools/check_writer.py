"""Check that the summary writer reproduces stored text, using one GPU.

    python tools/check_writer.py --config configs/dgp_plus/amazonvideo_k2.yaml --store <stored summaries.jsonl> --count 64

Node summaries are regenerated for a sample of stored keys and compared byte for byte, which proves the writer's
tokenisation, batching and decoding match. Prompt parity alone cannot show this, because it imports stored text.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from our_pipeline.config import load_config  # noqa: E402
from our_pipeline.graph.data import load_graph  # noqa: E402
from our_pipeline.text.prompt import load_template  # noqa: E402
from our_pipeline.text.summarise import ChatSummarizer, fill_template  # noqa: E402


def main():
    made = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    made.add_argument("--config", required=True)
    made.add_argument("--store", required=True)
    made.add_argument("--count", type=int, default=64)
    made.add_argument("--device", default="cuda:0")
    args = made.parse_args()
    cfg = load_config(args.config)
    graph = load_graph(Path(cfg["paths"]["data"]) / cfg["dataset"]["name"])
    rows = [json.loads(line) for line in open(args.store, encoding="utf-8")]
    sample = random.Random(0).sample(rows, args.count)
    budget, template = cfg["method"]["B_node"], load_template("node_summary")
    writer = ChatSummarizer(cfg["summarizer"], args.device)
    made_text = writer.summarize([fill_template(template, graph.texts[int(r["key"])], budget) for r in sample], budget)
    differing = [r["key"] for r, text in zip(sample, made_text) if text != r["text"]]
    print(json.dumps({"checked": len(sample), "differing": len(differing), "first_differing": differing[:5]}))
    if differing:
        raise SystemExit("WRITER PARITY FAILED")
    print("WRITER PARITY OK")


if __name__ == "__main__":
    main()
