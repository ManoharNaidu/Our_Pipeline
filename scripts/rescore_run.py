"""Score finished runs again from their saved adapters and keep full precision.

    python scripts/rescore_run.py --config configs/dgp_plus/amazon_musical_k1.yaml --seeds 0 --device cuda:2

Early runs wrote predictions.csv with 6 decimals, which ties scores below 5e-7. metrics.json is not affected, but the
bootstrap reads the file. This writes predictions_full.csv beside it, and compare_arms.py uses that file when present.
"""

import csv
import json
from pathlib import Path

from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

from _common import config_from, parser
from our_pipeline.config import config_hash
from our_pipeline.evaluate import compute_metrics
from our_pipeline.model.classifier import make_classifier
from our_pipeline.model.train import predict
from our_pipeline.pipeline import build_prompts


def main():
    made = parser(__doc__)
    made.add_argument("--seeds", type=int, nargs="+", required=True)
    made.add_argument("--device", default="cuda:0")
    args = made.parse_args()
    cfg = config_from(args)
    prompts = build_prompts(cfg, args.device)
    split, graph = prompts.split, prompts.graph
    nodes = {"val": split.val, "test": split.test}
    text = {k: [prompts.prompts[int(v)] for v in ids] for k, ids in nodes.items()}
    labels = {k: graph.labels[ids].astype(int) for k, ids in nodes.items()}
    model = make_classifier(cfg["classifier"], args.device)
    for seed in args.seeds:
        run_id = f"{cfg['dataset']['name']}_seed{seed}_{config_hash(cfg)}"
        run_dir = Path(cfg["paths"]["results"]) / "raw" / run_id
        result = set_peft_model_state_dict(model.model, load_peft_weights(str(Path(cfg["paths"]["results"]) / "checkpoints" / run_id)))
        if result.unexpected_keys:
            raise SystemExit(f"{run_id}: adapter does not fit the model")
        scores = {k: predict(model, text[k], model.labels, cfg["training"]["eval_batch_size"]) for k in nodes}
        stored = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["test"]
        again = compute_metrics(labels["test"], scores["test"])
        gaps = {m: round(abs(again[m] - stored[m]), 6) for m in ("auroc", "auprc")}
        print(f"{run_id}: gap to metrics.json {gaps}", flush=True)
        if max(gaps.values()) > 1e-3:
            raise SystemExit(f"{run_id}: scores do not reproduce metrics.json, nothing written")
        with open(run_dir / "predictions_full.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["node", "split", "label", "p_fraud"])
            for name in ("val", "test"):
                for node, label, p in zip(nodes[name], labels[name], scores[name]):
                    writer.writerow([int(node), name, int(label), f"{p:.9g}"])


if __name__ == "__main__":
    main()
