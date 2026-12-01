"""Pick the GNN depth of each variant family on GNN validation AUROC and write one pipeline config per family.

    python experiments/gnn/make_arm_configs.py yelpchi amazonvideo

A family is (model, relation mode, features) on one dataset: PMP-cat, PMP-merge, BWGNN (merge), each with DeBERTa only
and, where the dataset has numeric attributes, DeBERTa + numeric ("_num"). Within a family the depth (PMP layers 1/2,
BWGNN order C 1/2) with the higher chosen-config validation AUROC wins; a tie goes to the lower depth (rule G1, BW4).
Each config is configs/ours/<dataset>_k1.yaml + _exp1.yaml + cosine selection on the winner's embeddings: one change.
Test metrics are never read. Prints a table of the choices and writes experiments/gnn/configs/<dataset>_<family>.yaml.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "experiments/gnn/runs/embeddings"
CONFIGS = ROOT / "experiments/gnn/configs"

FAMILIES = {   # family name -> (embedding folder prefix, depth letter, description)
    "pmp_cat": ("pmp_cat_l", "PMP, relation mode cat (per-relation layers, concatenated)"),
    "pmp_merge": ("pmp_merge_l", "PMP, relation mode merge (one merged graph)"),
    "bwgnn": ("bwgnn_c", "BWGNN, merged graph"),
}


def main(datasets: list[str]) -> int:
    for ds in datasets:
        for family, (prefix, what) in FAMILIES.items():
            for suffix, feats in (("", "DeBERTa features"), ("_num", "DeBERTa + numeric attributes (z-scored)")):
                runs = {}
                for depth in (1, 2):
                    m = EMB / f"{ds}_{prefix}{depth}{suffix}" / "manifest.json"
                    if m.exists():
                        runs[depth] = json.loads(m.read_text())["chosen_config"]["val_auroc"]
                if not runs:
                    continue
                if len(runs) < 2:
                    print(f"{ds} {family}{suffix}: only depths {sorted(runs)} finished; skipped")
                    continue
                best = max(sorted(runs), key=lambda d: runs[d])        # max keeps the first (lower) depth on a tie
                folder = f"{ds}_{prefix}{best}{suffix}"
                name = f"{ds}_{family}{suffix}"
                text = (f"# Exp1 on {ds}: Ours K=1 with one change, neighbours ranked by cosine on {what} embeddings,\n"
                        f"# {feats}. Depth {best} chosen on GNN validation AUROC ({runs[1]:.2f} for 1, {runs[2]:.2f} for 2).\n"
                        f"# Written by experiments/gnn/make_arm_configs.py.\n"
                        f"defaults: [../../../configs/ours/{ds}_k1.yaml, _exp1.yaml]\n"
                        f"method:\n  selection: embedding_cosine\n"
                        f"  selection_embeddings: experiments/gnn/runs/embeddings/{folder}/embeddings.npy\n")
                (CONFIGS / f"{name}.yaml").write_text(text, encoding="utf-8")
                print(f"{name:32s} depth {best}  val AUROC d1 {runs[1]:.2f}  d2 {runs[2]:.2f}  -> configs/{name}.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
