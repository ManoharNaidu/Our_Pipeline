#!/usr/bin/env bash
# Exp1 extension (2026-11-19): train every GNN variant for one dataset, sequentially on one GPU.
#   bash experiments/gnn/run_gnn_grid.sh <dataset> <gpu>
# Variants: PMP relation mode {cat, merge} x layers {1, 2}; BWGNN (merge only) x order C {1, 2}; each with DeBERTa
# features only and with DeBERTa + numeric attributes (--numeric, only when the dataset has any).
# Outputs: experiments/gnn/runs/embeddings/<dataset>_<variant>[_num]/ ; finished variants are skipped by train_gnn.py.
set -euo pipefail
ds=$1; gpu=$2
cd "$(dirname "$0")/../.."
cfg=configs/ours/${ds}_k1.yaml
out=experiments/gnn/runs/embeddings
mkdir -p experiments/gnn/runs/logs
has_numeric=$(.venv/bin/python -c "import json; print(len(json.load(open('data/processed/$ds/graph.json')).get('numeric_names') or []))")
feats=("")
[[ $has_numeric -gt 0 ]] && feats+=("--numeric")
for feat in "${feats[@]}"; do
  suffix=""; [[ -n $feat ]] && suffix="_num"
  for mode in cat merge; do
    for l in 1 2; do
      name=${ds}_pmp_${mode}_l${l}${suffix}
      echo "== $name"
      CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -W ignore experiments/gnn/train_gnn.py --config "$cfg" --model pmp \
        --layers $l --relation-mode $mode $feat --device cuda:0 --out $out/$name
    done
  done
  for c in 1 2; do
    name=${ds}_bwgnn_c${c}${suffix}
    echo "== $name"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -W ignore experiments/gnn/train_gnn.py --config "$cfg" --model bwgnn \
      --layers $c --relation-mode merge $feat --device cuda:0 --out $out/$name
  done
done
echo "ALL DONE $ds"
