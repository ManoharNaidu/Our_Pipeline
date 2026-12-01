#!/usr/bin/env bash
# FLAG controls (2026-11-01), CPU, Reddit + Instagram, 5 seeds x 5 inits, per-node scores saved for every run.
#
#   bash scripts/reproduce/run_controls.sh            # resumable; results under results/controls/
#
#   text_dual  (7 GNNs, cosine)   dual branch with raw text in both branches: flag - text_dual = the LLM text alone
#   baseline_z (7 GNNs, default)  stored features z-scored on train nodes (the baseline that collapsed 47/175 Reddit runs)
#   mlp        (baseline, baseline_z, text; default sampler)  graph-free reference
#   rerun_*    baseline (default), text (cosine), flag (cosine) re-run with --save-scores; the seed/init streams are
#              deterministic on CPU, so each run should equal its results/main/ counterpart (checked afterwards)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" EXTRA_ARGS="--save-scores"
export DATASETS="${DATASETS:-reddit instagram}" SEEDS=5 INITS=5 DEVICE=cpu
GNNS="geniepath care_gnn gat bwgnn dga_gnn pmp gcn"
mkdir -p logs/controls
stamp() { date -u +%FT%TZ; }
job() {  # name variant samplers models par
  echo "$(stamp) start $1" >> logs/controls/queue.log
  local rc=0
  env VARIANT=$2 SAMPLERS="$3" MODELS="$4" PAR=$5 OUT="results/controls/$1" \
      bash scripts/reproduce/run_flag_md_matrix.sh > "logs/controls/$1_matrix.log" 2>&1 || rc=$?
  echo "$(stamp) end $1 rc=$rc fails=$(grep -c '^FAIL' "logs/controls/$1_matrix.log" || true)" >> logs/controls/queue.log
}
pids=()
job text_dual       text_dual  cosine  "$GNNS" 14 & pids+=("$!")
job baseline_z      baseline_z default "$GNNS" 14 & pids+=("$!")
job mlp_baseline    baseline   default mlp     2  & pids+=("$!")
job mlp_baseline_z  baseline_z default mlp     2  & pids+=("$!")
job mlp_text        text       default mlp     2  & pids+=("$!")
job rerun_flag      flag       cosine  "$GNNS" 14 & pids+=("$!")
job rerun_text      text       cosine  "$GNNS" 14 & pids+=("$!")
job rerun_baseline  baseline   default "$GNNS" 14 & pids+=("$!")
for p in "${pids[@]}"; do wait "$p"; done
echo "$(stamp) QUEUE_DONE" >> logs/controls/queue.log
