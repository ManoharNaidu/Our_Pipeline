#!/usr/bin/env bash
# Phase 4 step 1: YelpChi Gemma summaries, one generator per GPU (8 hash shards), node then metapath, then prompts.
# Resumable: the stores keep finished summaries, so a failed shard restarts where it stopped.
set -u
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python; CFG=configs/experiments/dgp_plus/yelp_gemma_k2.yaml; L=logs/step1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
stage() {  # stage <until>: run all shards, retry a failed shard twice
  local until=$1 pids=() i
  for i in 0 1 2 3 4 5 6 7; do
    ( for try in 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i DGP_GEN_SHARD=$i/8 $PY -W ignore scripts/generate_summaries.py --dataset yelpchi \
          --config $CFG --until $until --device cuda:0 >> $L/yelp_${until}_$i.log 2>&1 && exit 0
        echo "$(date -Is) $until shard $i failed try $try" >> $L/queue.log
      done; exit 1 ) &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  echo "$(date -Is) stage $until rc=$rc" >> $L/queue.log
  return $rc
}
echo "$(date -Is) start" >> $L/queue.log
stage node_summaries || exit 1
stage metapath_summaries || exit 2
CUDA_VISIBLE_DEVICES=0 $PY -W ignore scripts/generate_summaries.py --dataset yelpchi --config $CFG --until prompts --device cuda:0 > $L/yelp_prompts.log 2>&1
echo "$(date -Is) prompts rc=$? ALL_DONE" >> $L/queue.log
