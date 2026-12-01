#!/bin/bash
# LLaGA full runs (graph-LLM extras): one sequential worker per GPU; finished runs (metrics.json) are skipped,
# so re-running this script resumes. Jobs alternate between the two GPUs.
#     nohup bash experiments/baselines/llaga_queue.sh > experiments/baselines/logs/llaga/queue.log 2>&1 &
cd /workspace/Our_Pipeline
jobs=()
for s in 0 1 2 3 4; do for d in instagram amazon_musical amazonvideo reddit yelpchi; do jobs+=("$d $s"); done; done
worker() { local gpu=$1; shift; for j in "$@"; do set -- $j
    echo "$(date -u +%FT%TZ) start $1 seed$2 gpu$gpu"
    bash experiments/baselines/llaga_run.sh $1 $2 $gpu > experiments/baselines/logs/llaga/$1_s$2.log 2>&1
    echo "$(date -u +%FT%TZ) end $1 seed$2 gpu$gpu rc=$?"; done; }
g0=(); g1=(); i=0; for j in "${jobs[@]}"; do if (( i % 2 == 0 )); then g0+=("$j"); else g1+=("$j"); fi; i=$((i+1)); done
worker 0 "${g0[@]}" & worker 1 "${g1[@]}" & wait
echo "$(date -u +%FT%TZ) queue_end"
