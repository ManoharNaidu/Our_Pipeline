#!/bin/bash
# Starts the remaining GraphAdapter datasets when a GPU is free AND there is disk for their 13B token states
# (amazonvideo ~48 GB, amazon_musical ~51 GB, +6 GB margin). instagram (GPU0) and reddit (GPU1) are started by hand.
cd /workspace/Our_Pipeline/experiments/baselines
declare -A NEED=([amazonvideo]=54 [amazon_musical]=57)
gpu_busy() { pgrep -f "graphadapter_run.sh [a-z_]+ $1\$" >/dev/null; }
free_gb() { df -BG --output=avail /workspace | tail -1 | tr -dc 0-9; }
for ds in "${@:-amazonvideo amazon_musical}"; do
  while true; do
    for g in 0 1; do
      if ! gpu_busy $g && [ "$(free_gb)" -ge "${NEED[$ds]}" ]; then
        echo "$(date -u +%FT%TZ) start $ds gpu$g (free $(free_gb) GB)"
        nohup bash graphadapter_run.sh $ds $g > logs/graphadapter/$ds.log 2>&1 &
        sleep 120; continue 3
      fi
    done
    sleep 60
  done
done
echo "$(date -u +%FT%TZ) all datasets launched"
