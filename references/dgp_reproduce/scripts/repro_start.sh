#!/usr/bin/env bash
# Start the paper-recipe queue once the Gemma job has released the GPUs and both models are on disk.
cd "$(dirname "$0")/.."
H=$HOME/.cache/huggingface/hub
while pgrep -f step1_yelp_queue >/dev/null || pgrep -f 'hf download' >/dev/null; do sleep 15; done
ls $H/models--Qwen--Qwen3-8B/snapshots/*/config.json $H/models--microsoft--deberta-v3-base/snapshots/*/config.json > logs/repro/models_ok.log 2>&1 || exit 1
exec ../../.venv/bin/python scripts/repro_queue.py >> logs/repro/queue.log 2>&1
