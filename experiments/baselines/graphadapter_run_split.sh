#!/bin/bash
# B62 copy of graphadapter_run.sh for the storage-split YelpChi run (GA_SPLIT_NODE/GA_SPLIT_DIR passed to preprocess.py).
# GraphAdapter for one dataset (graph-LLM extras, B50): official scripts and README hyperparameters, Llama-2-13B frozen.
#   1. preprocess.py --type pretrain   (Llama-2-13B token hidden states of every node text; batch 2, fp16, official default)
#   2. preprocess.py --type prompt     (prompt embeddings: template_l + text + template_r, last token)
#   3. pretrain.py --hiddensize_gnn 64 --hiddensize_fusion 64 --learning_ratio 5e-4 --batch_size 32 --max_epoch 15 (README)
#   4. delete token_embeddings.npy (only pre-training reads it; disk, B50)
#   5. finetune.py --metric roc --step 14 (last saved pre-train epoch; README pre-trains 15 epochs = 0..14) for seeds 0-4,
#      each scored by experiments/baselines/graphadapter_score.py (our_pipeline.evaluate)
#     bash experiments/baselines/graphadapter_run.sh <dataset> <gpu>
# Resumes: each stage writes a marker; finished seeds (metrics.json) are skipped.
set -euo pipefail
ds=$1; gpu=$2
REPO=/workspace/Our_Pipeline; G=/workspace/ext/graphadapter_official; PY=/workspace/ext/graphadapter_venv/bin/python
LLAMA=/workspace/.hf_home/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1
OUT=$REPO/experiments/baselines/runs/graphadapter/$ds; mkdir -p "$OUT"
D=ours_$ds; SAVE=./save_models/$D/64_64_SAGE_2_32_0.0005_0.001_15_10/
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/.hf_home CUDA_VISIBLE_DEVICES=$gpu
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # B54: CPU-thread cap (shared, loaded host)
cd $G
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)" >> "$OUT/gpu_mem_mb.txt"; sleep 2; done ) &
SAMPLER=$!; trap 'kill $SAMPLER 2>/dev/null || true' EXIT
stage() { local name=$1; shift
  [ -f "$OUT/.stage_$name" ] && { echo "skip $name"; return 0; }
  local t0=$(date +%s); echo "$(date -u +%FT%TZ) $name start"
  "$@" > "$OUT/$name.log" 2>&1
  echo "$(( $(date +%s) - t0 ))" > "$OUT/.stage_$name"; echo "$(date -u +%FT%TZ) $name done ($(cat "$OUT/.stage_$name") s)"; }
# Optional GA_TOKEN_DIR (B59): keep the token states in another folder (e.g. RAM, /dev/shm) via the official
# --pretrain_save_path option; ./token_embedding/$D then links there because pretrain/finetune read that fixed path.
PSP=()
if [ -n "${GA_TOKEN_DIR:-}" ]; then PSP=(--pretrain_save_path "$GA_TOKEN_DIR/"); mkdir -p "$GA_TOKEN_DIR"; fi
stage preprocess_pretrain $PY preprocess.py --dataset_name $D --gpu 0 --plm_path $LLAMA --type pretrain "${PSP[@]}"
if [ -n "${GA_TOKEN_DIR:-}" ] && [ ! -e token_embedding/$D ]; then mkdir -p token_embedding; ln -s "$GA_TOKEN_DIR/$D" token_embedding/$D; fi
stage preprocess_prompt   $PY preprocess.py --dataset_name $D --gpu 0 --plm_path $LLAMA --type prompt "${PSP[@]}"
stage pretrain            $PY pretrain.py --dataset_name $D --device 0 --hiddensize_gnn 64 --hiddensize_fusion 64 --learning_ratio 5e-4 --batch_size 32 --max_epoch 15
[ -f "$SAVE/save_model_14.pkl" ] || { echo "missing $SAVE/save_model_14.pkl"; exit 1; }
du -sbL token_embedding/$D > "$OUT/token_embedding_bytes.txt"
[ -L token_embedding/$D/token_embeddings_head.h5 ] && rm -f "$(readlink -f token_embedding/$D/token_embeddings_head.h5)"
rm -f token_embedding/$D/token_embeddings.npy token_embedding/$D/token_embeddings.h5 token_embedding/$D/token_embeddings_head.h5   # B62
for s in 0 1 2 3 4; do
  R=$OUT/seed$s; [ -f "$R/metrics.json" ] && continue; mkdir -p "$R"
  t0=$(date +%s)
  $PY finetune.py --dataset_name $D --gpu 0 --metric roc --step 14 --save_path $SAVE --seed $s --score_dir "$R" > "$R/finetune.log" 2>&1
  echo "$(( $(date +%s) - t0 ))" > "$R/.finetune_seconds"
  (cd $REPO && .venv/bin/python experiments/baselines/graphadapter_score.py --dataset $ds --seed $s --out "$OUT" --gpu-index $gpu --ga-python $PY)
done
echo "$(date -u +%FT%TZ) $ds all seeds done"
