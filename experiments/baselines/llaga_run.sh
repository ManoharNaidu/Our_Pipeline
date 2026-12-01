#!/bin/bash
# One LLaGA run (graph-LLM extras): official train/train_mem.py (scripts/train.sh recipe: Vicuna-7B-v1.5-16k frozen,
# linear projector, ND template 2 hops x 10, 1 epoch, lr 2e-3, cosine, warmup 0.03, bf16, tf32, max_len 4096,
# per-device batch 16, gradient checkpointing), then official eval/eval_pretrain_logit.py (yes/no next-token logits)
# on val and test, then experiments/baselines/llaga_score.py (our_pipeline.evaluate).
#     bash experiments/baselines/llaga_run.sh <dataset> <seed> <gpu>
# Output: experiments/baselines/runs/llaga/<dataset>/seed<s>/ (refuses to reuse a finished folder; resumes a partial eval).
set -euo pipefail
ds=$1; seed=$2; gpu=$3
REPO=/workspace/Our_Pipeline; L=/workspace/ext/llaga_official; PY=/workspace/ext/llaga_venv/bin/python
BASE=/workspace/.hf_home/hub/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4
OUT=$REPO/experiments/baselines/runs/llaga/$ds/seed$seed
CKPT=/workspace/ext/llaga_ckpt/$ds/llaga-vicuna-7b-deberta-2-10-linear-projector_nc_seed$seed   # name must contain "llaga" (model/builder.py picks the projector loader by name); local only, never uploaded
[ -f "$OUT/metrics.json" ] && { echo "done already: $OUT"; exit 0; }
mkdir -p "$OUT" "$(dirname "$CKPT")"   # LLaGA train.py refuses an existing output_dir
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/.hf_home WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # B54: CPU-thread cap; with 128 default threads on a shared, loaded host the runs were CPU-bound (GPU 0 %)
cd $L

# GPU memory sampler (whole-GPU used memory, every 2 s; one job per GPU)
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu >> "$OUT/gpu_mem_mb.txt"; sleep 2; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

t0=$(date +%s)
if [ ! -f "$CKPT/.train_done" ]; then
  $PY train/train_mem.py \
    --model_name_or_path $BASE --version v1 --cache_dir /workspace/.hf_home/hub \
    --pretrained_embedding_type deberta --tune_mm_mlp_adapter True \
    --mm_use_graph_start_end False --mm_use_graph_patch_token False \
    --bf16 True --output_dir $CKPT --num_train_epochs 1 \
    --per_device_train_batch_size 16 --per_device_eval_batch_size 4 --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" --save_strategy "epoch" --learning_rate 2e-3 --weight_decay 0. \
    --warmup_ratio 0.03 --lr_scheduler_type "cosine" --logging_steps 1 --tf32 True \
    --model_max_length 4096 --gradient_checkpointing True --lazy_preprocess True --report_to none \
    --use_hop 2 --sample_neighbor_size 10 --mm_projector_type linear --use_task nc \
    --use_dataset ours_$ds --template ND --seed $seed > "$OUT/train.log" 2>&1
  touch "$CKPT/.train_done"   # CKPT now exists, created by train.py
fi
t1=$(date +%s)
for split in val test; do
  $PY eval/eval_pretrain_logit.py \
    --model_path $CKPT --model_base $BASE --conv_mode v1 --dataset ours_$ds --task nc --split $split \
    --pretrained_embedding_type deberta --use_hop 2 --sample_neighbor_size 10 --template ND \
    --cache_dir /workspace/.hf_home/hub --answers_file "$OUT/answers_$split.jsonl" > "$OUT/eval_$split.log" 2>&1
done
t2=$(date +%s)
kill $SAMPLER 2>/dev/null || true
cd $REPO
.venv/bin/python experiments/baselines/llaga_score.py --dataset $ds --seed $seed --out "$OUT" \
  --train-seconds $((t1-t0)) --eval-seconds $((t2-t1)) --gpu-index $gpu --llaga-python $PY
