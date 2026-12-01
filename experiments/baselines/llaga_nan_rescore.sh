#!/bin/bash
# B55: re-score only the rows whose official fp16 eval logits overflowed to NaN, with the same checkpoint in bf16
# (the precision LLaGA was trained in; patches/llaga_02_bf16_nan_rescore.diff), then merge and score.
# The fp16 answers are kept as answers_<split>.fp16.jsonl.     bash llaga_nan_rescore.sh <dataset> <seed> <gpu>
set -euo pipefail
ds=$1; seed=$2; gpu=$3
REPO=/workspace/Our_Pipeline; L=/workspace/ext/llaga_official; PY=/workspace/ext/llaga_venv/bin/python
BASE=/workspace/.hf_home/hub/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4
OUT=$REPO/experiments/baselines/runs/llaga/$ds/seed$seed
CKPT=/workspace/ext/llaga_ckpt/$ds/llaga-vicuna-7b-deberta-2-10-linear-projector_nc_seed$seed
[ -f "$OUT/metrics.json" ] && { echo "done already"; exit 0; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/.hf_home CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
# run timings (the original scoring step failed, so recover them from file times: queue start -> train.log -> eval_test.log)
start=$(grep "start $ds seed$seed " $REPO/experiments/baselines/logs/llaga/queue.log | tail -1 | cut -d' ' -f1)
t0=$(date -d "$start" +%s); t1=$(stat -c %Y "$OUT/train.log"); t2=$(stat -c %Y "$OUT/eval_test.log")
r0=$(date +%s)
for split in val test; do
  [ -f "$OUT/answers_$split.fp16.jsonl" ] || cp "$OUT/answers_$split.jsonl" "$OUT/answers_$split.fp16.jsonl"
  python3 -c "
import json,math,sys
ids=[json.loads(l)['question_id'] for l in open('$OUT/answers_$split.fp16.jsonl') if any(math.isnan(x) or math.isinf(x) for x in json.loads(l)['logit'])]
open('$OUT/nan_ids_$split.txt','w').write('\n'.join(map(str,ids))); print('$split nan rows', len(ids))"
  [ -s "$OUT/nan_ids_$split.txt" ] || continue
  rm -f "$OUT/answers_$split.bf16_rescore.jsonl"
  (cd $L && LLAGA_EVAL_DTYPE=bf16 LLAGA_ONLY_IDS="$OUT/nan_ids_$split.txt" $PY eval/eval_pretrain_logit.py \
    --model_path $CKPT --model_base $BASE --conv_mode v1 --dataset ours_$ds --task nc --split $split \
    --pretrained_embedding_type deberta --use_hop 2 --sample_neighbor_size 10 --template ND \
    --cache_dir /workspace/.hf_home/hub --answers_file "$OUT/answers_$split.bf16_rescore.jsonl" > "$OUT/eval_${split}_bf16_rescore.log" 2>&1)
  python3 -c "
import json,math
fix={json.loads(l)['question_id']:json.loads(l) for l in open('$OUT/answers_$split.bf16_rescore.jsonl')}
need=[int(x) for x in open('$OUT/nan_ids_$split.txt').read().split()]
assert sorted(fix)==sorted(need), 'rescore ids mismatch'
assert all(not any(math.isnan(x) or math.isinf(x) for x in r['logit']) for r in fix.values()), 'still NaN in bf16'
with open('$OUT/answers_$split.jsonl','w') as f:
    for l in open('$OUT/answers_$split.fp16.jsonl'):
        r=json.loads(l); r=fix.get(r['question_id'], r); f.write(json.dumps(r)+'\n')
print('$split merged', len(fix))"
done
r1=$(date +%s)
cd $REPO
.venv/bin/python experiments/baselines/llaga_score.py --dataset $ds --seed $seed --out "$OUT" \
  --train-seconds $((t1-t0)) --eval-seconds $((t2-t1+r1-r0)) --gpu-index $gpu --llaga-python $PY
