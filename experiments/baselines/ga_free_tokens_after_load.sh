#!/bin/bash
# B62: free a dataset's GraphAdapter token states as soon as pretrain.py has loaded them into RAM
# (pretrain_utils.load_llm_data runs once, before 'load_data...OK'; nothing reads them afterwards). Records their size first.
#     bash ga_free_tokens_after_load.sh <dataset>
ds=$1; D=ours_$ds; G=/workspace/ext/graphadapter_official
OUT=/workspace/Our_Pipeline/experiments/baselines/runs/graphadapter/$ds
until grep -q "load_data...OK" "$OUT/pretrain.log" 2>/dev/null; do sleep 20; done
T=$G/token_embedding/$D
B=$( (du -sbL "$T"; [ -L "$T/token_embeddings_head.h5" ] && du -sbL "$T/token_embeddings_head.h5") | awk '{s+=$1} END {print s}')
echo "$B $T (measured $(date -u +%FT%TZ) before early delete, incl. split head)" > "$OUT/token_embedding_bytes.before_free.txt"
[ -L "$T/token_embeddings_head.h5" ] && rm -f "$(readlink -f "$T/token_embeddings_head.h5")"
rm -f "$T/token_embeddings.npy" "$T/token_embeddings.h5" "$T/token_embeddings_head.h5"
echo "$(date -u +%FT%TZ) freed token states of $ds ($B bytes)"
