#!/usr/bin/env bash
# Resume the Exp1 GNN-swap queue (YelpChi + AmazonVideo, 12 arms) on a new instance.
# Read RESUME_HERE.md (repo root) first. Usage, from anywhere:
#     bash <repo>/experiments/gnn/resume_on_new_instance.sh                                # checks, then starts the queue
#     bash .../resume_on_new_instance.sh --check                                          # checks only, starts nothing
#     GPUS="0 1" bash .../resume_on_new_instance.sh                                       # choose GPUs (default: all)
#     NO_DASHBOARD=1 bash .../resume_on_new_instance.sh                                   # skip the dashboard service
# Safe to re-run: the queue skips every job with a done/ marker; a stopped training seed restarts from epoch 1.
set -euo pipefail
CHECK_ONLY=0; [[ ${1:-} == --check ]] && CHECK_ONLY=1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)   # the repo can live anywhere
cd "$REPO"
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "1. location"
[[ -f configs/base.yaml && -d src/our_pipeline ]] || die "$REPO is not an Our_Pipeline checkout (configs use paths relative to the repo root)"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
echo "repo $REPO, HF_HOME $HF_HOME"

say "2. Python environment"
if ! .venv/bin/python -c 'import torch, transformers, peft, our_pipeline' 2>/dev/null; then
  echo ".venv is missing or broken (its python links to /venv/main/bin/python3.12 of the Vast PyTorch image). Rebuilding with setup.sh."
  [[ $CHECK_ONLY == 1 ]] && die "environment broken; re-run without --check to rebuild"
  bash setup.sh --from 2 --no-data --no-tests
fi
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA not available"; print("torch", torch.__version__, "cuda", torch.version.cuda, "| GPUs:", torch.cuda.device_count(), torch.cuda.get_device_name(0))'

say "3. GPUs (training peaked at 22.5 GB; summaries are finished, so only training is left)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}
min_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
(( min_mem >= 30000 )) || die "a GPU has ${min_mem} MiB; need >= 32 GB (bf16 Gemma-2-9B + LoRA peaked at 22.5 GB)"
echo "using GPUs: $GPUS"

say "4. models in the local Hugging Face cache (runs offline)"
for m in models--google--gemma-2-9b-it models--microsoft--deberta-v3-base; do
  [[ -d $HF_HOME/hub/$m ]] || die "$HF_HOME/hub/$m missing: copy the Hugging Face cache from the old instance (or run 'bash setup.sh --models' with an HF token that has Gemma access)"
done
HF_HUB_OFFLINE=1 .venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
for repo, rev in [("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819"),
                  ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3")]:
    print(repo, "->", snapshot_download(repo, revision=rev, local_files_only=True))
EOF

say "5. experiment state"
.venv/bin/python - <<'EOF' || die "state incomplete: something was not copied (see MISSING above)"
import os, sys
from pathlib import Path
from our_pipeline.config import load_config
done = set(os.listdir("experiments/gnn/runs/queue/done"))
bad = 0
for ds in ("amazonvideo", "yelpchi"):
    for fam in ("pmp_cat", "pmp_merge", "bwgnn", "pmp_cat_num", "pmp_merge_num", "bwgnn_num"):
        a = f"{ds}_{fam}"
        cfg = load_config(f"experiments/gnn/configs/{a}.yaml")
        emb = Path(cfg["method"]["selection_embeddings"])
        prep = ["trim", "prompts"] + [f"{k}_{i}" for k in ("node", "meta") for i in range(8)]
        missing = [p for p in prep if f"{a}_{p}" not in done]
        if not emb.exists() or missing:
            bad += 1
        seeds = [s for s in range(5) if f"{a}_train_s{s}" in done]
        print(f"{a:28s} embeddings {'ok' if emb.exists() else 'MISSING'}  prep {'ok' if not missing else 'MISSING ' + str(missing[:3])}  seeds done {seeds}")
for d in ("runs/cache/trims", "runs/cache/node_summaries", "runs/cache/metapath_summaries", "runs/cache/embeddings",
          "runs/results/raw", "data/processed/yelpchi", "data/processed/amazonvideo"):
    if not Path(d).exists():
        print("MISSING", d); bad += 1
print("reference Ours K=1 runs:", sorted(p.name for p in Path("runs/results/raw").glob("*_seed0_4afef09209")) +
      sorted(p.name for p in Path("runs/results/raw").glob("*_seed0_4648fba6ae")))
sys.exit(1 if bad else 0)
EOF
pgrep -f scripts/run_queue.py >/dev/null && die "a queue is already running (pgrep -af run_queue.py)"
[[ $CHECK_ONLY == 1 ]] && { echo; echo "checks passed (--check: nothing started)"; exit 0; }

say "6. start the queue (same 12 configs, same order as the original run)"
mkdir -p experiments/gnn/runs/logs
C=experiments/gnn/configs
HF_HUB_OFFLINE=1 nohup .venv/bin/python scripts/run_queue.py \
  $C/amazonvideo_pmp_cat.yaml $C/yelpchi_pmp_cat.yaml $C/amazonvideo_pmp_merge.yaml $C/yelpchi_pmp_merge.yaml \
  $C/amazonvideo_bwgnn.yaml $C/yelpchi_bwgnn.yaml $C/amazonvideo_pmp_cat_num.yaml $C/yelpchi_pmp_cat_num.yaml \
  $C/amazonvideo_pmp_merge_num.yaml $C/yelpchi_pmp_merge_num.yaml $C/amazonvideo_bwgnn_num.yaml $C/yelpchi_bwgnn_num.yaml \
  --gpus $GPUS --out experiments/gnn/runs/queue >> experiments/gnn/runs/logs/queue.log 2>&1 &
sleep 60
tail -n 6 experiments/gnn/runs/queue/status.jsonl

say "7. dashboard (optional)"
if [[ ${NO_DASHBOARD:-0} == 1 ]]; then
  echo "skipped"
elif [[ -d /etc/supervisor/conf.d && -f /etc/portal.yaml ]]; then
  sed "s|__REPO__|$REPO|g" experiments/gnn/ops/gnn_dashboard.sh > /opt/supervisor-scripts/gnn_dashboard.sh && chmod +x /opt/supervisor-scripts/gnn_dashboard.sh
  cp experiments/gnn/ops/gnn_dashboard.conf /etc/supervisor/conf.d/gnn_dashboard.conf
  # the dashboard needs a FREE normal external port behind Caddy; pick one from:
  #   vast-capabilities | jq '.instance.open_ports[]|select(.in_use==false)'
  PORT=${DASH_PORT:-}
  if [[ -n $PORT ]]; then
    cp /etc/portal.yaml /etc/portal.yaml.bak.$(date +%s)
    python3 -c "import yaml; d=yaml.safe_load(open('/etc/portal.yaml')) or {'applications':{}}; d.setdefault('applications',{})['GNN Swap Dashboard']={'hostname':'localhost','external_port':$PORT,'internal_port':17100,'open_path':'/','name':'GNN Swap Dashboard'}; yaml.safe_dump(d, open('/etc/portal.yaml','w'), sort_keys=False)"
    supervisorctl restart caddy
  else
    echo "DASH_PORT not set: the service runs on 127.0.0.1:17100 only (SSH-forward it, or re-run step with DASH_PORT=<free port>)"
    echo "note: exit_portal.sh skips the service unless 'GNN Swap Dashboard' is in /etc/portal.yaml; without DASH_PORT run it by hand:"
    echo "  nohup .venv/bin/python experiments/gnn/dashboard_ext.py --host 127.0.0.1 --port 17100 > experiments/gnn/runs/logs/dashboard.log 2>&1 &"
  fi
  supervisorctl reread && supervisorctl update || true
else
  echo "no supervisor/portal here; run: nohup .venv/bin/python experiments/gnn/dashboard_ext.py --port 17100 &"
fi

say "done. Watch: tail -f experiments/gnn/runs/queue/status.jsonl  |  nvidia-smi  |  dashboard 127.0.0.1:17100"
