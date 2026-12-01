#!/bin/bash
# LLaGA env (official README): py3.10, torch 2.1.0+cu118, requirements.txt, flash-attn, PyG for torch 2.1.0+cu118.
# torch is held at 2.1.0 by a constraint file (attempt 1: requirements.txt pulled torch 2.14/cu13 and broke flash-attn).
set -ex
cd /workspace/ext
uv venv --python 3.10 llaga_venv
. llaga_venv/bin/activate
echo "torch==2.1.0" > logs/llaga_constraints.txt
uv pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
uv pip install -r llaga_official/requirements.txt -c logs/llaga_constraints.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu118
uv pip install torch_geometric==2.4.0 -c logs/llaga_constraints.txt
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.1.0+cu118.html -c logs/llaga_constraints.txt
uv pip install ninja packaging -c logs/llaga_constraints.txt
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.6/flash_attn-2.5.6+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" -c logs/llaga_constraints.txt
python -c "import torch, flash_attn, torch_geometric, transformers, deepspeed; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), flash_attn.__version__, torch_geometric.__version__, transformers.__version__, deepspeed.__version__)"
echo SETUP_OK
