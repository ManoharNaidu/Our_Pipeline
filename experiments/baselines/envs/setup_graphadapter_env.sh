#!/bin/bash
# GraphAdapter env. README: python 3.8, pytorch 1.10.2, pyg 2.3.1, transformers >= 4.28.1.
# Deviation (B48): torch 1.13.1+cu117 instead of 1.10.2, because pyg 2.3.1 fails to import on torch 1.10.2
# (TypeError in torch.utils.data typing for SMILESParser); pyg 2.3.1 itself is kept. transformers 4.31.0 = first with Llama 2.
set -ex
cd /workspace/ext
rm -rf graphadapter_venv
uv venv --python 3.8 graphadapter_venv
. graphadapter_venv/bin/activate
echo "torch==1.13.1+cu117" > logs/graphadapter_constraints.txt
X="--extra-index-url https://download.pytorch.org/whl/cu117 --index-strategy unsafe-best-match -c logs/graphadapter_constraints.txt"
uv pip install torch==1.13.1+cu117 $X
uv pip install "setuptools<70" $X
uv pip install torch_scatter==2.1.1 torch_sparse==0.6.17 --only-binary torch_scatter,torch_sparse -f https://data.pyg.org/whl/torch-1.13.0+cu117.html $X
uv pip install torch_geometric==2.3.1 "transformers==4.31.0" "numpy<1.25" tables joblib scikit-learn pandas tqdm sentencepiece "accelerate==0.21.0" protobuf $X
python -c "import torch, torch_geometric, torch_scatter, torch_sparse, transformers, tables; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch_geometric.__version__, transformers.__version__)"
echo SETUP_OK
