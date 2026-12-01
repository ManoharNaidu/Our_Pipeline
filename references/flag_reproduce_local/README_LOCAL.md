# FLAG-Reproduce: local snapshot kept for Our_Pipeline (B64, 2026-12-01)

The original `/workspace/FLAG-Reproduce` folder was deleted on 2026-12-01 at the user's request. This folder keeps:
- **The code**: `src`, `configs`, `prompts`, `scripts`, `tools`, `methods`, `docs`, `results` and the project files. Not kept: `.venv-*`, `data/`, `cache/embeddings`.
- **`cache/llm/ours_*`**: Phase 2 FLAG generations (Gemma-2-9b-it, vLLM) for our YelpChi and AmazonVideo graphs, about 25 GPU-h to regenerate.
- **`cache/sampling/ours_*.json`**: the sampling records that `experiments/baselines/collect_costs.py` reads.

Not kept: `cache/embeddings/ours_*` (MiniLM, about 13 s per dataset to recompute) and the `.pt` subgraph caches (recomputable with the FLAG code). The original FLAG datasets and results are on HF `Manu2711/FLAG_Reproduce`.
