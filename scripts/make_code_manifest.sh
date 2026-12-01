#!/usr/bin/env bash
# Rewrite code_manifest.txt: the code, configs and docs that setup.sh downloads (no data, results, caches, references/).
#     bash scripts/make_code_manifest.sh
set -euo pipefail
cd "$(dirname "$0")/.."
{
  echo "# Code files of Our_Pipeline, fetched by setup.sh. Regenerate: bash scripts/make_code_manifest.sh"
  {
    ls -1 .gitignore LICENSE README.md CLAUDE.md code_manifest.txt pyproject.toml requirements.txt setup.sh
    find configs docs scripts our_pipeline tests experiments/gnn -type f \
      -not -path 'experiments/gnn/runs/*' -not -path '*/__pycache__/*' -not -path '*.egg-info/*' \
      -not -name '*.pyc' -not -name '*.bak*'
  } | LC_ALL=C sort -u
} > code_manifest.txt
echo "code_manifest.txt: $(grep -vc '^#' code_manifest.txt) files"
