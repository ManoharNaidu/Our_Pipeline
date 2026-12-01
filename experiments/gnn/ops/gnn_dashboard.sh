#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
. "${utils}/exit_portal.sh" "GNN Swap Dashboard"

# __REPO__ is replaced with the repo path when experiments/gnn/ops/install_dashboard.sh installs this file.
cd __REPO__
pty __REPO__/.venv/bin/python experiments/gnn/dashboard_ext.py --host 127.0.0.1 --port 17100 __ARGS__ 2>&1
