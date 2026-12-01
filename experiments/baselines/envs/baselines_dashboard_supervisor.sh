#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
. "${utils}/exit_portal.sh" "Baselines Dashboard"
cd /workspace/Our_Pipeline
pty python3 experiments/baselines/dashboard_simple.py --host 127.0.0.1 --port 17200 2>&1
