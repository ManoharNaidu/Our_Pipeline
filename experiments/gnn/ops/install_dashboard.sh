#!/usr/bin/env bash
# Install the read-only Exp1 dashboard (experiments/gnn/dashboard_ext.py) as a supervisor service on a Vast instance.
#     DASH_PORT=<free normal external port> bash experiments/gnn/ops/install_dashboard.sh
# Extra dashboard_ext.py arguments go in DASH_ARGS, e.g. DASH_ARGS='--arms "amazon_musical_*" --queue experiments/gnn/runs/queue_stage2_80gb'
# Pick a free port with:  vast-capabilities | jq '.instance.open_ports[]|select(.in_use==false)'
# With DASH_PORT the service sits behind the Caddy auth edge (open it with ?token=$OPEN_BUTTON_TOKEN). Without it,
# nothing is exposed: run the dashboard by hand on 127.0.0.1:17100 and reach it through SSH forwarding.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO"

if [[ ! -d /etc/supervisor/conf.d || ! -f /etc/portal.yaml ]]; then
  echo "no supervisor/portal here; run: nohup .venv/bin/python experiments/gnn/dashboard_ext.py --port 17100 &"
  exit 0
fi
PORT=${DASH_PORT:-}
if [[ -z $PORT ]]; then
  echo "DASH_PORT not set: the service would be skipped (exit_portal.sh needs 'GNN Swap Dashboard' in /etc/portal.yaml)."
  echo "Run it by hand on loopback and SSH-forward port 17100:"
  echo "  nohup .venv/bin/python experiments/gnn/dashboard_ext.py --host 127.0.0.1 --port 17100 > experiments/gnn/runs/logs/dashboard.log 2>&1 &"
  exit 0
fi

sed -e "s|__REPO__|$REPO|g" -e "s|__ARGS__|${DASH_ARGS:-}|g" experiments/gnn/ops/gnn_dashboard.sh > /opt/supervisor-scripts/gnn_dashboard.sh
chmod +x /opt/supervisor-scripts/gnn_dashboard.sh
cp experiments/gnn/ops/gnn_dashboard.conf /etc/supervisor/conf.d/gnn_dashboard.conf
cp /etc/portal.yaml "/etc/portal.yaml.bak.$(date +%s)"
python3 -c "import yaml; d=yaml.safe_load(open('/etc/portal.yaml')) or {'applications':{}}; d.setdefault('applications',{})['GNN Swap Dashboard']={'hostname':'localhost','external_port':$PORT,'internal_port':17100,'open_path':'/','name':'GNN Swap Dashboard'}; yaml.safe_dump(d, open('/etc/portal.yaml','w'), sort_keys=False)"
supervisorctl restart caddy
supervisorctl reread && supervisorctl update
echo "dashboard: http://\$PUBLIC_IPADDR:\$VAST_TCP_PORT_$PORT/?token=\$OPEN_BUTTON_TOKEN"
