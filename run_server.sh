#!/usr/bin/env bash
# ==============================================================================
# Nexus Compute Coordinator Server Startup Script (Runs on Laptop A)
# ==============================================================================
set -e

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[Nexus Compute] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

# Seed demo company, provider, and sample workloads if not already seeded
.venv/bin/python -m server.seed

# Auto-select an open port (defaults to 8080 so it doesn't collide with other apps on 8000)
PORT=$(.venv/bin/python - << 'EOF'
import os, socket
preferred = [int(os.environ.get("GPUSHARE_PORT", "8080")), 8080, 8000, 8088, 8888, 9000]
for p in preferred:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", p))
            print(p)
            break
        except OSError:
            continue
EOF
)
export GPUSHARE_PORT="${PORT}"

LAN_IP=$(.venv/bin/python -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()" 2>/dev/null || echo "127.0.0.1")

echo "=============================================================================="
echo " Nexus Compute Coordinator Starting on Laptop A (0.0.0.0:${PORT})"
echo "------------------------------------------------------------------------------"
echo " 1. Demo Hub (Open in Browser)       : http://127.0.0.1:${PORT}"
echo " 2. AI Company Portal (Post Jobs)    : http://${LAN_IP}:${PORT}/company"
echo " 3. PC Provider Portal (Accept Jobs) : http://${LAN_IP}:${PORT}/provider"
echo "------------------------------------------------------------------------------"
echo " To connect the Worker Agent (on Laptop B or in a second terminal), copy & run:"
echo "   ./run_agent.sh http://${LAN_IP}:${PORT} 2"
echo "=============================================================================="

exec .venv/bin/uvicorn server.main:app --host 0.0.0.0 --port "${PORT}"
