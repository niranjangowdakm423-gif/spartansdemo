#!/usr/bin/env bash
# ==============================================================================
# Nexus Compute Standalone AI Company Backend Server Startup Script (Runs on Laptop C)
# Usage:
#   ./run_company_server.sh <COORDINATOR_URL> [PORT]
# Example (3-laptop demo on same Wi-Fi/hotspot):
#   ./run_company_server.sh http://10.168.20.38:8080 8080
# ==============================================================================
set -e

cd "$(dirname "$0")"

COORDINATOR_URL="${1:-${COORDINATOR_URL}}"
PORT="${2:-${COMPANY_SERVER_PORT:-8080}}"
COMPANY_API_KEY="${COMPANY_API_KEY:-gpushare-company-live-key-2026}"

if [ -z "${COORDINATOR_URL}" ]; then
  echo "Usage: ./run_company_server.sh <COORDINATOR_URL> [PORT]"
  echo "Example: ./run_company_server.sh http://10.168.20.38:8080 8080"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[Company Server] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install fastapi "uvicorn[standard]" httpx numpy pydantic
fi

LAN_IP=$(.venv/bin/python -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()" 2>/dev/null || echo "0.0.0.0")
PUBLIC_URL="${PUBLIC_URL:-http://${LAN_IP}:${PORT}}"

export COORDINATOR_URL="${COORDINATOR_URL}"
export COMPANY_API_KEY="${COMPANY_API_KEY}"
export PUBLIC_URL="${PUBLIC_URL}"
export COMPANY_SERVER_PORT="${PORT}"

exec .venv/bin/python -m company_server.main \
  --coordinator "${COORDINATOR_URL}" \
  --api-key "${COMPANY_API_KEY}" \
  --public-url "${PUBLIC_URL}" \
  --port "${PORT}"
