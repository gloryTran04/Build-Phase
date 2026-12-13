#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8000}"

if [[ "${1:-}" == "--dev" ]]; then
  echo "[SpotlightQC] Starting FastAPI (:8000) + Vite HMR (:5173)..."
  .venv/bin/uvicorn src.api.server:app --host 127.0.0.1 --port "$PORT" --reload &
  API_PID=$!
  trap 'kill $API_PID 2>/dev/null || true' EXIT
  npm --prefix web run dev
else
  if [[ ! -f "web/dist/index.html" ]]; then
    echo "[SpotlightQC] Building production React + Shadcn UI bundle..."
    npm --prefix web run build
  fi
  echo "[SpotlightQC] Launching SpotlightQC v2.0 Web App at http://127.0.0.1:${PORT}"
  exec .venv/bin/uvicorn src.api.server:app --host 127.0.0.1 --port "$PORT"
fi
