#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PHYSFLOW_ROOT_DATA:?Specify an isolated root. For Stage 1 use python scripts/replay.py}"
DB_DIR="$DATA_DIR/db"
LOG_DIR="$DATA_DIR/logs"
PID_FILE="$DATA_DIR/run.pid"
PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"

mkdir -p "$DB_DIR" "$LOG_DIR"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "PhysFlow 已在后台运行中 (PID=$(cat "$PID_FILE"))"
  exit 0
fi

export PHYSFLOW_DATA_DIR="$DB_DIR"
cd "$APP_DIR"
nohup python3 -m uvicorn backend.main:app --host "$HOST" --port "$PORT" \
  > "$LOG_DIR/server.out.log" 2> "$LOG_DIR/server.err.log" &

echo $! > "$PID_FILE"
sleep 1
echo "PhysFlow 已后台挂起 (PID=$(cat "$PID_FILE")) -> http://127.0.0.1:$PORT/index.html"
