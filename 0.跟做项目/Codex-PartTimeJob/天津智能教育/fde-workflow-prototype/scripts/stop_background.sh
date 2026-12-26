#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PHYSFLOW_ROOT_DATA:-$APP_DIR/client_data}"
PID_FILE="$DATA_DIR/run.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "未找到 run.pid，服务未运行。"
  exit 0
fi

PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  echo "已停止 PhysFlow 后台服务 (PID=$PID)"
fi
rm -f "$PID_FILE"
