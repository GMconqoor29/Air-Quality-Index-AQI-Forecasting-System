#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo " Starting Real-Time AIoT AQI Forecasting System (Hanoi)"
echo " - Backend API (OpenAQ 4946813 + ESP32 + 10 Models): :5000"
echo " - React Dashboard (Vite)                          : :5173"
echo "============================================================"

cleanup() {
    echo ""
    echo "Stopping services..."
    kill $(jobs -p) 2>/dev/null || true
}
trap cleanup EXIT INT TERM

.venv/bin/python src/serving/server.py &
BACKEND_PID=$!

echo "Waiting for Backend API (http://127.0.0.1:5000/api/health)..."
for i in $(seq 1 60); do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "Backend API exited unexpectedly during startup."
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:5000/api/health" >/dev/null 2>&1; then
        echo "Backend API is ready."
        break
    fi
    sleep 1
done

cd "$ROOT_DIR/frontend"
npm run dev

