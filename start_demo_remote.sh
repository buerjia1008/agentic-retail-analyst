#!/usr/bin/env bash
# Start the model API on a GPU host, open a tunnel, then launch the local UI.
# Required env vars: GPU_HOST, REMOTE_DIR, REMOTE_PYTHON, MODEL_PATH
set -e
cd "$(dirname "$0")"
: "${GPU_HOST:?set GPU_HOST (ssh config alias or user@host)}"
: "${REMOTE_DIR:?set REMOTE_DIR (path to agentic-retail-analyst on the GPU host)}"
: "${REMOTE_PYTHON:?set REMOTE_PYTHON (python executable on the GPU host)}"
: "${MODEL_PATH:?set MODEL_PATH (local model directory on the GPU host)}"

ssh -o BatchMode=yes "$GPU_HOST" "cd $REMOTE_DIR && (nohup $REMOTE_PYTHON api_server.py --provider transformers --model-id $MODEL_PATH --port 8765 > api_server.log 2>&1 &)"
echo "API server starting on $GPU_HOST; opening SSH tunnel..."
ssh -N -L 8765:127.0.0.1:8765 "$GPU_HOST" &
TUNNEL_PID=$!
trap 'kill $TUNNEL_PID 2>/dev/null || true' EXIT
sleep 3
python demo.py --backend remote --remote-url http://127.0.0.1:8765/ask
