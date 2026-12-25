@echo off
chcp 65001 >nul
cd /d "%~dp0"
REM Configure these once before use:
REM   set GPU_HOST=my-gpu-host
REM   set REMOTE_DIR=/path/to/agentic-retail-analyst
REM   set REMOTE_PYTHON=python
REM   set MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
if "%GPU_HOST%"=="" (
  echo Please set GPU_HOST, REMOTE_DIR, REMOTE_PYTHON and MODEL_PATH first.
  exit /b 1
)
echo [1/3] Starting agent API on %GPU_HOST% ...
ssh -o BatchMode=yes %GPU_HOST% "cd %REMOTE_DIR% && (nohup %REMOTE_PYTHON% api_server.py --provider transformers --model-id %MODEL_PATH% --port 8765 > api_server.log 2>&1 &) && echo server-started"
echo [2/3] Opening SSH tunnel 127.0.0.1:8765 ...
start "" ssh -N -L 8765:127.0.0.1:8765 %GPU_HOST%
timeout /t 3 /nobreak >nul
echo [3/3] Starting Gradio UI (remote backend)...
python demo.py --backend remote --remote-url http://127.0.0.1:8765/ask
