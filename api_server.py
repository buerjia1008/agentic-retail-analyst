"""Minimal HTTP wrapper around the retail agent, intended for local demos over an SSH tunnel.

Start on a GPU host:
    python api_server.py --provider transformers --model-id /path/to/Qwen2.5-7B-Instruct --port 8765

From the laptop:
    ssh -N -L 8765:127.0.0.1:8765 gpu-host

Then run the Gradio UI locally:
    python demo.py --backend remote --remote-url http://127.0.0.1:8765/ask

The server binds to 127.0.0.1 by default, so it is not exposed on the network.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from retail_agent.agent import build_agent
from retail_agent.model_factory import build_model

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="HTTP wrapper for the retail agent demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--provider", choices=("transformers", "openai-compatible"), default="transformers")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--api-base")
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data" / "retail.sqlite3")
    parser.add_argument("--warmup", action="store_true", help="Load the model before serving.")
    args = parser.parse_args()

    state = {"agent": None, "audit": None}

    def ensure_agent():
        if state["agent"] is None:
            model = build_model(
                args.provider,
                args.model_id,
                revision=args.revision,
                api_base=args.api_base,
            )
            agent, audit = build_agent(model, args.database)
            state["agent"] = agent
            state["audit"] = audit
        return state["agent"], state["audit"]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "provider": args.provider,
                        "model_id": args.model_id,
                        "loaded": state["agent"] is not None,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/ask":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                question = str(body.get("question", "")).strip()
                if not question:
                    self._send(400, {"error": "question is required"})
                    return
                agent, audit = ensure_agent()
                audit.clear()
                started = time.perf_counter()
                error = None
                try:
                    answer = agent.run(question)
                except Exception as exc:  # noqa: BLE001 - surface agent errors to the UI
                    answer = None
                    error = f"{type(exc).__name__}: {exc}"
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                self._send(
                    200,
                    {
                        "question": question,
                        "answer": answer,
                        "query_audit": audit.copy(),
                        "latency_ms": latency_ms,
                        "error": error,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, fmt, *format_args):
            return

    if args.warmup:
        print("Loading model and tools ...", flush=True)
        ensure_agent()
        print("Model ready.", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Retail agent API listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
