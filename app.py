"""FastAPI service wrapper for the retail analytics agent.

Run locally / on a GPU host:
    export RETAIL_PROVIDER=transformers
    export RETAIL_MODEL_ID=/path/to/Qwen2.5-7B-Instruct
    uvicorn app:app --host 127.0.0.1 --port 8000

Or with an OpenAI-compatible provider (no local weights):
    export RETAIL_PROVIDER=openai-compatible
    export OPENAI_API_KEY=...
    export RETAIL_MODEL_ID=<provider-model-id>
    uvicorn app:app --port 8000

Environment variables:
    RETAIL_PROVIDER        transformers | openai-compatible   (default: transformers)
    RETAIL_MODEL_ID        model path or model id               (required for /ask)
    RETAIL_REVISION        revision for transformers            (default: main)
    RETAIL_API_BASE        base URL for openai-compatible       (optional)
    RETAIL_DB              path to retail.sqlite3               (default: data/retail.sqlite3)
    RETAIL_WITH_KNOWLEDGE  1/true to add search_retail_definitions
"""
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retail_agent.agent import build_agent
from retail_agent.model_factory import build_model

PROJECT_ROOT = Path(__file__).resolve().parent


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    question: str
    answer: str | None
    query_audit: list[dict[str, Any]]
    latency_ms: float
    error: str | None = None


def _truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def create_app(agent_factory=None):
    """Build the FastAPI app. `agent_factory` returns (agent, audit_list) for tests."""
    state = {"agent": None, "audit": None, "last_trace": None}
    lock = threading.Lock()
    provider = os.environ.get("RETAIL_PROVIDER", "transformers")
    model_id = os.environ.get("RETAIL_MODEL_ID", "")
    with_knowledge = _truthy(os.environ.get("RETAIL_WITH_KNOWLEDGE", ""))

    def ensure_agent():
        if state["agent"] is None:
            if agent_factory is not None:
                agent, audit = agent_factory()
            else:
                if not model_id:
                    raise RuntimeError("RETAIL_MODEL_ID is not set")
                model = build_model(
                    provider,
                    model_id,
                    revision=os.environ.get("RETAIL_REVISION", "main"),
                    api_base=os.environ.get("RETAIL_API_BASE"),
                )
                database = os.environ.get("RETAIL_DB", str(PROJECT_ROOT / "data" / "retail.sqlite3"))
                agent, audit = build_agent(
                    model, database, include_knowledge=with_knowledge
                )
            state["agent"], state["audit"] = agent, audit
        return state["agent"], state["audit"]

    app = FastAPI(
        title="Agentic Retail Analyst API",
        description="Tool-calling SQL analytics agent over the UCI Online Retail dataset.",
        version="1.0.0",
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "provider": provider,
            "model_id": model_id or None,
            "with_knowledge": with_knowledge,
            "loaded": state["agent"] is not None,
        }

    @app.get("/stats")
    def stats():
        if state["last_trace"] is None:
            return {"last_trace": None}
        return {"last_trace": state["last_trace"]}

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest):
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be blank")
        try:
            agent, audit = ensure_agent()
        except Exception as exc:  # noqa: BLE001 - configuration error surfaced to caller
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

        with lock:
            audit.clear()
            started = time.perf_counter()
            error = None
            try:
                answer = agent.run(question)
            except Exception as exc:  # noqa: BLE001 - return agent failures as data
                answer = None
                error = f"{type(exc).__name__}: {exc}"
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            trace = audit.copy()

        state["last_trace"] = {
            "question": question,
            "latency_ms": latency_ms,
            "sql_queries": len(trace),
            "failed_sql_queries": sum(1 for item in trace if "error" in item),
        }
        return AskResponse(
            question=question,
            answer=answer,
            query_audit=trace,
            latency_ms=latency_ms,
            error=error,
        )

    return app


app = create_app()
