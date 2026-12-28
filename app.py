"""FastAPI service wrapper for the retail analytics agent.

Production-oriented endpoints:
    GET  /health       - readiness, config, and model-loaded flag
    GET  /stats        - last request trace (backward compatible)
    GET  /metrics      - aggregated latency (P50/P95), error rates, tokens, cache stats
    GET  /traces       - recent persisted request traces (SQLite WAL)
    POST /ask          - synchronous JSON response with request_id + SQL trace
    POST /ask/stream   - Server-Sent Events (start / sql_executed / done / error)

Hardening:
- Double-checked locking fixes concurrent cold-start double model loading.
- SQLite WAL TraceStore persists telemetry across restarts.
- Sliding-window per-client rate limiter (returns 429 + Retry-After).
- Optional Bearer auth via RETAIL_API_TOKEN (off by default for local dev).
- Thread-safe LRU+TTL QueryCache wired into built agents.
"""
import json
import os
import secrets
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from retail_agent.agent import build_agent
from retail_agent.database import QueryCache
from retail_agent.evaluation import _collect_token_usage
from retail_agent.model_factory import build_model
from retail_agent.trace_store import TraceStore

PROJECT_ROOT = Path(__file__).resolve().parent


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    request_id: str | None = None
    question: str
    answer: str | None
    query_audit: list[dict[str, Any]]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


def _truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def estimate_cost_usd(input_tokens, output_tokens, input_per_million=0.14, output_per_million=0.28):
    """Estimate USD cost using configurable per-1M-token pricing (default: DeepSeek/small API tier)."""
    return round(
        (input_tokens * input_per_million + output_tokens * output_per_million) / 1_000_000,
        6,
    )


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests=60, window_seconds=60.0):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(0.01, self.window_seconds - (now - bucket[0]))
                return False, retry_after
            bucket.append(now)
            return True, 0.0


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def create_app(
    agent_factory=None,
    *,
    trace_db_path=None,
    rate_limit_requests=None,
    rate_limit_window_seconds=60.0,
    api_token=None,
    cache_maxsize=128,
    cache_ttl_seconds=300.0,
):
    """Build the FastAPI app. `agent_factory` returns (agent, audit_list) for tests."""
    state = {"agent": None, "audit": None, "last_trace": None}
    init_lock = threading.Lock()
    run_lock = threading.Lock()
    provider = os.environ.get("RETAIL_PROVIDER", "transformers")
    model_id = os.environ.get("RETAIL_MODEL_ID", "")
    knowledge_mode = os.environ.get(
        "RETAIL_KNOWLEDGE_MODE",
        "tool" if _truthy(os.environ.get("RETAIL_WITH_KNOWLEDGE", "")) else "none",
    )
    with_knowledge = knowledge_mode == "tool"
    resolved_token = api_token if api_token is not None else os.environ.get("RETAIL_API_TOKEN", "").strip()
    max_rpm = rate_limit_requests
    if max_rpm is None:
        max_rpm = int(os.environ.get("RETAIL_RATE_LIMIT_RPM", "60"))
    limiter = SlidingWindowRateLimiter(max_requests=max_rpm, window_seconds=rate_limit_window_seconds)
    query_cache = QueryCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)

    resolved_trace_db = (
        Path(trace_db_path)
        if trace_db_path is not None
        else Path(os.environ.get("RETAIL_TRACE_DB", str(PROJECT_ROOT / "data" / "traces.sqlite3")))
    )
    trace_store = TraceStore(resolved_trace_db)

    def ensure_agent():
        # Double-checked locking prevents concurrent cold-start double model load.
        if state["agent"] is not None:
            return state["agent"], state["audit"]
        with init_lock:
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
                    database = os.environ.get(
                        "RETAIL_DB", str(PROJECT_ROOT / "data" / "retail.sqlite3")
                    )
                    agent, audit = build_agent(
                        model,
                        database,
                        knowledge_mode="tool" if with_knowledge else "none",
                        cache=query_cache,
                    )
                state["agent"], state["audit"] = agent, audit
            return state["agent"], state["audit"]

    def verify_auth(authorization: str | None = Header(default=None)):
        if not resolved_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        supplied = authorization.removeprefix("Bearer ").strip()
        if not secrets.compare_digest(supplied, resolved_token):
            raise HTTPException(status_code=403, detail="Invalid Bearer token")

    def enforce_rate_limit(request: Request):
        client_key = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_key)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": f"{retry_after:.2f}"},
            )

    def execute_question(question: str):
        request_id = str(uuid.uuid4())
        agent, audit = ensure_agent()
        with run_lock:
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
            input_tokens, output_tokens = _collect_token_usage(agent)
        cost_usd = estimate_cost_usd(input_tokens, output_tokens)
        state["last_trace"] = {
            "request_id": request_id,
            "question": question,
            "latency_ms": latency_ms,
            "sql_queries": len(trace),
            "failed_sql_queries": sum(1 for item in trace if "error" in item),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": cost_usd,
        }
        trace_store.record(
            request_id=request_id,
            question=question,
            answer=answer,
            query_audit=trace,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost_usd,
            error=error,
        )
        return AskResponse(
            request_id=request_id,
            question=question,
            answer=answer,
            query_audit=trace,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost_usd,
            error=error,
        )

    app = FastAPI(
        title="Agentic Retail Analyst API",
        description="Tool-calling SQL analytics agent over the UCI Online Retail dataset.",
        version="1.2.0",
    )
    app.state.trace_store = trace_store
    app.state.query_cache = query_cache

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "provider": provider,
            "model_id": model_id or None,
            "with_knowledge": with_knowledge,
            "knowledge_mode": knowledge_mode,
            "auth_enabled": bool(resolved_token),
            "loaded": state["agent"] is not None,
        }

    @app.get("/stats")
    def stats():
        if state["last_trace"] is None:
            return {"last_trace": None}
        return {"last_trace": state["last_trace"]}

    @app.get("/metrics", dependencies=[Depends(verify_auth)])
    def metrics():
        return {
            "service": trace_store.metrics(),
            "query_cache": query_cache.stats(),
        }

    @app.get("/traces", dependencies=[Depends(verify_auth)])
    def traces(limit: int = Query(default=20, ge=1, le=200)):
        return {"traces": trace_store.recent(limit=limit)}

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_auth), Depends(enforce_rate_limit)])
    def ask(payload: AskRequest):
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be blank")
        try:
            return execute_question(question)
        except Exception as exc:  # noqa: BLE001 - configuration error surfaced to caller
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/ask/stream", dependencies=[Depends(verify_auth), Depends(enforce_rate_limit)])
    def ask_stream(payload: AskRequest):
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be blank")
        try:
            ensure_agent()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

        def event_gen():
            request_id = str(uuid.uuid4())
            yield _format_sse("start", {"request_id": request_id, "question": question})
            try:
                response = execute_question(question)
                for idx, item in enumerate(response.query_audit, start=1):
                    yield _format_sse("sql_executed", {"index": idx, **item})
                if response.error:
                    yield _format_sse("error", {"request_id": response.request_id, "error": response.error})
                yield _format_sse("done", response.model_dump())
            except Exception as exc:  # noqa: BLE001
                yield _format_sse("error", {"request_id": request_id, "error": f"{type(exc).__name__}: {exc}"})

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    return app


app = create_app()
