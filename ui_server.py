"""Product UI server for the Agentic Retail Analyst.

Final product configuration (no experiment knobs):
- gateway model fast/sn (OpenAI-compatible)
- routed business-definition knowledge
- multi-agent flow: supervisor routes to a specialist sub-agent, a
  deterministic verifier checks SQL evidence / lint / numeric sanity, and
  failures escalate to a Senior Analyst sub-agent
- bounded admission control (max concurrent + queue) with 503 + Retry-After

Streams agent execution (reasoning, tool calls, observations, final answer)
over Server-Sent Events and serves the single-page frontend in `web/`.

    set OPENAI_BASE_URL=http://<gateway-host>:9111/v1
    set OPENAI_API_KEY=<gateway virtual key>
    uvicorn ui_server:app --port 7865
"""
import asyncio
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from smolagents.memory import ActionStep

from retail_agent.agent import build_agent
from retail_agent.database import execute_readonly_query
from retail_agent.evaluation import relaxed_results_match
from retail_agent.model_factory import build_model
from retail_agent.multi_agent import SENIOR_ESCALATION_NOTE, route_question, verify_result
from retail_agent.scheduler import BoundedScheduler

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
DATABASE_PATH = PROJECT_ROOT / "data" / "retail.sqlite3"
REPORTS_DIR = PROJECT_ROOT / "reports"
BENCHMARK_DIR = PROJECT_ROOT / "benchmarks"

TOOL_LABELS = {
    "inspect_retail_schema": ("看表结构", "schema"),
    "profile_retail_data": ("数据画像", "schema"),
    "query_retail_data": ("执行 SQL", "sql"),
    "search_retail_definitions": ("检索业务口径", "knowledge"),
    "final_answer": ("生成最终回答", "answer"),
}

AGENT_MODE = "multi"
KNOWLEDGE_MODE = "routed"

MODEL_LOCK = threading.Lock()
MODEL_CACHE: dict[str, Any] = {}
SCHEDULER = BoundedScheduler(
    max_concurrent=int(os.environ.get("RETAIL_UI_MAX_CONCURRENT", "4")),
    max_queue=int(os.environ.get("RETAIL_UI_MAX_QUEUE", "16")),
    timeout_seconds=float(os.environ.get("RETAIL_UI_QUEUE_TIMEOUT", "15")),
)


# --------------------------------------------------------------------------- model
def gateway_model_id() -> str:
    return os.environ.get("RETAIL_UI_MODEL", "fast/sn")


def get_model(model_id: str):
    with MODEL_LOCK:
        if model_id in MODEL_CACHE:
            return MODEL_CACHE[model_id]
        model = build_model(
            "openai-compatible",
            model_id,
            api_base=os.environ.get("OPENAI_BASE_URL"),
        )
        MODEL_CACHE[model_id] = model
        return model


# --------------------------------------------------------------------------- data / benchmark
def _load_all_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for name in ("cases.json", "hard_cases.json"):
        path = BENCHMARK_DIR / name
        if path.exists():
            cases.extend(json.loads(path.read_text(encoding="utf-8")))
    return cases


def _benchmark_summary() -> dict[str, Any]:
    summary: dict[str, Any] = {"cases": len(_load_all_cases())}
    mapping = {
        "dev": ["dev-gateway-multi.json", "dev-gateway-final.json"],
        "test": ["test-gateway-multi.json", "test-gateway-final.json"],
        "hard": ["hard-gateway-multi.json", "hard-gateway-final.json"],
    }
    for split, files in mapping.items():
        for name in files:
            path = REPORTS_DIR / name
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))
                summary[split] = {
                    "passed": report.get("passed_count"),
                    "total": report.get("case_count"),
                    "accuracy": report.get("execution_accuracy"),
                }
                break
    return summary


def _dataset_stats() -> dict[str, Any]:
    try:
        row = execute_readonly_query(
            DATABASE_PATH,
            "SELECT COUNT(*) AS rows_, COUNT(DISTINCT country) AS countries, "
            "COUNT(DISTINCT stock_code) AS products, COUNT(DISTINCT customer_id) AS customers, "
            "MIN(invoice_date) AS first_date, MAX(invoice_date) AS last_date "
            "FROM retail_transactions",
        )["rows"][0]
        return {**row, "period": f"{str(row['first_date'])[:7]} ~ {str(row['last_date'])[:7]}"}
    except Exception:  # noqa: BLE001 - UI should still load without the DB
        return {"rows_": 541909, "countries": 38, "products": 4070, "customers": 4372,
                "period": "2010-12 ~ 2011-12"}


def _examples() -> list[dict[str, str]]:
    wanted = [
        ("dev-01", "基础 · Top-N"),
        ("dev-16", "口径 · 百分比"),
        ("dev-25", "难点 · 两级聚合"),
        ("dev-27", "条件 · 子查询"),
        ("H01", "困难 · 环比窗口"),
        ("H05", "困难 · 份额子查询"),
        ("H07", "困难 · 中位数"),
        ("H11", "困难 · 星期均值"),
        ("test-13", "留出 · 分国家均值"),
    ]
    by_id = {case["id"]: case for case in _load_all_cases()}
    examples = []
    for case_id, tag in wanted:
        case = by_id.get(case_id)
        if case:
            examples.append({"id": case_id, "tag": tag, "question": case["question"], "category": case.get("category", "")})
    return examples


def _check_benchmark(question: str, actual_rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    normalized = " ".join(question.split()).lower()
    for case in _load_all_cases():
        if " ".join(case["question"].split()).lower() == normalized:
            try:
                expected = execute_readonly_query(DATABASE_PATH, case["reference_sql"])["rows"]
                passed = actual_rows is not None and relaxed_results_match(actual_rows, expected)
            except Exception:  # noqa: BLE001
                passed = None
            return {
                "id": case["id"],
                "split": case.get("split"),
                "category": case.get("category"),
                "passed": passed,
            }
    return None


# --------------------------------------------------------------------------- step serialisation
def _parse_observation(tool_name: str, raw: str | None) -> dict[str, Any]:
    if not raw:
        return {"type": "empty"}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {"type": "text", "text": str(raw)[:6000]}
    if tool_name == "query_retail_data":
        if "error" in data:
            return {"type": "sql_error", "sql": data.get("sql"), "error": data.get("error")}
        return {
            "type": "sql_result",
            "sql": data.get("sql"),
            "columns": data.get("columns", []),
            "rows": data.get("rows", [])[:50],
            "row_count": data.get("row_count"),
            "truncated": data.get("truncated"),
            "duration_ms": data.get("duration_ms"),
        }
    if tool_name == "inspect_retail_schema":
        return {"type": "schema", "columns": data.get("columns", []), "profile": data.get("profile", {})}
    if tool_name == "profile_retail_data":
        return {"type": "profile", "profile": data.get("profile", {})}
    if tool_name == "search_retail_definitions":
        return {"type": "definitions", "query": data.get("query"), "results": data.get("results", [])}
    return {"type": "json", "data": data}


def _reasoning_of(message) -> str:
    try:
        raw = getattr(message, "raw", None)
        choices = getattr(raw, "choices", None) or []
        if choices:
            msg = choices[0].message
            return getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
    except Exception:  # noqa: BLE001
        pass
    return ""


def _serialize_step(step: ActionStep) -> dict[str, Any]:
    message = getattr(step, "model_output_message", None)
    calls = []
    for call in getattr(message, "tool_calls", None) or []:
        calls.append(
            {
                "id": getattr(call, "id", None),
                "name": call.function.name,
                "arguments": call.function.arguments,
            }
        )
    tool_name = calls[0]["name"] if calls else None
    label = TOOL_LABELS.get(tool_name or "", (tool_name or "步骤", "default"))
    tokens = getattr(step, "token_usage", None)
    duration_ms = None
    timing = getattr(step, "timing", None)
    try:
        if timing is not None and getattr(timing, "start_time", None) and getattr(timing, "end_time", None):
            duration_ms = round((timing.end_time - timing.start_time) * 1000, 1)
    except Exception:  # noqa: BLE001
        pass
    raw_obs = getattr(step, "observations", None)
    return {
        "step_number": getattr(step, "step_number", None),
        "tool_name": tool_name,
        "tool_label": label[0],
        "tool_kind": label[1],
        "tool_calls": calls,
        "reasoning": _reasoning_of(message),
        "observation": _parse_observation(tool_name or "", raw_obs),
        "duration_ms": duration_ms,
        "tokens": {
            "input": getattr(tokens, "input_tokens", None) if tokens else None,
            "output": getattr(tokens, "output_tokens", None) if tokens else None,
        },
        "error": str(getattr(step, "error", None)) if getattr(step, "error", None) else None,
    }


def _sum_tokens(agent) -> tuple[int, int]:
    input_tokens = 0
    output_tokens = 0
    memory = getattr(agent, "memory", None)
    for step in getattr(memory, "steps", []) or []:
        usage = getattr(step, "token_usage", None)
        if usage is None:
            msg = getattr(step, "model_output_message", None)
            usage = getattr(msg, "token_usage", None) if msg else None
        if usage is not None:
            input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
    return input_tokens, output_tokens


# --------------------------------------------------------------------------- streaming
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _run_multi_agent(req: ChatRequest, emit, release_callback):
    """Supervisor -> specialist -> verifier -> optional Senior escalation."""
    model_id = gateway_model_id()
    step_counter = {"n": 0}

    def next_step_number() -> int:
        step_counter["n"] += 1
        return step_counter["n"]

    try:
        model = get_model(model_id)
        route = route_question(req.question)
        emit(
            "step",
            {
                "step_number": next_step_number(),
                "tool_name": "supervisor",
                "tool_label": "调度子智能体",
                "tool_kind": "route",
                "reasoning": f"Supervisor 意图路由：{route['reason']} → {route['specialist']}",
                "tool_calls": [
                    {"id": None, "name": "route_question", "arguments": {"question": req.question}}
                ],
                "observation": {
                    "type": "route",
                    "domain": route["domain"],
                    "specialist": route["specialist"],
                    "matched": route["matched"],
                    "reason": route["reason"],
                },
                "duration_ms": 0,
                "tokens": {"input": 0, "output": 0},
                "error": None,
            },
        )

        def on_step(step, **kwargs):
            try:
                payload = _serialize_step(step)
                payload["step_number"] = next_step_number()
                payload["specialist"] = route["specialist"]
                emit("step", payload)
            except Exception as exc:  # noqa: BLE001
                emit("step", {"step_number": None, "error": str(exc)})

        started = time.perf_counter()
        error = None
        total_in = 0
        total_out = 0
        agent, audit = build_agent(
            model,
            DATABASE_PATH,
            knowledge_mode=KNOWLEDGE_MODE,
            question=req.question,
            extra_instructions=route["note"],
        )
        agent.step_callbacks.register(ActionStep, on_step)
        try:
            answer = agent.run(req.question)
        except Exception as exc:  # noqa: BLE001
            answer = None
            error = f"{type(exc).__name__}: {exc}"
        i, o = _sum_tokens(agent)
        total_in += i
        total_out += o
        verification = verify_result(req.question, answer, audit)
        escalated = False

        if not verification["ok"]:
            escalated = True
            emit(
                "step",
                {
                    "step_number": next_step_number(),
                    "tool_name": "senior_analyst",
                    "tool_label": "升级兜底 · Senior Analyst",
                    "tool_kind": "escalation",
                    "reasoning": "Verifier 未通过："
                    + "; ".join(verification["issues"])
                    + " → 触发升级兜底，由 Senior Analyst 子智能体重做",
                    "tool_calls": [
                        {"id": None, "name": "escalate", "arguments": {"issues": verification["issues"]}}
                    ],
                    "observation": {
                        "type": "escalation",
                        "issues": verification["issues"],
                        "lint_warnings": verification["lint_warnings"],
                    },
                    "duration_ms": 0,
                    "tokens": {"input": 0, "output": 0},
                    "error": None,
                    "specialist": "SeniorAnalyst · 高级分析专家",
                },
            )
            try:
                senior, senior_audit = build_agent(
                    model,
                    DATABASE_PATH,
                    knowledge_mode=KNOWLEDGE_MODE,
                    question=req.question,
                    extra_instructions=SENIOR_ESCALATION_NOTE,
                )
                senior.step_callbacks.register(ActionStep, on_step)
                answer = senior.run(req.question)
                audit = senior_audit
                verification = verify_result(req.question, answer, audit)
                i, o = _sum_tokens(senior)
                total_in += i
                total_out += o
            except Exception as exc:  # noqa: BLE001
                error = f"escalation failed: {type(exc).__name__}: {exc}"

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        successful = [item for item in audit if "error" not in item and "rows" in item]
        actual_rows = successful[-1]["rows"] if successful else None
        benchmark = _check_benchmark(req.question, actual_rows)
        emit(
            "done",
            {
                "question": req.question,
                "answer": answer,
                "error": error,
                "latency_ms": latency_ms,
                "model_id": model_id,
                "agent_mode": AGENT_MODE,
                "knowledge_mode": KNOWLEDGE_MODE,
                "route": route,
                "verification": verification,
                "escalated": escalated,
                "tokens": {"input": total_in, "output": total_out, "total": total_in + total_out},
                "query_audit": audit,
                "sql_queries": len(audit),
                "failed_sql_queries": sum(1 for item in audit if "error" in item),
                "benchmark": benchmark,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    except Exception as exc:  # noqa: BLE001
        emit("error", {"message": f"{type(exc).__name__}: {exc}"})
    finally:
        release_callback()


app = FastAPI(title="Retail Analyst Agent UI", version="2.0.0")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(index_file)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "database": DATABASE_PATH.is_file(),
        "gateway_configured": bool(os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL")),
        "agent_mode": AGENT_MODE,
        "knowledge_mode": KNOWLEDGE_MODE,
        "scheduler": SCHEDULER.metrics(),
    }


@app.get("/api/config")
def config():
    return {
        "agent_mode": AGENT_MODE,
        "model_id": gateway_model_id(),
        "knowledge_mode": KNOWLEDGE_MODE,
        "knowledge_modes": [
            {"id": "routed", "label": "routed · 路由注入"},
        ],
        "examples": _examples(),
        "dataset": _dataset_stats(),
        "benchmark": _benchmark_summary(),
        "capabilities": [
            {"icon": "⇄", "title": "Supervisor 多智能体调度", "desc": "意图路由到 5 类专家子智能体（时间序列 / 客户 / 商品退货 / 占比 / 销售排行）"},
            {"icon": "✓", "title": "Verifier + 升级兜底", "desc": "确定性校验 SQL 证据、SQL lint 与数值合理性；失败自动升级 Senior Analyst"},
            {"icon": "⚡", "title": "有界并发与限流", "desc": "并发 4 / 排队 16 / 超时 15s；过载返回 503 + Retry-After，不拖垮服务"},
            {"icon": "🔒", "title": "只读 SQL 沙箱", "desc": "SQLite 只读连接 + authorizer 白名单 + SELECT/WITH 限制 + 100 行 / 8s 上限"},
            {"icon": "📚", "title": "业务口径路由注入", "desc": "按问题动态注入 Top-2 业务口径（销售过滤 / 两级聚合 / 份额分母等）"},
            {"icon": "🧪", "title": "评测集 53 题", "desc": "dev 28 / test 13 / hard 12，执行准确率 + 严格匹配双指标"},
        ],
        "tools": [
            {"name": "inspect_retail_schema", "desc": "查看 8 列业务语义 + 数据画像"},
            {"name": "query_retail_data", "desc": "只读 SQL 执行（authorizer / 100 行 / 8s）"},
            {"name": "final_answer", "desc": "终答前需通过 SQL 证据护栏"},
        ],
    }


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    admitted, retry_after, reason = SCHEDULER.acquire()
    if not admitted:
        raise HTTPException(
            status_code=503,
            detail=f"当前并发已满（{reason}），请稍后重试",
            headers={"Retry-After": f"{retry_after:.1f}"},
        )
    loop = asyncio.get_running_loop()
    async_queue: asyncio.Queue = asyncio.Queue()

    def emit(kind: str, payload: dict[str, Any]):
        loop.call_soon_threadsafe(async_queue.put_nowait, (kind, payload))

    threading.Thread(
        target=_run_multi_agent, args=(req, emit, SCHEDULER.release), daemon=True
    ).start()

    async def event_generator():
        while True:
            kind, payload = await async_queue.get()
            data = json.dumps(payload, ensure_ascii=False, default=str)
            yield f"event: {kind}\ndata: {data}\n\n"
            if kind in ("done", "error"):
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
