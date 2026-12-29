"""Supervisor + specialist sub-agents + deterministic verifier / escalation.

Flow for every question:

    Supervisor (deterministic intent router)
        -> specialist sub-agent (focused prompt for the question domain)
        -> Verifier (SQL evidence + sql_guard lint + numeric sanity)
            ok   -> final answer
            fail -> escalate to a Senior Analyst sub-agent (same model, stricter prompt)

The design keeps the fast, cheap path for normal questions and provides a
measurable fallback path for errors without silently returning wrong answers.
"""
import json
import re
import statistics
import time
from pathlib import Path

from retail_agent.agent import build_agent
from retail_agent.database import execute_readonly_query
from retail_agent.sql_guard import lint_sql

DOMAIN_RULES = [
    (
        "time_series",
        "TimeSeriesAnalyst · 时间序列专家",
        "处理月份/星期/日期/同比环比/累计/连续月份类问题：用 strftime('%Y-%m', invoice_date) 取月份、"
        "substr(invoice_date,1,4) 取年、CASE 映射 strftime('%w') 为星期名；环比/累计用窗口函数 LAG / SUM() OVER。",
        ["month", "weekday", "day of week", "date", "year", "quarter", "growth", "mom", "consecutive", "cumulative"],
    ),
    (
        "customer",
        "CustomerAnalyst · 客户分析专家",
        "处理客户维度：排除 customer_id IS NULL（除非问题问缺失 ID）、COUNT(DISTINCT customer_id)、"
        "按客户聚合/排名、按客户算平均值或 cohort（首次下单月份）。",
        ["customer", "customers", "client", "cohort", "repeat", "newly acquired", "per customer"],
    ),
    (
        "product_returns",
        "ProductAnalyst · 商品与退货专家",
        "处理商品/退货：stock_code 是文本商品码、quantity<0 为退货；退货率需总行数（含正负行）与负数量行数，"
        "先筛选合格商品再聚合；按发票平均商品数用两级子查询。",
        ["product", "products", "stock_code", "stock code", "sku", "return rate", "returns", "returned", "return line", "negative quantity"],
    ),
    (
        "share_ratio",
        "RatioAnalyst · 占比与两级聚合专家",
        "处理占比/百分比/两级聚合：分子限子集、分母是同一销售过滤后的全量；平均发票金额/每发票平均商品数必须先"
        "内层 GROUP BY invoice_no 汇总，再外层 AVG/COUNT；单值题只返回一列。",
        ["percentage", "percent", "share", "ratio", "rate", "proportion", "average invoice", "per invoice", "median", "average number"],
    ),
    (
        "sales_ranking",
        "SalesAnalyst · 销售与排行专家",
        "处理销售/收入/排行：revenue=quantity*unit_price，排除取消单与非正数量；按要求排序、tie-break、LIMIT；"
        "单值题只返回一列。",
        ["highest", "top", "most", "largest", "best", "revenue", "sales", "sold", "units", "rank", "lowest"],
    ),
]

GENERAL_SPECIALIST = (
    "general",
    "GeneralAnalyst · 通用分析专家",
    "按工作流先看 schema，再写一条精确 SQL 执行；单值题只返回一列。",
)


def route_question(question):
    """Deterministic priority-ordered supervisor routing.

    Specific analytical domains (time, customer, product/returns, ratio) take
    precedence over the generic sales/ranking domain, so a question such as
    "which month had the lowest revenue" goes to the time-series specialist.
    """
    text = (question or "").casefold()
    for domain, label, note, keywords in DOMAIN_RULES:
        matched = [kw for kw in keywords if kw in text]
        if matched:
            return {
                "domain": domain,
                "specialist": label,
                "note": note,
                "matched": matched,
                "reason": f"matched {domain} keywords: {', '.join(matched[:5])}",
            }
    return {
        "domain": GENERAL_SPECIALIST[0],
        "specialist": GENERAL_SPECIALIST[1],
        "note": GENERAL_SPECIALIST[2],
        "matched": [],
        "reason": "no domain keyword matched; fallback to general analyst",
    }


SENIOR_ESCALATION_NOTE = (
    "This is the escalated senior review after a failed verification. Re-read the question carefully; "
    "confirm the SQL covers every condition, correct aggregation level (per line item vs per invoice), "
    "ordering/tie-break/LIMIT, ROUND(...,2), and return exactly the requested columns (one column for single-value answers)."
)


def _collect_tokens(agent):
    input_tokens = 0
    output_tokens = 0
    memory = getattr(agent, "memory", None)
    for step in getattr(memory, "steps", []) or []:
        usage = getattr(step, "token_usage", None)
        if usage is None:
            message = getattr(step, "model_output_message", None)
            usage = getattr(message, "token_usage", None) if message else None
        if usage is not None:
            input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
    return input_tokens, output_tokens


def verify_result(question, answer, audit):
    """Deterministic verifier sub-process (no extra LLM call)."""
    issues = []
    successful = [item for item in audit if "error" not in item and "rows" in item]
    if not answer or not str(answer).strip():
        issues.append("empty final answer")
    if not successful:
        issues.append("no successful SQL query")
        return {"ok": False, "issues": issues, "lint_warnings": [], "sql_executed": 0}
    if any("error" in item for item in audit):
        issues.append(f"{sum(1 for item in audit if 'error' in item)} failed SQL attempt(s)")
    last = successful[-1]
    warnings = lint_sql(last.get("sql", ""), question)
    if warnings:
        issues.append("sql lint: " + "; ".join(str(w) for w in warnings))
    rows = last.get("rows") or []
    if rows:
        numeric_cells = [
            v for row in rows for v in row.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if numeric_cells and not re.search(r"\d", str(answer)):
            issues.append("answer contains no number although result rows are numeric")
    return {
        "ok": not issues,
        "issues": issues,
        "lint_warnings": warnings,
        "sql_executed": len(successful),
    }


def run_multi_agent(
    model,
    database_path,
    question,
    knowledge_mode="routed",
    include_examples=True,
    cache=None,
    emit=None,
    specialist_override=None,
):
    """Supervisor -> specialist -> verifier -> optional escalation."""
    route = route_question(question)
    if specialist_override:
        route["domain"] = specialist_override
        route["specialist"] = f"Override · {specialist_override}"
    if emit:
        emit({"type": "route", **route})
    started = time.perf_counter()
    agent, audit = build_agent(
        model,
        database_path,
        include_examples=include_examples,
        knowledge_mode=knowledge_mode,
        question=question,
        cache=cache,
        extra_instructions=route["note"],
    )
    answer = agent.run(question)
    input_tokens, output_tokens = _collect_tokens(agent)
    verification = verify_result(question, answer, audit)
    escalated = False
    senior_attempt = None
    if not verification["ok"]:
        escalated = True
        if emit:
            emit({"type": "escalation", "reason": "; ".join(verification["issues"])})
        senior_agent, senior_audit = build_agent(
            model,
            database_path,
            include_examples=include_examples,
            knowledge_mode=knowledge_mode,
            question=question,
            cache=cache,
            extra_instructions=SENIOR_ESCALATION_NOTE,
        )
        senior_answer = senior_agent.run(question)
        s_in, s_out = _collect_tokens(senior_agent)
        input_tokens += s_in
        output_tokens += s_out
        senior_verification = verify_result(question, senior_answer, senior_audit)
        senior_attempt = {"answer": senior_answer, "verification": senior_verification}
        answer, audit = senior_answer, senior_audit
        verification = senior_verification
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "answer": answer,
        "query_audit": list(audit),
        "route": route,
        "verification": verification,
        "escalated": escalated,
        "senior_attempt": senior_attempt,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def evaluate_multi_agent(model, database_path, cases, knowledge_mode="routed", include_examples=True, cache=None):
    from retail_agent.evaluation import (
        _percentile,
        relaxed_results_match,
        strict_results_match,
    )

    results = []
    route_counter = {}
    for case in cases:
        run = run_multi_agent(
            model,
            database_path,
            case["question"],
            knowledge_mode=knowledge_mode,
            include_examples=include_examples,
            cache=cache,
        )
        audit = run["query_audit"]
        expected = execute_readonly_query(database_path, case["reference_sql"])
        successful = [item for item in audit if "error" not in item and "rows" in item]
        actual = successful[-1] if successful else None
        passed = actual is not None and relaxed_results_match(actual["rows"], expected["rows"])
        strict_passed = actual is not None and strict_results_match(actual["rows"], expected["rows"])
        route = run["route"]
        route_counter[route["domain"]] = route_counter.get(route["domain"], 0) + 1
        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "question": case["question"],
                "passed": passed,
                "strict_passed": strict_passed,
                "route": route,
                "escalated": run["escalated"],
                "verification": run["verification"],
                "agent_answer": run["answer"],
                "executed_queries": audit,
                "expected_rows": expected["rows"],
                "actual_rows": None if actual is None else actual["rows"],
                "latency_ms": run["latency_ms"],
                "sql_query_count": len(audit),
                "failed_sql_query_count": sum(1 for item in audit if "error" in item),
                "input_tokens": run["input_tokens"],
                "output_tokens": run["output_tokens"],
                "error": None,
            }
        )

    total = len(results)
    passed = sum(r["passed"] for r in results)
    strict_passed = sum(r["strict_passed"] for r in results)
    latencies = [r["latency_ms"] for r in results]
    categories = {}
    for r in results:
        bucket = categories.setdefault(r["category"], {"case_count": 0, "passed_count": 0})
        bucket["case_count"] += 1
        bucket["passed_count"] += int(r["passed"])
    for bucket in categories.values():
        bucket["execution_accuracy"] = round(bucket["passed_count"] / bucket["case_count"], 4)
    return {
        "case_count": total,
        "passed_count": passed,
        "execution_accuracy": round(passed / total, 4),
        "strict_passed_count": strict_passed,
        "strict_execution_accuracy": round(strict_passed / total, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        "mean_sql_queries": round(statistics.mean(r["sql_query_count"] for r in results), 2),
        "total_sql_queries": sum(r["sql_query_count"] for r in results),
        "total_failed_sql_queries": sum(r["failed_sql_query_count"] for r in results),
        "cases_with_sql_errors": sum(1 for r in results if r["failed_sql_query_count"] > 0),
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in results), 1),
        "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in results), 1),
        "route_distribution": route_counter,
        "escalation_count": sum(1 for r in results if r["escalated"]),
        "escalation_rate": round(sum(1 for r in results if r["escalated"]) / total, 4),
        "category_breakdown": categories,
        "cases": results,
    }
