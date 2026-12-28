import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from smolagents.utils import AgentError

from retail_agent.database import execute_readonly_query


NUMERIC_TOLERANCE = 0.011


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalize_scalar(value, decimals=6):
    if isinstance(value, float):
        return round(value, decimals)
    return value


def canonical_row(row, decimals=2):
    """Order- and column-order-insensitive row key used for execution accuracy.

    Numeric values are compared at the precision requested by the questions
    (two decimals) so rounding differences such as 43.1 vs 43.10 do not count
    as failures. Strings and integers are compared exactly.
    """
    values = []
    for value in row.values():
        if _is_number(value):
            values.append(("num", round(float(value), decimals)))
        else:
            values.append(("str", str(value)))
    return tuple(sorted(values))


def normalize_rows(rows):
    return [tuple(_normalize_scalar(value) for value in row.values()) for row in rows]


def strict_results_match(actual, expected):
    return normalize_rows(actual) == normalize_rows(expected)


def relaxed_results_match(actual, expected):
    if len(actual) != len(expected):
        return False
    actual_keys = sorted(canonical_row(row) for row in actual)
    expected_keys = sorted(canonical_row(row) for row in expected)
    return actual_keys == expected_keys


def results_match(actual, expected):
    """Backwards-compatible alias for the primary (relaxed) metric."""
    return relaxed_results_match(actual, expected)


def load_cases(path, split):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = [case for case in cases if case["split"] == split]
    if not selected:
        raise ValueError(f"No evaluation cases found for split '{split}'.")
    return selected


def _percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(0, index)]




def _collect_token_usage(agent):
    """Sum input/output tokens reported by smolagents steps for the current run."""
    input_tokens = 0
    output_tokens = 0
    memory = getattr(agent, "memory", None)
    for step in getattr(memory, "steps", []) or []:
        usage = getattr(step, "token_usage", None)
        if usage is None:
            message = getattr(step, "model_output_message", None)
            usage = getattr(message, "token_usage", None)
        if usage is None:
            continue
        input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
    return input_tokens, output_tokens

def _failure_type(passed, error, actual):
    if passed:
        return "passed"
    if error:
        return "agent_error"
    if actual is None:
        return "no_successful_query"
    return "wrong_result"


def evaluate_agent(agent, query_audit, database_path, cases):
    results = []
    for case in cases:
        query_audit.clear()
        error = None
        started = time.perf_counter()
        try:
            answer = agent.run(case["question"])
        except AgentError as exception:
            answer = None
            error = f"{type(exception).__name__}: {exception}"
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        input_tokens, output_tokens = _collect_token_usage(agent)

        expected = execute_readonly_query(database_path, case["reference_sql"])
        successful_queries = [
            item for item in query_audit if "error" not in item and "rows" in item
        ]
        failed_queries = [item for item in query_audit if "error" in item]
        actual = successful_queries[-1] if successful_queries else None
        passed = actual is not None and relaxed_results_match(actual["rows"], expected["rows"])
        strict_passed = actual is not None and strict_results_match(actual["rows"], expected["rows"])
        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "question": case["question"],
                "passed": passed,
                "strict_passed": strict_passed,
                "failure_type": _failure_type(passed, error, actual),
                "agent_answer": answer,
                "executed_queries": query_audit.copy(),
                "expected_rows": expected["rows"],
                "actual_rows": None if actual is None else actual["rows"],
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "sql_query_count": len(query_audit),
                "failed_sql_query_count": len(failed_queries),
                "error": error,
            }
        )

    total = len(results)
    passed = sum(result["passed"] for result in results)
    strict_passed = sum(result["strict_passed"] for result in results)
    latencies = [result["latency_ms"] for result in results]

    categories = defaultdict(lambda: {"case_count": 0, "passed_count": 0})
    for result in results:
        bucket = categories[result["category"]]
        bucket["case_count"] += 1
        bucket["passed_count"] += int(result["passed"])
    for bucket in categories.values():
        bucket["execution_accuracy"] = round(
            bucket["passed_count"] / bucket["case_count"], 4
        )

    return {
        "case_count": total,
        "passed_count": passed,
        "execution_accuracy": round(passed / total, 4),
        "strict_passed_count": strict_passed,
        "strict_execution_accuracy": round(strict_passed / total, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        "mean_sql_queries": round(
            statistics.mean(result["sql_query_count"] for result in results), 2
        ),
        "total_input_tokens": sum(result["input_tokens"] for result in results),
        "total_output_tokens": sum(result["output_tokens"] for result in results),
        "mean_input_tokens": round(
            statistics.mean(result["input_tokens"] for result in results), 1
        ),
        "mean_output_tokens": round(
            statistics.mean(result["output_tokens"] for result in results), 1
        ),
        "total_sql_queries": sum(result["sql_query_count"] for result in results),
        "total_failed_sql_queries": sum(
            result["failed_sql_query_count"] for result in results
        ),
        "cases_with_sql_errors": sum(
            1 for result in results if result["failed_sql_query_count"] > 0
        ),
        "category_breakdown": dict(sorted(categories.items())),
        "cases": results,
    }


def evaluate_routed_agent(
    model,
    database_path,
    cases,
    *,
    include_examples=True,
    planning_interval=None,
):
    """Evaluate the agent with deterministic per-question business-rule routing."""
    from retail_agent.agent import build_agent

    results = []
    for case in cases:
        agent, query_audit = build_agent(
            model,
            database_path,
            include_examples=include_examples,
            planning_interval=planning_interval,
            knowledge_mode="routed",
            question=case["question"],
        )
        single = evaluate_agent(agent, query_audit, database_path, [case])
        results.extend(single["cases"])

    total = len(results)
    passed = sum(r["passed"] for r in results)
    strict_passed = sum(r["strict_passed"] for r in results)
    latencies = [r["latency_ms"] for r in results]
    categories = defaultdict(lambda: {"case_count": 0, "passed_count": 0})
    for r in results:
        b = categories[r["category"]]
        b["case_count"] += 1
        b["passed_count"] += int(r["passed"])
    for b in categories.values():
        b["execution_accuracy"] = round(b["passed_count"] / b["case_count"], 4)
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
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in results), 1),
        "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in results), 1),
        "total_sql_queries": sum(r["sql_query_count"] for r in results),
        "total_failed_sql_queries": sum(r["failed_sql_query_count"] for r in results),
        "cases_with_sql_errors": sum(1 for r in results if r["failed_sql_query_count"] > 0),
        "category_breakdown": dict(sorted(categories.items())),
        "cases": results,
    }
