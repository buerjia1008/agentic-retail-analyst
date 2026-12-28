"""Retroactive evaluator & report comparator for agentic-retail-analyst.

Reads all saved evaluation JSON reports in `reports/` and computes:
1. Side-by-side accuracy, strict accuracy, Wilson/Bootstrap 95% CI, latency
   (mean/median/P95), SQL error rates, token totals, and estimated API cost.
2. Automated prose-vs-SQL consistency audit: checks whether numeric values
   stated in the model's `agent_answer` match numbers present in `actual_rows`
   (catching silent answer-vs-SQL contradictions like baseline `dev-15`).
3. Static SQL pitfall lint summary across all executed final queries.
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

from retail_agent.sql_guard import lint_sql

PROJECT_ROOT = Path(__file__).resolve().parent
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_IGNORE_SMALL_INTS = {1, 2, 3, 4, 5, 2010, 2011, 1000, 1000000}


def wilson_ci_95(passed, total):
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = passed / total
    denom = 1 + (z * z) / total
    center = (p + (z * z) / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + (z * z) / (4 * total)) / total) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_ci_95(outcomes, iterations=2000, seed=2026):
    if not outcomes:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(outcomes)
    means = []
    for _ in range(iterations):
        sample = [outcomes[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * (iterations - 1))]
    hi = means[int(0.975 * (iterations - 1))]
    return [round(lo, 4), round(hi, 4)]


def estimate_cost_usd(input_tokens, output_tokens, input_per_m=0.14, output_per_m=0.28):
    return round((input_tokens * input_per_m + output_tokens * output_per_m) / 1_000_000, 5)


def _extract_row_numbers(rows):
    nums = set()
    for row in rows or []:
        for val in row.values():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                nums.add(round(float(val), 2))
                nums.add(round(float(val), 0))
    return nums


def check_prose_number_consistency(case):
    """Return any substantial numbers in `agent_answer` missing from `actual_rows`."""
    answer = str(case.get("agent_answer") or "")
    actual_rows = case.get("actual_rows") or []
    if not answer or not actual_rows:
        return []
    row_nums = _extract_row_numbers(actual_rows)
    # Also accept year/month parts present in string columns (e.g. '2011-11').
    for row in actual_rows:
        for val in row.values():
            if isinstance(val, str):
                for m in _NUMBER_RE.findall(val):
                    try:
                        row_nums.add(round(float(m.replace(",", "")), 2))
                    except ValueError:
                        pass
    mismatches = []
    for raw in _NUMBER_RE.findall(answer):
        try:
            num = float(raw.replace(",", ""))
        except ValueError:
            continue
        if num in _IGNORE_SMALL_INTS and float(num).is_integer():
            continue
        # Skip numbers that appear verbatim in the question (e.g., threshold > 10, > 100).
        question = str(case.get("question") or "")
        if raw in question:
            continue
        if round(num, 2) not in row_nums and round(num, 0) not in row_nums:
            mismatches.append(raw)
    return mismatches


def analyze_report(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "execution_accuracy" not in data:
        return None
    cases = data.get("cases", [])
    outcomes = [1 if c.get("passed") else 0 for c in cases]
    in_tok = int(data.get("total_input_tokens") or 0)
    out_tok = int(data.get("total_output_tokens") or 0)

    prose_flags = []
    lint_flags = []
    for c in cases:
        mismatches = check_prose_number_consistency(c)
        if mismatches:
            prose_flags.append({"id": c["id"], "passed": c.get("passed"), "unmatched_numbers": mismatches})
        queries = c.get("executed_queries") or []
        successful = [q for q in queries if "error" not in q and "rows" in q]
        if successful:
            warnings = lint_sql(successful[-1].get("sql", ""), c.get("question", ""))
            if warnings:
                lint_flags.append({"id": c["id"], "passed": c.get("passed"), "warnings": warnings})

    return {
        "file": Path(path).name,
        "split": data.get("split"),
        "passed_count": data["passed_count"],
        "case_count": data["case_count"],
        "execution_accuracy": data["execution_accuracy"],
        "wilson_ci_95": wilson_ci_95(data["passed_count"], data["case_count"]),
        "bootstrap_ci_95": bootstrap_ci_95(outcomes),
        "strict_passed_count": data["strict_passed_count"],
        "strict_execution_accuracy": data["strict_execution_accuracy"],
        "cases_with_sql_errors": data.get("cases_with_sql_errors", 0),
        "total_failed_sql_queries": data.get("total_failed_sql_queries", 0),
        "mean_latency_ms": data.get("mean_latency_ms"),
        "p95_latency_ms": data.get("p95_latency_ms"),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "estimated_cost_usd_deepseek_tier": estimate_cost_usd(in_tok, out_tok) if (in_tok or out_tok) else None,
        "prose_number_flags": prose_flags,
        "sql_lint_flags": lint_flags,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare saved retail-agent evaluation reports.")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "report-comparison.json")
    args = parser.parse_args()

    summaries = []
    for path in sorted(args.reports_dir.glob("*.json")):
        if path.name == args.output.name:
            continue
        item = analyze_report(path)
        if item is not None:
            summaries.append(item)

    report = {
        "metric": "Retroactive statistical comparison (Wilson/Bootstrap 95% CI, cost estimate, prose-vs-SQL audit, SQL lint).",
        "pricing_assumption_usd_per_1m": {"input": 0.14, "output": 0.28},
        "reports": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for s in summaries:
        print(
            f"{s['file']:34s} | {s['split']:4s} | {s['passed_count']:2d}/{s['case_count']:2d} "
            f"({s['execution_accuracy']*100:5.1f}%) CI95={s['wilson_ci_95']} | "
            f"sql_err={s['cases_with_sql_errors']} | prose_flags={len(s['prose_number_flags'])} | "
            f"lint_flags={len(s['sql_lint_flags'])} | cost=${s['estimated_cost_usd_deepseek_tier']}"
        )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
