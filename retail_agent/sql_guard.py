"""Deterministic SQL diagnostics and static pitfall linting for the retail agent.

Provides actionable error hints when SQLite rejects a query (for example the
`dev-25` subquery scoping error where `country` is grouped in the outer query
without being projected by the inner subquery) and lightweight non-blocking
lint warnings for common business-logic mistakes.
"""
import re

VALID_COLUMNS = frozenset(
    {
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "customer_id",
        "country",
    }
)

_MISSING_COL_RE = re.compile(r"no such column:\s*(?:[a-zA-Z_]\w*\.)?([a-zA-Z_]\w*)", re.IGNORECASE)
_MISSING_TABLE_RE = re.compile(r"no such table:\s*([a-zA-Z_]\w*)", re.IGNORECASE)
_DENIED_FUNC_RE = re.compile(r"not authorized to use function:\s*([a-zA-Z_]\w*)", re.IGNORECASE)
_SUBQUERY_FROM_RE = re.compile(r"\bFROM\s*\(", re.IGNORECASE)
_GROUP_BY_INVOICE_RE = re.compile(r"\bGROUP\s+BY\b[^;]*\binvoice_no\b", re.IGNORECASE)
_AVG_LINE_RE = re.compile(r"\bAVG\s*\(\s*(?:[a-zA-Z_]\w*\.)?quantity\s*\*\s*(?:[a-zA-Z_]\w*\.)?unit_price\s*\)", re.IGNORECASE)
_WEEKDAY_RAW_RE = re.compile(r"strftime\s*\(\s*'%w'\s*,", re.IGNORECASE)
_ROUND_RE = re.compile(r"\bROUND\s*\(", re.IGNORECASE)
_PER_INVOICE_Q_RE = re.compile(r"\b(average|avg)\b.*\binvoice\b|\bper\s+invoice\b", re.IGNORECASE)
_ROUND_2_Q_RE = re.compile(r"round(?:ed)?\s+to\s+2\s+decimals|percentage|share", re.IGNORECASE)
_WEEKDAY_NAME_Q_RE = re.compile(r"weekday name|day of the week", re.IGNORECASE)


def diagnose_sql_error(sql, error_message):
    """Return a targeted repair hint for a failed SQLite query, or None."""
    if not error_message:
        return None
    message = str(error_message)
    sql_text = sql or ""

    col_match = _MISSING_COL_RE.search(message)
    if col_match:
        missing = col_match.group(1)
        if missing.casefold() in VALID_COLUMNS and _SUBQUERY_FROM_RE.search(sql_text):
            return (
                f"Column '{missing}' exists on retail_transactions, but the outer query "
                f"cannot see it because the inner subquery did not select/group by '{missing}'. "
                f"Add '{missing}' to the inner subquery SELECT list and GROUP BY clause."
            )
        if missing.casefold() not in VALID_COLUMNS:
            return (
                f"Unknown column '{missing}'. Valid columns on retail_transactions are: "
                f"{', '.join(sorted(VALID_COLUMNS))}."
            )

    if "misuse of aggregate" in message.casefold():
        return (
            "SQLite cannot put an aggregate (SUM/AVG/COUNT) inside WHERE or nest "
            "aggregates like AVG(COUNT(...)). Filter groups with HAVING, or compute "
            "the inner aggregate in a subquery first and aggregate in the outer query."
        )

    table_match = _MISSING_TABLE_RE.search(message)
    if table_match:
        return (
            f"Table '{table_match.group(1)}' does not exist. Only 'retail_transactions' "
            "is available."
        )

    func_match = _DENIED_FUNC_RE.search(message)
    if func_match:
        return (
            f"Function '{func_match.group(1)}' is blocked by the read-only sandbox. "
            "Use standard SQL aggregation and string/date functions."
        )

    if "only one sql statement" in message.casefold():
        return "Submit exactly one SELECT or WITH statement per query_retail_data call."

    return None


def lint_sql(sql, question=None):
    """Return non-blocking diagnostic warnings for likely semantic SQL mistakes."""
    warnings = []
    sql_text = sql or ""
    q_text = question or ""

    if _PER_INVOICE_Q_RE.search(q_text) and _AVG_LINE_RE.search(sql_text) and not _SUBQUERY_FROM_RE.search(sql_text):
        warnings.append(
            "possible_line_item_vs_invoice_bug: question asks for an invoice-level "
            "average, but query averages quantity * unit_price directly over line items "
            "without a per-invoice GROUP BY invoice_no subquery."
        )

    if _WEEKDAY_RAW_RE.search(sql_text) and _WEEKDAY_NAME_Q_RE.search(q_text):
        if not re.search(r"\bCASE\b.*\bSunday\b", sql_text, flags=re.IGNORECASE | re.DOTALL):
            warnings.append(
                "raw_weekday_number: query uses strftime('%w', ...) without mapping "
                "'0'..'6' to English weekday names via CASE."
            )

    if _ROUND_2_Q_RE.search(q_text) and not _ROUND_RE.search(sql_text):
        warnings.append(
            "missing_round_2: question requests 2-decimal rounding or percentage, "
            "but query has no ROUND(..., 2)."
        )

    if _PER_INVOICE_Q_RE.search(q_text) and _GROUP_BY_INVOICE_RE.search(sql_text):
        if not _SUBQUERY_FROM_RE.search(sql_text) and re.search(r"\bLIMIT\s+1\b", sql_text, re.IGNORECASE):
            warnings.append(
                "flat_group_by_limit_1: query groups by invoice_no with LIMIT 1 "
                "instead of aggregating per-invoice totals in an outer query."
            )

    return warnings
