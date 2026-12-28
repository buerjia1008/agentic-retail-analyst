import json
import sqlite3
import time

from smolagents import tool

from retail_agent.database import (
    execute_readonly_query,
    inspect_schema,
    profile_retail_data as build_dataset_profile,
)
from retail_agent.knowledge import search_definitions
from retail_agent.sql_guard import diagnose_sql_error


COLUMN_DESCRIPTIONS = {
    "invoice_no": (
        "Invoice number. 6-digit numbers are sales invoices; values starting "
        "with 'C' are cancelled invoices."
    ),
    "stock_code": (
        "Product code (mostly 5-digit codes). Also contains non-product codes "
        "such as 'POST', 'M', 'D' and 'BANK CHARGES'."
    ),
    "description": "Free-text product description. Can be NULL.",
    "quantity": (
        "Units on the line item. Negative values are returns/cancellations; "
        "positive values are sales."
    ),
    "invoice_date": (
        "Timestamp stored as TEXT in the form 'YYYY-MM-DD HH:MM:SS'."
    ),
    "unit_price": "Unit price in GBP. Can be 0 for free/adjustment lines.",
    "customer_id": (
        "Customer identifier stored as TEXT. NULL for guest checkouts "
        "(about a quarter of all rows)."
    ),
    "country": (
        "Customer country name, e.g. 'United Kingdom', 'EIRE' (Ireland), "
        "'Germany'."
    ),
}


def build_tools(database_path, include_knowledge=False, cache=None):
    query_audit = []

    @tool
    def inspect_retail_schema() -> str:
        """Return the retail_transactions columns, their meaning, and planning hints.

        Call this before writing SQL. The result includes column descriptions
        and lightweight planning hints (row count, date range, sample country
        values, and key schema notes). It does NOT contain pre-computed answer
        counts; always run query_retail_data for numeric answers.
        """
        columns = []
        for column in inspect_schema(database_path):
            columns.append(
                {
                    "name": column["name"],
                    "type": column["type"],
                    "description": COLUMN_DESCRIPTIONS.get(column["name"], ""),
                }
            )
        return json.dumps(
            {
                "table": "retail_transactions",
                "columns": columns,
                "profile": build_dataset_profile(database_path),
            },
            ensure_ascii=False,
        )

    @tool
    def profile_retail_data() -> str:
        """Return lightweight dataset planning hints without querying single rows.

        Includes table row count, date range, a few sample country names, and
        schema notes (cancellation prefix, NULL customer_id, negative returns,
        TEXT date format). Does NOT return answer counts; run SQL to answer
        numeric questions.
        """
        return json.dumps(
            {"table": "retail_transactions", "profile": build_dataset_profile(database_path)},
            ensure_ascii=False,
        )

    @tool
    def query_retail_data(sql: str) -> str:
        """Run one read-only SELECT query against retail_transactions.

        Args:
            sql: A single SELECT or WITH query. Only the retail_transactions
                table is accessible. Results are capped at 100 rows and 8 seconds.
        """
        started = time.perf_counter()
        try:
            result = execute_readonly_query(database_path, sql, cache=cache)
        except (ValueError, sqlite3.Error, FileNotFoundError) as error:
            error_text = str(error)
            result = {
                "error": error_text,
                "sql": sql,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            hint = diagnose_sql_error(sql, error_text)
            if hint:
                result["hint"] = hint
        query_audit.append(result)
        return json.dumps(result, ensure_ascii=False, default=str)

    @tool
    def search_retail_definitions(query: str) -> str:
        """Search the small curated knowledge base of business definitions.

        Use this when a question depends on how a metric is defined, for example
        "sales filter", "average invoice value", "share denominator", "weekday
        names" or "missing customer_id". Returns the top matching notes with ids
        and scores so the answer can cite them.

        Args:
            query: A short natural-language question about a business rule.
        """
        results = search_definitions(query, top_k=3)
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)

    tools = [inspect_retail_schema, profile_retail_data, query_retail_data]
    if include_knowledge:
        tools.append(search_retail_definitions)
    return tools, query_audit
