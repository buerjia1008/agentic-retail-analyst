import json
import sqlite3
import time

from smolagents import tool

from retail_agent.database import (
    execute_readonly_query,
    inspect_schema,
    profile_retail_data as build_dataset_profile,
)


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


def build_tools(database_path):
    query_audit = []

    @tool
    def inspect_retail_schema() -> str:
        """Return the retail_transactions columns, their meaning, and dataset facts.

        Call this before writing SQL. The result includes column descriptions
        and a compact profile of the dataset (row count, date range, counts of
        cancelled invoices, missing customers, negative quantities, etc.).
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
        """Return dataset-level statistics without querying single rows.

        Includes total rows, number of invoices, cancelled invoices, date range,
        distinct countries/stock codes/customers, and counts of missing
        customer_id/description, negative quantities and zero prices.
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
            result = execute_readonly_query(database_path, sql)
        except (ValueError, sqlite3.Error, FileNotFoundError) as error:
            result = {
                "error": str(error),
                "sql": sql,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        query_audit.append(result)
        return json.dumps(result, ensure_ascii=False, default=str)

    return [inspect_retail_schema, profile_retail_data, query_retail_data], query_audit
