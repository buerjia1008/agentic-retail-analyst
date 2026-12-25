"""MCP server exposing the retail analyst's read-only tools.

Run (stdio transport, what MCP clients expect):
    python mcp_server.py

Example client configuration (Claude Desktop / Cursor / other MCP clients):
    {
      "mcpServers": {
        "retail-analyst": {
          "command": "python",
          "args": ["/absolute/path/to/agentic-retail-analyst/mcp_server.py"],
          "env": {"RETAIL_DB": "/absolute/path/to/data/retail.sqlite3"}
        }
      }
    }

The server is read-only: it uses the same SQLite authorizer, single-statement
SELECT/WITH rule, 100-row cap and 8-second timeout as the Python tools.
"""
import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from retail_agent.database import (
    execute_readonly_query,
    inspect_schema,
    profile_retail_data as build_dataset_profile,
)
from retail_agent.knowledge import search_definitions
from retail_agent.tools import COLUMN_DESCRIPTIONS

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("RETAIL_DB", str(PROJECT_ROOT / "data" / "retail.sqlite3")))

server = MCPServer(
    "retail-analyst",
    instructions=(
        "Read-only tools over the UCI Online Retail table retail_transactions. "
        "Inspect the schema first, use search_retail_definitions for metric "
        "definitions, then run read-only SELECT/WITH queries."
    ),
)


@server.tool()
def inspect_retail_schema() -> str:
    """Return the retail_transactions columns, their meaning, and dataset hints."""
    columns = []
    for column in inspect_schema(DB_PATH):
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
            "profile": build_dataset_profile(DB_PATH),
        },
        ensure_ascii=False,
    )


@server.tool()
def profile_retail_data() -> str:
    """Return dataset-level planning hints: row count, date range, sample values."""
    return json.dumps(
        {"table": "retail_transactions", "profile": build_dataset_profile(DB_PATH)},
        ensure_ascii=False,
    )


@server.tool()
def search_retail_definitions(query: str) -> str:
    """Search curated business definitions (sales filter, per-invoice aggregation, etc.)."""
    return json.dumps(
        {"query": query, "results": search_definitions(query, top_k=3)},
        ensure_ascii=False,
    )


@server.tool()
def query_retail_data(sql: str) -> str:
    """Run one read-only SELECT/WITH query against retail_transactions (100 rows, 8s)."""
    try:
        result = execute_readonly_query(DB_PATH, sql)
    except Exception as exc:  # noqa: BLE001 - return the error as data for the model
        result = {"error": str(exc), "sql": sql}
    return json.dumps(result, ensure_ascii=False, default=str)


if __name__ == "__main__":
    server.run(transport="stdio")
