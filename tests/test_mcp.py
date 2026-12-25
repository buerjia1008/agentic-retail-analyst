import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import mcp_server
from retail_agent.database import create_database_from_rows


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "fixture.sqlite3"
        create_database_from_rows(
            self.database_path,
            [
                ("100", "A1", "Widget", 2, "2011-01-01 10:00:00", 3.5, "12", "UK"),
            ],
        )
        self._original_db = mcp_server.DB_PATH
        mcp_server.DB_PATH = self.database_path

    def tearDown(self):
        mcp_server.DB_PATH = self._original_db
        self.temp_dir.cleanup()

    def test_lists_expected_tools(self):
        tools = asyncio.run(mcp_server.server.list_tools())
        names = {tool.name for tool in tools}
        self.assertEqual(
            names,
            {
                "inspect_retail_schema",
                "profile_retail_data",
                "search_retail_definitions",
                "query_retail_data",
            },
        )

    def test_query_tool_runs_read_only_sql(self):
        result = asyncio.run(
            mcp_server.server.call_tool(
                "query_retail_data",
                {"sql": "SELECT COUNT(*) AS n FROM retail_transactions"},
            )
        )
        payload = json.loads(result.content[0].text)
        self.assertEqual(payload["rows"], [{"n": 1}])
        self.assertEqual(payload["row_count"], 1)

    def test_query_tool_rejects_write_statements(self):
        result = asyncio.run(
            mcp_server.server.call_tool(
                "query_retail_data",
                {"sql": "DELETE FROM retail_transactions"},
            )
        )
        payload = json.loads(result.content[0].text)
        self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
