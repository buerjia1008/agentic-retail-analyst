import asyncio
import json
import unittest

import mcp_server


class McpServerTests(unittest.TestCase):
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
                {"sql": "SELECT 1 AS value"},
            )
        )
        payload = json.loads(result.content[0].text)
        self.assertEqual(payload["rows"], [{"value": 1}])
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
