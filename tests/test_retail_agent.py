import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from retail_agent.database import (
    create_database_from_rows,
    execute_readonly_query,
    profile_retail_data,
)
from retail_agent.evaluation import evaluate_agent, results_match
from retail_agent.model_factory import build_model
from retail_agent.tools import build_tools


class ReadOnlyAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "retail.sqlite3"
        create_database_from_rows(
            self.database_path,
            [
                ("100", "A1", "Widget", 2, "2011-01-01 10:00:00", 3.5, "12", "UK"),
                ("100", "A2", "Gadget", 1, "2011-01-01 10:00:00", 5.0, "12", "UK"),
                ("C101", "A1", "Widget", -1, "2011-01-02 10:00:00", 3.5, "12", "UK"),
            ],
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_select_returns_rows_and_sql_trace(self):
        result = execute_readonly_query(
            self.database_path,
            "SELECT country, SUM(quantity * unit_price) AS revenue "
            "FROM retail_transactions WHERE invoice_no NOT LIKE 'C%' GROUP BY country",
        )
        self.assertEqual(result["rows"], [{"country": "UK", "revenue": 12.0}])
        self.assertIn("SELECT country", result["sql"])
        self.assertFalse(result["truncated"])

    def test_write_and_schema_access_are_rejected(self):
        forbidden_queries = (
            "DELETE FROM retail_transactions",
            "PRAGMA table_info(retail_transactions)",
            "SELECT name FROM sqlite_master",
            "SELECT 1; DELETE FROM retail_transactions",
        )
        for query in forbidden_queries:
            with self.subTest(query=query):
                with self.assertRaises((ValueError, sqlite3.Error)):
                    execute_readonly_query(self.database_path, query)

        connection = sqlite3.connect(self.database_path)
        try:
            count = connection.execute("SELECT COUNT(*) FROM retail_transactions").fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(count, 3)

    def test_reads_from_other_tables_are_blocked_even_through_a_cte(self):
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("CREATE TABLE private_data (value TEXT)")
            connection.execute("INSERT INTO private_data VALUES ('hidden')")
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(sqlite3.DatabaseError):
            execute_readonly_query(
                self.database_path,
                "WITH hidden AS (SELECT value FROM private_data) "
                "SELECT value FROM hidden",
            )

    def test_result_limit_is_enforced(self):
        result = execute_readonly_query(
            self.database_path,
            "SELECT invoice_no FROM retail_transactions ORDER BY invoice_no",
            max_rows=2,
        )
        self.assertEqual(result["row_count"], 2)
        self.assertTrue(result["truncated"])

    def test_long_running_query_is_interrupted(self):
        query = (
            "WITH RECURSIVE numbers(value) AS ("
            "SELECT 1 UNION ALL SELECT value + 1 FROM numbers WHERE value < 1000000000"
            ") SELECT COUNT(*) AS total FROM numbers"
        )
        with self.assertRaises(sqlite3.OperationalError):
            execute_readonly_query(
                self.database_path,
                query,
                timeout_seconds=0.01,
            )

    def test_results_match_ignores_column_aliases_and_small_float_noise(self):
        self.assertTrue(
            results_match(
                [{"value": 12.0000001}],
                [{"revenue": 12.0}],
            )
        )

    def test_evaluator_reports_execution_and_operational_metrics(self):
        query = (
            "SELECT country, ROUND(SUM(quantity * unit_price), 2) AS revenue "
            "FROM retail_transactions WHERE invoice_no NOT LIKE 'C%' "
            "GROUP BY country"
        )
        audit = []

        class ScriptedAgent:
            def run(self, question):
                result = execute_readonly_query(self.database_path, query)
                audit.append(result)
                return "UK revenue is 12.00."

            def __init__(self, database_path):
                self.database_path = database_path

        result = evaluate_agent(
            ScriptedAgent(self.database_path),
            audit,
            self.database_path,
            [
                {
                    "id": "test-evaluator",
                    "question": "What is the UK revenue?",
                    "reference_sql": query,
                }
            ],
        )
        self.assertEqual(result["passed_count"], 1)
        self.assertEqual(result["execution_accuracy"], 1.0)
        self.assertGreaterEqual(result["mean_latency_ms"], 0)
        self.assertEqual(result["mean_sql_queries"], 1)

    def test_tool_returns_explicit_error_and_audits_failed_query(self):
        tools, audit = build_tools(self.database_path)
        query_tool = next(tool for tool in tools if tool.name == "query_retail_data")
        result = query_tool.forward("DELETE FROM retail_transactions")
        self.assertIn("error", result)
        self.assertEqual(audit[-1]["sql"], "DELETE FROM retail_transactions")

    def test_profile_returns_planning_hints_not_answer_counts(self):
        profile = profile_retail_data(self.database_path)
        self.assertEqual(profile["table_row_count"], 3)
        self.assertIn("date_range", profile)
        self.assertIn("example_country_values", profile)
        self.assertNotIn("rows_negative_quantity", profile)
        self.assertNotIn("distinct_customers", profile)

    def test_inspect_schema_tool_includes_column_descriptions_and_profile(self):
        tools, _ = build_tools(self.database_path)
        schema_tool = next(tool for tool in tools if tool.name == "inspect_retail_schema")
        payload = json.loads(schema_tool.forward())
        columns = {column["name"]: column for column in payload["columns"]}
        self.assertIn("cancelled", columns["invoice_no"]["description"].lower())
        self.assertIn("profile", payload)

    def test_results_match_ignores_row_order_column_order_and_float_noise(self):
        actual = [
            {"revenue": 12.004, "country": "UK"},
            {"revenue": 5.0, "country": "FR"},
        ]
        expected = [
            {"country": "FR", "total": 5.0},
            {"country": "UK", "total": 12.0},
        ]
        self.assertTrue(results_match(actual, expected))
        self.assertFalse(
            results_match([{"country": "UK"}], [{"country": "FR"}])
        )

    def test_evaluator_reports_categories_and_failure_types(self):
        audit = []

        class FailingAgent:
            def run(self, question):
                audit.append(
                    {
                        "error": "no such column: missing",
                        "sql": "SELECT missing FROM retail_transactions",
                    }
                )
                return "could not compute"

        result = evaluate_agent(
            FailingAgent(),
            audit,
            self.database_path,
            [
                {
                    "id": "test-failure",
                    "category": "filtering",
                    "question": "What is the missing value?",
                    "reference_sql": "SELECT COUNT(*) AS n FROM retail_transactions",
                }
            ],
        )
        self.assertEqual(result["passed_count"], 0)
        self.assertEqual(result["cases"][0]["failure_type"], "no_successful_query")
        self.assertEqual(result["cases_with_sql_errors"], 1)
        self.assertEqual(result["category_breakdown"]["filtering"]["case_count"], 1)


class ModelFactoryTests(unittest.TestCase):
    def test_api_provider_requires_key_without_displaying_or_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is required"):
                build_model("openai-compatible", "test-model")

    @patch("retail_agent.model_factory.SanitizingOpenAIModel")
    def test_api_provider_reads_key_and_base_url_from_environment(self, model_class):
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": "https://example.test/v1"},
            clear=True,
        ):
            build_model("openai-compatible", "test-model")

        model_class.assert_called_once_with(
            model_id="test-model",
            api_base="https://example.test/v1",
            api_key="test-key",
        )


if __name__ == "__main__":
    unittest.main()
