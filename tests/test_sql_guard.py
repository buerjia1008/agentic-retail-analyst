import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from retail_agent.database import (
    QueryCache,
    create_database_from_rows,
    execute_readonly_query,
    strip_leading_sql_comments,
)
from retail_agent.sql_guard import diagnose_sql_error, lint_sql
from retail_agent.tools import build_tools


class SqlGuardAndHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "retail.sqlite3"
        create_database_from_rows(
            self.db_path,
            [("100", "A1", "Widget", 2, "2011-01-01 10:00:00", 3.5, "12", "UK")],
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_memory_dos_and_fingerprint_functions_are_blocked(self):
        blocked = (
            "SELECT LENGTH(zeroblob(1000))",
            "SELECT LENGTH(randomblob(1000))",
            "SELECT printf('%d', 1)",
            "SELECT format('%d', 1)",
            "SELECT sqlite_version()",
        )
        for sql in blocked:
            with self.subTest(sql=sql):
                with self.assertRaises(sqlite3.OperationalError):
                    execute_readonly_query(self.db_path, sql)

    def test_leading_comments_allow_select_but_still_block_writes(self):
        result = execute_readonly_query(
            self.db_path,
            "/* check */ -- count\nSELECT COUNT(*) AS n FROM retail_transactions",
        )
        self.assertEqual(result["rows"], [{"n": 1}])
        with self.assertRaises(ValueError):
            execute_readonly_query(self.db_path, "/* benign */ DELETE FROM retail_transactions")
        self.assertEqual(
            strip_leading_sql_comments("-- hi\nSELECT 1"),
            "SELECT 1",
        )

    def test_diagnose_sql_error_handles_subquery_scope_and_aggregate_misuse(self):
        subquery_sql = (
            "SELECT country, AVG(t) FROM "
            "(SELECT invoice_no, SUM(quantity * unit_price) AS t FROM retail_transactions GROUP BY invoice_no) "
            "GROUP BY country"
        )
        hint = diagnose_sql_error(subquery_sql, "no such column: country")
        self.assertIn("inner subquery", hint)
        self.assertIn("country", hint)

        agg_hint = diagnose_sql_error("SELECT invoice_no FROM retail_transactions WHERE SUM(quantity) > 10", "misuse of aggregate: SUM()")
        self.assertIn("HAVING", agg_hint)

        func_hint = diagnose_sql_error("SELECT zeroblob(10)", "not authorized to use function: zeroblob")
        self.assertIn("zeroblob", func_hint)

    def test_lint_sql_flags_known_pitfalls(self):
        avg_warnings = lint_sql(
            "SELECT AVG(quantity * unit_price) FROM retail_transactions WHERE quantity > 0",
            "What is the average value of a non-cancelled invoice?",
        )
        self.assertTrue(any("possible_line_item_vs_invoice_bug" in w for w in avg_warnings))

        round_warnings = lint_sql(
            "SELECT 100.0 * SUM(CASE WHEN quantity < 0 THEN 1 ELSE 0 END) / COUNT(*) FROM retail_transactions",
            "What percentage of line items have a negative quantity? Round to 2 decimals.",
        )
        self.assertTrue(any("missing_round_2" in w for w in round_warnings))

        weekday_warnings = lint_sql(
            "SELECT strftime('%w', invoice_date), SUM(quantity) FROM retail_transactions GROUP BY 1",
            "Which day of the week had the highest sales? Return the English weekday name.",
        )
        self.assertTrue(any("raw_weekday_number" in w for w in weekday_warnings))

    def test_tool_docstrings_do_not_claim_removed_profile_counts(self):
        tools, audit = build_tools(self.db_path)
        schema_tool = next(t for t in tools if t.name == "inspect_retail_schema")
        profile_tool = next(t for t in tools if t.name == "profile_retail_data")
        self.assertIn("does not contain pre-computed answer", schema_tool.description.lower())
        self.assertIn("does not return answer counts", profile_tool.description.lower())

        query_tool = next(t for t in tools if t.name == "query_retail_data")
        payload = json.loads(query_tool.forward("SELECT zeroblob(10)"))
        self.assertIn("error", payload)
        self.assertIn("hint", payload)
        self.assertEqual(audit[-1]["hint"], payload["hint"])

    def test_query_cache_hits_and_normalizes_whitespace(self):
        cache = QueryCache(maxsize=8, ttl_seconds=60)
        first = execute_readonly_query(self.db_path, "SELECT COUNT(*) AS n FROM retail_transactions", cache=cache)
        second = execute_readonly_query(self.db_path, "SELECT  COUNT(*) AS n   FROM retail_transactions;", cache=cache)
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["rows"], second["rows"])
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["misses"], 1)


if __name__ == "__main__":
    unittest.main()
