import unittest
from types import SimpleNamespace
from unittest import mock

from retail_agent.multi_agent import route_question, run_multi_agent, verify_result


class FakeAgent:
    def __init__(self, answer, audit):
        self.answer = answer
        self.audit = audit
        self.memory = SimpleNamespace(steps=[])

    def run(self, question):
        return self.answer


class MultiAgentTests(unittest.TestCase):
    def test_supervisor_routes_to_expected_specialist(self):
        cases = {
            "Which five countries have the highest total sales revenue?": "sales_ranking",
            "Which month in 2011 had the lowest sales revenue?": "time_series",
            "How many customers placed orders in two consecutive months?": "time_series",
            "What is the share of 2011 revenue from the top 10 customers?": "customer",
            "Which products have the highest return rate?": "product_returns",
            "What is the average invoice value in 2011?": "share_ratio",
            "How many rows are in the table?": "general",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(route_question(question)["domain"], expected)

    def test_verifier_requires_sql_evidence(self):
        result = verify_result("How many rows?", "42", [])
        self.assertFalse(result["ok"])
        self.assertIn("no successful SQL query", result["issues"])

    def test_verifier_flags_lint_and_missing_numbers(self):
        bad_sql = "SELECT ROUND(AVG(quantity * unit_price), 2) FROM retail_transactions"
        result = verify_result(
            "What is the average invoice value?",
            "around 20",
            [{"sql": bad_sql, "rows": [{"a": 20.04}], "row_count": 1}],
        )
        self.assertFalse(result["ok"])
        self.assertTrue(any("lint" in issue for issue in result["issues"]))

        no_number = verify_result(
            "How many rows?",
            "many",
            [{"sql": "SELECT COUNT(*) AS n FROM retail_transactions", "rows": [{"n": 42}], "row_count": 1}],
        )
        self.assertFalse(no_number["ok"])

    def test_verifier_accepts_clean_result(self):
        result = verify_result(
            "How many rows?",
            "There are 42 rows.",
            [{"sql": "SELECT COUNT(*) AS n FROM retail_transactions", "rows": [{"n": 42}], "row_count": 1}],
        )
        self.assertTrue(result["ok"])

    def test_verifier_failure_escalates_to_senior_analyst(self):
        first_audit = []
        senior_audit = [
            {
                "sql": "SELECT COUNT(*) AS n FROM retail_transactions",
                "rows": [{"n": 42}],
                "row_count": 1,
            }
        ]
        first = FakeAgent("I am not sure.", first_audit)
        senior = FakeAgent("There are 42 rows.", senior_audit)
        events = []
        with mock.patch(
            "retail_agent.multi_agent.build_agent", side_effect=[(first, first_audit), (senior, senior_audit)]
        ) as mocked:
            result = run_multi_agent(
                "fake-model",
                "unused.sqlite3",
                "How many rows are in the table?",
                emit=events.append,
            )
        self.assertEqual(mocked.call_count, 2)
        self.assertTrue(result["escalated"])
        self.assertEqual(result["answer"], "There are 42 rows.")
        self.assertTrue(result["verification"]["ok"])
        self.assertIsNotNone(result["senior_attempt"])
        self.assertIn("route", [e["type"] for e in events])
        self.assertIn("escalation", [e["type"] for e in events])


if __name__ == "__main__":
    unittest.main()
