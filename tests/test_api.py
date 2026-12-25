import unittest

from fastapi.testclient import TestClient

from app import create_app


class FakeAgent:
    def __init__(self, audit):
        self.audit = audit

    def run(self, question):
        self.audit.append(
            {
                "sql": "SELECT COUNT(*) AS n FROM retail_transactions",
                "columns": ["n"],
                "rows": [{"n": 3}],
                "row_count": 1,
                "truncated": False,
                "duration_ms": 1.2,
            }
        )
        return "There are 3 rows."


class RetailApiTests(unittest.TestCase):
    def setUp(self):
        audit = []

        def factory():
            return FakeAgent(audit), audit

        self.app = create_app(agent_factory=factory)
        self.client = TestClient(self.app)

    def test_health_reports_not_loaded_before_first_request(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["loaded"])

    def test_ask_runs_agent_and_returns_trace(self):
        response = self.client.post("/ask", json={"question": "How many rows are there?"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "There are 3 rows.")
        self.assertIsNone(body["error"])
        self.assertEqual(len(body["query_audit"]), 1)
        self.assertEqual(body["query_audit"][0]["rows"], [{"n": 3}])
        self.assertGreaterEqual(body["latency_ms"], 0)

        health = self.client.get("/health").json()
        self.assertTrue(health["loaded"])

        stats = self.client.get("/stats").json()
        self.assertEqual(stats["last_trace"]["sql_queries"], 1)
        self.assertEqual(stats["last_trace"]["failed_sql_queries"], 0)

    def test_blank_question_is_rejected_with_422(self):
        response = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

        response = self.client.post("/ask", json={})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
