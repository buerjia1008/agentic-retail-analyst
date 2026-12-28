import concurrent.futures
import tempfile
import threading
import time
import unittest
from pathlib import Path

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
        self.tmp = tempfile.TemporaryDirectory()
        self.trace_db = Path(self.tmp.name) / "traces.sqlite3"
        audit = []

        def factory():
            return FakeAgent(audit), audit

        self.factory = factory
        self.app = create_app(agent_factory=factory, trace_db_path=self.trace_db)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.app.state.trace_store.close()
        self.tmp.cleanup()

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
        self.assertTrue(body["request_id"])
        self.assertEqual(len(body["query_audit"]), 1)
        self.assertEqual(body["query_audit"][0]["rows"], [{"n": 3}])
        self.assertGreaterEqual(body["latency_ms"], 0)

        health = self.client.get("/health").json()
        self.assertTrue(health["loaded"])

        stats = self.client.get("/stats").json()
        self.assertEqual(stats["last_trace"]["sql_queries"], 1)
        self.assertEqual(stats["last_trace"]["failed_sql_queries"], 0)

        metrics = self.client.get("/metrics").json()
        self.assertEqual(metrics["service"]["request_count"], 1)

        traces = self.client.get("/traces?limit=5").json()["traces"]
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["request_id"], body["request_id"])

    def test_blank_question_is_rejected_with_422(self):
        response = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

        response = self.client.post("/ask", json={})
        self.assertEqual(response.status_code, 422)

    def test_sse_stream_emits_lifecycle_events(self):
        response = self.client.post("/ask/stream", json={"question": "Count rows"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        text = response.text
        self.assertIn("event: start", text)
        self.assertIn("event: sql_executed", text)
        self.assertIn("event: done", text)

    def test_concurrent_cold_start_initializes_agent_once(self):
        calls = 0
        lock = threading.Lock()
        barrier = threading.Barrier(4)
        db_path = Path(self.tmp.name) / "race.sqlite3"

        def slow_factory():
            nonlocal calls
            time.sleep(0.05)
            with lock:
                calls += 1
            audit = []
            return FakeAgent(audit), audit

        app = create_app(agent_factory=slow_factory, trace_db_path=db_path)
        client = TestClient(app)
        try:
            def run_one(_):
                barrier.wait()
                return client.post("/ask", json={"question": "Hi"}).status_code

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                statuses = list(pool.map(run_one, range(4)))
            self.assertEqual(statuses, [200, 200, 200, 200])
            self.assertEqual(calls, 1)
        finally:
            app.state.trace_store.close()

    def test_auth_and_rate_limit_and_restart_persistence(self):
        self.client.post("/ask", json={"question": "First persisted"})
        self.app.state.trace_store.close()

        restarted = create_app(
            agent_factory=self.factory,
            trace_db_path=self.trace_db,
            api_token="secret-tok",
            rate_limit_requests=1,
        )
        client = TestClient(restarted)
        try:
            self.assertEqual(client.get("/metrics").status_code, 401)
            self.assertEqual(
                client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code,
                403,
            )
            ok_metrics = client.get("/metrics", headers={"Authorization": "Bearer secret-tok"})
            self.assertEqual(ok_metrics.status_code, 200)
            self.assertEqual(ok_metrics.json()["service"]["request_count"], 1)

            headers = {"Authorization": "Bearer secret-tok"}
            self.assertEqual(client.post("/ask", json={"question": "ok"}, headers=headers).status_code, 200)
            limited = client.post("/ask", json={"question": "blocked"}, headers=headers)
            self.assertEqual(limited.status_code, 429)
            self.assertIn("retry-after", {k.lower() for k in limited.headers.keys()})
        finally:
            restarted.state.trace_store.close()


if __name__ == "__main__":
    unittest.main()
