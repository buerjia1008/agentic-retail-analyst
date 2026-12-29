import unittest

from fastapi.testclient import TestClient

import ui_server


class UiServerTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(ui_server.app)

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("database", body)
        self.assertEqual(body["agent_mode"], "multi")
        self.assertIn("scheduler", body)

    def test_config_fixed_product_mode(self):
        response = self.client.get("/api/config")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["agent_mode"], "multi")
        self.assertEqual(body["knowledge_mode"], "routed")
        self.assertEqual(body["model_id"], "fast/sn")
        self.assertNotIn("models", body)
        self.assertGreaterEqual(len(body["examples"]), 6)
        self.assertGreaterEqual(len(body["capabilities"]), 4)
        self.assertIn(body["dataset"].get("rows_"), (541909, 541909))

    def test_index_page_served_without_experiment_knobs(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Retail Analyst Agent", response.text)
        self.assertNotIn("modelSelect", response.text)
        self.assertNotIn("modeSelect", response.text)


if __name__ == "__main__":
    unittest.main()
