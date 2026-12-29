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

    def test_config_exposes_models_examples_and_tools(self):
        response = self.client.get("/api/config")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(any(m["id"] == "fast/sn" for m in body["models"]))
        self.assertGreaterEqual(len(body["examples"]), 6)
        self.assertEqual(len(body["tools"]), 4)
        self.assertIn(body["dataset"].get("rows_"), (541909, 541909))

    def test_index_page_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Retail Analyst Agent", response.text)


if __name__ == "__main__":
    unittest.main()
