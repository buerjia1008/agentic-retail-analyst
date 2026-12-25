import unittest

from retail_agent.knowledge import search_definitions


class KnowledgeRetrievalTests(unittest.TestCase):
    def test_cancellation_query_ranks_cancellation_note_in_top3(self):
        ids = [item["id"] for item in search_definitions("How do I identify cancelled invoices?")]
        self.assertIn("cancellation", ids)

    def test_average_invoice_query_ranks_two_level_note_first(self):
        results = search_definitions("How do I compute average invoice value?")
        self.assertEqual(results[0]["id"], "two_level_subquery")

    def test_empty_query_returns_no_results(self):
        self.assertEqual(search_definitions("   "), [])


if __name__ == "__main__":
    unittest.main()
