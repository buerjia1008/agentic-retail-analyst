import unittest

from retail_agent.agent import build_instructions
from retail_agent.knowledge import (
    DOCUMENTS,
    format_routed_context,
    route_definitions,
    rrf_fuse,
    search_definitions,
    search_definitions_hybrid,
)


class KnowledgeRetrievalTests(unittest.TestCase):
    def test_cancellation_query_ranks_cancellation_note_in_top3(self):
        ids = [item["id"] for item in search_definitions("How do I identify cancelled invoices?")]
        self.assertIn("cancellation", ids)

    def test_average_invoice_query_ranks_two_level_note_first(self):
        results = search_definitions("How do I compute average invoice value?")
        self.assertEqual(results[0]["id"], "two_level_subquery")

    def test_empty_query_returns_no_results(self):
        self.assertEqual(search_definitions("   "), [])

    def test_rrf_fuse_boosts_documents_in_multiple_channels(self):
        fused = rrf_fuse(
            {
                "a": [{"id": "x", "title": "X", "text": "x"}, {"id": "y", "title": "Y", "text": "y"}],
                "b": [{"id": "y", "title": "Y", "text": "y"}, {"id": "z", "title": "Z", "text": "z"}],
            },
            top_k=3,
        )
        self.assertEqual(fused[0]["id"], "y")
        self.assertEqual(sorted(fused[0]["matched_channels"]), ["a", "b"])

    def test_hybrid_search_recovers_synonym_and_typo_queries(self):
        aov = search_definitions_hybrid("What is the average order value (AOV) per basket?", top_k=3)
        self.assertEqual(aov[0]["id"], "two_level_subquery")
        typo = search_definitions_hybrid("cancelld credit reversl invoices", top_k=3)
        self.assertEqual(typo[0]["id"], "cancellation")

    def test_router_injects_concise_rules_and_abstains_off_topic(self):
        routed = route_definitions("What is the average invoice value by country?", top_k=2)
        self.assertTrue(any(item["id"] == "two_level_subquery" for item in routed))
        self.assertLessEqual(len(routed), 2)
        self.assertEqual(route_definitions("What is the weather in London tomorrow?"), [])
        self.assertEqual(route_definitions("How do I bake a chocolate cake?"), [])

        block = format_routed_context(routed)
        instructions = build_instructions(knowledge_mode="routed", routed_notes=routed)
        self.assertIn("[two_level_subquery]", block)
        self.assertIn("Relevant business definitions (auto-routed):", instructions)
        self.assertNotIn("search_retail_definitions", instructions)

    def test_documents_have_aliases(self):
        self.assertTrue(all(doc.get("aliases") for doc in DOCUMENTS))


if __name__ == "__main__":
    unittest.main()
