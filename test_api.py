"""Offline API/tool integration tests. No paid API calls are made by this test suite."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
import policy_rag


class TestToolAPI(unittest.TestCase):
    def test_all_five_tools_are_declared(self):
        names = {item.name for item in main.FUNCTION_DECLARATIONS}
        self.assertEqual(names, {
            "classify_ticket_category", "lookup_order_status",
            "check_refund_eligibility", "lookup_customer", "search_policy_docs",
        })

    def test_dispatch_order_lookup(self):
        result = main._dispatch_tool("lookup_order_status", {"order_id": "A123"})
        self.assertTrue(result["found"])
        self.assertEqual(result["status"], "Shipped")

    def test_dispatch_policy_search_routes_to_rag(self):
        expected = {"status": "success", "results": [{"source": "refund_policy.txt", "chunk_id": "refund_policy_chunk_001", "text": "Refunds take 5 to 7 business days.", "similarity": 0.8}]}
        with patch.object(main, "search_policy_docs", return_value=expected) as mocked:
            result = main._dispatch_tool("search_policy_docs", {"query": "refund timing", "top_k": 2})
        mocked.assert_called_once_with("refund timing", top_k=2)
        self.assertEqual(result, expected)

    def test_chunking_and_cosine(self):
        chunks = policy_rag.chunk_text("one two three four five", max_words=2)
        self.assertEqual(chunks, ["one two", "three four", "five"])
        self.assertAlmostEqual(policy_rag.cosine_similarity([1, 0], [1, 0]), 1.0)

    def test_embedding_cache_prevents_second_document_embedding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = root / "policies"
            docs.mkdir()
            (docs / "refund_policy.txt").write_text("Refunds are processed within five business days.", encoding="utf-8")
            cache = root / "embedding_cache.json"
            calls = []
            def fake_embed(text):
                calls.append(text)
                return [1.0, 0.0, 0.0]
            chunks1, cache1, stats1 = policy_rag.build_policy_index(policy_dir=docs, cache_file=cache, embedder=fake_embed)
            self.assertEqual(stats1["embeddings_created"], 1)
            chunks2, cache2, stats2 = policy_rag.build_policy_index(policy_dir=docs, cache_file=cache, embedder=fake_embed)
            self.assertEqual(stats2["cache_hits"], 1)
            self.assertEqual(stats2["embeddings_created"], 0)
            self.assertEqual(len(calls), 1)

    def test_unknown_warranty_is_not_supported_by_refund_policy(self):
        self.assertFalse(policy_rag._has_policy_coverage(
            "Do you offer a lifetime warranty?",
            "Customers can request a return within seven calendar days of delivery."
        ))


if __name__ == "__main__":
    unittest.main(verbosity=2)
