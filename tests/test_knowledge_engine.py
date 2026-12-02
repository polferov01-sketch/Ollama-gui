"""Contract tests for the knowledge search service (without SQLite or model downloads)."""
import unittest

from core.knowledge import (
    KnowledgeEngine,
    SearchDiagnostics,
    SearchHit,
    SearchRequest,
    SearchResponse,
)


class FakeReranker:
    def __init__(self, scores=None, last_error="local model unavailable"):
        self.scores = scores
        self.last_error = last_error
        self.device = "cpu"
        self.dtype = "fp32"
        self.calls = []

    def score(self, query, texts, model_name="model", device="auto"):
        self.calls.append((query, texts, model_name, device))
        return self.scores

    def status(self, model_name, enabled, requested_device):
        return {
            "model": model_name,
            "enabled": enabled,
            "device": requested_device,
        }

    def selftest(self, model_name, device):
        return {"model": model_name, "device": device, "ok": True}


class KnowledgeEngineTests(unittest.TestCase):
    def test_retrieve_forwards_query_filters_and_normalizes_legacy_hits(self):
        calls = []
        reranker = FakeReranker()
        
        def retrieve(*args):
            calls.append(args)
            return [(0.91, 12, 0.8), (0.72, 19, 0.3)]

        service = KnowledgeEngine(retrieve, reranker=reranker)
        request = SearchRequest(
            query_vector=(0.1, 0.2, 0.3),
            allowed_document_ids=frozenset({3, 8}),
            document_boost={8: 0.15},
            top_k=7,
            min_score=0.24,
            query_text="bearing temperature",
            fallback_text="temperature",
        )

        response = service.retrieve(request)

        self.assertEqual(calls, [[
            [0.1, 0.2, 0.3],
            frozenset({3, 8}),
            {8: 0.15},
            7,
            0.24,
            "bearing temperature",
            "temperature",
        ]])
        self.assertEqual(response.query, "bearing temperature")
        self.assertEqual(
            response.hits,
            [
                SearchHit(0.91, 12, 0.8),
                SearchHit(0.72, 19, 0.3),
            ],
        )
        self.assertEqual(response.legacy_hits, [(0.91, 12, 0.8), (0.72, 19, 0.3)])
        self.assertEqual(response.diagnostics.candidate_count, 2)
        self.assertGreaterEqual(response.diagnostics.elapsed_ms, 0)

    def test_retrieve_uses_fallback_text_when_query_text_is_empty(self):
        service = KnowledgeEngine(lambda *_args: [])
        request = SearchRequest(
            query_vector=(1.0,),
            allowed_document_ids=None,
            document_boost={},
            top_k=1,
            min_score=0.0,
            fallback_text="fallback query",
        )

        response = service.retrieve(request)

        self.assertEqual(response.query, "fallback query")
        self.assertEqual(response.hits, [])
        self.assertEqual(response.diagnostics.candidate_count, 0)

    def test_rerank_preserves_stable_order_and_places_unscored_hits_after_scored(self):
        reranker = FakeReranker(scores=[0.1, 0.9])
        service = KnowledgeEngine(lambda *_args: [], reranker=reranker)
        response = SearchResponse(
            query="test",
            hits=[
                SearchHit(0.9, 1, 0.5),
                SearchHit(0.8, 2, 0.4),
                SearchHit(0.7, 3, 0.3),
            ],
            diagnostics=SearchDiagnostics(candidate_count=3),
        )

        result = service.rerank(
            response,
            "test query",
            {1: "first text", 2: "second text"},
            enabled=True,
            model_name="local-reranker",
            device="cpu",
        )

        self.assertIs(result, response)
        self.assertEqual([hit.chunk_id for hit in result.hits], [2, 1, 3])
        self.assertEqual(result.hits[0].reranker_score, 0.9)
        self.assertIsNone(result.hits[-1].reranker_score)
        self.assertEqual(reranker.calls, [
            ("test query", ["first text", "second text"], "local-reranker", "cpu")
        ])
        self.assertEqual(result.diagnostics.backend, "hybrid+cross_encoder")
        self.assertEqual(result.diagnostics.details["reranked_count"], 2)
        self.assertTrue(result.diagnostics.details["reranker_available"])

    def test_reranker_failure_keeps_hybrid_order_and_reports_warning(self):
        reranker = FakeReranker(scores=None)
        service = KnowledgeEngine(lambda *_args: [], reranker=reranker)
        response = SearchResponse(
            query="test",
            hits=[SearchHit(0.9, 10, 0.5), SearchHit(0.8, 11, 0.4)],
            diagnostics=SearchDiagnostics(candidate_count=2),
        )

        result = service.rerank(response, "test", {10: "a" * 100, 11: "b" * 100})

        self.assertEqual([hit.chunk_id for hit in result.hits], [10, 11])
        self.assertEqual(result.diagnostics.backend, "legacy_hybrid")
        self.assertFalse(result.diagnostics.details["reranker_available"])
        self.assertEqual(result.diagnostics.details["error"], "local model unavailable")
        self.assertTrue(any("сохранён порядок гибридного поиска" in warning for warning in result.warnings))

    def test_disabled_reranker_does_not_call_model(self):
        reranker = FakeReranker(scores=[0.7])
        service = KnowledgeEngine(lambda *_args: [], reranker=reranker)
        response = SearchResponse(
            query="test",
            hits=[SearchHit(0.9, 1, 0.6)],
            diagnostics=SearchDiagnostics(candidate_count=1),
        )

        result = service.rerank(response, "test", {1: "candidate"}, enabled=False)

        self.assertIs(result, response)
        self.assertEqual(reranker.calls, [])
        self.assertEqual(result.hits[0].reranker_score, None)

    def test_status_and_selftest_forward_configuration(self):
        reranker = FakeReranker()
        service = KnowledgeEngine(lambda *_args: [], reranker=reranker)

        status = service.reranker_status("local-model", enabled=False, device="cpu")
        selftest = service.reranker_selftest("local-model", device="cpu")

        self.assertEqual(status, {"model": "local-model", "enabled": False, "device": "cpu"})
        self.assertEqual(selftest, {"model": "local-model", "device": "cpu", "ok": True})


if __name__ == "__main__":
    unittest.main()
