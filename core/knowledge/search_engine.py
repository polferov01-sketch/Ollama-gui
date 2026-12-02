# -*- coding: utf-8 -*-
"""Оркестрация поиска знаний и переоценки найденных фрагментов."""
import time
from dataclasses import replace
from typing import Callable

from .models import SearchDiagnostics, SearchHit, SearchRequest, SearchResponse
from .reranker import LocalCrossEncoderReranker


class KnowledgeEngine:
    """Единая точка входа для поиска знаний и переоценки кандидатов."""

    def __init__(self, retriever: Callable, reranker=None):
        if not callable(retriever):
            raise TypeError("retriever должен быть вызываемым объектом")
        self._retriever = retriever
        self._reranker = reranker or LocalCrossEncoderReranker()

    def retrieve(self, request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        raw_hits = self._retriever(
            list(request.query_vector),
            request.allowed_document_ids,
            dict(request.document_boost),
            request.top_k,
            request.min_score,
            request.query_text,
            request.fallback_text,
        )
        hits = [
            SearchHit(
                semantic_score=float(row[0]),
                chunk_id=int(row[1]),
                lexical_score=float(row[2]),
            )
            for row in raw_hits
        ]
        diagnostics = SearchDiagnostics(
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            candidate_count=len(hits),
        )
        return SearchResponse(
            query=request.query_text or request.fallback_text,
            hits=hits,
            diagnostics=diagnostics,
        )

    def reranker_status(self, model_name="BAAI/bge-reranker-v2-m3", enabled=True, device="auto"):
        """Возвращает статус локальной модели без её загрузки в память."""
        return self._reranker.status(model_name=model_name, enabled=enabled, requested_device=device)

    def reranker_selftest(self, model_name="BAAI/bge-reranker-v2-m3", device="auto"):
        """Проверяет модель на паре релевантный/нерелевантный фрагмент."""
        return self._reranker.selftest(model_name=model_name, device=device)

    def rerank(self, response: SearchResponse, query: str, texts_by_chunk: dict,
               enabled=True, model_name="BAAI/bge-reranker-v2-m3", device="auto") -> SearchResponse:
        """Переупорядочивает найденные чанки; при недоступности модели сохраняет исходный порядок."""
        if not enabled or not response.hits:
            return response
        started = time.perf_counter()
        candidates = [hit for hit in response.hits if texts_by_chunk.get(hit.chunk_id)]
        if not candidates:
            response.warnings.append("Для reranker не найден текст кандидатов")
            return response
        scores = self._reranker.score(
            query,
            [texts_by_chunk[hit.chunk_id] for hit in candidates],
            model_name=model_name,
            device=device,
        )
        if scores is None or len(scores) != len(candidates):
            response.diagnostics.details["rerank_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
            response.diagnostics.details["reranker_available"] = False
            response.diagnostics.details["error"] = self._reranker.last_error or "модель недоступна"
            response.warnings.append("Reranker недоступен; сохранён порядок гибридного поиска")
            return response
        score_by_id = {hit.chunk_id: float(score) for hit, score in zip(candidates, scores)}
        response.hits = [
            replace(hit, reranker_score=score_by_id.get(hit.chunk_id))
            for hit in response.hits
        ]
        # Python sort стабилен: при равной оценке сохраняется порядок hybrid ranking.
        response.hits.sort(
            key=lambda hit: (
                hit.reranker_score is not None,
                hit.reranker_score if hit.reranker_score is not None else float("-inf"),
            ),
            reverse=True,
        )
        response.diagnostics.backend = "hybrid+cross_encoder"
        response.diagnostics.details["reranked_count"] = len(candidates)
        response.diagnostics.details["rerank_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        response.diagnostics.details["reranker_available"] = True
        response.diagnostics.details["device"] = self._reranker.device or ""
        response.diagnostics.details["dtype"] = self._reranker.dtype or ""
        return response


# Внутренний адаптер для совместимости с прежним импортом до обновления вызывающего кода.
KnowledgeService = KnowledgeEngine
