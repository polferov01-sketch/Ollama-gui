# -*- coding: utf-8 -*-
"""Контракты Knowledge Engine. Не зависят от SQLite, Ollama или UI."""
from dataclasses import dataclass, field
from typing import Any, FrozenSet, Mapping, Optional, Tuple


@dataclass(frozen=True)
class SearchRequest:
    """Нормализованный запрос к гибридному поиску по документам."""

    query_vector: Tuple[float, ...]
    allowed_document_ids: Optional[FrozenSet[int]]
    document_boost: Mapping[int, float]
    top_k: int
    min_score: float
    query_text: str = ""
    fallback_text: str = ""

    def __post_init__(self):
        if not self.query_vector:
            raise ValueError("query_vector не может быть пустым")
        if self.top_k < 1:
            raise ValueError("top_k должен быть не меньше 1")
        if self.allowed_document_ids is not None and any(
            not isinstance(doc_id, int) or doc_id < 1
            for doc_id in self.allowed_document_ids
        ):
            raise ValueError("allowed_document_ids содержит некорректный ID")


@dataclass(frozen=True)
class SearchHit:
    """Результат поиска в унифицированном виде."""

    semantic_score: float
    chunk_id: int
    lexical_score: float
    reranker_score: Optional[float] = None

    def as_legacy_tuple(self):
        """Совместимость с прежним форматом (score, chunk_id, lexical_score)."""
        return self.semantic_score, self.chunk_id, self.lexical_score


@dataclass
class SearchDiagnostics:
    elapsed_ms: float = 0.0
    candidate_count: int = 0
    backend: str = "legacy_hybrid"
    details: dict = field(default_factory=dict)


@dataclass
class SearchResponse:
    query: str
    hits: list
    diagnostics: SearchDiagnostics
    warnings: list = field(default_factory=list)

    @property
    def legacy_hits(self):
        """Временный адаптер для кода сборки контекста, ожидающего tuple."""
        return [hit.as_legacy_tuple() for hit in self.hits]
