"""Regression tests for chat history and RAG context construction."""
import unittest

from core.chat import ChatContextBuilder, trim_history


def _settings():
    return {
        "embed_model": "local-embed",
        "chat_model": "local-chat",
        "keep_alive": "5m",
        "num_ctx": 8192,
        "num_predict": 2048,
        "think": False,
        "system_prompt": "system",
    }


class _Knowledge:
    def retrieve(self, _request):
        raise AssertionError("Поиск не должен запускаться в этих тестах")

    def rerank(self, *_args, **_kwargs):
        raise AssertionError("Reranker не должен запускаться в этих тестах")


class ChatContextTests(unittest.TestCase):
    def make_builder(self, query, indexed_model="local-embed"):
        return ChatContextBuilder(
            query=query,
            meta_get=lambda _key, default="": indexed_model,
            embed=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Эмбеддинг не должен запускаться")
            ),
            oll=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Ollama не должна вызываться")
            ),
            knowledge=_Knowledge(),
            normalize_vector=lambda vector: vector,
            chunk_params=lambda: (2400, 400),
            calib_reserve=lambda _model, reserve, _think: reserve,
            calib_cpt=lambda _model: (2.0, 0),
            settings_provider=_settings,
        )

    def test_glossary_is_used_when_project_has_no_documents(self):
        def query(sql, _params=(), _write=False):
            if "FROM glossary_entries" in sql:
                return [{"term": "API", "expansion": "интерфейс программирования", "notes": ""}]
            if "FROM manual_knowledge" in sql:
                return []
            return []

        builder = self.make_builder(query)
        context, sources = builder.build(
            {"id": 3, "project_id": 7, "scope": "all"},
            "Что означает API?",
            [],
            lambda _event: None,
            _settings(),
        )

        self.assertIn("API — интерфейс программирования", context)
        self.assertIn("ВОПРОС: Что означает API?", context)
        self.assertEqual(sources, [])

    def test_manual_knowledge_remains_available_when_embedding_model_mismatches(self):
        warnings = []
        manual = {
            "id": 4,
            "title": "Подтверждённый факт",
            "text": "alpha " + ("проверенное ручное знание. " * 20),
            "source_doc_id": None,
            "source_page": 6,
            "source_chunk_id": None,
            "updated": 10,
        }

        def query(sql, _params=(), _write=False):
            if "FROM manual_knowledge" in sql:
                return [manual]
            return []

        builder = self.make_builder(query, indexed_model="old-embed")
        builder.meta_get = lambda _key, default="": "old-embed"
        context, events = builder.build(
            {"id": 3, "project_id": 7, "scope": "all"},
            "alpha",
            [],
            warnings.append,
            _settings(),
        )

        self.assertTrue(any("индекс создан моделью old-embed" in item["x"] for item in warnings))
        self.assertIn("проверенное ручное знание", context)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["manual"])
        self.assertEqual(events[0]["page"], 6)

    def test_page_hits_preserve_direct_page_lookup(self):
        queried = []

        def query(sql, params=(), _write=False):
            queried.append((sql, params))
            return [{"id": 123}] if "page IN" in sql else []

        builder = self.make_builder(query)
        self.assertEqual(builder._page_hits("что находится на стр. 12", {5}), [(None, 123, 9.0)])
        self.assertTrue(any("page IN" in sql for sql, _params in queried))

    def test_trim_history_keeps_latest_messages_and_strips_think(self):
        history = [
            {"role": "user", "content": "старое сообщение"},
            {"role": "assistant", "content": "ответ <think>скрыто</think> видимое"},
            {"role": "user", "content": "новый вопрос"},
        ]

        trimmed = trim_history(history, 40)

        self.assertEqual([item["role"] for item in trimmed], ["assistant", "user"])
        self.assertNotIn("<think>", trimmed[0]["content"])
        self.assertIn("видимое", trimmed[0]["content"])


if __name__ == "__main__":
    unittest.main()
