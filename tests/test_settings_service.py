"""Regression tests for SettingsUpdateService."""
import copy
import threading
import unittest
from unittest.mock import Mock

from core.settings import DEFAULT_SETTINGS
from core.settings_service import SettingsUpdateService


class SettingsUpdateServiceTests(unittest.TestCase):
    def setUp(self):
        self.settings = copy.deepcopy(DEFAULT_SETTINGS)
        self.calls = []
        self.rows = {"active": 0, "count": 0, "queued": []}
        self.jobs = Mock()
        self.save = Mock()
        self.bump = Mock()
        self.meta_set = Mock()

        def query(sql, params=(), write=False):
            self.calls.append((sql, params, write))
            if sql.startswith("SELECT COUNT(*) n FROM documents WHERE status"):
                return [{"n": self.rows["active"]}]
            if sql == "SELECT COUNT(*) n FROM documents":
                return [{"n": self.rows["count"]}]
            if sql == "SELECT id FROM documents WHERE status='queued'":
                return [{"id": value} for value in self.rows["queued"]]
            return []

        self.query = query
        self.service = SettingsUpdateService(
            settings=self.settings,
            defaults=DEFAULT_SETTINGS,
            query=query,
            jobs=self.jobs,
            bump=self.bump,
            meta_set=self.meta_set,
            state_lock=threading.RLock(),
            save=self.save,
            find_finecmd=lambda _path="": "/local/FineCmd.exe",
            ollama_url_validator=lambda value: value.startswith(
                ("http://localhost", "http://127.0.0.1")
            ),
        )

    def test_get_payload_preserves_legacy_shape_and_objects(self):
        payload = self.service.get_payload()
        self.assertEqual(set(payload), {"s", "def"})
        self.assertIs(payload["s"], self.settings)
        self.assertIs(payload["def"], DEFAULT_SETTINGS)

    def test_update_filters_unknown_keys_and_preserves_settings_version(self):
        result, status = self.service.update({
            "chat_model": "  local-model  ",
            "unknown_future_setting": "ignored",
            "settings_version": 1,
        })
        self.assertEqual(status, 200)
        self.assertEqual(result["chat_model"], "local-model")
        self.assertEqual(result["settings_version"], DEFAULT_SETTINGS["settings_version"])
        self.assertNotIn("unknown_future_setting", result)
        self.save.assert_called_once_with()
        self.assertEqual(self.calls, [])

    def test_invalid_values_are_rejected_without_mutation_or_save(self):
        cases = [
            ({"temperature": True}, "temperature"),
            ({"num_ctx": 1024}, "num_ctx"),
            ({"think": 1}, "think"),
            ({"ocr_mode": "sometimes"}, "ocr_mode"),
            ({"ollama_url": "https://example.com:11434"}, "автономного режима"),
            ({"chunk_size": 200, "chunk_overlap": 150}, "chunk_overlap"),
        ]
        for payload, expected in cases:
            with self.subTest(payload=payload):
                result, status = self.service.update(payload)
                self.assertEqual(status, 400)
                self.assertIn(expected, result["error"])
        self.assertEqual(self.settings, DEFAULT_SETTINGS)
        self.save.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_abbyy_requires_a_resolvable_local_executable(self):
        self.service.find_finecmd = lambda _path="": None
        result, status = self.service.update({"ocr_engine": "abbyy"})
        self.assertEqual(status, 400)
        self.assertIn("FineCmd.exe не найден", result["error"])
        self.save.assert_not_called()

    def test_embedding_change_is_rejected_while_documents_are_active(self):
        self.rows["active"] = 2
        self.rows["count"] = 5
        result, status = self.service.update({
            "embed_model": "new-embed", "reindex": True,
        })
        self.assertEqual(status, 409)
        self.assertIn("Дождитесь завершения", result["error"])
        self.assertEqual(self.settings["embed_model"], DEFAULT_SETTINGS["embed_model"])
        self.save.assert_not_called()
        self.bump.assert_not_called()
        self.meta_set.assert_not_called()

    def test_embedding_change_requires_explicit_reindex_confirmation(self):
        self.rows["count"] = 5
        result, status = self.service.update({"embed_model": "new-embed"})
        self.assertEqual(status, 409)
        self.assertIn("reindex=true", result["error"])
        self.assertEqual(self.settings["embed_model"], DEFAULT_SETTINGS["embed_model"])
        self.save.assert_not_called()
        self.bump.assert_not_called()
        self.meta_set.assert_not_called()

    def test_confirmed_embedding_change_requeues_docs_and_invalidates_index(self):
        self.rows["count"] = 3
        self.rows["queued"] = [14, 15, 16]
        result, status = self.service.update({
            "embed_model": "new-embed", "reindex": True, "temperature": "0.7",
        })
        self.assertEqual(status, 200)
        self.assertEqual(result["embed_model"], "new-embed")
        self.assertEqual(result["temperature"], 0.7)
        self.assertEqual([item.args[0] for item in self.jobs.put.call_args_list], [14, 15, 16])
        self.bump.assert_called_once_with()
        self.meta_set.assert_called_once_with("embedding_model", "new-embed")
        self.save.assert_called_once_with()
        sql = [item[0] for item in self.calls]
        update_sql = (
            "UPDATE documents SET status='queued',"
            "progress='Ожидание переиндексации',error=NULL"
        )
        self.assertIn(update_sql, sql)
        self.assertLess(sql.index(update_sql), sql.index(
            "SELECT id FROM documents WHERE status='queued'"
        ))

    def test_embedding_change_with_empty_database_does_not_queue_or_bump(self):
        result, status = self.service.update({"embed_model": "new-embed"})
        self.assertEqual(status, 200)
        self.assertEqual(result["embed_model"], "new-embed")
        self.jobs.put.assert_not_called()
        self.bump.assert_not_called()
        self.meta_set.assert_called_once_with("embedding_model", "new-embed")
        self.save.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
