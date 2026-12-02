"""Regression tests for settings defaults, persistence, and legacy migration."""
import json
import os
import tempfile
import unittest

from core.settings import DEFAULT_SETTINGS, SettingsStore, ollama_url_ok


class SettingsStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = os.path.join(self.temp_dir.name, "settings.json")

    def test_defaults_and_atomic_save(self):
        store = SettingsStore(self.path)
        self.assertEqual(store.values, DEFAULT_SETTINGS)
        store.values["chat_model"] = "custom-model"
        store.save()
        self.assertTrue(os.path.isfile(self.path))
        self.assertFalse(os.path.exists(self.path + ".tmp"))
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream)["chat_model"], "custom-model")

    def test_legacy_v1_settings_migrate_without_losing_overrides(self):
        legacy = {
            "chat_model": "my-local-model",
            "rag_top_k": 8,
            "rag_fill": False,
            "chunk_size": 500,
            "chunk_overlap": 100,
            "abbyy_pdf_scope": "scans",
        }
        with open(self.path, "w", encoding="utf-8") as stream:
            json.dump(legacy, stream)

        store = SettingsStore(self.path)
        store.migrate()

        self.assertEqual(store.values["chat_model"], "my-local-model")
        self.assertEqual(store.values["rag_top_k"], 20)
        self.assertTrue(store.values["rag_fill"])
        self.assertEqual(store.values["max_pdf_pages"], 0)
        self.assertEqual(store.values["abbyy_pdf_scope"], "mixed")
        self.assertEqual(store.values["chunk_size"], 2400)
        self.assertEqual(store.values["chunk_overlap"], 400)
        self.assertTrue(store.values["rag_spread"])
        self.assertEqual(store.values["settings_version"], 4)

    def test_invalid_ollama_address_falls_back_to_local_default(self):
        with open(self.path, "w", encoding="utf-8") as stream:
            json.dump({
                "ollama_url": "https://example.com:11434",
                "chat_model": "preserved-model",
            }, stream)

        store = SettingsStore(self.path)
        self.assertEqual(store.values["ollama_url"], DEFAULT_SETTINGS["ollama_url"])
        self.assertEqual(store.values["chat_model"], "preserved-model")
        self.assertTrue(ollama_url_ok("http://127.0.0.1:11434"))
        self.assertFalse(ollama_url_ok("https://example.com:11434"))

    def test_unknown_keys_and_invalid_types_are_ignored(self):
        with open(self.path, "w", encoding="utf-8") as stream:
            json.dump({
                "chat_model": "valid-model",
                "temperature": "not-a-number",
                "think": 1,
                "unknown_future_key": "ignored",
            }, stream)

        store = SettingsStore(self.path)
        self.assertEqual(store.values["chat_model"], "valid-model")
        self.assertEqual(store.values["temperature"], DEFAULT_SETTINGS["temperature"])
        self.assertEqual(store.values["think"], DEFAULT_SETTINGS["think"])
        self.assertNotIn("unknown_future_key", store.values)

    def test_malformed_json_falls_back_to_defaults(self):
        with open(self.path, "w", encoding="utf-8") as stream:
            stream.write("{ broken json")

        store = SettingsStore(self.path)
        self.assertEqual(store.values["chat_model"], DEFAULT_SETTINGS["chat_model"])
        self.assertEqual(store.values["settings_version"], 1)


if __name__ == "__main__":
    unittest.main()
