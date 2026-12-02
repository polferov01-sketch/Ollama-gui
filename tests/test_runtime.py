"""Проверки единого runtime-контекста и отсутствия дублирования объектов."""
import unittest

from core import engine


class RuntimeContextTests(unittest.TestCase):
    def test_wait_for_verifications_joins_registered_threads(self):
        class FinishedThread:
            def __init__(self):
                self.joined = False
            def join(self):
                self.joined = True

        thread = FinishedThread()
        engine._VERIFY_THREADS.clear()
        with engine._VERIFY_THREADS_LOCK:
            engine._VERIFY_THREADS[999999] = thread

        engine.wait_for_verifications()

        self.assertTrue(thread.joined)
        self.assertNotIn(999999, engine._VERIFY_THREADS)

    def test_context_reuses_existing_engine_objects(self):
        first = engine.create_runtime_context()
        second = engine.create_runtime_context()

        self.assertIs(first, second)
        self.assertIs(first.settings_store, engine.SETTINGS)
        self.assertIs(first.settings_update_service, engine.SETTINGS_UPDATE_SERVICE)
        self.assertIs(first.settings, engine.S)
        self.assertIs(first.database, engine.DATABASE)
        self.assertIs(first.ollama_client, engine.OLLAMA_CLIENT)
        self.assertIs(first.knowledge_service, engine.KNOWLEDGE)
        self.assertIs(first.knowledge_retriever, engine.RETRIEVER)
        self.assertIs(first.document_extractor, engine.EXTRACTOR)
        self.assertIs(first.document_processor, engine.PROCESSOR)
        self.assertIs(first.chat_context_builder, engine.CHAT_CONTEXT)
        self.assertIs(first.answer_verifier, engine.ANSWER_VERIFIER)
        self.assertIs(first.answer_verification_manager, engine.ANSWER_VERIFICATION)
        self.assertIs(first.document_analyzer, engine.ANALYZER)

        self.assertIs(first.document_processor.settings, first.settings)
        self.assertIs(first.ollama_client.settings, first.settings)
        self.assertIs(engine.JOBS, first.document_processor.jobs)


if __name__ == "__main__":
    unittest.main()
