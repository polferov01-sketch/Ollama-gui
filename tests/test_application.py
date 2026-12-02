"""Тесты оркестрации жизненного цикла приложения без реального Ollama."""
import unittest
from unittest.mock import Mock, call

from core.application import Application


class FakeThread:
    def __init__(self, target, daemon, name=None, args=()):
        self.target = target
        self.daemon = daemon
        self.name = name
        self.args = args
        self.started = False
        self.joined = False

    def start(self):
        self.started = True

    def join(self):
        self.joined = True


class FakeTimer(FakeThread):
    def __init__(self, interval, target):
        super().__init__(target=target, daemon=False)
        self.interval = interval
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


class FakeServer:
    def __init__(self):
        self.served = False
        self.closed = False

    def serve_forever(self):
        self.served = True
        raise KeyboardInterrupt

    def server_close(self):
        self.closed = True


class ApplicationTests(unittest.TestCase):
    def make_engine(self, lock=True):
        engine = Mock()
        engine.acquire_single_instance.return_value = lock
        runtime = Mock()
        runtime.settings_store.migrate = Mock()
        runtime.settings_store.defaults = {"embed_model": "test-embed"}
        runtime.database.backup = Mock()
        runtime.database.query.return_value = [{"id": 17}, {"id": 18}]
        runtime.initialize_database.return_value = True
        runtime.document_processor.jobs = engine.JOBS
        runtime.document_processor.worker = engine.worker
        runtime.knowledge_retriever.index.return_value = {"ids": [1, 2]}
        engine.create_runtime_context.return_value = runtime
        engine.attach_mock(runtime, "runtime")
        engine.DEF = {"embed_model": "test-embed"}
        engine.APP_VERSION = "test"
        engine.np = object()
        engine.HAS_PIL = True
        engine.q.return_value = [{"id": 900}]
        engine.JOBS = Mock()
        engine.worker = Mock()
        engine.index.return_value = {"ids": [1, 2]}
        engine.make_server.return_value = (FakeServer(), 8765)
        engine.release_single_instance = Mock()
        engine.wait_for_verifications = Mock()
        runtime.answer_verification_manager.wait_for_idle = Mock()
        runtime.document_analyzer.wait_for_idle = Mock()
        return engine

    def test_startup_order_and_cleanup(self):
        engine = self.make_engine()
        threads = []
        timers = []
        opened = []
        def thread_factory(**kwargs):
            item = FakeThread(**kwargs)
            threads.append(item)
            return item
        def timer_factory(interval, target):
            item = FakeTimer(interval, target)
            timers.append(item)
            return item

        Application(
            engine,
            thread_factory=thread_factory,
            timer_factory=timer_factory,
            browser_open=opened.append,
        ).run()
        # Run the fake prewarm target explicitly: FakeThread records but does not
        # execute background functions, so the dependency boundary is testable.
        threads[1].target(*threads[1].args)
        runtime = engine.create_runtime_context.return_value
        runtime.knowledge_retriever.index.assert_called_once_with()
        engine.index.assert_not_called()

        engine.prepare_runtime.assert_called_once_with()
        runtime = engine.create_runtime_context.return_value
        runtime.settings_store.migrate.assert_called_once_with()
        runtime.database.backup.assert_called_once_with()
        runtime.initialize_database.assert_called_once_with(
            extract_identifiers=engine._extract_identifiers,
            make_doc_summary=engine.make_doc_summary,
            compact_sources=engine.compact_sources,
            default_embed_model=runtime.settings_store.defaults["embed_model"],
        )
        self.assertLess(
            engine.mock_calls.index(call.prepare_runtime()),
            engine.mock_calls.index(call.acquire_single_instance()),
        )
        self.assertLess(
            engine.mock_calls.index(call.acquire_single_instance()),
            engine.mock_calls.index(call.runtime.settings_store.migrate()),
        )
        self.assertLess(
            runtime.mock_calls.index(call.settings_store.migrate()),
            runtime.mock_calls.index(call.database.backup()),
        )
        self.assertLess(
            runtime.mock_calls.index(call.database.backup()),
            runtime.mock_calls.index(call.initialize_database(
                extract_identifiers=engine._extract_identifiers,
                make_doc_summary=engine.make_doc_summary,
                compact_sources=engine.compact_sources,
                default_embed_model=runtime.settings_store.defaults["embed_model"],
            )),
        )
        runtime.database.query.assert_called_once_with(
            "SELECT id FROM documents WHERE status IN ('queued','processing')"
        )
        engine.q.assert_not_called()
        self.assertEqual([call.args[0] for call in runtime.document_processor.jobs.put.call_args_list], [17, 18])
        self.assertEqual([thread.name for thread in threads], ["document-worker", "index-prewarm"])
        self.assertTrue(all(thread.daemon and thread.started and thread.joined for thread in threads))
        self.assertEqual(len(threads[0].args), 1)
        self.assertTrue(threads[0].args[0].is_set())
        engine.make_server.return_value[0].serve_forever
        self.assertTrue(engine.make_server.return_value[0].served)
        self.assertTrue(engine.make_server.return_value[0].closed)
        self.assertFalse(engine.make_server.return_value[0].daemon_threads)
        self.assertTrue(engine.make_server.return_value[0].block_on_close)
        runtime.document_analyzer.wait_for_idle.assert_called_once_with()
        runtime.answer_verification_manager.wait_for_idle.assert_called_once_with()
        engine.wait_for_verifications.assert_not_called()
        self.assertEqual(len(timers), 1)
        self.assertTrue(timers[0].cancelled)
        engine.release_single_instance.assert_called_once_with()

    def test_lock_contention_stops_before_initialization(self):
        engine = self.make_engine(lock=False)
        with self.assertRaises(SystemExit):
            Application(engine, thread_factory=FakeThread, timer_factory=FakeTimer).run()
        runtime = engine.create_runtime_context.return_value
        runtime.settings_store.migrate.assert_not_called()
        runtime.database.backup.assert_not_called()
        runtime.initialize_database.assert_not_called()
        runtime.document_analyzer.wait_for_idle.assert_not_called()
        runtime.answer_verification_manager.wait_for_idle.assert_not_called()
        engine.wait_for_verifications.assert_not_called()
        engine.release_single_instance.assert_not_called()

    def test_server_creation_failure_releases_single_instance_lock(self):
        engine = self.make_engine()
        engine.make_server.side_effect = OSError("port unavailable")
        with self.assertRaises(OSError):
            Application(engine, thread_factory=FakeThread, timer_factory=FakeTimer).run()
        engine.release_single_instance.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
