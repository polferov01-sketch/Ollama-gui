"""Тесты оркестрации жизненного цикла приложения без реального Ollama."""
import unittest
from unittest.mock import Mock, call

from core.application import Application


class FakeThread:
    def __init__(self, target, daemon, name=None):
        self.target = target
        self.daemon = daemon
        self.name = name
        self.started = False

    def start(self):
        self.started = True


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
        engine.APP_VERSION = "test"
        engine.np = object()
        engine.HAS_PIL = True
        engine.q.return_value = [{"id": 17}, {"id": 18}]
        engine.JOBS = Mock()
        engine.worker = Mock()
        engine.index.return_value = {"ids": [1, 2]}
        engine.make_server.return_value = (FakeServer(), 8765)
        engine.release_single_instance = Mock()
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

        engine.prepare_runtime.assert_called_once_with()
        engine.migrate_settings.assert_called_once_with()
        engine._backup_db.assert_called_once_with()
        engine.init_db.assert_called_once_with()
        self.assertLess(
            engine.mock_calls.index(call.prepare_runtime()),
            engine.mock_calls.index(call.acquire_single_instance()),
        )
        self.assertLess(
            engine.mock_calls.index(call.acquire_single_instance()),
            engine.mock_calls.index(call.migrate_settings()),
        )
        self.assertLess(
            engine.mock_calls.index(call.migrate_settings()),
            engine.mock_calls.index(call._backup_db()),
        )
        self.assertEqual([call.args[0] for call in engine.JOBS.put.call_args_list], [17, 18])
        self.assertEqual([thread.name for thread in threads], ["document-worker", "index-prewarm"])
        self.assertTrue(all(thread.daemon and thread.started for thread in threads))
        engine.make_server.return_value[0].serve_forever
        self.assertTrue(engine.make_server.return_value[0].served)
        self.assertTrue(engine.make_server.return_value[0].closed)
        self.assertEqual(len(timers), 1)
        self.assertTrue(timers[0].cancelled)
        engine.release_single_instance.assert_called_once_with()

    def test_lock_contention_stops_before_initialization(self):
        engine = self.make_engine(lock=False)
        with self.assertRaises(SystemExit):
            Application(engine, thread_factory=FakeThread, timer_factory=FakeTimer).run()
        engine.migrate_settings.assert_not_called()
        engine._backup_db.assert_not_called()
        engine.init_db.assert_not_called()
        engine.release_single_instance.assert_not_called()

    def test_server_creation_failure_releases_single_instance_lock(self):
        engine = self.make_engine()
        engine.make_server.side_effect = OSError("port unavailable")
        with self.assertRaises(OSError):
            Application(engine, thread_factory=FakeThread, timer_factory=FakeTimer).run()
        engine.release_single_instance.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
