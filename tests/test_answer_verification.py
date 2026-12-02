"""Regression tests for source-grounded answer verification."""
import json
import unittest

from core.answer_verification import AnswerVerifier, AnswerVerificationManager


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


class AnswerVerifierTests(unittest.TestCase):
    def make_verifier(self, response=None, oll_error=None):
        calls = {"acquire": 0, "release": 0, "requests": []}

        def oll(path, payload, timeout, background=False):
            calls["requests"].append((path, payload, timeout, background))
            if oll_error:
                raise oll_error
            return _Response({"message": {"content": json.dumps(response)}})

        verifier = AnswerVerifier(
            oll=oll,
            acquire_ollama=lambda: calls.__setitem__("acquire", calls["acquire"] + 1),
            release_ollama=lambda: calls.__setitem__("release", calls["release"] + 1),
            json_object_from_text=json.loads,
            logger=type("Logger", (), {"exception": staticmethod(lambda *_args: None)})(),
        )
        return verifier, calls

    def test_empty_answer_and_missing_sources_do_not_call_ollama(self):
        verifier, calls = self.make_verifier()

        empty = verifier.verify("  ", [{"text": "source"}], {})
        missing = verifier.verify("Ответ", [], {})

        self.assertEqual(empty["status"], "not_checked")
        self.assertEqual(missing["status"], "no_sources")
        self.assertEqual(calls["requests"], [])
        self.assertEqual(calls["acquire"], 0)

    def test_cited_source_is_prioritized_and_exact_quote_is_supported(self):
        response = {
            "overall": "supported",
            "summary": "Подтверждено",
            "claims": [{
                "claim": "Давление равно 10 bar",
                "status": "supported",
                "evidence": "Значение приведено в документе",
                "quote": "The pressure is 10 bar",
                "sources": [2],
                "conflict": False,
            }],
        }
        verifier, calls = self.make_verifier(response)
        sources = [
            {"name": "Первый документ", "text": "Другая информация о температуре в этом техническом документе и условиях эксплуатации оборудования."},
            {"name": "Второй документ", "page": 4, "text": "The pressure is 10 bar under nominal conditions. This value is specified in the equipment operating requirements and applies during normal continuous operation."},
        ]

        result = verifier.verify("Давление равно 10 bar [2].", sources, {
            "num_ctx": 8192, "chat_model": "chat", "keep_alive": "5m",
        })

        self.assertEqual(result["status"], "supported")
        self.assertTrue(result["claims"][0]["quote_valid"])
        self.assertEqual(result["claims"][0]["sources"], [2])
        prompt = calls["requests"][0][1]["messages"][0]["content"]
        self.assertLess(prompt.index("[2] Второй документ"), prompt.index("[1] Первый документ"))
        self.assertEqual(calls["acquire"], 1)
        self.assertEqual(calls["release"], 1)

    def test_nonexistent_verbatim_quote_downgrades_supported_claim(self):
        response = {
            "summary": "Проверено",
            "claims": [{
                "claim": "Устройство работает при 10 bar",
                "status": "supported",
                "evidence": "По мнению модели",
                "quote": "Устройство всегда работает при 10 bar",
                "sources": [1],
                "conflict": False,
            }],
        }
        verifier, _calls = self.make_verifier(response)

        result = verifier.verify("Устройство работает при 10 bar [1].", [
            {"name": "Паспорт", "text": "Рабочее давление: 10 bar. Это значение указано в техническом паспорте оборудования и относится к штатному режиму эксплуатации при соблюдении условий производителя."},
        ], {"num_ctx": 8192, "chat_model": "chat", "keep_alive": "5m"})

        self.assertEqual(result["claims"][0]["status"], "partial")
        self.assertFalse(result["claims"][0]["quote_valid"])
        self.assertEqual(result["claims"][0]["quote"], "")

    def test_ollama_failure_releases_outer_gate(self):
        verifier, calls = self.make_verifier(oll_error=RuntimeError("offline"))

        result = verifier.verify("Факт", [{"text": "Источник содержит проверяемый факт и дополнительные сведения о требованиях к эксплуатации оборудования в штатных условиях."}], {
            "num_ctx": 4096, "chat_model": "chat", "keep_alive": "5m",
        })

        self.assertEqual(result["status"], "error")
        self.assertEqual(calls["acquire"], 1)
        self.assertEqual(calls["release"], 1)


if __name__ == "__main__":
    unittest.main()



class AnswerVerificationManagerTests(unittest.TestCase):
    def test_start_persists_result_and_wait_joins_background_thread(self):
        import threading

        entered = threading.Event()
        release = threading.Event()
        calls = []

        class BlockingVerifier:
            def verify(self, answer, sources, settings):
                entered.set()
                self.payload = (answer, sources, settings)
                if not release.wait(2):
                    raise TimeoutError("test verifier was not released")
                return {"status": "supported", "claims": []}

        def query(sql, args=(), write=False):
            calls.append((sql, args, write))
            if sql.startswith("SELECT"):
                return [{"stats": json.dumps({"verifying": True, "other": 1})}]
            return 1

        logger = type("Logger", (), {
            "exception": staticmethod(lambda *_args: None)
        })()
        manager = AnswerVerificationManager(BlockingVerifier(), query=query, logger=logger)
        thread = manager.start(71, "answer", [{"text": "source"}], {"chat_model": "local"})
        self.assertTrue(entered.wait(2))
        self.assertTrue(manager.is_active(71))
        self.assertIs(manager.threads[71], thread)

        release.set()
        manager.wait_for_idle()

        self.assertFalse(manager.is_active(71))
        self.assertNotIn(71, manager.threads)
        self.assertEqual(calls[0][1], (71,))
        self.assertTrue(calls[1][2])
        saved = json.loads(calls[1][1][0])
        self.assertEqual(saved, {
            "other": 1,
            "verification": {"status": "supported", "claims": []},
        })

    def test_duplicate_active_message_is_rejected(self):
        import threading

        entered = threading.Event()
        release = threading.Event()

        class BlockingVerifier:
            def verify(self, *_args):
                entered.set()
                release.wait(2)
                return {"status": "partial", "claims": []}

        logger = type("Logger", (), {
            "exception": staticmethod(lambda *_args: None)
        })()
        manager = AnswerVerificationManager(BlockingVerifier(), query=lambda *_args: [], logger=logger)
        manager.start(72, "answer", [], {})
        self.assertTrue(entered.wait(2))
        with self.assertRaises(RuntimeError):
            manager.start(72, "duplicate", [], {})
        release.set()
        manager.wait_for_idle()

    def test_thread_start_failure_cleans_registry(self):
        class FailingThread:
            def __init__(self, **_kwargs):
                pass
            def start(self):
                raise RuntimeError("thread start failed")
            def join(self):
                pass

        logger = type("Logger", (), {
            "exception": staticmethod(lambda *_args: None)
        })()
        manager = AnswerVerificationManager(
            type("Verifier", (), {"verify": lambda *_args: {}})(),
            query=lambda *_args: [],
            logger=logger,
            thread_factory=FailingThread,
        )
        with self.assertRaisesRegex(RuntimeError, "thread start failed"):
            manager.start(73, "answer", [], {})
        self.assertFalse(manager.is_active(73))
        self.assertNotIn(73, manager.threads)
