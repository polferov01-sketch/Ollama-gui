"""Тесты логики, вынесенной из engine.py в профильные модули (калибровка, удаление, автоназвание и др.)."""
import io
import json
import os
import tempfile
import unittest

from core.chat import CPT_DEFAULT, ContextCalibration
from core.database import Database
from core.document_analysis import analysis_chat
from core.document_extraction import Cancelled
from core.document_processing import DocumentProcessor, auto_title
from core.textutil import compact_sources, _strip_think


class FakeResponse(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.meta = {}
        self.cal = ContextCalibration(lambda k, d="": self.meta.get(k, d), self.meta.__setitem__)

    def test_defaults_without_samples(self):
        self.assertEqual(self.cal.cpt("m"), (CPT_DEFAULT, 0))
        self.assertEqual(self.cal.reserve("m", 4000, True), 4000)

    def test_record_and_use_samples(self):
        for _ in range(5):
            self.cal.record("m", 4000, 2000, 500, 8192)   # 2.0 симв./ток.
        cpt, n = self.cal.cpt("m")
        self.assertEqual(n, 5)
        self.assertAlmostEqual(cpt, 2.0 * 0.92, places=2)
        self.assertLess(self.cal.reserve("m", 6144, True), 6144)

    def test_implausible_or_full_window_samples_dropped(self):
        self.cal.record("m", 4000, 8000, 0, 8192)    # окно заполнено (>97 %)
        self.cal.record("m", 100, 10, 0, 8192)       # слишком мало данных
        self.assertEqual(self.cal.cpt("m")[1], 0)

    def test_corrupt_meta_is_ignored(self):
        self.meta["calib:m"] = "{not json"
        self.assertEqual(self.cal.cpt("m"), (CPT_DEFAULT, 0))


class CompactSourcesTests(unittest.TestCase):
    def test_truncates_long_text_only(self):
        out = compact_sources([{"text": "x" * 700, "n": 1}, {"text": "short"}], limit=600)
        self.assertEqual(len(out[0]["text"]), 601)
        self.assertTrue(out[0]["text"].endswith("…"))
        self.assertEqual(out[1]["text"], "short")
        self.assertEqual(compact_sources(None), [])


class AutoTitleTests(unittest.TestCase):
    SETTINGS = {"chat_model": "m", "keep_alive": "1m", "num_ctx": 8192}

    def test_uses_model_title(self):
        def oll(path, body, t, background=False):
            return FakeResponse(json.dumps({"message": {"content": "<think>x</think>Паспорт насоса"}}).encode())
        self.assertEqual(auto_title("текст документа", ".pdf", settings=self.SETTINGS, oll=oll,
                                    strip_think=_strip_think), "Паспорт насоса.pdf")

    def test_falls_back_to_first_meaningful_line(self):
        def oll(*a, **k): raise RuntimeError("down")
        raw = "а\nРуководство по эксплуатации\nещё"
        self.assertEqual(auto_title(raw, ".docx", settings=self.SETTINGS, oll=oll,
                                    strip_think=_strip_think), "Руководство по эксплуатации.docx")

    def test_retries_without_think(self):
        calls = []
        def oll(path, body, t, background=False):
            calls.append("think" in body)
            if "think" in body: raise RuntimeError("model does not support think")
            return FakeResponse(json.dumps({"message": {"content": "Название"}}).encode())
        self.assertEqual(auto_title("x", ".txt", settings=self.SETTINGS, oll=oll,
                                    strip_think=_strip_think), "Название.txt")
        self.assertEqual(calls, [True, False])


class AnalysisChatTests(unittest.TestCase):
    def test_returns_text_and_releases_lock(self):
        events = []
        def oll(path, body, t, lock=True):
            events.append(("oll", lock, "think" in body))
            return FakeResponse(json.dumps({"message": {"content": " итог "}}).encode())
        out = analysis_chat("p", {"chat_model": "m"}, oll=oll,
                            acquire_ollama=lambda: events.append("acq"),
                            release_ollama=lambda: events.append("rel"))
        self.assertEqual(out, "итог")
        self.assertEqual(events, ["acq", ("oll", False, True), "rel"])

    def test_empty_answer_raises_but_still_releases(self):
        released = []
        oll = lambda *a, **k: FakeResponse(json.dumps({"message": {"content": ""}}).encode())
        with self.assertRaises(RuntimeError):
            analysis_chat("p", {"chat_model": "m"}, oll=oll, acquire_ollama=lambda: None,
                          release_ollama=lambda: released.append(1))
        self.assertEqual(released, [1])


class DeleteDocumentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.db = Database(os.path.join(self.tmp.name, "app.db"), self.tmp.name, 5)
        self.db.initialize(lambda t: [], lambda p: "", lambda s: s, "bge-m3", "bge-m3")
        os.makedirs(os.path.join(self.tmp.name, "files"), exist_ok=True)
        self.bumped = []
        self.proc = DocumentProcessor(
            settings={"chunk_size": 2400, "chunk_overlap": 400}, data_dir=self.tmp.name, database=self.db,
            query=self.db.query, has_fts5=lambda: self.db.has_fts5, extract=lambda *a: ([], 0, 0),
            auto_title=lambda *a: "", embed=lambda *a, **k: [], nrm=lambda v: v, split_rich=lambda *a, **k: [],
            pages_from_fulltext=lambda v: [], make_doc_summary=lambda p: "", extract_identifiers=lambda t: [],
            bump=lambda *ids: self.bumped.extend(ids), cancelled=Cancelled, max_extracted_chars=1000)
        pid = self.db.query("SELECT id FROM projects LIMIT 1")[0]["id"]
        cols = [r["name"] for r in self.db.query("PRAGMA table_info(documents)")]
        self.ids = []
        for i in range(2):
            row = {"name": f"d{i}", "ext": ".txt", "size": 1, "sha": f"s{i}", "status": "ready", "project_id": pid}
            row = {k: v for k, v in row.items() if k in cols}
            self.db.query(f"INSERT INTO documents({','.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()), True)
        self.ids = [r["id"] for r in self.db.query("SELECT id FROM documents ORDER BY id")]
        for i in self.ids:
            with open(os.path.join(self.tmp.name, "files", f"{i}.txt"), "w") as fh: fh.write("x")

    def test_deletes_rows_files_and_invalidates_index(self):
        self.assertEqual(self.proc.delete_documents([self.ids[0]]), 1)
        self.assertEqual([r["id"] for r in self.db.query("SELECT id FROM documents")], [self.ids[1]])
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "files", f"{self.ids[0]}.txt")))
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "files", f"{self.ids[1]}.txt")))
        self.assertEqual(self.bumped, [self.ids[0]])
        self.assertNotIn(self.ids[0], self.proc.cancelled_docs.union(self.proc.document_locks))

    def test_empty_and_missing_ids(self):
        self.assertEqual(self.proc.delete_documents([]), 0)
        self.assertEqual(self.proc.delete_documents([9999]), 0)

    def test_busy_document_keeps_cancel_flag_and_data(self):
        """Занятый документ не удаляется, но флаг отмены остаётся: идущая обработка прервётся (прежнее поведение)."""
        lock = self.proc.document_lock(self.ids[0]); lock.acquire()
        self.proc.lock_document = lambda i, t=120: (_ for _ in ()).throw(TimeoutError("busy"))
        try:
            with self.assertRaises(TimeoutError):
                self.proc.delete_documents([self.ids[0]])
        finally:
            lock.release()
        self.assertIn(self.ids[0], self.proc.cancelled_docs)
        self.assertEqual(len(self.db.query("SELECT id FROM documents")), 2)

    def test_lock_failure_on_second_id_releases_first_and_clears_its_flag(self):
        real = self.proc.lock_document
        def flaky(i, t=120):
            if i == self.ids[1]: raise TimeoutError("busy")
            return real(i, t)
        self.proc.lock_document = flaky
        with self.assertRaises(TimeoutError):
            self.proc.delete_documents(self.ids)
        self.assertNotIn(self.ids[0], self.proc.cancelled_docs)
        self.assertIn(self.ids[1], self.proc.cancelled_docs)
        self.assertTrue(self.proc.document_lock(self.ids[0]).acquire(timeout=0.1))   # блокировка освобождена


if __name__ == "__main__":
    unittest.main()
