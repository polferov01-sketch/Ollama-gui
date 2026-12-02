"""Тесты иерархического анализа документов и сохранения покрытия страниц."""
import json
import os
import tempfile
import unittest

from core.database import Database
from core.document_analysis import DocumentAnalyzer


class FakeThread:
    instances = []

    def __init__(self, target, args, daemon, name):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.name = name
        self.started = False
        self.joined = False
        self.instances.append(self)

    def start(self):
        self.started = True

    def join(self):
        self.joined = True


class DocumentAnalyzerTests(unittest.TestCase):
    def setUp(self):
        FakeThread.instances.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Database(os.path.join(self.temp.name, "app.db"), self.temp.name, 5)
        self.database.initialize(
            lambda _text: [], lambda _pages: "", lambda _sources: {"sources": []},
            "bge-m3", "bge-m3",
        )
        self.project_id = self.database.query(
            "SELECT id FROM projects ORDER BY id LIMIT 1"
        )[0]["id"]
        self.doc_id = self.database.query(
            "INSERT INTO documents(name,ext,size,sha,status,pages,fulltext,created,project_id) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            ("manual.txt", ".txt", 100, "analysis-test", "ready", 31,
             "[стр. 1]\ntext", 1.0, self.project_id), True,
        )
        self.calls = []
        self.analyzer = DocumentAnalyzer(
            query=self.database.query,
            settings={"chat_model": "qwen3:8b", "num_ctx": 8192, "num_predict": 1000},
            chat=lambda prompt, settings: self.calls.append((prompt, settings)) or f"summary-{len(self.calls)}",
            pages_from_fulltext=lambda _fulltext: [(i, f"page body {i}") for i in range(1, 32)],
            thread_factory=FakeThread,
        )

    def create_run(self, status="queued"):
        now = 2.0
        return self.database.query(
            "INSERT INTO document_analysis_runs"
            "(doc_id,project_id,status,model,created,updated) VALUES(?,?,?,?,?,?)",
            (self.doc_id, self.project_id, status, "qwen3:8b", now, now), True,
        )

    def test_start_creates_queued_run_and_launches_background_thread(self):
        run_id = self.analyzer.start(self.doc_id, self.project_id)
        self.assertIn(run_id, self.analyzer.active)
        row = self.database.query(
            "SELECT status,model FROM document_analysis_runs WHERE id=?", (run_id,)
        )[0]
        self.assertEqual(row, {"status": "queued", "model": "qwen3:8b"})
        self.assertEqual(len(FakeThread.instances), 1)
        thread = FakeThread.instances[0]
        self.assertTrue(thread.started)
        self.assertTrue(thread.daemon)
        self.assertEqual(thread.name, f"doc-analysis-{run_id}")
        self.assertEqual(thread.args, (run_id, self.doc_id, self.project_id))

    def test_wait_for_idle_joins_and_clears_tracked_threads(self):
        run_id = self.analyzer.start(self.doc_id, self.project_id)
        thread = FakeThread.instances[0]

        self.analyzer.wait_for_idle()

        self.assertTrue(thread.joined)
        self.assertNotIn(run_id, self.analyzer.threads)

    def test_start_reuses_existing_queued_run_without_duplicate_thread(self):
        existing_id = self.create_run()
        run_id = self.analyzer.start(self.doc_id, self.project_id)
        self.assertEqual(run_id, existing_id)
        self.assertEqual(FakeThread.instances, [])
        self.assertEqual(self.analyzer.active, set())

    def test_run_saves_each_section_and_hierarchical_final_result(self):
        run_id = self.create_run()
        self.analyzer.active.add(run_id)
        self.analyzer.run(run_id, self.doc_id, self.project_id)
        row = self.database.query(
            "SELECT status,progress,total,phase,result,error "
            "FROM document_analysis_runs WHERE id=?", (run_id,)
        )[0]
        self.assertEqual((row["status"], row["progress"], row["total"], row["phase"]),
                         ("done", 7, 7, "Завершено"))
        self.assertEqual(row["error"], "")
        result = json.loads(row["result"])
        self.assertEqual(result["sections_processed"], 7)
        self.assertEqual(result["pages_with_text"], list(range(1, 32)))
        self.assertEqual(len(result["section_results"]), 7)
        sections = self.database.query(
            "SELECT section_no,page_start,page_end,status FROM document_analysis_sections "
            "WHERE run_id=? ORDER BY section_no", (run_id,)
        )
        self.assertEqual(len(sections), 7)
        self.assertEqual(sections[0], {
            "section_no": 1, "page_start": 1, "page_end": 5, "status": "done",
        })
        self.assertEqual(sections[-1], {
            "section_no": 7, "page_start": 31, "page_end": 31, "status": "done",
        })
        # 7 разделов + 2 промежуточных сводки + 1 финальный обзор.
        self.assertEqual(len(self.calls), 10)
        self.assertTrue(all(settings["chat_model"] == "qwen3:8b" for _, settings in self.calls))
        self.assertNotIn(run_id, self.analyzer.active)

    def test_run_records_pages_without_text_in_coverage(self):
        run_id = self.create_run()
        self.analyzer.pages_from_fulltext = lambda _text: [
            (1, "first page"), (2, "   "), (3, "third page"),
        ]
        self.analyzer.run(run_id, self.doc_id, self.project_id)
        result = json.loads(self.database.query(
            "SELECT result FROM document_analysis_runs WHERE id=?", (run_id,)
        )[0]["result"])
        self.assertEqual(result["pages_without_text"], [2])
        self.assertIn(
            {"section": None, "page_start": 2, "page_end": 2, "status": "no_text"},
            result["coverage"],
        )

    def test_run_failure_is_persisted_and_active_marker_is_cleared(self):
        run_id = self.create_run()
        self.analyzer.active.add(run_id)
        self.analyzer.pages_from_fulltext = lambda _text: []
        self.analyzer.run(run_id, self.doc_id, self.project_id)
        row = self.database.query(
            "SELECT status,error,phase FROM document_analysis_runs WHERE id=?", (run_id,)
        )[0]
        self.assertEqual(row["status"], "error")
        self.assertIn("Не удалось выделить текстовые разделы", row["error"])
        self.assertEqual(row["phase"], "Ошибка")
        self.assertNotIn(run_id, self.analyzer.active)

    def test_start_rejects_missing_or_not_ready_document(self):
        with self.assertRaisesRegex(ValueError, "не готов к анализу"):
            self.analyzer.start(self.doc_id + 100, self.project_id)
        self.database.query(
            "UPDATE documents SET status='processing' WHERE id=?", (self.doc_id,)
        )
        with self.assertRaisesRegex(ValueError, "не готов к анализу"):
            self.analyzer.start(self.doc_id, self.project_id)


if __name__ == "__main__":
    unittest.main()
