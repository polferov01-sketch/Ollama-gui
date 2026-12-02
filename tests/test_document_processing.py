"""Regression tests for document queue state and processing invariants."""
import math
import os
import tempfile
import unittest
import struct
import threading

from core.database import Database
from core.document_extraction import Cancelled
from core.document_processing import DocumentProcessor


def make_processor(settings=None, query=None):
    class DummyDatabase:
        def connect(self, timeout=60):
            raise AssertionError("DB connection should not be opened in these unit tests")
    return DocumentProcessor(
        settings=settings or {"chunk_size": 2400, "chunk_overlap": 400},
        data_dir="/tmp/test-data", database=DummyDatabase(),
        query=query or (lambda _sql, _args=(): []),
        has_fts5=lambda: True, extract=lambda *_args: ([], 0, 0),
        auto_title=lambda *_args: "", embed=lambda *_args, **_kwargs: [],
        nrm=lambda value: value, split_rich=lambda *_args, **_kwargs: [],
        pages_from_fulltext=lambda _value: [], make_doc_summary=lambda _pages: "",
        extract_identifiers=lambda _text: [], bump=lambda *_ids: None,
        cancelled=Cancelled, max_extracted_chars=60_000_000,
    )


class DocumentProcessorTests(unittest.TestCase):
    def test_document_lock_is_shared_by_id_and_released(self):
        processor = make_processor()
        first = processor.document_lock(17)
        self.assertIs(first, processor.document_lock("17"))
        lock = processor.lock_document(17, timeout=0.01)
        self.assertIs(lock, first)
        lock.release()
        processor.forget_document(17)
        self.assertNotIn(17, processor.document_locks)

    def test_lock_timeout_is_reported_without_stealing_lock(self):
        processor = make_processor()
        lock = processor.document_lock(3)
        lock.acquire()
        errors = []
        def contend():
            try:
                acquired = processor.lock_document(3, timeout=0.02)
            except TimeoutError as error:
                errors.append(str(error))
            else:
                acquired.release()
        thread = threading.Thread(target=contend)
        try:
            thread.start()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIn("Документ ещё обрабатывается", errors[0])
        finally:
            lock.release()

    def test_cancel_flag_raises_shared_cancelled_exception(self):
        processor = make_processor()
        processor.cancelled_docs.add(42)
        with self.assertRaises(Cancelled):
            processor.check_cancel(42)

    def test_chunk_parameters_are_clamped_and_overlap_cannot_exceed_half(self):
        processor = make_processor({"chunk_size": 99999, "chunk_overlap": 99999})
        self.assertEqual(processor.chunk_params(), (4000, 2000))
        processor.settings.update({"chunk_size": 100, "chunk_overlap": -10})
        self.assertEqual(processor.chunk_params(), (200, 0))

    def test_stale_chunk_query_uses_current_chunk_configuration(self):
        calls = []
        processor = make_processor(
            {"chunk_size": 2400, "chunk_overlap": 400},
            query=lambda sql, args=(): calls.append((sql, args)) or [{"id": 8}],
        )
        self.assertEqual(processor.stale_chunk_docs(), [{"id": 8}])
        self.assertEqual(calls[0][1], (0, 2400, 400))
        self.assertIn("status='ready'", calls[0][0])


    def test_worker_stops_after_active_job_and_preserves_pending_database_work(self):
        processor = make_processor()
        started = threading.Event()
        finish = threading.Event()
        processed = []
        queries = []

        def process(doc_id):
            processed.append(doc_id)
            started.set()
            self.assertTrue(finish.wait(timeout=2))

        processor.process = process
        processor.query = lambda sql, args=(): queries.append((sql, args)) or []
        processor.jobs.put(1)  # выполняющаяся обычная задача
        processor.jobs.put(2)  # ожидающее переразбиение
        processor.jobs.put(3)  # обычный документ со статусом queued
        processor.rechunk_docs.add(2)

        stop_event = threading.Event()
        thread = threading.Thread(target=processor.worker, args=(stop_event,))
        thread.start()
        self.assertTrue(started.wait(timeout=2))
        stop_event.set()
        finish.set()
        thread.join(timeout=3)

        self.assertFalse(thread.is_alive())
        self.assertEqual(processed, [1])
        self.assertEqual(processor.jobs.qsize(), 0)
        self.assertNotIn(2, processor.rechunk_docs)
        self.assertEqual(
            queries,
            [(
                "UPDATE documents SET progress='',error=NULL "
                "WHERE id=? AND status='ready'",
                (2,),
            )],
        )
        # Проверяем, что task_done вызван для активной и всех снятых с очереди задач.
        processor.jobs.join()


class DocumentProcessingDatabaseTests(unittest.TestCase):
    def setUp(self):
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
        self.fulltext = "[стр. 7]\nСохранённый исходный текст документа"

    def add_ready_document_with_old_chunk(self):
        doc_id = self.database.query(
            "INSERT INTO documents(name,orig,ext,size,sha,status,created,project_id,"
            "fulltext,pages,ocr_pages,chunks,chars) VALUES(?,?,?,?,?,'ready',?,?,?,?,?,?,?)",
            ("source.txt", "source.txt", ".txt", 10, "sha-test", 1.0,
             self.project_id, self.fulltext, 3, 1, 1, len(self.fulltext)), True,
        )
        chunk_id = self.database.query(
            "INSERT INTO chunks(doc_id,page,heading,text,emb) VALUES(?,?,?,?,?)",
            (doc_id, 1, "Old heading", "old chunk content", b"old-vector"), True,
        )
        self.database.query(
            "INSERT INTO identifier_index(doc_id,chunk_id,original,normalized,page,heading) "
            "VALUES(?,?,?,?,?,?)",
            (doc_id, chunk_id, "OLD-1", "OLD1", 1, "Old heading"), True,
        )
        if self.database.has_fts5:
            self.database.query(
                "INSERT INTO chunks_fts(rowid,text,chunk_id,doc_id) VALUES(?,?,?,?)",
                (chunk_id, "old chunk content", chunk_id, doc_id), True,
            )
        return doc_id, chunk_id

    def make_processor(self, extract_identifiers, extract=None):
        def normalize(vector):
            length = math.sqrt(sum(value * value for value in vector)) or 1.0
            return [value / length for value in vector]
        return DocumentProcessor(
            settings={"chunk_size": 2400, "chunk_overlap": 400, "auto_rename": False},
            data_dir=self.temp.name, database=self.database, query=self.database.query,
            has_fts5=lambda: self.database.has_fts5,
            extract=extract or (lambda *_args: self.fail("Rechunk must not repeat extraction/OCR")),
            auto_title=lambda *_args: "", embed=lambda batch, background=True: [[3.0, 4.0] for _ in batch],
            nrm=normalize,
            split_rich=lambda text, _size, _overlap, initial_heading="": [("RECHUNKED " + text, "Section A")],
            pages_from_fulltext=lambda _fulltext: [(7, "saved body text")],
            make_doc_summary=lambda _pages: "updated summary",
            extract_identifiers=extract_identifiers, bump=lambda *_ids: None,
            cancelled=Cancelled, max_extracted_chars=60_000_000,
        )

    def test_rechunk_replaces_chunks_and_provenance_without_reextracting(self):
        doc_id, old_chunk_id = self.add_ready_document_with_old_chunk()
        processor = self.make_processor(lambda _text: [("ABC-123", "ABC123")])
        processor.rechunk_docs.add(doc_id)
        processor.process(doc_id)

        chunks = self.database.query(
            "SELECT id,page,heading,text,emb FROM chunks WHERE doc_id=?", (doc_id,)
        )
        self.assertEqual(len(chunks), 1)
        self.assertNotEqual(chunks[0]["id"], old_chunk_id)
        self.assertEqual((chunks[0]["page"], chunks[0]["heading"], chunks[0]["text"]),
                         (7, "Section A", "RECHUNKED saved body text"))
        embedding = struct.unpack("ff", chunks[0]["emb"])
        self.assertAlmostEqual(embedding[0], 0.6, places=5)
        self.assertAlmostEqual(embedding[1], 0.8, places=5)

        document = self.database.query(
            "SELECT status,fulltext,pages,ocr_pages,chunks,chars,summary,chunk_size,chunk_overlap "
            "FROM documents WHERE id=?", (doc_id,),
        )[0]
        self.assertEqual(document["status"], "ready")
        self.assertEqual(document["fulltext"], self.fulltext)
        self.assertEqual((document["pages"], document["ocr_pages"]), (3, 1))
        self.assertEqual(document["chunks"], 1)
        self.assertEqual(document["chars"], len(self.fulltext))
        self.assertEqual(document["summary"], "updated summary")
        self.assertEqual((document["chunk_size"], document["chunk_overlap"]), (2400, 400))

        identifiers = self.database.query(
            "SELECT original,normalized,page,heading FROM identifier_index WHERE doc_id=?", (doc_id,)
        )
        self.assertEqual(identifiers, [
            {"original": "ABC-123", "normalized": "ABC123", "page": 7, "heading": "Section A"}
        ])
        if self.database.has_fts5:
            self.assertEqual(
                self.database.query("SELECT text FROM chunks_fts WHERE doc_id=?", (doc_id,)),
                [{"text": "RECHUNKED saved body text"}],
            )

    def test_new_document_is_extracted_embedded_and_committed(self):
        doc_id = self.database.query(
            "INSERT INTO documents(name,orig,ext,size,sha,status,created,project_id) "
            "VALUES(?,?,?,?,?,'queued',?,?)",
            ("fresh.txt", "fresh.txt", ".txt", 21, "sha-new", 1.0, self.project_id),
            True,
        )
        files_dir = os.path.join(self.temp.name, "files")
        os.makedirs(files_dir, exist_ok=True)
        source_path = os.path.join(files_dir, f"{doc_id}.txt")
        with open(source_path, "w", encoding="utf-8") as stream:
            stream.write("original uploaded file")
        extracted = []

        def extract(path, ext, progress):
            extracted.append((path, ext))
            progress("Извлечение тестового документа")
            return [(2, "fresh extracted body")], 1, 0

        processor = self.make_processor(lambda _text: [], extract=extract)
        processor.process(doc_id)

        self.assertEqual(extracted, [(source_path, ".txt")])
        document = self.database.query(
            "SELECT status,fulltext,pages,ocr_pages,chunks FROM documents WHERE id=?",
            (doc_id,),
        )[0]
        self.assertEqual(document, {
            "status": "ready",
            "fulltext": "[стр. 2]" + chr(10) + "fresh extracted body",
            "pages": 1,
            "ocr_pages": 0,
            "chunks": 1,
        })
        chunk = self.database.query(
            "SELECT page,text FROM chunks WHERE doc_id=?", (doc_id,)
        )
        self.assertEqual(chunk, [{"page": 2, "text": "RECHUNKED fresh extracted body"}])

    def test_failed_rechunk_rolls_back_old_chunks_and_identifiers(self):
        doc_id, old_chunk_id = self.add_ready_document_with_old_chunk()
        def fail_identifier(_text):
            raise RuntimeError("simulated identifier indexing failure")
        processor = self.make_processor(fail_identifier)
        processor.rechunk_docs.add(doc_id)
        with self.assertRaisesRegex(RuntimeError, "simulated identifier indexing failure"):
            processor.process(doc_id)

        self.assertEqual(
            self.database.query("SELECT id,text FROM chunks WHERE doc_id=?", (doc_id,)),
            [{"id": old_chunk_id, "text": "old chunk content"}],
        )
        self.assertEqual(
            self.database.query("SELECT original,normalized FROM identifier_index WHERE doc_id=?", (doc_id,)),
            [{"original": "OLD-1", "normalized": "OLD1"}],
        )
        document = self.database.query(
            "SELECT status,fulltext FROM documents WHERE id=?", (doc_id,)
        )[0]
        self.assertEqual((document["status"], document["fulltext"]), ("ready", self.fulltext))
        if self.database.has_fts5:
            self.assertEqual(
                self.database.query("SELECT text FROM chunks_fts WHERE doc_id=?", (doc_id,)),
                [{"text": "old chunk content"}],
            )


if __name__ == "__main__":
    unittest.main()
