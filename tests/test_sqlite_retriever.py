"""Tests for the SQLite-backed vector and lexical retrieval component."""
import os
import sqlite3
import struct
import tempfile
import unittest

from core.database import Database
from core.knowledge.sqlite_retriever import SQLiteHybridRetriever
from core.textutil import (
    _STOP,
    _anchor_is_strong,
    _extract_anchors,
    _query_identifiers,
    _stem,
    _terms,
)


try:
    import numpy as np
except ImportError:  # NumPy is optional for the pure-Python compatibility path.
    np = None


class SQLiteHybridRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temporary.name, "retrieval.db")
        self.database = Database(self.db_path, self.temporary.name, 5)
        connection = self.database.connect()
        try:
            connection.executescript(
                """
                CREATE TABLE documents(id INTEGER PRIMARY KEY, status TEXT NOT NULL);
                CREATE TABLE chunks(
                    id INTEGER PRIMARY KEY,
                    doc_id INTEGER NOT NULL,
                    text TEXT DEFAULT '',
                    emb BLOB
                );
                CREATE TABLE identifier_index(
                    chunk_id INTEGER NOT NULL,
                    doc_id INTEGER NOT NULL,
                    normalized TEXT NOT NULL
                );
                """
            )
            connection.commit()
        finally:
            connection.close()
        self.retriever = self.make_retriever(numpy_module=None)

    def tearDown(self):
        self.temporary.cleanup()

    def make_retriever(self, numpy_module):
        return SQLiteHybridRetriever(
            self.database,
            numpy_module=numpy_module,
            has_fts5=lambda: False,
            terms=_terms,
            extract_anchors=_extract_anchors,
            anchor_is_strong=_anchor_is_strong,
            stem=_stem,
            stop_words=_STOP,
            query_identifiers=_query_identifiers,
        )

    def add_document(self, document_id, chunk_id, vector):
        connection = self.database.connect()
        try:
            connection.execute(
                "INSERT INTO documents(id, status) VALUES(?, 'ready')",
                (document_id,),
            )
            connection.execute(
                "INSERT INTO chunks(id, doc_id, text, emb) VALUES(?, ?, '', ?)",
                (chunk_id, document_id, struct.pack("<2f", *vector)),
            )
            connection.commit()
        finally:
            connection.close()

    def update_vector(self, chunk_id, vector):
        connection = self.database.connect()
        try:
            connection.execute(
                "UPDATE chunks SET emb=? WHERE id=?",
                (struct.pack("<2f", *vector), chunk_id),
            )
            connection.commit()
        finally:
            connection.close()

    def test_search_respects_allowed_document_ids(self):
        self.add_document(1, 11, (1.0, 0.0))
        self.add_document(2, 22, (0.0, 1.0))

        hits = self.retriever.search(
            [1.0, 0.0],
            {2},
            {},
            5,
            0.0,
        )

        self.assertEqual([hit[1] for hit in hits], [22])
        self.assertEqual(hits[0][0], 0.0)

    def test_document_bump_refreshes_cached_vectors(self):
        self.add_document(1, 11, (1.0, 0.0))
        before = self.retriever.index()
        self.assertEqual(before["ids"], [11])

        self.update_vector(11, (0.0, 1.0))
        self.retriever.bump(1)
        after = self.retriever.index()

        self.assertEqual(after["ids"], [11])
        self.assertEqual(list(after["m"][0]), [0.0, 1.0])
        self.assertEqual(list(before["m"][0]), [1.0, 0.0])

    def test_failed_index_build_restores_invalidations(self):
        self.add_document(1, 11, (1.0, 0.0))
        self.retriever.bump(1)
        original_connect = self.database.connect
        fail_once = [True]

        def failing_connect(*args, **kwargs):
            if fail_once[0]:
                fail_once[0] = False
                raise sqlite3.OperationalError("temporary database failure")
            return original_connect(*args, **kwargs)

        self.database.connect = failing_connect
        try:
            with self.assertRaises(sqlite3.OperationalError):
                self.retriever.index()
            self.assertIn(1, self.retriever._dirty_docs)
            self.assertTrue(self.retriever._full_rebuild[0])

            recovered = self.retriever.index()
            self.assertEqual(recovered["ids"], [11])
            self.assertNotIn(1, self.retriever._dirty_docs)
        finally:
            self.database.connect = original_connect

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_incremental_patch_replaces_only_dirty_document_rows(self):
        self.add_document(1, 11, (1.0, 0.0))
        self.add_document(2, 22, (0.0, 1.0))
        retriever = self.make_retriever(numpy_module=np)
        before = retriever.index()
        old_matrix = before["m"].copy()

        self.update_vector(11, (0.5, 0.5))
        retriever.bump(1)
        after = retriever.index()

        self.assertEqual(after["ids"], [11, 22])
        np.testing.assert_allclose(after["m"][0], [0.5, 0.5])
        np.testing.assert_allclose(after["m"][1], [0.0, 1.0])
        np.testing.assert_allclose(old_matrix[0], [1.0, 0.0])
        np.testing.assert_allclose(old_matrix[1], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
