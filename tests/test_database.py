"""Regression tests for SQLite persistence, migrations, and backup integrity."""
import json
import os
import sqlite3
import tempfile
import unittest

from core.database import Database


def _empty_identifiers(_text):
    return []


def _empty_summary(_pages):
    return ""


def _compact_sources(_sources):
    return {"compacted": True}


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = os.path.join(self.temp_dir.name, "app.db")
        self.database = Database(self.db_path, self.temp_dir.name, 5)

    def initialize(self):
        return self.database.initialize(
            _empty_identifiers,
            _empty_summary,
            _compact_sources,
            "bge-m3",
            "bge-m3",
        )

    def test_initialize_is_idempotent_and_preserves_records(self):
        self.initialize()
        project_id = self.database.query(
            "INSERT INTO projects(name, created) VALUES(?, ?)",
            ("Test project", 1.0),
            True,
        )
        self.database.query(
            "INSERT INTO chats(title, scope, updated, project_id) VALUES(?,?,?,?)",
            ("Test chat", "", 1.0, project_id),
            True,
        )

        self.initialize()
        rows = self.database.query(
            "SELECT name FROM projects WHERE id=?",
            (project_id,),
        )
        self.assertEqual(rows, [{"name": "Test project"}])
        self.assertTrue(self.database.integrity_check()["ok"])

    def test_query_enforces_foreign_keys_and_rolls_back_invalid_insert(self):
        self.initialize()
        with self.assertRaises(sqlite3.IntegrityError):
            self.database.query(
                "INSERT INTO chats(title, project_id) VALUES(?, ?)",
                ("orphan", 999999),
                True,
            )
        self.assertEqual(
            self.database.query("SELECT COUNT(*) AS n FROM chats")[0]["n"],
            0,
        )

    def test_legacy_schema_migrates_columns_and_keeps_existing_content(self):
        connection = sqlite3.connect(self.db_path)
        try:
            connection.executescript("""
                CREATE TABLE projects(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    created REAL NOT NULL
                );
                CREATE TABLE chats(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    scope TEXT,
                    updated REAL
                );
                CREATE TABLE messages(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT,
                    content TEXT,
                    thinking TEXT,
                    sources TEXT,
                    stats TEXT,
                    created REAL
                );
                CREATE TABLE documents(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    ext TEXT,
                    size INTEGER,
                    sha TEXT,
                    status TEXT,
                    progress TEXT,
                    error TEXT,
                    pages INTEGER DEFAULT 0,
                    ocr_pages INTEGER DEFAULT 0,
                    chunks INTEGER DEFAULT 0,
                    chars INTEGER DEFAULT 0,
                    fulltext TEXT,
                    created REAL
                );
                CREATE TABLE chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                    page INTEGER,
                    text TEXT,
                    emb BLOB
                );
                INSERT INTO projects(name, created) VALUES('По умолчанию', 1.0);
                INSERT INTO chats(title, scope, updated) VALUES('Old chat', '', 2.0);
                INSERT INTO documents(
                    name, ext, size, sha, status, progress, error,
                    pages, ocr_pages, chunks, chars, fulltext, created
                ) VALUES(
                    'Заметка: legacy', '.note', 4, 'legacy-sha', 'ready', '',
                    NULL, 1, 0, 0, 4, 'legacy body', 3.0
                );
                INSERT INTO messages(chat_id, role, content, sources, created)
                VALUES(1, 'user', 'old message', '["xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"]', 4.0);
                PRAGMA user_version=2;
            """)
            connection.commit()
        finally:
            connection.close()

        self.initialize()

        check = sqlite3.connect(self.db_path)
        try:
            chat_columns = {row[1] for row in check.execute("PRAGMA table_info(chats)")}
            document_columns = {row[1] for row in check.execute("PRAGMA table_info(documents)")}
            message_columns = {row[1] for row in check.execute("PRAGMA table_info(messages)")}
        finally:
            check.close()

        self.assertIn("project_id", chat_columns)
        self.assertIn("orig", document_columns)
        self.assertIn("project_id", document_columns)
        self.assertIn("summary", document_columns)
        self.assertIn("rating", message_columns)
        self.assertEqual(
            self.database.query("SELECT content FROM messages WHERE id=1"),
            [{"content": "old message"}],
        )
        compacted = self.database.query("SELECT sources FROM messages WHERE id=1")[0]["sources"]
        self.assertEqual(json.loads(compacted), {"compacted": True})
        self.assertEqual(
            self.database.query("SELECT title, text FROM manual_knowledge"),
            [{"title": "legacy", "text": "body"}],
        )
        self.assertEqual(
            self.database.query("PRAGMA user_version")[0]["user_version"],
            5,
        )
        self.assertTrue(self.database.integrity_check()["ok"])

    def test_backup_is_published_only_after_integrity_checks(self):
        self.initialize()
        self.database.query(
            "INSERT INTO projects(name, created) VALUES(?, ?)",
            ("Backup test", 1.0),
            True,
        )
        backup_path = self.database.backup()
        self.assertTrue(backup_path)
        self.assertTrue(os.path.isfile(backup_path))
        self.assertFalse(os.path.exists(backup_path + ".tmp"))
        self.assertTrue(self.database.integrity_check(path=backup_path)["ok"])
        copied = sqlite3.connect(backup_path)
        try:
            names = {row[0] for row in copied.execute("SELECT name FROM projects")}
        finally:
            copied.close()
        self.assertIn("Backup test", names)


if __name__ == "__main__":
    unittest.main()
