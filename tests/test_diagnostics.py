import os
import tempfile
import unittest
import zipfile

from core.diagnostics import DiagnosticManager


class DiagnosticManagerTests(unittest.TestCase):
    def test_disabled_by_default_and_records_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            manager = DiagnosticManager(root, os.path.join(root, "app.db"), os.path.join(root, "app.log"))
            self.assertFalse(manager.status()["enabled"])
            self.assertFalse(manager.record("ignored"))
            manager.set_enabled(True)
            self.assertTrue(manager.record("sample", value="тест"))
            manager.set_enabled(False)
            archive = manager.export_zip()
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
                self.assertTrue(any(name.startswith("diagnostics/") and name.endswith(".jsonl") for name in names))
                self.assertIn("manifest.json", names)

    def test_export_includes_original_files_and_database_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "files"))
            with open(os.path.join(root, "files", "source.txt"), "w", encoding="utf-8") as f:
                f.write("исходный документ")
            db = os.path.join(root, "app.db")
            import sqlite3
            connection = sqlite3.connect(db)
            connection.execute("CREATE TABLE sample(value TEXT)")
            connection.execute("INSERT INTO sample VALUES('source')")
            connection.commit()
            connection.close()
            manager = DiagnosticManager(root, db, os.path.join(root, "app.log"))
            manager.set_enabled(True)
            archive = manager.export_zip()
            with zipfile.ZipFile(archive) as stream:
                self.assertIn("data/files/source.txt", stream.namelist())
                self.assertIn("data/app.db", stream.namelist())


if __name__ == "__main__":
    unittest.main()
