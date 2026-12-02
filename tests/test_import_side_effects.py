"""Проверка отсутствия файловых побочных эффектов при импорте движка."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EngineImportSideEffectsTests(unittest.TestCase):
    def test_import_does_not_create_files_or_migrate_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "user-data"
            data_dir.mkdir()
            settings_path = data_dir / "settings.json"
            original = {
                "settings_version": 1,
                "chat_model": "custom-local-model",
                "chunk_size": 500,
                "chunk_overlap": 100,
                "rag_top_k": 8,
                "rag_fill": False,
            }
            settings_path.write_text(json.dumps(original), encoding="utf-8")

            script = r"""
import builtins
import json
import os
from pathlib import Path

data_dir = Path(os.environ["QWEN_DATA_DIR"])
settings_path = data_dir / "settings.json"
original_settings = settings_path.read_bytes()

real_open = builtins.open
def guarded_open(path, *args, **kwargs):
    if str(path).replace("\\", "/").endswith("/web/templates/index.html"):
        raise AssertionError("HTML template must not be read during import")
    return real_open(path, *args, **kwargs)
builtins.open = guarded_open

import core.engine as engine

assert not (data_dir / "files").exists()
assert not (data_dir / "app.log").exists()
assert settings_path.read_bytes() == original_settings

engine.prepare_runtime()
assert (data_dir / "files").is_dir()
assert (data_dir / "app.log").is_file()
assert settings_path.read_bytes() == original_settings

engine.migrate_settings()
migrated = json.loads(settings_path.read_text(encoding="utf-8"))
assert migrated["settings_version"] == 4
assert migrated["chat_model"] == "custom-local-model"
assert migrated["chunk_size"] == 2400
assert migrated["chunk_overlap"] == 400
assert migrated["rag_top_k"] == 20
assert migrated["rag_fill"] is True
"""
            env = os.environ.copy()
            env["QWEN_DATA_DIR"] = str(data_dir)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=PROJECT_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
