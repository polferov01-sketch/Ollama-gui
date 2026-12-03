"""Подробная локальная диагностика с экспортом исходных данных."""
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
import zipfile


class DiagnosticManager:
    """Сбор событий включается пользователем; ошибки диагностики не влияют на приложение."""

    def __init__(self, data_dir, database_path, log_file):
        self.data_dir = os.path.abspath(data_dir)
        self.database_path = os.path.abspath(database_path)
        self.log_file = os.path.abspath(log_file)
        self.root = os.path.join(self.data_dir, "diagnostics")
        self._lock = threading.RLock()
        self._enabled = False
        self._session_id = None
        self._events_path = None

    def status(self):
        with self._lock:
            return {"enabled": self._enabled, "session_id": self._session_id}

    def set_enabled(self, enabled):
        with self._lock:
            enabled = bool(enabled)
            if enabled and not self._enabled:
                os.makedirs(self.root, exist_ok=True)
                self._session_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
                self._events_path = os.path.join(self.root, self._session_id + ".jsonl")
            self._enabled = enabled
            return self.status()

    def record(self, event, **data):
        """Записывает событие отдельно от основного потока; исключения намеренно подавляются."""
        try:
            with self._lock:
                if not self._enabled or not self._events_path:
                    return False
                payload = {
                    "timestamp": time.time(),
                    "session_id": self._session_id,
                    "thread": threading.current_thread().name,
                    "event": str(event),
                    **data,
                }
                with open(self._events_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            return True
        except Exception:
            logging.exception("Не удалось записать диагностическое событие")
            return False

    def export_zip(self):
        """Формирует согласованный снимок БД и добавляет оригиналы, настройки и логи."""
        with self._lock:
            session_id = self._session_id
            events_path = self._events_path
        if not session_id:
            raise RuntimeError("Сначала включите подробную диагностику и воспроизведите проблему")
        os.makedirs(self.root, exist_ok=True)
        archive_path = os.path.join(self.root, "diagnostics-" + session_id + ".zip")
        snapshot_path = os.path.join(self.root, ".snapshot-" + session_id + ".db")
        manifest = {
            "created_at": time.time(),
            "session_id": session_id,
            "contains_original_documents": True,
            "contains_database_snapshot": True,
            "privacy_notice": "Архив содержит исходные документы, базу знаний, распознанные тексты, сообщения и настройки. Перед отправкой проверьте его содержимое.",
        }
        try:
            if os.path.isfile(self.database_path):
                source = sqlite3.connect(self.database_path, timeout=30)
                target = sqlite3.connect(snapshot_path)
                try:
                    source.execute("PRAGMA busy_timeout=30000")
                    source.backup(target)
                finally:
                    target.close()
                    source.close()
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                archive.writestr("README.txt",
                    "Диагностический архив Ollama GUI.\n"
                    "Содержит исходные файлы документов, снимок SQLite, настройки, журналы и диагностические события.\n"
                    "Данные могут включать конфиденциальную информацию. Проверьте архив перед передачей третьим лицам.\n")
                if os.path.isfile(snapshot_path):
                    archive.write(snapshot_path, "data/app.db")
                for name in ("settings.json", "app.log", "app.log.1", "app.log.2", "app.log.3"):
                    path = os.path.join(self.data_dir, name)
                    if os.path.isfile(path):
                        archive.write(path, "data/" + name)
                files_dir = os.path.join(self.data_dir, "files")
                if os.path.isdir(files_dir):
                    for root, dirs, names in os.walk(files_dir):
                        dirs.sort()
                        for name in sorted(names):
                            path = os.path.join(root, name)
                            if os.path.isfile(path) and not os.path.islink(path):
                                archive.write(path, os.path.join("data/files", os.path.relpath(path, files_dir)))
                if events_path and os.path.isfile(events_path):
                    archive.write(events_path, "diagnostics/" + os.path.basename(events_path))
            return archive_path
        finally:
            try:
                if os.path.exists(snapshot_path):
                    os.remove(snapshot_path)
            except OSError:
                logging.exception("Не удалось удалить временный снимок диагностической БД")
